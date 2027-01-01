// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Daniel Cook (cook0001). All Rights Reserved.
//
// Clean-room software implementation of Metal 3 MTLIOCommandQueue, MTLIOCommandBuffer,
// and MTLIOFileHandle backed by POSIX pread, GCD dispatch queues, Apple's
// Compression.framework (LZFSE / LZ4 / LZMA / ZLIB), MTLBlitCommandEncoder, and
// MTLSharedEvent synchronization.

#import "m3c_io_queue.h"

#include <compression.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static NSError *m3c_io_error(MTLIOError code, NSString *msg) {
	return [NSError errorWithDomain:MTLIOErrorDomain
	                           code:code
	                       userInfo:@{ NSLocalizedDescriptionKey: msg ?: @"Metal IO error" }];
}

static bool pread_exact(int fd, uint8_t *dst, size_t len, uint64_t offset) {
	size_t done = 0;
	while (done < len) {
		ssize_t r = pread(fd, dst + done, len - done, (off_t)(offset + done));
		if (r < 0) {
			if (errno == EINTR)
				continue;
			return false;
		}
		if (r == 0)
			return false;
		done += (size_t)r;
	}
	return true;
}

// Compressed files are untrusted input: a few KB can expand to many GB, and container
// chunks may overlap. All chunks of one file share this budget of decoded bytes.
static uint64_t m3c_decode_budget(void) {
	return (uint64_t)NSProcessInfo.processInfo.physicalMemory / 2;
}

static bool budget_take(atomic_uint_fast64_t *budget, uint64_t n) {
	uint_fast64_t left = atomic_load_explicit(budget, memory_order_relaxed);
	do {
		if (n > left) return false;
	} while (!atomic_compare_exchange_weak_explicit(budget, &left, left - n, memory_order_relaxed, memory_order_relaxed));
	return true;
}

static void budget_refund(atomic_uint_fast64_t *budget, uint64_t n) {
	atomic_fetch_add_explicit(budget, n, memory_order_relaxed);
}

static compression_algorithm m3c_compression_algo(MTLIOCompressionMethod method) {
	switch (method) {
		case MTLIOCompressionMethodZlib:     return COMPRESSION_ZLIB;
		case MTLIOCompressionMethodLZFSE:    return COMPRESSION_LZFSE;
		case MTLIOCompressionMethodLZ4:      return COMPRESSION_LZ4;
		case MTLIOCompressionMethodLZMA:     return COMPRESSION_LZMA;
		case MTLIOCompressionMethodLZBitmap: return COMPRESSION_LZFSE;
		default:                             return COMPRESSION_LZFSE;
	}
}

// ============================================================================
// M3CIOFileHandle
// ============================================================================

@implementation M3CIOFileHandle {
	int _fd;
	uint64_t _fileSize;
	BOOL _isCompressed;
	MTLIOCompressionMethod _method;
	// Cached decompressed payload for compressed MTLIO handles (lazy-decoded once).
	NSData *_decodedData;
	dispatch_queue_t _decodeLock;
}

@synthesize label = _label;

- (int)fileDescriptor { return _fd; }
- (uint64_t)fileSize { return _fileSize; }
- (BOOL)isCompressed { return _isCompressed; }
- (MTLIOCompressionMethod)compressionMethod { return _method; }

- (nullable instancetype)initWithURL:(NSURL *)url
                          compressed:(BOOL)compressed
                   compressionMethod:(MTLIOCompressionMethod)method
                               error:(NSError **)error {
	self = [super init];
	if (!self) return nil;

	_fd = -1;
	_isCompressed = compressed;
	_method = method;
	_decodeLock = dispatch_queue_create("org.patchcraft.m3c.iohandle.decode", DISPATCH_QUEUE_SERIAL);

	if (!url || !url.isFileURL || !url.path) {
		if (error) *error = m3c_io_error(MTLIOErrorURLInvalid, @"Invalid file URL for MTLIOFileHandle");
		return nil;
	}

	// O_NONBLOCK: opening a FIFO must not hang before the S_ISREG check below.
	int fd = open(url.fileSystemRepresentation, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
	if (fd < 0) {
		if (error) {
			*error = m3c_io_error(
				MTLIOErrorURLInvalid,
				[NSString stringWithFormat:@"Failed to open %@: %s", url.path, strerror(errno)]
			);
		}
		return nil;
	}

	struct stat st;
	if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
		close(fd);
		if (error) *error = m3c_io_error(MTLIOErrorURLInvalid, @"MTLIOFileHandle target is not a regular file");
		return nil;
	}

	_fd = fd;
	_fileSize = (uint64_t)st.st_size;
	return self;
}

- (void)dealloc {
	if (_fd >= 0) {
		close(_fd);
		_fd = -1;
	}
}

static bool decode_stream_chunk(const uint8_t *src, size_t srcLen, compression_algorithm algo, atomic_uint_fast64_t *budget, NSMutableData *dst) {
	compression_stream stream;
	if (compression_stream_init(&stream, COMPRESSION_STREAM_DECODE, algo) != COMPRESSION_STATUS_OK)
		return false;
	stream.src_ptr = src;
	stream.src_size = srcLen;
	uint8_t scratch[65536];
	bool ok = true;
	while (true) {
		stream.dst_ptr = scratch;
		stream.dst_size = sizeof(scratch);
		compression_status st = compression_stream_process(&stream, COMPRESSION_STREAM_FINALIZE);
		size_t produced = sizeof(scratch) - stream.dst_size;
		if (produced > 0) {
			if (!budget_take(budget, produced)) {
				ok = false;
				break;
			}
			[dst appendBytes:scratch length:produced];
		}
		if (st == COMPRESSION_STATUS_END)
			break;
		if (st == COMPRESSION_STATUS_ERROR || (produced == 0 && stream.src_size == 0)) {
			ok = false;
			break;
		}
	}
	compression_stream_destroy(&stream);
	return ok;
}

static bool decode_lz4_raw_buffer(const uint8_t *src, size_t srcLen, uint64_t hintOutSize, atomic_uint_fast64_t *budget, NSMutableData *dst) {
	// Apple's Compression.framework only supports COMPRESSION_LZ4_RAW via
	// compression_decode_buffer (not compression_stream_init). Allocate +1 byte
	// beyond hintOutSize so outLen < cap reliably detects truncation.
	const size_t kMaxCap = 64ULL * 1024ULL * 1024ULL + 1ULL;
	size_t cap;
	if (hintOutSize > 0 && hintOutSize < kMaxCap) {
		cap = (size_t)hintOutSize + 1;
	} else if (srcLen < (16ULL * 1024ULL * 1024ULL)) {
		cap = srcLen * 4 + 4096;
	} else {
		cap = kMaxCap;
	}
	if (cap < 4096) cap = 4096;

	for (int attempt = 0; attempt < 16; ++attempt) {
		uint8_t *buf = (uint8_t *)malloc(cap);
		if (!buf) return false;
		size_t outLen = compression_decode_buffer(buf, cap, src, srcLen, NULL, COMPRESSION_LZ4_RAW);
		if (outLen > 0 && outLen < cap) {
			if (!budget_take(budget, outLen)) {
				free(buf);
				return false;
			}
			[dst appendBytes:buf length:outLen];
			free(buf);
			return true;
		}
		free(buf);
		if (outLen == 0) return false;
		if (cap >= kMaxCap) return false;
		cap = (cap > kMaxCap / 2) ? kMaxCap : (cap * 2);
	}
	return false;
}

static bool decode_chunk_for_method(
	const uint8_t *src,
	size_t srcLen,
	MTLIOCompressionMethod method,
	uint64_t hintOutSize,
	atomic_uint_fast64_t *budget,
	NSMutableData *dst
) {
	if (method == MTLIOCompressionMethodLZ4) {
		// Apple's 0xbadc0fee MTLIO container stores raw LZ4 blocks (COMPRESSION_LZ4_RAW),
		// whereas standalone Compression.framework streams carry a "bv41" header (COMPRESSION_LZ4).
		const bool hasBv41 = (srcLen >= 4 && memcmp(src, "bv41", 4) == 0);
		if (hasBv41) {
			NSUInteger mark = dst.length;
			if (decode_stream_chunk(src, srcLen, COMPRESSION_LZ4, budget, dst))
				return true;
			budget_refund(budget, dst.length - mark);
			[dst setLength:mark];
		}
		if (decode_lz4_raw_buffer(src, srcLen, hintOutSize, budget, dst))
			return true;
		if (!hasBv41) {
			NSUInteger mark = dst.length;
			if (decode_stream_chunk(src, srcLen, COMPRESSION_LZ4, budget, dst))
				return true;
			budget_refund(budget, dst.length - mark);
			[dst setLength:mark];
		}
		return false;
	}
	NSUInteger mark = dst.length;
	if (decode_stream_chunk(src, srcLen, m3c_compression_algo(method), budget, dst))
		return true;
	budget_refund(budget, dst.length - mark);
	[dst setLength:mark];
	return false;
}

// Decodes either Apple's chunked MTLIO compressed container (0xbadc0fee magic)
// or a raw Compression.framework stream into memory once.
- (nullable NSData *)decodeCompressedPayload:(NSError **)error {
	__block NSData *result = nil;
	__block NSError *localErr = nil;

	dispatch_sync(_decodeLock, ^{
		if (self->_decodedData) {
			result = self->_decodedData;
			return;
		}
		if (self->_fileSize == 0) {
			self->_decodedData = [NSData data];
			result = self->_decodedData;
			return;
		}

		uint8_t *raw = (uint8_t *)malloc((size_t)self->_fileSize);
		if (!raw) {
			localErr = m3c_io_error(MTLIOErrorInternal, @"Out of memory reading compressed IO file");
			return;
		}
		if (!pread_exact(self->_fd, raw, (size_t)self->_fileSize, 0)) {
			free(raw);
			localErr = m3c_io_error(MTLIOErrorInternal, @"Failed reading compressed IO file");
			return;
		}

		NSMutableData *decoded = [NSMutableData data];
		__block atomic_uint_fast64_t budget = m3c_decode_budget();

		// Check for Apple's MTLIOCompressionContext container:
		//   Header (24 B): u32 magic (0xbadc0fee), u32 flags, u64 chunkSize, u64 numChunks
		//   Table (numChunks * 24 B): { u64 isCompressed, u64 offset, u64 byteSize }
		if (self->_fileSize >= 24) {
			uint32_t magic = 0;
			memcpy(&magic, raw, 4);
			if (magic == 0xbadc0feeU) {
				uint64_t chunkSize = 0, numChunks = 0;
				memcpy(&chunkSize, raw + 8, 8);
				memcpy(&numChunks, raw + 16, 8);
				if (numChunks == 0) {
					free(raw);
					self->_decodedData = [NSData data];
					result = self->_decodedData;
					return;
				}
				if (numChunks <= 1048576ULL &&
				    24ULL + numChunks * 24ULL <= self->_fileSize) {
					bool allOk = true;
					if (numChunks >= 4) {
						// Parallel multi-core chunk decompression across GCD worker pool.
						void **parts = (void **)calloc((size_t)numChunks, sizeof(void *));
						size_t *partLens = (size_t *)calloc((size_t)numChunks, sizeof(size_t));
						if (parts && partLens) {
							__block atomic_bool anyFail = false;
							MTLIOCompressionMethod method = self->_method;
							uint64_t fSize = self->_fileSize;
							dispatch_apply((size_t)numChunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
								if (atomic_load_explicit(&anyFail, memory_order_relaxed)) return;
								uint64_t cFlags = 0, cOff = 0, cLen = 0;
								const size_t ent = (size_t)(24ULL + (uint64_t)c * 24ULL);
								memcpy(&cFlags, raw + ent, 8);
								memcpy(&cOff, raw + ent + 8, 8);
								memcpy(&cLen, raw + ent + 16, 8);
								if (cOff > fSize || cLen > fSize - cOff) {
									atomic_store_explicit(&anyFail, true, memory_order_release);
									return;
								}
								if (cFlags == 0) {
									if (!budget_take(&budget, cLen)) {
										atomic_store_explicit(&anyFail, true, memory_order_release);
										return;
									}
									void *copy = malloc((size_t)(cLen > 0 ? cLen : 1));
									if (!copy) {
										atomic_store_explicit(&anyFail, true, memory_order_release);
										return;
									}
									if (cLen > 0) memcpy(copy, raw + cOff, (size_t)cLen);
									parts[c] = copy;
									partLens[c] = (size_t)cLen;
								} else {
									@autoreleasepool {
										NSMutableData *local = [NSMutableData dataWithCapacity:(NSUInteger)(chunkSize > 0 && chunkSize <= 16ULL * 1024ULL * 1024ULL ? chunkSize : 4096ULL)];
										if (!decode_chunk_for_method(raw + cOff, (size_t)cLen, method, chunkSize, &budget, local)) {
											atomic_store_explicit(&anyFail, true, memory_order_release);
											return;
										}
										size_t outL = local.length;
										void *copy = malloc(outL > 0 ? outL : 1);
										if (!copy) {
											atomic_store_explicit(&anyFail, true, memory_order_release);
											return;
										}
										if (outL > 0) memcpy(copy, local.bytes, outL);
										parts[c] = copy;
										partLens[c] = outL;
									}
								}
							});
							allOk = !atomic_load_explicit(&anyFail, memory_order_acquire);
							if (allOk) {
								size_t totalLen = 0;
								for (uint64_t c = 0; c < numChunks; ++c) {
									if (partLens[c] > SIZE_MAX - totalLen) {
										allOk = false;
										break;
									}
									totalLen += partLens[c];
								}
								if (allOk) {
									[decoded setLength:totalLen];
									uint8_t *dstBytes = (uint8_t *)decoded.mutableBytes;
									size_t cursor = 0;
									for (uint64_t c = 0; c < numChunks; ++c) {
										if (partLens[c] > 0) {
											memcpy(dstBytes + cursor, parts[c], partLens[c]);
											cursor += partLens[c];
										}
										// Release early so peak memory stays near the decoded size.
										free(parts[c]);
										parts[c] = NULL;
									}
								}
							}
							for (uint64_t c = 0; c < numChunks; ++c) free(parts[c]);
						} else {
							allOk = false;
						}
						free(parts);
						free(partLens);
					} else {
						for (uint64_t c = 0; c < numChunks; ++c) {
							uint64_t cFlags = 0, cOff = 0, cLen = 0;
							const size_t ent = (size_t)(24ULL + c * 24ULL);
							memcpy(&cFlags, raw + ent, 8);
							memcpy(&cOff, raw + ent + 8, 8);
							memcpy(&cLen, raw + ent + 16, 8);
							if (cOff > self->_fileSize || cLen > self->_fileSize - cOff) {
								allOk = false;
								break;
							}
							if (cFlags == 0) {
								if (!budget_take(&budget, cLen)) {
									allOk = false;
									break;
								}
								[decoded appendBytes:raw + cOff length:(size_t)cLen];
							} else if (!decode_chunk_for_method(raw + cOff, (size_t)cLen, self->_method, chunkSize, &budget, decoded)) {
								allOk = false;
								break;
							}
						}
					}
					if (allOk && decoded.length > 0) {
						free(raw);
						self->_decodedData = decoded;
						result = decoded;
						return;
					}
					// Recognized 0xbadc0fee container failed (corrupt, OOB, or over budget):
					// do not fall through to headerless raw-stream decoding (e.g. LZ4_RAW).
					free(raw);
					localErr = m3c_io_error(MTLIOErrorInternal, @"Corrupt or oversized compressed MTLIO container");
					return;
				}
			}
		}

		// Fallback: raw Compression.framework stream.
		atomic_store_explicit(&budget, m3c_decode_budget(), memory_order_relaxed);
		if (decode_chunk_for_method(raw, (size_t)self->_fileSize, self->_method, 0, &budget, decoded) && decoded.length > 0) {
			free(raw);
			self->_decodedData = decoded;
			result = decoded;
			return;
		}

		free(raw);
		localErr = m3c_io_error(MTLIOErrorInternal, @"Unsupported or corrupt compressed MTLIO stream");
	});

	if (!result && error) *error = localErr;
	return result;
}

- (BOOL)readBytes:(void *)dst length:(size_t)length atOffset:(uint64_t)offset error:(NSError **)error {
	if (length == 0) return YES;
	if (!dst) {
		if (error) *error = m3c_io_error(MTLIOErrorInternal, @"NULL destination buffer");
		return NO;
	}

	if (_isCompressed) {
		NSData *decoded = [self decodeCompressedPayload:error];
		if (!decoded) return NO;
		if (offset > decoded.length || length > decoded.length - offset) {
			if (error) *error = m3c_io_error(MTLIOErrorInternal, @"Read range exceeds decompressed MTLIOFileHandle size");
			return NO;
		}
		memcpy(dst, (const uint8_t *)decoded.bytes + offset, length);
		return YES;
	}

	if (offset > _fileSize || length > _fileSize - offset) {
		if (error) *error = m3c_io_error(MTLIOErrorInternal, @"Read range exceeds MTLIOFileHandle size");
		return NO;
	}
	if (!pread_exact(_fd, (uint8_t *)dst, length, offset)) {
		if (error) *error = m3c_io_error(MTLIOErrorInternal, @"pread() failed on MTLIOFileHandle");
		return NO;
	}
	return YES;
}

@end

// ============================================================================
// M3CIOCommand / M3CIOCommandBuffer
// ============================================================================

typedef NS_ENUM(NSInteger, M3CIOOpKind) {
	M3CIOOpLoadBytes = 0,
	M3CIOOpLoadBuffer,
	M3CIOOpLoadTexture,
	M3CIOOpCopyStatus,
	M3CIOOpWaitEvent,
	M3CIOOpSignalEvent,
	M3CIOOpBarrier,
};

@interface M3CIOOp : NSObject
@property (nonatomic) M3CIOOpKind kind;
@property (nonatomic) void *rawPointer;
@property (nonatomic, strong, nullable) id<MTLBuffer> buffer;
@property (nonatomic, strong, nullable) id<MTLTexture> texture;
@property (nonatomic, strong, nullable) M3CIOFileHandle *handle;
@property (nonatomic, strong, nullable) id<MTLSharedEvent> event;
@property (nonatomic) uint64_t eventValue;
@property (nonatomic) NSUInteger dstOffset;
@property (nonatomic) NSUInteger srcOffset;
@property (nonatomic) NSUInteger size;
@property (nonatomic) NSUInteger slice;
@property (nonatomic) NSUInteger level;
@property (nonatomic) MTLSize texSize;
@property (nonatomic) NSUInteger bytesPerRow;
@property (nonatomic) NSUInteger bytesPerImage;
@property (nonatomic) MTLOrigin dstOrigin;
@end

@implementation M3CIOOp
@end

@interface M3CIOCommandBuffer : NSObject <MTLIOCommandBuffer>
@property (nullable, copy, atomic) NSString *label;
@property (readonly) MTLIOStatus status;
@property (nullable, readonly) NSError *error;
- (instancetype)initWithQueue:(M3CIOCommandQueue *)queue
                dispatchQueue:(dispatch_queue_t)dq
                 metalQueue:(id<MTLCommandQueue>)mtlQueue
             scratchAllocator:(nullable id<MTLIOScratchBufferAllocator>)allocator
                  concurrency:(dispatch_semaphore_t)inFlightSem;
@end

static void m3c_pixel_format_block_size(MTLPixelFormat fmt, NSUInteger *outW, NSUInteger *outH) {
	NSUInteger w = 1, h = 1;
	switch (fmt) {
		case MTLPixelFormatBC1_RGBA:
		case MTLPixelFormatBC1_RGBA_sRGB:
		case MTLPixelFormatBC2_RGBA:
		case MTLPixelFormatBC2_RGBA_sRGB:
		case MTLPixelFormatBC3_RGBA:
		case MTLPixelFormatBC3_RGBA_sRGB:
		case MTLPixelFormatBC4_RUnorm:
		case MTLPixelFormatBC4_RSnorm:
		case MTLPixelFormatBC5_RGUnorm:
		case MTLPixelFormatBC5_RGSnorm:
		case MTLPixelFormatBC6H_RGBFloat:
		case MTLPixelFormatBC6H_RGBUfloat:
		case MTLPixelFormatBC7_RGBAUnorm:
		case MTLPixelFormatBC7_RGBAUnorm_sRGB:
		case MTLPixelFormatEAC_R11Unorm:
		case MTLPixelFormatEAC_R11Snorm:
		case MTLPixelFormatEAC_RG11Unorm:
		case MTLPixelFormatEAC_RG11Snorm:
		case MTLPixelFormatEAC_RGBA8:
		case MTLPixelFormatEAC_RGBA8_sRGB:
		case MTLPixelFormatETC2_RGB8:
		case MTLPixelFormatETC2_RGB8_sRGB:
		case MTLPixelFormatETC2_RGB8A1:
		case MTLPixelFormatETC2_RGB8A1_sRGB:
		case MTLPixelFormatASTC_4x4_sRGB:
		case MTLPixelFormatASTC_4x4_LDR:
		case MTLPixelFormatASTC_4x4_HDR:
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
		case MTLPixelFormatPVRTC_RGB_4BPP:
		case MTLPixelFormatPVRTC_RGB_4BPP_sRGB:
		case MTLPixelFormatPVRTC_RGBA_4BPP:
		case MTLPixelFormatPVRTC_RGBA_4BPP_sRGB:
			w = 4; h = 4; break;
		case MTLPixelFormatPVRTC_RGB_2BPP:
		case MTLPixelFormatPVRTC_RGB_2BPP_sRGB:
		case MTLPixelFormatPVRTC_RGBA_2BPP:
		case MTLPixelFormatPVRTC_RGBA_2BPP_sRGB:
#pragma clang diagnostic pop
			w = 8; h = 4; break;
		case MTLPixelFormatASTC_5x4_sRGB:
		case MTLPixelFormatASTC_5x4_LDR:
		case MTLPixelFormatASTC_5x4_HDR:
			w = 5; h = 4; break;
		case MTLPixelFormatASTC_5x5_sRGB:
		case MTLPixelFormatASTC_5x5_LDR:
		case MTLPixelFormatASTC_5x5_HDR:
			w = 5; h = 5; break;
		case MTLPixelFormatASTC_6x5_sRGB:
		case MTLPixelFormatASTC_6x5_LDR:
		case MTLPixelFormatASTC_6x5_HDR:
			w = 6; h = 5; break;
		case MTLPixelFormatASTC_8x5_sRGB:
		case MTLPixelFormatASTC_8x5_LDR:
		case MTLPixelFormatASTC_8x5_HDR:
			w = 8; h = 5; break;
		case MTLPixelFormatASTC_10x5_sRGB:
		case MTLPixelFormatASTC_10x5_LDR:
		case MTLPixelFormatASTC_10x5_HDR:
			w = 10; h = 5; break;
		case MTLPixelFormatASTC_6x6_sRGB:
		case MTLPixelFormatASTC_6x6_LDR:
		case MTLPixelFormatASTC_6x6_HDR:
			w = 6; h = 6; break;
		case MTLPixelFormatASTC_8x6_sRGB:
		case MTLPixelFormatASTC_8x6_LDR:
		case MTLPixelFormatASTC_8x6_HDR:
			w = 8; h = 6; break;
		case MTLPixelFormatASTC_10x6_sRGB:
		case MTLPixelFormatASTC_10x6_LDR:
		case MTLPixelFormatASTC_10x6_HDR:
			w = 10; h = 6; break;
		case MTLPixelFormatASTC_8x8_sRGB:
		case MTLPixelFormatASTC_8x8_LDR:
		case MTLPixelFormatASTC_8x8_HDR:
			w = 8; h = 8; break;
		case MTLPixelFormatASTC_10x8_sRGB:
		case MTLPixelFormatASTC_10x8_LDR:
		case MTLPixelFormatASTC_10x8_HDR:
			w = 10; h = 8; break;
		case MTLPixelFormatASTC_10x10_sRGB:
		case MTLPixelFormatASTC_10x10_LDR:
		case MTLPixelFormatASTC_10x10_HDR:
			w = 10; h = 10; break;
		case MTLPixelFormatASTC_12x10_sRGB:
		case MTLPixelFormatASTC_12x10_LDR:
		case MTLPixelFormatASTC_12x10_HDR:
			w = 12; h = 10; break;
		case MTLPixelFormatASTC_12x12_sRGB:
		case MTLPixelFormatASTC_12x12_LDR:
		case MTLPixelFormatASTC_12x12_HDR:
			w = 12; h = 12; break;
		default:
			break;
	}
	if (outW) *outW = w;
	if (outH) *outH = h;
}

static bool m3c_extent_valid(NSUInteger origin, NSUInteger size, NSUInteger base, NSUInteger level, NSUInteger block) {
	NSUInteger limit = (level < 64) ? MAX(base >> level, (NSUInteger)1) : 1;
	limit = (limit + block - 1) / block * block; // Compressed blocks may overhang small mips.
	return origin <= limit && size <= limit - origin;
}

// Metal only checks blit regions when the validation layer is on.
static bool m3c_texture_region_valid(
	id<MTLTexture> tex,
	NSUInteger slice,
	NSUInteger level,
	MTLOrigin origin,
	MTLSize size,
	NSUInteger blockW,
	NSUInteger blockH
) {
	const bool cube = tex.textureType == MTLTextureTypeCube || tex.textureType == MTLTextureTypeCubeArray;
	if (level >= tex.mipmapLevelCount) return false;
	if (cube && tex.arrayLength > NSUIntegerMax / 6) return false;
	if (slice >= tex.arrayLength * (cube ? 6 : 1)) return false;
	return m3c_extent_valid(origin.x, size.width, tex.width, level, blockW) &&
	       m3c_extent_valid(origin.y, size.height, tex.height, level, blockH) &&
	       m3c_extent_valid(origin.z, size.depth, tex.depth, level, 1);
}

@implementation M3CIOCommandBuffer {
	M3CIOCommandQueue *_queue;
	dispatch_queue_t _dq;
	id<MTLCommandQueue> _mtlQueue;
	id<MTLIOScratchBufferAllocator> _scratchAllocator;
	dispatch_semaphore_t _inFlightSem;

	NSMutableArray<M3CIOOp *> *_ops;
	NSMutableArray<MTLIOCommandBufferHandler> *_handlers;
	dispatch_semaphore_t _doneSem;
	dispatch_semaphore_t _activeWaitSem;
	pthread_mutex_t _lock;
	_Atomic NSInteger _status;
	_Atomic BOOL _cancelRequested;
	_Atomic BOOL _committed;
	NSError *_error;
}

@synthesize label = _label;

- (instancetype)initWithQueue:(M3CIOCommandQueue *)queue
                dispatchQueue:(dispatch_queue_t)dq
                   metalQueue:(id<MTLCommandQueue>)mtlQueue
             scratchAllocator:(nullable id<MTLIOScratchBufferAllocator>)allocator
                  concurrency:(dispatch_semaphore_t)inFlightSem {
	self = [super init];
	if (!self) return nil;
	_queue = queue;
	_dq = dq;
	_mtlQueue = mtlQueue;
	_scratchAllocator = allocator;
	_inFlightSem = inFlightSem;
	_ops = [NSMutableArray array];
	_handlers = [NSMutableArray array];
	_doneSem = dispatch_semaphore_create(0);
	pthread_mutex_init(&_lock, NULL);
	atomic_store(&_status, MTLIOStatusPending);
	atomic_store(&_cancelRequested, NO);
	atomic_store(&_committed, NO);
	return self;
}

- (void)dealloc {
	pthread_mutex_destroy(&_lock);
}

- (MTLIOStatus)status {
	return (MTLIOStatus)atomic_load_explicit(&_status, memory_order_acquire);
}

- (nullable NSError *)error {
	pthread_mutex_lock(&_lock);
	NSError *e = _error;
	pthread_mutex_unlock(&_lock);
	return e;
}

- (void)addCompletedHandler:(MTLIOCommandBufferHandler)block {
	if (!block) return;
	BOOL alreadyDone = NO;
	pthread_mutex_lock(&_lock);
	if (self.status != MTLIOStatusPending) {
		alreadyDone = YES;
	} else {
		[_handlers addObject:[block copy]];
	}
	pthread_mutex_unlock(&_lock);
	if (alreadyDone) {
		block(self);
	}
}

- (void)appendOp:(M3CIOOp *)op {
	// Same lock as commit: once committed, executeAllOps iterates _ops on another thread.
	pthread_mutex_lock(&_lock);
	if (!atomic_load_explicit(&_committed, memory_order_acquire)) {
		[_ops addObject:op];
	}
	pthread_mutex_unlock(&_lock);
}

- (void)loadBytes:(void *)pointer
             size:(NSUInteger)size
     sourceHandle:(id<MTLIOFileHandle>)sourceHandle
sourceHandleOffset:(NSUInteger)sourceHandleOffset {
	M3CIOOp *op = [M3CIOOp new];
	op.kind = M3CIOOpLoadBytes;
	op.rawPointer = pointer;
	op.size = size;
	op.handle = (M3CIOFileHandle *)sourceHandle;
	op.srcOffset = sourceHandleOffset;
	[self appendOp:op];
}

- (void)loadBuffer:(id<MTLBuffer>)buffer
            offset:(NSUInteger)offset
              size:(NSUInteger)size
      sourceHandle:(id<MTLIOFileHandle>)sourceHandle
sourceHandleOffset:(NSUInteger)sourceHandleOffset {
	M3CIOOp *op = [M3CIOOp new];
	op.kind = M3CIOOpLoadBuffer;
	op.buffer = buffer;
	op.dstOffset = offset;
	op.size = size;
	op.handle = (M3CIOFileHandle *)sourceHandle;
	op.srcOffset = sourceHandleOffset;
	[self appendOp:op];
}

- (void)loadTexture:(id<MTLTexture>)texture
              slice:(NSUInteger)slice
              level:(NSUInteger)level
               size:(MTLSize)size
  sourceBytesPerRow:(NSUInteger)sourceBytesPerRow
sourceBytesPerImage:(NSUInteger)sourceBytesPerImage
  destinationOrigin:(MTLOrigin)destinationOrigin
       sourceHandle:(id<MTLIOFileHandle>)sourceHandle
 sourceHandleOffset:(NSUInteger)sourceHandleOffset {
	M3CIOOp *op = [M3CIOOp new];
	op.kind = M3CIOOpLoadTexture;
	op.texture = texture;
	op.slice = slice;
	op.level = level;
	op.texSize = size;
	op.bytesPerRow = sourceBytesPerRow;
	op.bytesPerImage = sourceBytesPerImage;
	op.dstOrigin = destinationOrigin;
	op.handle = (M3CIOFileHandle *)sourceHandle;
	op.srcOffset = sourceHandleOffset;
	[self appendOp:op];
}

- (void)copyStatusToBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset {
	M3CIOOp *op = [M3CIOOp new];
	op.kind = M3CIOOpCopyStatus;
	op.buffer = buffer;
	op.dstOffset = offset;
	[self appendOp:op];
}

- (void)waitForEvent:(id<MTLSharedEvent>)event value:(uint64_t)value {
	M3CIOOp *op = [M3CIOOp new];
	op.kind = M3CIOOpWaitEvent;
	op.event = event;
	op.eventValue = value;
	[self appendOp:op];
}

- (void)signalEvent:(id<MTLSharedEvent>)event value:(uint64_t)value {
	M3CIOOp *op = [M3CIOOp new];
	op.kind = M3CIOOpSignalEvent;
	op.event = event;
	op.eventValue = value;
	[self appendOp:op];
}

- (void)addBarrier {
	M3CIOOp *op = [M3CIOOp new];
	op.kind = M3CIOOpBarrier;
	[self appendOp:op];
}

- (void)pushDebugGroup:(NSString *)string { (void)string; }
- (void)popDebugGroup {}
- (void)enqueue {}

- (void)tryCancel {
	atomic_store_explicit(&_cancelRequested, YES, memory_order_release);
	pthread_mutex_lock(&_lock);
	dispatch_semaphore_t waitSem = _activeWaitSem;
	pthread_mutex_unlock(&_lock);
	if (waitSem) {
		dispatch_semaphore_signal(waitSem);
	}
}

- (void)waitUntilCompleted {
	if (self.status != MTLIOStatusPending) return;
	dispatch_semaphore_wait(_doneSem, DISPATCH_TIME_FOREVER);
	dispatch_semaphore_signal(_doneSem);
}

- (id<MTLBuffer>)acquireStagingBuffer:(NSUInteger)size outScratch:(id<MTLIOScratchBuffer> __strong *)outScratch {
	if (_scratchAllocator) {
		id<MTLIOScratchBuffer> sb = [_scratchAllocator newScratchBufferWithMinimumSize:size];
		// The allocator is caller-supplied; a short buffer would overflow in readBytes:.
		if (!sb || !sb.buffer || sb.buffer.length < size) return nil;
		if (outScratch) *outScratch = sb;
		return sb.buffer;
	}
	return [_queue.device newBufferWithLength:size options:MTLResourceStorageModeShared];
}

- (void)writeStatus:(MTLIOStatus)st toBuffer:(id<MTLBuffer>)buf offset:(NSUInteger)offset {
	if (!buf || offset > buf.length || sizeof(uint32_t) > buf.length - offset) return;
	uint32_t raw = (uint32_t)st;
	if (buf.storageMode == MTLStorageModePrivate) {
		id<MTLBuffer> tmp = [_queue.device newBufferWithBytes:&raw length:sizeof(raw) options:MTLResourceStorageModeShared];
		id<MTLCommandBuffer> cb = tmp ? [_mtlQueue commandBuffer] : nil;
		id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
		if (!blit) return;
		[blit copyFromBuffer:tmp sourceOffset:0 toBuffer:buf destinationOffset:offset size:sizeof(raw)];
		[blit endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
	} else {
		memcpy((uint8_t *)buf.contents + offset, &raw, sizeof(raw));
		if (buf.storageMode == MTLStorageModeManaged) {
			[buf didModifyRange:NSMakeRange(offset, sizeof(raw))];
		}
	}
}

- (void)executeAllOps {
	if (_inFlightSem) dispatch_semaphore_wait(_inFlightSem, DISPATCH_TIME_FOREVER);

	MTLIOStatus finalStatus = MTLIOStatusComplete;
	NSError *finalError = nil;
	NSMutableArray<M3CIOOp *> *statusCopies = [NSMutableArray array];
	NSMutableArray<M3CIOOp *> *trailingSignals = [NSMutableArray array];

	NSInteger lastWorkIdx = -1;
	for (NSUInteger idx = 0; idx < _ops.count; ++idx) {
		M3CIOOpKind k = _ops[idx].kind;
		if (k != M3CIOOpCopyStatus && k != M3CIOOpSignalEvent && k != M3CIOOpBarrier) {
			lastWorkIdx = (NSInteger)idx;
		}
	}

	for (NSUInteger idx = 0; idx < _ops.count; ++idx) {
		M3CIOOp *op = _ops[idx];
		if (op.kind == M3CIOOpCopyStatus) {
			[statusCopies addObject:op];
			continue;
		}
		if (finalStatus != MTLIOStatusComplete) {
			continue;
		}
		if (atomic_load_explicit(&_cancelRequested, memory_order_acquire)) {
			finalStatus = MTLIOStatusCancelled;
			continue;
		}

		switch (op.kind) {
			case M3CIOOpBarrier:
				break;

			case M3CIOOpWaitEvent: {
				if (op.event && op.event.signaledValue < op.eventValue) {
					dispatch_semaphore_t evSem = dispatch_semaphore_create(0);
					pthread_mutex_lock(&_lock);
					_activeWaitSem = evSem;
					BOOL cancelled = atomic_load_explicit(&_cancelRequested, memory_order_acquire);
					pthread_mutex_unlock(&_lock);
					if (cancelled) {
						pthread_mutex_lock(&_lock);
						_activeWaitSem = nil;
						pthread_mutex_unlock(&_lock);
						finalStatus = MTLIOStatusCancelled;
						break;
					}
					MTLSharedEventListener *listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0)];
					[op.event notifyListener:listener atValue:op.eventValue block:^(id<MTLSharedEvent> e, uint64_t v) {
						(void)e; (void)v;
						dispatch_semaphore_signal(evSem);
					}];
					dispatch_semaphore_wait(evSem, DISPATCH_TIME_FOREVER);
					pthread_mutex_lock(&_lock);
					_activeWaitSem = nil;
					pthread_mutex_unlock(&_lock);
					if (atomic_load_explicit(&_cancelRequested, memory_order_acquire)) {
						finalStatus = MTLIOStatusCancelled;
					}
				}
				break;
			}

			case M3CIOOpSignalEvent: {
				// Defer signals encoded after copyStatusToBuffer: (and after all load/wait work)
				// so waiters waking on the event observe the written status buffer.
				if ((NSInteger)idx > lastWorkIdx && statusCopies.count > 0) {
					[trailingSignals addObject:op];
				} else if (op.event) {
					op.event.signaledValue = op.eventValue;
				}
				break;
			}

			case M3CIOOpLoadBytes: {
				if (![op.handle isKindOfClass:[M3CIOFileHandle class]]) {
					finalStatus = MTLIOStatusError;
					finalError = m3c_io_error(MTLIOErrorInternal, @"Incompatible MTLIOFileHandle");
					break;
				}
				NSError *err = nil;
				if (![op.handle readBytes:op.rawPointer length:op.size atOffset:op.srcOffset error:&err]) {
					finalStatus = MTLIOStatusError;
					finalError = err;
				}
				break;
			}

			case M3CIOOpLoadBuffer: {
				if (![op.handle isKindOfClass:[M3CIOFileHandle class]] || !op.buffer) {
					finalStatus = MTLIOStatusError;
					finalError = m3c_io_error(MTLIOErrorInternal, @"Invalid handle or destination MTLBuffer");
					break;
				}
				if (op.dstOffset > op.buffer.length || op.size > op.buffer.length - op.dstOffset) {
					finalStatus = MTLIOStatusError;
					finalError = m3c_io_error(MTLIOErrorInternal, @"loadBuffer exceeds destination MTLBuffer bounds");
					break;
				}
				if (op.size == 0) break;
				NSError *err = nil;
				if (op.buffer.storageMode != MTLStorageModePrivate) {
					uint8_t *dst = (uint8_t *)op.buffer.contents + op.dstOffset;
					if (![op.handle readBytes:dst length:op.size atOffset:op.srcOffset error:&err]) {
						finalStatus = MTLIOStatusError;
						finalError = err;
					} else if (op.buffer.storageMode == MTLStorageModeManaged) {
						[op.buffer didModifyRange:NSMakeRange(op.dstOffset, op.size)];
					}
				} else {
					id<MTLIOScratchBuffer> scratch = nil;
					id<MTLBuffer> stage = [self acquireStagingBuffer:op.size outScratch:&scratch];
					if (!stage) {
						finalStatus = MTLIOStatusCancelled;
						break;
					}
					if (![op.handle readBytes:stage.contents length:op.size atOffset:op.srcOffset error:&err]) {
						finalStatus = MTLIOStatusError;
						finalError = err;
						break;
					}
					if (stage.storageMode == MTLStorageModeManaged) {
						[stage didModifyRange:NSMakeRange(0, op.size)];
					}
					id<MTLCommandBuffer> cb = [_mtlQueue commandBuffer];
					id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
					[blit copyFromBuffer:stage sourceOffset:0 toBuffer:op.buffer destinationOffset:op.dstOffset size:op.size];
					[blit endEncoding];
					[cb commit];
					[cb waitUntilCompleted];
					if (cb.status != MTLCommandBufferStatusCompleted) {
						finalStatus = MTLIOStatusError;
						finalError = cb.error ?: m3c_io_error(MTLIOErrorInternal, @"GPU blit failed in loadBuffer");
					}
					(void)scratch;
				}
				break;
			}

			case M3CIOOpLoadTexture: {
				if (![op.handle isKindOfClass:[M3CIOFileHandle class]] || !op.texture) {
					finalStatus = MTLIOStatusError;
					finalError = m3c_io_error(MTLIOErrorInternal, @"Invalid handle or destination MTLTexture");
					break;
				}
				NSUInteger blockW = 1, blockH = 1;
				m3c_pixel_format_block_size(op.texture.pixelFormat, &blockW, &blockH);
				if (!m3c_texture_region_valid(op.texture, op.slice, op.level, op.dstOrigin, op.texSize, blockW, blockH)) {
					finalStatus = MTLIOStatusError;
					finalError = m3c_io_error(MTLIOErrorInternal, @"loadTexture region exceeds destination MTLTexture bounds");
					break;
				}
				NSUInteger rowCount = (op.texSize.height == 0)
					? 0
					: ((op.texSize.height - 1) / blockH + 1);
				if (rowCount > 0 && op.bytesPerRow > NSUIntegerMax / rowCount) {
					finalStatus = MTLIOStatusError;
					finalError = m3c_io_error(MTLIOErrorInternal, @"loadTexture byte count overflow");
					break;
				}
				NSUInteger depth = op.texSize.depth > 0 ? op.texSize.depth : 1;
				// The blit reads bytesPerRow * rowCount per slice, so a smaller bytesPerImage
				// would make the GPU read past the end of the staging buffer.
				NSUInteger sliceBytes = op.bytesPerRow * rowCount;
				if (op.bytesPerImage > sliceBytes) {
					sliceBytes = op.bytesPerImage;
				} else if (op.bytesPerImage > 0 && op.bytesPerImage < sliceBytes && depth > 1) {
					finalStatus = MTLIOStatusError;
					finalError = m3c_io_error(MTLIOErrorInternal, @"loadTexture sourceBytesPerImage is too small");
					break;
				}
				if (sliceBytes > NSUIntegerMax / depth) {
					finalStatus = MTLIOStatusError;
					finalError = m3c_io_error(MTLIOErrorInternal, @"loadTexture total byte count overflow");
					break;
				}
				NSUInteger totalBytes = sliceBytes * depth;
				if (totalBytes == 0) break;

				id<MTLIOScratchBuffer> scratch = nil;
				id<MTLBuffer> stage = [self acquireStagingBuffer:totalBytes outScratch:&scratch];
				if (!stage) {
					finalStatus = MTLIOStatusCancelled;
					break;
				}
				NSError *err = nil;
				if (![op.handle readBytes:stage.contents length:totalBytes atOffset:op.srcOffset error:&err]) {
					finalStatus = MTLIOStatusError;
					finalError = err;
					break;
				}
				if (stage.storageMode == MTLStorageModeManaged) {
					[stage didModifyRange:NSMakeRange(0, totalBytes)];
				}

				id<MTLCommandBuffer> cb = [_mtlQueue commandBuffer];
				id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
				[blit copyFromBuffer:stage
				        sourceOffset:0
				   sourceBytesPerRow:op.bytesPerRow
				 sourceBytesPerImage:sliceBytes
				          sourceSize:op.texSize
				           toTexture:op.texture
				    destinationSlice:op.slice
				    destinationLevel:op.level
				   destinationOrigin:op.dstOrigin];
				[blit endEncoding];
				[cb commit];
				[cb waitUntilCompleted];
				if (cb.status != MTLCommandBufferStatusCompleted) {
					finalStatus = MTLIOStatusError;
					finalError = cb.error ?: m3c_io_error(MTLIOErrorInternal, @"GPU blit failed in loadTexture");
				}
				(void)scratch;
				break;
			}

			case M3CIOOpCopyStatus:
				break;
		}
	}

	for (M3CIOOp *sc in statusCopies) {
		[self writeStatus:finalStatus toBuffer:sc.buffer offset:sc.dstOffset];
	}
	if (finalStatus == MTLIOStatusComplete) {
		for (M3CIOOp *sig in trailingSignals) {
			if (sig.event) {
				sig.event.signaledValue = sig.eventValue;
			}
		}
	}

	NSArray<MTLIOCommandBufferHandler> *handlersCopy = nil;
	pthread_mutex_lock(&_lock);
	_error = finalError;
	atomic_store_explicit(&_status, finalStatus, memory_order_release);
	handlersCopy = [_handlers copy];
	[_handlers removeAllObjects];
	pthread_mutex_unlock(&_lock);

	dispatch_semaphore_signal(_doneSem);
	for (MTLIOCommandBufferHandler h in handlersCopy) {
		h(self);
	}
	if (_inFlightSem) dispatch_semaphore_signal(_inFlightSem);
}

- (void)commit {
	pthread_mutex_lock(&_lock);
	BOOL alreadyCommitted = atomic_exchange_explicit(&_committed, YES, memory_order_acq_rel);
	pthread_mutex_unlock(&_lock);
	if (alreadyCommitted) return;

	dispatch_async(_dq, ^{
		@autoreleasepool {
			[self executeAllOps];
		}
	});
}

@end

// ============================================================================
// M3CIOCommandQueue
// ============================================================================

@implementation M3CIOCommandQueue {
	id<MTLDevice> _device;
	id<MTLCommandQueue> _mtlQueue;
	dispatch_queue_t _dq;
	id<MTLIOScratchBufferAllocator> _scratchAllocator;
	dispatch_semaphore_t _inFlightSem;
}

@synthesize label = _label;

- (id<MTLDevice>)device { return _device; }

- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                             descriptor:(MTLIOCommandQueueDescriptor *)descriptor
                                  error:(NSError **)error {
	self = [super init];
	if (!self) return nil;
	if (!device || !descriptor) {
		if (error) *error = m3c_io_error(MTLIOErrorInternal, @"Invalid device or descriptor");
		return nil;
	}
	_device = device;
	_mtlQueue = [device newCommandQueue];
	if (!_mtlQueue) {
		if (error) *error = m3c_io_error(MTLIOErrorInternal, @"Failed to create backing MTLCommandQueue");
		return nil;
	}
	_scratchAllocator = descriptor.scratchBufferAllocator;

	dispatch_qos_class_t qos = QOS_CLASS_DEFAULT;
	if (descriptor.priority == MTLIOPriorityHigh) qos = QOS_CLASS_USER_INITIATED;
	else if (descriptor.priority == MTLIOPriorityLow) qos = QOS_CLASS_UTILITY;

	dispatch_queue_attr_t baseAttr = (descriptor.type == MTLIOCommandQueueTypeSerial)
		? DISPATCH_QUEUE_SERIAL
		: DISPATCH_QUEUE_CONCURRENT;
	dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(baseAttr, qos, 0);
	_dq = dispatch_queue_create("org.patchcraft.m3c.ioqueue", attr);

	NSUInteger maxInFlight = descriptor.maxCommandsInFlight;
	if (maxInFlight > 0) {
		_inFlightSem = dispatch_semaphore_create((long)maxInFlight);
	}
	return self;
}

- (void)enqueueBarrier {
	dispatch_barrier_async(_dq, ^{});
}

- (id<MTLIOCommandBuffer>)commandBuffer {
	return [[M3CIOCommandBuffer alloc] initWithQueue:self
	                                   dispatchQueue:_dq
	                                      metalQueue:_mtlQueue
	                                scratchAllocator:_scratchAllocator
	                                     concurrency:_inFlightSem];
}

- (id<MTLIOCommandBuffer>)commandBufferWithUnretainedReferences {
	return [self commandBuffer];
}

@end
