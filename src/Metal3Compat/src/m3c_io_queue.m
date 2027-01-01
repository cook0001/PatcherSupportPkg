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

	int fd = open(url.fileSystemRepresentation, O_RDONLY | O_CLOEXEC);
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

static bool decode_stream_chunk(const uint8_t *src, size_t srcLen, compression_algorithm algo, NSMutableData *dst) {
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

static bool decode_lz4_raw_buffer(const uint8_t *src, size_t srcLen, uint64_t hintOutSize, NSMutableData *dst) {
	// Apple's Compression.framework only supports COMPRESSION_LZ4_RAW via
	// compression_decode_buffer (not compression_stream_init).
	size_t cap = (hintOutSize > 0 && hintOutSize <= 64ULL * 1024ULL * 1024ULL)
		? (size_t)hintOutSize
		: (srcLen < (16ULL * 1024ULL * 1024ULL) ? (srcLen * 4 + 4096) : (64ULL * 1024ULL * 1024ULL));
	if (cap < 4096) cap = 4096;

	for (int attempt = 0; attempt < 4; ++attempt) {
		uint8_t *buf = (uint8_t *)malloc(cap);
		if (!buf) return false;
		size_t outLen = compression_decode_buffer(buf, cap, src, srcLen, NULL, COMPRESSION_LZ4_RAW);
		if (outLen > 0 && (hintOutSize > 0 || outLen < cap)) {
			[dst appendBytes:buf length:outLen];
			free(buf);
			return true;
		}
		free(buf);
		if (outLen == 0) return false;
		if (cap >= 64ULL * 1024ULL * 1024ULL) return false;
		cap *= 2;
	}
	return false;
}

static bool decode_chunk_for_method(
	const uint8_t *src,
	size_t srcLen,
	MTLIOCompressionMethod method,
	uint64_t hintOutSize,
	NSMutableData *dst
) {
	if (method == MTLIOCompressionMethodLZ4) {
		// Apple's 0xbadc0fee MTLIO container stores raw LZ4 blocks (COMPRESSION_LZ4_RAW),
		// whereas standalone Compression.framework streams carry a "bv41" header (COMPRESSION_LZ4).
		const bool hasBv41 = (srcLen >= 4 && memcmp(src, "bv41", 4) == 0);
		if (hasBv41) {
			NSUInteger mark = dst.length;
			if (decode_stream_chunk(src, srcLen, COMPRESSION_LZ4, dst))
				return true;
			[dst setLength:mark];
		}
		if (decode_lz4_raw_buffer(src, srcLen, hintOutSize, dst))
			return true;
		if (!hasBv41) {
			NSUInteger mark = dst.length;
			if (decode_stream_chunk(src, srcLen, COMPRESSION_LZ4, dst))
				return true;
			[dst setLength:mark];
		}
		return false;
	}
	NSUInteger mark = dst.length;
	if (decode_stream_chunk(src, srcLen, m3c_compression_algo(method), dst))
		return true;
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

		// Check for Apple's MTLIOCompressionContext container:
		//   Header (24 B): u32 magic (0xbadc0fee), u32 flags, u64 chunkSize, u64 numChunks
		//   Table (numChunks * 24 B): { u64 isCompressed, u64 offset, u64 byteSize }
		if (self->_fileSize >= 48) {
			uint32_t magic = 0;
			memcpy(&magic, raw, 4);
			if (magic == 0xbadc0feeU) {
				uint64_t chunkSize = 0, numChunks = 0;
				memcpy(&chunkSize, raw + 8, 8);
				memcpy(&numChunks, raw + 16, 8);
				if (numChunks > 0 && numChunks <= 1048576ULL &&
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
										if (!decode_chunk_for_method(raw + cOff, (size_t)cLen, method, chunkSize, local)) {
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
								for (uint64_t c = 0; c < numChunks; ++c) totalLen += partLens[c];
								[decoded setLength:totalLen];
								uint8_t *dstBytes = (uint8_t *)decoded.mutableBytes;
								size_t cursor = 0;
								for (uint64_t c = 0; c < numChunks; ++c) {
									if (partLens[c] > 0) {
										memcpy(dstBytes + cursor, parts[c], partLens[c]);
										cursor += partLens[c];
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
								[decoded appendBytes:raw + cOff length:(size_t)cLen];
							} else if (!decode_chunk_for_method(raw + cOff, (size_t)cLen, self->_method, chunkSize, decoded)) {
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
					[decoded setLength:0];
				}
			}
		}

		// Fallback: raw Compression.framework stream.
		if (decode_chunk_for_method(raw, (size_t)self->_fileSize, self->_method, 0, decoded) && decoded.length > 0) {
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

@implementation M3CIOCommandBuffer {
	M3CIOCommandQueue *_queue;
	dispatch_queue_t _dq;
	id<MTLCommandQueue> _mtlQueue;
	id<MTLIOScratchBufferAllocator> _scratchAllocator;
	dispatch_semaphore_t _inFlightSem;

	NSMutableArray<M3CIOOp *> *_ops;
	NSMutableArray<MTLIOCommandBufferHandler> *_handlers;
	dispatch_semaphore_t _doneSem;
	pthread_mutex_t _lock;
	_Atomic NSInteger _status;
	_Atomic BOOL _cancelRequested;
	BOOL _committed;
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
	[_ops addObject:op];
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
	[_ops addObject:op];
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
	[_ops addObject:op];
}

- (void)copyStatusToBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset {
	M3CIOOp *op = [M3CIOOp new];
	op.kind = M3CIOOpCopyStatus;
	op.buffer = buffer;
	op.dstOffset = offset;
	[_ops addObject:op];
}

- (void)waitForEvent:(id<MTLSharedEvent>)event value:(uint64_t)value {
	M3CIOOp *op = [M3CIOOp new];
	op.kind = M3CIOOpWaitEvent;
	op.event = event;
	op.eventValue = value;
	[_ops addObject:op];
}

- (void)signalEvent:(id<MTLSharedEvent>)event value:(uint64_t)value {
	M3CIOOp *op = [M3CIOOp new];
	op.kind = M3CIOOpSignalEvent;
	op.event = event;
	op.eventValue = value;
	[_ops addObject:op];
}

- (void)addBarrier {
	M3CIOOp *op = [M3CIOOp new];
	op.kind = M3CIOOpBarrier;
	[_ops addObject:op];
}

- (void)pushDebugGroup:(NSString *)string { (void)string; }
- (void)popDebugGroup {}
- (void)enqueue {}

- (void)tryCancel {
	atomic_store_explicit(&_cancelRequested, YES, memory_order_release);
}

- (void)waitUntilCompleted {
	if (self.status != MTLIOStatusPending) return;
	dispatch_semaphore_wait(_doneSem, DISPATCH_TIME_FOREVER);
	dispatch_semaphore_signal(_doneSem);
}

- (id<MTLBuffer>)acquireStagingBuffer:(NSUInteger)size outScratch:(id<MTLIOScratchBuffer> __strong *)outScratch {
	if (_scratchAllocator) {
		id<MTLIOScratchBuffer> sb = [_scratchAllocator newScratchBufferWithMinimumSize:size];
		if (!sb || !sb.buffer) return nil;
		if (outScratch) *outScratch = sb;
		return sb.buffer;
	}
	return [_queue.device newBufferWithLength:size options:MTLResourceStorageModeShared];
}

- (void)writeStatus:(MTLIOStatus)st toBuffer:(id<MTLBuffer>)buf offset:(NSUInteger)offset {
	if (!buf || offset + sizeof(uint32_t) > buf.length) return;
	uint32_t raw = (uint32_t)st;
	if (buf.storageMode == MTLStorageModePrivate) {
		id<MTLBuffer> tmp = [_queue.device newBufferWithBytes:&raw length:sizeof(raw) options:MTLResourceStorageModeShared];
		id<MTLCommandBuffer> cb = [_mtlQueue commandBuffer];
		id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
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

	for (M3CIOOp *op in _ops) {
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
					MTLSharedEventListener *listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0)];
					[op.event notifyListener:listener atValue:op.eventValue block:^(id<MTLSharedEvent> e, uint64_t v) {
						(void)e; (void)v;
						dispatch_semaphore_signal(evSem);
					}];
					dispatch_semaphore_wait(evSem, DISPATCH_TIME_FOREVER);
				}
				break;
			}

			case M3CIOOpSignalEvent: {
				if (op.event) {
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
				NSUInteger sliceBytes = op.bytesPerImage > 0
					? op.bytesPerImage
					: (op.bytesPerRow * op.texSize.height);
				NSUInteger totalBytes = sliceBytes * (op.texSize.depth > 0 ? op.texSize.depth : 1);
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
	if (_committed) {
		pthread_mutex_unlock(&_lock);
		return;
	}
	_committed = YES;
	pthread_mutex_unlock(&_lock);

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
