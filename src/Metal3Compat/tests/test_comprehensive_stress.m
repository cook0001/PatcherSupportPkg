// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Daniel Cook (cook0001). All Rights Reserved.
// Comprehensive Stress, Edge-Case, Quality (PSNR), and Benchmark Suite for libMetal3Compat
// covering BOTH Intel Iris Pro 5200 and NVIDIA GeForce GT 750M.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>

#include "metal3_compat.h"
#import "m3c_io_queue.h"
#import "m3c_metalfx.h"

#include <assert.h>
#include <compression.h>
#include <mach/mach_time.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static double now_ms(void) {
	static mach_timebase_info_data_t tb = {0, 0};
	if (tb.denom == 0) mach_timebase_info(&tb);
	return (double)mach_absolute_time() * (double)tb.numer / (double)tb.denom / 1e6;
}

// ============================================================================
// Helper: Custom MTLIOScratchBufferAllocator (both valid pool and nil-failure)
// ============================================================================

@interface TestScratchBuf : NSObject <MTLIOScratchBuffer>
@property (nonatomic, strong) id<MTLBuffer> buffer;
@end
@implementation TestScratchBuf
@end

@interface TestScratchAllocator : NSObject <MTLIOScratchBufferAllocator>
@property (nonatomic, strong) id<MTLDevice> device;
@property (nonatomic) BOOL failNext;
@property (nonatomic) int callCount;
@end
@implementation TestScratchAllocator
- (nullable id<MTLIOScratchBuffer>)newScratchBufferWithMinimumSize:(NSUInteger)minimumSize {
	_callCount++;
	if (_failNext) return nil;
	TestScratchBuf *sb = [TestScratchBuf new];
	sb.buffer = [_device newBufferWithLength:minimumSize options:MTLResourceStorageModeShared];
	return sb;
}
@end

// ============================================================================
// Suite A: M3CIOCommandQueue Edge Cases & Stress
// ============================================================================

static void suiteA_io_stress(id<MTLDevice> dev) {
	printf("\n  [Suite A: M3CIOCommandQueue Edge Cases, Multi-Codec, Barriers & Concurrency]\n");
	NSError *err = nil;

	// A1. Invalid URL -> MTLIOErrorURLInvalid
	id<MTLIOFileHandle> badFH = [[M3CIOFileHandle alloc] initWithURL:[NSURL fileURLWithPath:@"/nonexistent/m3c_missing.bin"]
	                                                      compressed:NO
	                                               compressionMethod:MTLIOCompressionMethodLZFSE
	                                                           error:&err];
	assert(badFH == nil && err != nil && [err.domain isEqualToString:MTLIOErrorDomain] && err.code == MTLIOErrorURLInvalid);

	// Prepare 24 KB test file
	const size_t kSize = 24576;
	uint8_t *payload = malloc(kSize);
	assert(payload != NULL);
	for (size_t i = 0; i < kSize; i++) payload[i] = (uint8_t)((i * 73u + (i >> 8) * 19u + 5u) & 0xFFu);

	NSString *rawPath = @"/tmp/m3c_stress_raw.bin";
	[[NSData dataWithBytes:payload length:kSize] writeToFile:rawPath atomically:YES];
	M3CIOFileHandle *rawFH = [[M3CIOFileHandle alloc] initWithURL:[NSURL fileURLWithPath:rawPath]
	                                                   compressed:NO
	                                            compressionMethod:MTLIOCompressionMethodLZFSE
	                                                        error:&err];
	assert(rawFH != nil);

	// A2. Out-of-bounds read -> MTLIOStatusError + non-nil error
	MTLIOCommandQueueDescriptor *qd = [MTLIOCommandQueueDescriptor new];
	qd.type = MTLIOCommandQueueTypeConcurrent;
	qd.maxCommandsInFlight = 2;
	M3CIOCommandQueue *ioq = [[M3CIOCommandQueue alloc] initWithDevice:dev descriptor:qd error:&err];
	assert(ioq != nil);
	{
		uint8_t tmp[64];
		id<MTLIOCommandBuffer> cb = [ioq commandBuffer];
		[cb loadBytes:tmp size:64 sourceHandle:rawFH sourceHandleOffset:kSize - 16];
		[cb commit];
		[cb waitUntilCompleted];
		assert(cb.status == MTLIOStatusError && cb.error != nil);
	}

	// A3. tryCancel while blocked in waitForEvent -> wakes promptly without signaling gate
	{
		id<MTLSharedEvent> gate = [dev newSharedEvent];
		id<MTLBuffer> statusBuf = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
		uint8_t tmp[64] = {0};
		id<MTLIOCommandBuffer> cb = [ioq commandBuffer];
		[cb waitForEvent:gate value:1];
		[cb loadBytes:tmp size:64 sourceHandle:rawFH sourceHandleOffset:0];
		[cb copyStatusToBuffer:statusBuf offset:0];
		[cb commit];
		dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_MSEC), dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^{
			[cb tryCancel];
		});
		[cb waitUntilCompleted];
		assert(cb.status == MTLIOStatusCancelled);
		assert(*(uint32_t *)statusBuf.contents == (uint32_t)MTLIOStatusCancelled);
	}

	// A3b. BC7 2D loadTexture with sourceBytesPerImage=0 + 0-byte private loadBuffer
	{
		size_t bc7Size = 16 * 16 * 16; // 64x64 BC7 = 16x16 blocks * 16B
		uint8_t *bc7Data = calloc(1, bc7Size);
		assert(bc7Data != NULL);
		memset(bc7Data, 0xA5, bc7Size);
		NSString *bc7Path = @"/tmp/m3c_stress_bc7.bin";
		[[NSData dataWithBytes:bc7Data length:bc7Size] writeToFile:bc7Path atomically:YES];
		M3CIOFileHandle *bc7FH = [[M3CIOFileHandle alloc] initWithURL:[NSURL fileURLWithPath:bc7Path]
		                                                   compressed:NO
		                                            compressionMethod:MTLIOCompressionMethodLZFSE
		                                                        error:&err];
		assert(bc7FH != nil);
		MTLTextureDescriptor *btd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBC7_RGBAUnorm width:64 height:64 mipmapped:NO];
		btd.storageMode = MTLStorageModePrivate;
		btd.usage = MTLTextureUsageShaderRead;
		id<MTLTexture> bc7Tex = [dev newTextureWithDescriptor:btd];
		id<MTLBuffer> priv0 = [dev newBufferWithLength:64 options:MTLResourceStorageModePrivate];
		id<MTLIOCommandBuffer> cb = [ioq commandBuffer];
		[cb loadTexture:bc7Tex slice:0 level:0 size:MTLSizeMake(64, 64, 1)
		  sourceBytesPerRow:256 sourceBytesPerImage:0
		  destinationOrigin:MTLOriginMake(0, 0, 0) sourceHandle:bc7FH sourceHandleOffset:0];
		[cb loadBuffer:priv0 offset:0 size:0 sourceHandle:bc7FH sourceHandleOffset:0];
		[cb commit];
		[cb waitUntilCompleted];
		assert(cb.status == MTLIOStatusComplete && cb.error == nil);
		unlink(bc7Path.UTF8String);
		free(bc7Data);
	}

	// A4. Custom MTLIOScratchBufferAllocator (success + nil cancellation)
	{
		TestScratchAllocator *alloc = [TestScratchAllocator new];
		alloc.device = dev;
		MTLIOCommandQueueDescriptor *sqd = [MTLIOCommandQueueDescriptor new];
		sqd.type = MTLIOCommandQueueTypeSerial;
		sqd.scratchBufferAllocator = alloc;
		M3CIOCommandQueue *sioq = [[M3CIOCommandQueue alloc] initWithDevice:dev descriptor:sqd error:&err];
		assert(sioq != nil);

		MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:64 mipmapped:NO];
		td.storageMode = MTLStorageModePrivate;
		td.usage = MTLTextureUsageShaderRead;
		id<MTLTexture> tex = [dev newTextureWithDescriptor:td];

		// Success path
		id<MTLIOCommandBuffer> cb1 = [sioq commandBuffer];
		[cb1 loadTexture:tex slice:0 level:0 size:MTLSizeMake(64, 64, 1)
		  sourceBytesPerRow:64 * 4 sourceBytesPerImage:16384
		  destinationOrigin:MTLOriginMake(0, 0, 0) sourceHandle:rawFH sourceHandleOffset:0];
		[cb1 commit];
		[cb1 waitUntilCompleted];
		assert(cb1.status == MTLIOStatusComplete && alloc.callCount == 1);

		// Nil scratch allocator -> must cancel cleanly per Apple header contract
		alloc.failNext = YES;
		id<MTLIOCommandBuffer> cb2 = [sioq commandBuffer];
		[cb2 loadTexture:tex slice:0 level:0 size:MTLSizeMake(64, 64, 1)
		  sourceBytesPerRow:64 * 4 sourceBytesPerImage:16384
		  destinationOrigin:MTLOriginMake(0, 0, 0) sourceHandle:rawFH sourceHandleOffset:0];
		[cb2 commit];
		[cb2 waitUntilCompleted];
		assert(cb2.status == MTLIOStatusCancelled && alloc.callCount == 2);
	}

	// A5. Concurrent queue throttling (maxCommandsInFlight=2) + enqueueBarrier + 12 buffers
	{
		NSMutableArray<id<MTLIOCommandBuffer>> *cbs = [NSMutableArray array];
		NSMutableArray<id<MTLBuffer>> *bufs = [NSMutableArray array];
		for (int i = 0; i < 12; i++) {
			if (i == 6) [ioq enqueueBarrier];
			id<MTLBuffer> b = [dev newBufferWithLength:1024 options:MTLResourceStorageModeShared];
			[bufs addObject:b];
			id<MTLIOCommandBuffer> cb = [ioq commandBuffer];
			[cb loadBuffer:b offset:0 size:1024 sourceHandle:rawFH sourceHandleOffset:(NSUInteger)(i * 1024)];
			[cb commit];
			[cbs addObject:cb];
		}
		for (int i = 0; i < 12; i++) {
			[cbs[i] waitUntilCompleted];
			assert(cbs[i].status == MTLIOStatusComplete);
			assert(memcmp(bufs[i].contents, payload + i * 1024, 1024) == 0);
		}
	}

	// A6. Multi-codec compression: LZFSE, LZ4, LZMA, ZLIB (Apple 0xbadc0fee container + raw stream)
	struct {
		const char *name;
		MTLIOCompressionMethod mtlMethod;
		compression_algorithm compAlgo;
	} codecs[] = {
		{"LZFSE", MTLIOCompressionMethodLZFSE, COMPRESSION_LZFSE},
		{"LZ4",   MTLIOCompressionMethodLZ4,   COMPRESSION_LZ4},
		{"LZMA",  MTLIOCompressionMethodLZMA,  COMPRESSION_LZMA},
		{"ZLIB",  MTLIOCompressionMethodZlib,  COMPRESSION_ZLIB},
	};
	for (size_t c = 0; c < sizeof(codecs)/sizeof(codecs[0]); c++) {
		// Container via Apple MTLIOCreateCompressionContext (3 chunks of 8192 bytes)
		NSString *cPath = [NSString stringWithFormat:@"/tmp/m3c_stress_%s_cont.bin", codecs[c].name];
		MTLIOCompressionContext ctx = MTLIOCreateCompressionContext(cPath.UTF8String, codecs[c].mtlMethod, 8192);
		assert(ctx != NULL);
		MTLIOCompressionContextAppendData(ctx, payload, kSize);
		assert(MTLIOFlushAndDestroyCompressionContext(ctx) == MTLIOCompressionStatusComplete);

		M3CIOFileHandle *fhC = [[M3CIOFileHandle alloc] initWithURL:[NSURL fileURLWithPath:cPath]
		                                                 compressed:YES
		                                          compressionMethod:codecs[c].mtlMethod
		                                                      error:&err];
		assert(fhC != nil);
		id<MTLBuffer> dstC = [dev newBufferWithLength:kSize options:MTLResourceStorageModeShared];
		id<MTLIOCommandBuffer> cbC = [ioq commandBuffer];
		[cbC loadBuffer:dstC offset:0 size:kSize sourceHandle:fhC sourceHandleOffset:0];
		[cbC commit];
		[cbC waitUntilCompleted];
		assert(cbC.status == MTLIOStatusComplete && memcmp(dstC.contents, payload, kSize) == 0);

		// Raw stream via Compression.framework
		uint8_t *rawComp = malloc(kSize + 4096);
		size_t compSz = compression_encode_buffer(rawComp, kSize + 4096, payload, kSize, NULL, codecs[c].compAlgo);
		assert(compSz > 0);
		NSString *rPath = [NSString stringWithFormat:@"/tmp/m3c_stress_%s_raw.bin", codecs[c].name];
		[[NSData dataWithBytes:rawComp length:compSz] writeToFile:rPath atomically:YES];
		free(rawComp);

		M3CIOFileHandle *fhR = [[M3CIOFileHandle alloc] initWithURL:[NSURL fileURLWithPath:rPath]
		                                                 compressed:YES
		                                          compressionMethod:codecs[c].mtlMethod
		                                                      error:&err];
		assert(fhR != nil);
		id<MTLBuffer> dstR = [dev newBufferWithLength:kSize options:MTLResourceStorageModeShared];
		id<MTLIOCommandBuffer> cbR = [ioq commandBuffer];
		[cbR loadBuffer:dstR offset:0 size:kSize sourceHandle:fhR sourceHandleOffset:0];
		[cbR commit];
		[cbR waitUntilCompleted];
		assert(cbR.status == MTLIOStatusComplete && memcmp(dstR.contents, payload, kSize) == 0);
		unlink(cPath.UTF8String);
		unlink(rPath.UTF8String);
	}

	unlink(rawPath.UTF8String);
	free(payload);
	printf("    PASS (invalidURL, OOB error, tryCancel, scratchAlloc ok+nil, serial+barrier+throttle, LZFSE/LZ4/LZMA/ZLIB container+raw)\n");
}

// ============================================================================
// Suite B: MSL 3.x Polyfill Torture Test (Every Atomic Op, IEEE bf16 Edge Cases, Async Compile)
// ============================================================================

static void suiteB_msl3_torture(id<MTLDevice> dev) {
	printf("\n  [Suite B: MSL 3.x Polyfill Torture Test (All atomic<float> Ops, IEEE bf16 Corners, Async Compile)]\n");
	NSString *src = @
		"#include <metal_stdlib>\n"
		"using namespace metal;\n"
		"[[max_total_threads_per_threadgroup(64)]]\n"
		"kernel void torture(\n"
		"  device atomic<float>       *devOps [[buffer(0)]],\n" // [0]=add/sub, [1]=exch, [2]=cas_ok, [3]=cas_fail_obs
		"  device const atomic<float> *devRO  [[buffer(1)]],\n"
		"  device float               *outF   [[buffer(2)]],\n"
		"  device ushort              *outBF  [[buffer(3)]],\n"
		"  device uint                *outU   [[buffer(4)]],\n"
		"  constant uint              *packed [[buffer(5)]],\n"
		"  uint tid                           [[thread_position_in_grid]],\n"
		"  uint lid                           [[thread_position_in_threadgroup]]\n"
		") {\n"
		"  threadgroup atomic<float> tgExch;\n"
		"  threadgroup atomic<float> tgCas;\n"
		"  if (lid == 0u) {\n"
		"    atomic_store_explicit(&tgExch, 10.0f, memory_order_relaxed);\n"
		"    atomic_store_explicit(&tgCas,  42.0f, memory_order_relaxed);\n"
		"  }\n"
		"  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
		"\n"
		"  // 1. device add + sub net effect: each of 128 threads adds +3.0, subtracts 1.0 -> net +256.0\n"
		"  atomic_fetch_add_explicit(&devOps[0], 3.0f, memory_order_relaxed);\n"
		"  atomic_fetch_sub_explicit(&devOps[0], 1.0f, memory_order_relaxed);\n"
		"\n"
		"  if (tid == 0u) {\n"
		"    // 2. const device load\n"
		"    outF[0] = atomic_load_explicit(&devRO[0], memory_order_relaxed);\n"
		"    // 3. device exchange\n"
		"    outF[1] = atomic_exchange_explicit(&devOps[1], 99.5f, memory_order_relaxed);\n"
		"    outF[2] = atomic_load_explicit(&devOps[1], memory_order_relaxed);\n"
		"    // 4. device CAS success & failure expected update\n"
		"    float expOk = 7.0f;\n"
		"    bool ok1 = atomic_compare_exchange_weak_explicit(&devOps[2], &expOk, 11.0f, memory_order_relaxed, memory_order_relaxed);\n"
		"    float expBad = 123.0f;\n"
		"    bool ok2 = atomic_compare_exchange_weak_explicit(&devOps[2], &expBad, 999.0f, memory_order_relaxed, memory_order_relaxed);\n"
		"    outU[0] = (ok1 ? 1u : 0u) | (ok2 ? 2u : 0u);\n"
		"    outF[3] = expBad;\n"
		"    // 5. threadgroup exchange + CAS fail expected update (tests Kepler threadgroup CAS fix!)\n"
		"    outF[4] = atomic_exchange_explicit(&tgExch, 20.0f, memory_order_relaxed);\n"
		"    float tgExpBad = 5.0f;\n"
		"    bool tgOk = atomic_compare_exchange_weak_explicit(&tgCas, &tgExpBad, 88.0f, memory_order_relaxed, memory_order_relaxed);\n"
		"    outU[1] = tgOk ? 1u : 0u;\n"
		"    outF[5] = tgExpBad;\n"
		"\n"
		"    // 6. IEEE 754 bfloat16 corner cases + compound ops + bfloat2/3/4\n"
		"    bfloat bfPos0 = bfloat(0.0f);\n"
		"    bfloat bfNeg0 = -bfPos0;\n"
		"    bfloat bfInf  = bfloat(INFINITY);\n"
		"    bfloat bfNInf = bfloat(-INFINITY);\n"
		"    bfloat bfNaN  = bfloat(NAN);\n"
		"    // Ties-to-even: 0x3f808000 -> 0x3f80 (even), 0x3f818000 -> 0x3f82 (round up to even)\n"
		"    bfloat bfTieEven = bfloat(as_type<float>(0x3f808000u));\n"
		"    bfloat bfTieOdd  = bfloat(as_type<float>(0x3f818000u));\n"
		"    outBF[0] = bfPos0._bits;\n"
		"    outBF[1] = bfNeg0._bits;\n"
		"    outBF[2] = bfInf._bits;\n"
		"    outBF[3] = bfNInf._bits;\n"
		"    outBF[4] = bfNaN._bits;\n"
		"    outBF[5] = bfTieEven._bits;\n"
		"    outBF[6] = bfTieOdd._bits;\n"
		"    outU[2]  = isnan(float(bfNaN)) ? 1u : 0u;\n"
		"\n"
		"    bfloat acc = bfloat(10.0f);\n"
		"    acc += bfloat(5.0f);\n"
		"    acc -= bfloat(3.0f);\n"
		"    acc *= bfloat(2.0f);\n"
		"    acc /= bfloat(4.0f);\n" // ((10+5)-3)*2/4 = 6.0
		"    outF[6] = float(acc);\n"
		"    bfloat2 v2 = bfloat2(1.5f, -2.5f);\n"
		"    bfloat3 v3 = bfloat3(3.0f, 4.0f, 5.0f);\n"
		"    outF[7] = float2(v2).x + float2(v2).y + float3(v3).z;\n" // 1.5 - 2.5 + 5.0 = 4.0
		"    // 7. unpack_4x8 in same shader\n"
		"    float4 sn = unpack_snorm4x8_to_float(packed[0]);\n"
		"    float4 un = unpack_unorm4x8_to_float(packed[1]);\n"
		"    outF[8] = sn.x;\n"
		"    outF[9] = un.w;\n"
		"  }\n"
		"}\n";

	MTLCompileOptions *opts = [MTLCompileOptions new];
	opts.languageVersion = (MTLLanguageVersion)0x30002;
	opts.maxTotalThreadsPerThreadgroup = 64;

	// Test ASYNC newLibraryWithSource:options:completionHandler: path!
	dispatch_semaphore_t sem = dispatch_semaphore_create(0);
	__block id<MTLLibrary> lib = nil;
	__block NSError *libErr = nil;
	double t0 = now_ms();
	[dev newLibraryWithSource:src options:opts completionHandler:^(id<MTLLibrary> l, NSError *e) {
		lib = l;
		libErr = e;
		dispatch_semaphore_signal(sem);
	}];
	assert(dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)) == 0);
	if (!lib) {
		fprintf(stderr, "    ASYNC COMPILE FAIL: %s\n", libErr.localizedDescription.UTF8String);
		assert(false);
	}
	assert(opts.languageVersion == (MTLLanguageVersion)0x30002 && opts.maxTotalThreadsPerThreadgroup == 64);

	NSError *err = nil;
	id<MTLComputePipelineState> cps = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"torture"] error:&err];
	assert(cps != nil);
	double compileMs = now_ms() - t0;

	float initDev[4] = { 0.0f, 55.0f, 7.0f, 0.0f };
	float initRO[1]  = { 3.14159f };
	uint32_t packed[2] = { 0x807F0081u, 0xFF804000u };
	id<MTLBuffer> bDev = [dev newBufferWithBytes:initDev length:sizeof(initDev) options:MTLResourceStorageModeShared];
	id<MTLBuffer> bRO  = [dev newBufferWithBytes:initRO  length:sizeof(initRO)  options:MTLResourceStorageModeShared];
	id<MTLBuffer> bF   = [dev newBufferWithLength:16 * 4 options:MTLResourceStorageModeShared];
	id<MTLBuffer> bBF  = [dev newBufferWithLength:16 * 2 options:MTLResourceStorageModeShared];
	id<MTLBuffer> bU   = [dev newBufferWithLength:8 * 4  options:MTLResourceStorageModeShared];
	id<MTLBuffer> bP   = [dev newBufferWithBytes:packed length:sizeof(packed) options:MTLResourceStorageModeShared];

	id<MTLCommandQueue> q = [dev newCommandQueue];
	id<MTLCommandBuffer> cb = [q commandBuffer];
	id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
	[e setComputePipelineState:cps];
	[e setBuffer:bDev offset:0 atIndex:0];
	[e setBuffer:bRO  offset:0 atIndex:1];
	[e setBuffer:bF   offset:0 atIndex:2];
	[e setBuffer:bBF  offset:0 atIndex:3];
	[e setBuffer:bU   offset:0 atIndex:4];
	[e setBuffer:bP   offset:0 atIndex:5];
	[e dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	[e endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	assert(cb.status == MTLCommandBufferStatusCompleted);

	float *dv = (float *)bDev.contents;
	float *of = (float *)bF.contents;
	uint16_t *ob = (uint16_t *)bBF.contents;
	uint32_t *ou = (uint32_t *)bU.contents;

	assert(fabsf(dv[0] - 256.0f) < 1e-3f);
	assert(fabsf(of[0] - 3.14159f) < 1e-4f);
	assert(fabsf(of[1] - 55.0f) < 1e-3f && fabsf(of[2] - 99.5f) < 1e-3f);
	assert(ou[0] == 1u && fabsf(of[3] - 11.0f) < 1e-3f);
	assert(fabsf(of[4] - 10.0f) < 1e-3f && ou[1] == 0u && fabsf(of[5] - 42.0f) < 1e-3f);
	assert(ob[0] == 0x0000u && ob[1] == 0x8000u);
	assert(ob[2] == 0x7f80u && ob[3] == 0xff80u);
	assert(ou[2] == 1u);
	assert(ob[5] == 0x3f80u && ob[6] == 0x3f82u); // Exact IEEE 754 round-to-nearest-even!
	assert(fabsf(of[6] - 6.0f) < 1e-3f && fabsf(of[7] - 4.0f) < 1e-3f);
	assert(fabsf(of[8] + 1.0f) < 0.01f && fabsf(of[9] - 1.0f) < 0.01f);

	printf("    PASS (async compile=%.1fms: add/sub=256 exch=55->99.5 devCAS=11 tgCAS=42 bf16 ties=0x%04x/0x%04x NaN=ok)\n",
	       compileMs, ob[5], ob[6]);
}

// ============================================================================
// Suite C: Native MetalFX vs Clean-Room M3CSpatialScaler Quality (PSNR) & Perf
// ============================================================================

static void suiteC_metalfx_quality_and_bench(id<MTLDevice> dev) {
	printf("\n  [Suite C: Native MetalFX vs Clean-Room M3CSpatialScaler Quality (PSNR) & Multi-Format/Res Bench]\n");
	id<MTLCommandQueue> q = [dev newCommandQueue];

	// C1. All pixel formats smoke test on Clean-Room M3CSpatialScaler
	struct { const char *name; MTLPixelFormat fmt; } fmts[] = {
		{"RGBA8Unorm",      MTLPixelFormatRGBA8Unorm},
		{"BGRA8Unorm",      MTLPixelFormatBGRA8Unorm},
		{"RGBA8Unorm_sRGB", MTLPixelFormatRGBA8Unorm_sRGB},
		{"RGB10A2Unorm",    MTLPixelFormatRGB10A2Unorm},
		{"RGBA16Float",     MTLPixelFormatRGBA16Float},
		{"RG11B10Float",    MTLPixelFormatRG11B10Float},
	};
	printf("    Format matrix (64x64 -> 128x128): ");
	for (size_t i = 0; i < sizeof(fmts)/sizeof(fmts[0]); i++) {
		MTLFXSpatialScalerDescriptor *sd = [MTLFXSpatialScalerDescriptor new];
		sd.inputWidth = 64; sd.inputHeight = 64;
		sd.outputWidth = 128; sd.outputHeight = 128;
		sd.colorTextureFormat = fmts[i].fmt;
		sd.outputTextureFormat = fmts[i].fmt;
		sd.colorProcessingMode = MTLFXSpatialScalerColorProcessingModePerceptual;
		M3CSpatialScaler *sc = [[M3CSpatialScaler alloc] initWithDevice:dev descriptor:sd error:nil];
		assert(sc != nil);

		MTLTextureDescriptor *itd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmts[i].fmt width:64 height:64 mipmapped:NO];
		itd.usage = sc.colorTextureUsage;
		itd.storageMode = MTLStorageModePrivate;
		MTLTextureDescriptor *otd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmts[i].fmt width:128 height:128 mipmapped:NO];
		otd.usage = sc.outputTextureUsage;
		otd.storageMode = MTLStorageModePrivate;

		sc.colorTexture = [dev newTextureWithDescriptor:itd];
		sc.outputTexture = [dev newTextureWithDescriptor:otd];
		id<MTLCommandBuffer> cb = [q commandBuffer];
		[sc encodeToCommandBuffer:cb];
		[cb commit];
		[cb waitUntilCompleted];
		assert(cb.status == MTLCommandBufferStatusCompleted);
		printf("%s=OK ", fmts[i].name);
	}
	printf("\n");

	// C2. Head-to-head quality comparison (PSNR & MAE) on rich diagonal/edge/gradient 256x144 -> 512x288 RGBA16Float
	{
		const NSUInteger iW = 256, iH = 144, oW = 512, oH = 288;
		__fp16 *srcImg = calloc(iW * iH * 4, sizeof(__fp16));
		for (NSUInteger y = 0; y < iH; y++) {
			for (NSUInteger x = 0; x < iW; x++) {
				float fx = (float)x / (float)(iW - 1);
				float fy = (float)y / (float)(iH - 1);
				// Smooth gradient + sharp diagonal edge + circular ring
				float diag = ((float)x * 0.7f + (float)y * 0.9f > 180.0f) ? 0.85f : 0.15f;
				float dx = (float)x - 128.0f, dy = (float)y - 72.0f;
				float ring = (fabsf(sqrtf(dx*dx + dy*dy) - 40.0f) < 3.0f) ? 0.95f : 0.0f;
				NSUInteger idx = (y * iW + x) * 4;
				srcImg[idx + 0] = (__fp16)fminf(1.0f, diag * 0.7f + fx * 0.3f);
				srcImg[idx + 1] = (__fp16)fminf(1.0f, fy * 0.6f + ring * 0.4f);
				srcImg[idx + 2] = (__fp16)fminf(1.0f, (1.0f - fx) * 0.5f + ring * 0.5f);
				srcImg[idx + 3] = (__fp16)1.0f;
			}
		}

		MTLTextureDescriptor *itd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:iW height:iH mipmapped:NO];
		itd.usage = MTLTextureUsageShaderRead;
		itd.storageMode = MTLStorageModeManaged;
		id<MTLTexture> inTex = [dev newTextureWithDescriptor:itd];
		[inTex replaceRegion:MTLRegionMake2D(0, 0, iW, iH) mipmapLevel:0 withBytes:srcImg bytesPerRow:iW * 8];
		free(srcImg);

		MTLFXSpatialScalerDescriptor *sd = [MTLFXSpatialScalerDescriptor new];
		sd.inputWidth = iW; sd.inputHeight = iH;
		sd.outputWidth = oW; sd.outputHeight = oH;
		sd.colorTextureFormat = MTLPixelFormatRGBA16Float;
		sd.outputTextureFormat = MTLPixelFormatRGBA16Float;
		sd.colorProcessingMode = MTLFXSpatialScalerColorProcessingModePerceptual;

		// Native MetalFX (temporarily disable force_sw_metalfx via direct M3C vs descriptor!)
		id<MTLFXSpatialScaler> nativeSc = [sd newSpatialScalerWithDevice:dev];
		M3CSpatialScaler *swSc = [[M3CSpatialScaler alloc] initWithDevice:dev descriptor:sd error:nil];
		assert(nativeSc != nil && ![nativeSc isKindOfClass:[M3CSpatialScaler class]] && swSc != nil);

		MTLTextureDescriptor *otd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:oW height:oH mipmapped:NO];
		otd.usage = nativeSc.outputTextureUsage | swSc.outputTextureUsage | MTLTextureUsageShaderRead;
		otd.storageMode = MTLStorageModePrivate;
		id<MTLTexture> outNative = [dev newTextureWithDescriptor:otd];
		id<MTLTexture> outSW     = [dev newTextureWithDescriptor:otd];

		MTLTextureDescriptor *rtd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:oW height:oH mipmapped:NO];
		rtd.storageMode = MTLStorageModeManaged;
		id<MTLTexture> rdNative = [dev newTextureWithDescriptor:rtd];
		id<MTLTexture> rdSW     = [dev newTextureWithDescriptor:rtd];

		nativeSc.colorTexture = inTex; nativeSc.outputTexture = outNative;
		swSc.colorTexture     = inTex; swSc.outputTexture     = outSW;

		id<MTLCommandBuffer> cb = [q commandBuffer];
		[nativeSc encodeToCommandBuffer:cb];
		[swSc encodeToCommandBuffer:cb];
		id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
		[blit copyFromTexture:outNative sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0) sourceSize:MTLSizeMake(oW,oH,1)
		            toTexture:rdNative destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
		[blit copyFromTexture:outSW sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0) sourceSize:MTLSizeMake(oW,oH,1)
		            toTexture:rdSW destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
		[blit synchronizeResource:rdNative];
		[blit synchronizeResource:rdSW];
		[blit endEncoding];
		[cb commit];
		[cb waitUntilCompleted];

		__fp16 *pN = malloc(oW * oH * 4 * sizeof(__fp16));
		__fp16 *pS = malloc(oW * oH * 4 * sizeof(__fp16));
		[rdNative getBytes:pN bytesPerRow:oW * 8 fromRegion:MTLRegionMake2D(0, 0, oW, oH) mipmapLevel:0];
		[rdSW     getBytes:pS bytesPerRow:oW * 8 fromRegion:MTLRegionMake2D(0, 0, oW, oH) mipmapLevel:0];

		double mse = 0.0, mae = 0.0;
		int badPx = 0;
		size_t nVals = oW * oH * 3;
		for (NSUInteger i = 0; i < oW * oH; i++) {
			for (int c = 0; c < 3; c++) {
				float vn = (float)pN[i*4 + c];
				float vs = (float)pS[i*4 + c];
				if (isnan(vs) || isinf(vs) || vs < -0.01f || vs > 1.01f) badPx++;
				double d = (double)vs - (double)vn;
				mse += d * d;
				mae += fabs(d);
			}
		}
		mse /= (double)nVals;
		mae /= (double)nVals;
		double psnr = mse > 1e-12 ? 10.0 * log10(1.0 / mse) : 99.0;
		free(pN); free(pS);
		assert(badPx == 0 && psnr > 25.0);
		printf("    Quality vs Apple MetalFX (256x144->512x288): PSNR=%.2f dB, MAE=%.4f, badPx=%d [PASS]\n",
		       psnr, mae, badPx);
	}

	// C3. Head-to-head throughput benchmark across 3 real resolutions
	struct { const char *label; NSUInteger iW, iH, oW, oH; } res[] = {
		{"720p -> 1440p",  1280,  720, 2560, 1440},
		{"900p -> Retina", 1440,  900, 2880, 1800},
		{"1080p -> Retina",1920, 1080, 2880, 1800},
	};
	for (size_t r = 0; r < sizeof(res)/sizeof(res[0]); r++) {
		MTLFXSpatialScalerDescriptor *sd = [MTLFXSpatialScalerDescriptor new];
		sd.inputWidth = res[r].iW; sd.inputHeight = res[r].iH;
		sd.outputWidth = res[r].oW; sd.outputHeight = res[r].oH;
		sd.colorTextureFormat = MTLPixelFormatRGBA16Float;
		sd.outputTextureFormat = MTLPixelFormatRGBA16Float;
		sd.colorProcessingMode = MTLFXSpatialScalerColorProcessingModePerceptual;

		id<MTLFXSpatialScaler> nativeSc = [sd newSpatialScalerWithDevice:dev];
		M3CSpatialScaler *swSc = [[M3CSpatialScaler alloc] initWithDevice:dev descriptor:sd error:nil];

		MTLTextureDescriptor *itd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:res[r].iW height:res[r].iH mipmapped:NO];
		itd.usage = MTLTextureUsageShaderRead;
		itd.storageMode = MTLStorageModePrivate;
		MTLTextureDescriptor *otd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:res[r].oW height:res[r].oH mipmapped:NO];
		otd.usage = nativeSc.outputTextureUsage | swSc.outputTextureUsage;
		otd.storageMode = MTLStorageModePrivate;

		id<MTLTexture> inT = [dev newTextureWithDescriptor:itd];
		id<MTLTexture> outT = [dev newTextureWithDescriptor:otd];
		nativeSc.colorTexture = inT; nativeSc.outputTexture = outT;
		swSc.colorTexture     = inT; swSc.outputTexture     = outT;

		const int N = 8;
		// Native warmup + measure
		{ id<MTLCommandBuffer> w = [q commandBuffer]; [nativeSc encodeToCommandBuffer:w]; [w commit]; [w waitUntilCompleted]; }
		double t0 = now_ms();
		for (int i = 0; i < N; i++) { id<MTLCommandBuffer> cb = [q commandBuffer]; [nativeSc encodeToCommandBuffer:cb]; [cb commit]; [cb waitUntilCompleted]; }
		double nativeMs = (now_ms() - t0) / N;

		// Clean-room warmup + measure
		{ id<MTLCommandBuffer> w = [q commandBuffer]; [swSc encodeToCommandBuffer:w]; [w commit]; [w waitUntilCompleted]; }
		double t1 = now_ms();
		for (int i = 0; i < N; i++) { id<MTLCommandBuffer> cb = [q commandBuffer]; [swSc encodeToCommandBuffer:cb]; [cb commit]; [cb waitUntilCompleted]; }
		double swMs = (now_ms() - t1) / N;

		printf("    Bench %-15s: Native=%.2f ms/f  CleanRoom(CatmullRom+CAS)=%.2f ms/f\n",
		       res[r].label, nativeMs, swMs);
	}
}

int main(void) {
	setvbuf(stdout, NULL, _IONBF, 0);
	@autoreleasepool {
		// Install with fail-safe native MetalFX (so Suite C can compare Native vs direct M3CSpatialScaler!)
		M3CConfig cfg = {
			.promote_mac2               = true,
			.promote_metal3             = true,
			.rewrite_shaders            = true,
			.sanitize_compile_options   = true,
			.enable_sw_io_fallback      = true,
			.force_sw_io                = false,
			.enable_sw_metalfx_fallback = true,
			.force_sw_metalfx           = false,
			.debug_logging              = false,
		};
		assert(m3c_install_with_config(&cfg));

		NSArray<id<MTLDevice>> *devices = MTLCopyAllDevices();
		assert(devices.count == 2);

		for (id<MTLDevice> dev in devices) {
			printf("\n====================================================================\n");
			printf("STRESS SUITE: %s (%s)\n", dev.name.UTF8String, object_getClassName(dev));
			suiteA_io_stress(dev);
			suiteB_msl3_torture(dev);
			suiteC_metalfx_quality_and_bench(dev);
		}
		puts("\nALL COMPREHENSIVE DUAL-GPU STRESS & BENCHMARK SUITES PASSED!");
	}
	return 0;
}
