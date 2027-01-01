// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Daniel Cook (cook0001). All Rights Reserved.
//
// Live Dual-GPU Hardware Verification Suite for libMetal3Compat on MacBookPro11,3
// (Intel Iris Pro 5200 + NVIDIA GeForce GT 750M).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <IOSurface/IOSurface.h>

#include "metal3_compat.h"
#import "m3c_io_queue.h"
#import "m3c_metalfx.h"

#include <assert.h>
#include <compression.h>
#include <mach/mach_time.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static double now_ms(void) {
	static mach_timebase_info_data_t tb = {0, 0};
	if (tb.denom == 0) mach_timebase_info(&tb);
	return (double)mach_absolute_time() * (double)tb.numer / (double)tb.denom / 1e6;
}

static void check_family_and_featureset(id<MTLDevice> dev) {
	printf("  [1. Family & FeatureSet Promotion + Safe ICB Guard]\n");
	BOOL mac1 = [dev supportsFamily:MTLGPUFamilyMac1];
	BOOL mac2 = [dev supportsFamily:MTLGPUFamilyMac2];
	BOOL m3   = [dev supportsFamily:MTLGPUFamilyMetal3];
	BOOL fs2  = [dev supportsFeatureSet:MTLFeatureSet_macOS_GPUFamily2_v1];
	printf("    Mac1=%d Mac2=%d Metal3=%d FeatureSet_Mac2_v1=%d\n", mac1, mac2, m3, fs2);
	assert(mac1 && mac2 && m3 && fs2);

	// Verify promoted Mac1 devices (especially Kepler NVMTLDevice) cleanly return nil
	// rather than throwing NSInvalidArgumentException when a caller probes ICB.
	MTLIndirectCommandBufferDescriptor *icbDesc = [MTLIndirectCommandBufferDescriptor new];
	icbDesc.commandTypes = MTLIndirectCommandTypeDraw;
	icbDesc.inheritBuffers = NO;
	icbDesc.inheritPipelineState = YES;
	id<MTLIndirectCommandBuffer> icb = [dev newIndirectCommandBufferWithDescriptor:icbDesc maxCommandCount:16 options:0];
	printf("    ICB probe returned %s without exception [PASS]\n", icb ? "valid ICB" : "nil (guarded)");
}

static void check_msl3_atomic_float_and_bfloat(id<MTLDevice> dev) {
	printf("  [2. Live GPU MSL 3.2 + atomic<float> (device + threadgroup) + atomic<uint> + bfloat/bfloat4]\n");
	NSString *src = @
		"#include <metal_stdlib>\n"
		"using namespace metal;\n"
		"[[max_total_threads_per_threadgroup(64)]]\n"
		"kernel void test_atomics_and_bf16(\n"
		"  device atomic<float> *outSum  [[buffer(0)]],\n"
		"  device atomic<float> *outMin  [[buffer(1)]],\n"
		"  device atomic<float> *outMax  [[buffer(2)]],\n"
		"  device atomic<uint>  *outCnt  [[buffer(3)]],\n"
		"  device bfloat        *outBF   [[buffer(4)]],\n"
		"  device float         *outF32  [[buffer(5)]],\n"
		"  device float4        *outVec  [[buffer(6)]],\n"
		"  uint tid                      [[thread_position_in_grid]],\n"
		"  uint lid                      [[thread_position_in_threadgroup]]\n"
		") {\n"
		"  threadgroup atomic<float> tgSum;\n"
		"  if (lid == 0u) atomic_store_explicit(&tgSum, 0.0f, memory_order_relaxed);\n"
		"  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
		"  atomic_fetch_add_explicit(&tgSum, 1.0f, memory_order_relaxed);\n"
		"  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
		"  if (lid == 0u) {\n"
		"    float v = atomic_load_explicit(&tgSum, memory_order_relaxed);\n"
		"    atomic_fetch_add_explicit(&outSum[0], v, memory_order_relaxed);\n"
		"  }\n"
		"  float signedVal = float(int(tid) - 512);\n"
		"  atomic_fetch_min_explicit(&outMin[0], signedVal, memory_order_relaxed);\n"
		"  atomic_fetch_max_explicit(&outMax[0], signedVal, memory_order_relaxed);\n"
		"  atomic_fetch_add_explicit(&outCnt[0], 1u, memory_order_relaxed);\n"
		"  if (tid < 8u) {\n"
		"    bfloat a = bfloat(1.5f + float(tid) * 0.25f);\n"
		"    bfloat b = bfloat(2.0f);\n"
		"    bfloat c = a * b + bfloat(0.5f);\n"
		"    outBF[tid] = c;\n"
		"    outF32[tid] = float(c);\n"
		"  }\n"
		"  if (tid == 0u) {\n"
		"    bfloat4 bv = bfloat4(1.0f, -2.5f, 3.25f, 100.0f);\n"
		"    outVec[0] = float4(bv);\n"
		"  }\n"
		"}\n";

	MTLCompileOptions *opts = [MTLCompileOptions new];
	opts.languageVersion = (MTLLanguageVersion)0x30002; // MSL 3.2 (clamped automatically)
	opts.maxTotalThreadsPerThreadgroup = 64;           // Cleared automatically on Mac1

	NSError *err = nil;
	double t0 = now_ms();
	id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
	if (!lib) {
		fprintf(stderr, "    COMPILE FAIL: %s\n", err.localizedDescription.UTF8String);
		assert(false);
	}
	id<MTLFunction> fn = [lib newFunctionWithName:@"test_atomics_and_bf16"];
	id<MTLComputePipelineState> cps = [dev newComputePipelineStateWithFunction:fn error:&err];
	if (!cps) {
		fprintf(stderr, "    PSO FAIL: %s\n", err.localizedDescription.UTF8String);
		assert(false);
	}
	double compileMs = now_ms() - t0;

	// Verify caller options were not mutated.
	assert(opts.languageVersion == (MTLLanguageVersion)0x30002);
	assert(opts.maxTotalThreadsPerThreadgroup == 64);

	float initZero = 0.0f, initBig = 1e9f, initNeg = -1e9f;
	uint32_t initCnt = 0;
	id<MTLBuffer> bSum = [dev newBufferWithBytes:&initZero length:4 options:MTLResourceStorageModeShared];
	id<MTLBuffer> bMin = [dev newBufferWithBytes:&initBig  length:4 options:MTLResourceStorageModeShared];
	id<MTLBuffer> bMax = [dev newBufferWithBytes:&initNeg  length:4 options:MTLResourceStorageModeShared];
	id<MTLBuffer> bCnt = [dev newBufferWithBytes:&initCnt  length:4 options:MTLResourceStorageModeShared];
	id<MTLBuffer> bBF  = [dev newBufferWithLength:8 * 2    options:MTLResourceStorageModeShared];
	id<MTLBuffer> bF32 = [dev newBufferWithLength:8 * 4    options:MTLResourceStorageModeShared];
	id<MTLBuffer> bVec = [dev newBufferWithLength:16       options:MTLResourceStorageModeShared];

	id<MTLCommandQueue> q = [dev newCommandQueue];
	id<MTLCommandBuffer> cb = [q commandBuffer];
	id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
	[enc setComputePipelineState:cps];
	[enc setBuffer:bSum offset:0 atIndex:0];
	[enc setBuffer:bMin offset:0 atIndex:1];
	[enc setBuffer:bMax offset:0 atIndex:2];
	[enc setBuffer:bCnt offset:0 atIndex:3];
	[enc setBuffer:bBF  offset:0 atIndex:4];
	[enc setBuffer:bF32 offset:0 atIndex:5];
	[enc setBuffer:bVec offset:0 atIndex:6];
	[enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	[enc endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	printf("    cb.status=%ld cb.error=%s\n", (long)cb.status, cb.error ? cb.error.localizedDescription.UTF8String : "none");
	assert(cb.status == MTLCommandBufferStatusCompleted);

	float gotSum = *(float *)bSum.contents;
	float gotMin = *(float *)bMin.contents;
	float gotMax = *(float *)bMax.contents;
	uint32_t gotCnt = *(uint32_t *)bCnt.contents;
	uint16_t *bfBits = (uint16_t *)bBF.contents;
	float *f32 = (float *)bF32.contents;
	float *vec = (float *)bVec.contents;

	printf("    RESULT (compile=%.1fms): sum=%.2f min=%.2f max=%.2f uintCnt=%u bf[0]=0x%04x(%.2f) bf4=(%.1f,%.1f,%.2f,%.0f)\n",
	       compileMs, gotSum, gotMin, gotMax, gotCnt, bfBits[0], f32[0], vec[0], vec[1], vec[2], vec[3]);

	// tid=0: (1.5 * 2.0 + 0.5) = 3.5 -> IEEE 754 bf16 = 0x4060
	assert(fabsf(gotSum - 1024.0f) < 1e-3f);
	assert(fabsf(gotMin + 512.0f) < 1e-3f);
	assert(fabsf(gotMax - 511.0f) < 1e-3f);
	assert(gotCnt == 1024u);
	assert(bfBits[0] == 0x4060u && fabsf(f32[0] - 3.5f) < 1e-3f);
	assert(fabsf(f32[1] - 4.0f) < 1e-3f);
	assert(fabsf(vec[0] - 1.0f) < 1e-3f && fabsf(vec[1] + 2.5f) < 1e-3f &&
	       fabsf(vec[2] - 3.25f) < 1e-3f && fabsf(vec[3] - 100.0f) < 1e-3f);
}

static void check_sw_io_queue(id<MTLDevice> dev) {
	printf("  [3. Software M3CIOCommandQueue (Raw + Private Buffer/Texture + Events + Status + Apple LZFSE Container)]\n");
	MTLIOCommandQueueDescriptor *desc = [MTLIOCommandQueueDescriptor new];
	desc.type = MTLIOCommandQueueTypeConcurrent;
	desc.priority = MTLIOPriorityHigh;
	NSError *err = nil;
	id<MTLIOCommandQueue> ioq = [dev newIOCommandQueueWithDescriptor:desc error:&err];
	assert(ioq != nil && [ioq isKindOfClass:[M3CIOCommandQueue class]]);

	// Prepare 64x64 RGBA8 pattern (16384 bytes)
	uint8_t img[64 * 64 * 4];
	for (size_t i = 0; i < sizeof(img); i++) img[i] = (uint8_t)((i * 37u + 13u) & 0xFFu);

	NSString *rawPath = @"/tmp/m3c_test_raw.bin";
	[[NSData dataWithBytes:img length:sizeof(img)] writeToFile:rawPath atomically:YES];
	id<MTLIOFileHandle> rawFH = [dev newIOFileHandleWithURL:[NSURL fileURLWithPath:rawPath] error:&err];
	assert(rawFH != nil && [rawFH isKindOfClass:[M3CIOFileHandle class]]);

	// Create compressed file via Apple's official MTLIOCreateCompressionContext (0xbadc0fee container)
	NSString *compPath = @"/tmp/m3c_test_comp.bin";
	MTLIOCompressionContext cctx = MTLIOCreateCompressionContext(compPath.UTF8String, MTLIOCompressionMethodLZFSE, 8192);
	assert(cctx != NULL);
	MTLIOCompressionContextAppendData(cctx, img, sizeof(img));
	assert(MTLIOFlushAndDestroyCompressionContext(cctx) == MTLIOCompressionStatusComplete);
	id<MTLIOFileHandle> compFH = [dev newIOFileHandleWithURL:[NSURL fileURLWithPath:compPath]
	                                       compressionMethod:MTLIOCompressionMethodLZFSE
	                                                   error:&err];
	assert(compFH != nil && [compFH isKindOfClass:[M3CIOFileHandle class]]);

	uint8_t bytesDst[512] = {0};
	id<MTLBuffer> privBuf = [dev newBufferWithLength:sizeof(img) options:MTLResourceStorageModePrivate];
	id<MTLBuffer> compBuf = [dev newBufferWithLength:sizeof(img) options:MTLResourceStorageModeShared];
	id<MTLBuffer> statusBuf = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];

	MTLTextureDescriptor *ptd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:64 mipmapped:NO];
	ptd.storageMode = MTLStorageModePrivate;
	ptd.usage = MTLTextureUsageShaderRead;
	id<MTLTexture> privTex = [dev newTextureWithDescriptor:ptd];

	id<MTLSharedEvent> gateEv = [dev newSharedEvent];
	id<MTLSharedEvent> doneEv = [dev newSharedEvent];

	__block BOOL handlerFired = NO;
	id<MTLIOCommandBuffer> cb = [ioq commandBuffer];
	[cb waitForEvent:gateEv value:1];
	[cb loadBytes:bytesDst size:sizeof(bytesDst) sourceHandle:rawFH sourceHandleOffset:128];
	[cb loadBuffer:privBuf offset:0 size:sizeof(img) sourceHandle:rawFH sourceHandleOffset:0];
	[cb addBarrier];
	[cb loadTexture:privTex slice:0 level:0 size:MTLSizeMake(64, 64, 1)
	  sourceBytesPerRow:64 * 4 sourceBytesPerImage:sizeof(img)
	  destinationOrigin:MTLOriginMake(0, 0, 0) sourceHandle:compFH sourceHandleOffset:0];
	[cb loadBuffer:compBuf offset:0 size:sizeof(img) sourceHandle:compFH sourceHandleOffset:0];
	[cb copyStatusToBuffer:statusBuf offset:0];
	[cb signalEvent:doneEv value:7];
	[cb addCompletedHandler:^(id<MTLIOCommandBuffer> b) {
		if (b.status == MTLIOStatusComplete) handlerFired = YES;
	}];
	[cb commit];

	// Signal gate event from another thread to prove waitForEvent works cleanly.
	dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_MSEC), dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^{
		gateEv.signaledValue = 1;
	});
	[cb waitUntilCompleted];
	assert(cb.status == MTLIOStatusComplete && cb.error == nil);
	assert(doneEv.signaledValue == 7);
	assert(*(uint32_t *)statusBuf.contents == (uint32_t)MTLIOStatusComplete);
	assert(memcmp(bytesDst, img + 128, sizeof(bytesDst)) == 0);
	assert(memcmp(compBuf.contents, img, sizeof(img)) == 0);

	// Blit private buffer & private texture back to verify GPU contents.
	id<MTLBuffer> readBuf = [dev newBufferWithLength:sizeof(img) options:MTLResourceStorageModeShared];
	MTLTextureDescriptor *rtd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:64 mipmapped:NO];
	rtd.storageMode = MTLStorageModeManaged;
	id<MTLTexture> readTex = [dev newTextureWithDescriptor:rtd];

	id<MTLCommandQueue> mq = [dev newCommandQueue];
	id<MTLCommandBuffer> mcb = [mq commandBuffer];
	id<MTLBlitCommandEncoder> blit = [mcb blitCommandEncoder];
	[blit copyFromBuffer:privBuf sourceOffset:0 toBuffer:readBuf destinationOffset:0 size:sizeof(img)];
	[blit copyFromTexture:privTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0) sourceSize:MTLSizeMake(64,64,1)
	            toTexture:readTex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
	[blit synchronizeResource:readTex];
	[blit endEncoding];
	[mcb commit];
	[mcb waitUntilCompleted];

	uint8_t texOut[sizeof(img)] = {0};
	[readTex getBytes:texOut bytesPerRow:64 * 4 fromRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0];
	assert(memcmp(readBuf.contents, img, sizeof(img)) == 0);
	assert(memcmp(texOut, img, sizeof(img)) == 0);
	// Give async handler a brief spin if still unwinding.
	for (int i = 0; i < 20 && !handlerFired; i++) usleep(1000);
	assert(handlerFired);

	printf("    PASS (rawBytes + privBuf + privTex + LZFSE 2-chunk 0xbadc0fee + wait/signalEvent + copyStatus)\n");
}

static void check_sw_metalfx_and_benchmark(id<MTLDevice> dev) {
	printf("  [4. Clean-Room M3CSpatialScaler Accuracy (Perceptual / Linear / HDR / sRGB Render Fallback) & Benchmarks]\n");
	id<MTLCommandQueue> q = [dev newCommandQueue];

	// 4a. HDR reversible tonemap (>1.0 highlights) + dynamic resolution + fence!
	{
		MTLFXSpatialScalerDescriptor *sd = [MTLFXSpatialScalerDescriptor new];
		sd.inputWidth = 128;
		sd.inputHeight = 128;
		sd.outputWidth = 256;
		sd.outputHeight = 256;
		sd.colorTextureFormat = MTLPixelFormatRGBA16Float;
		sd.outputTextureFormat = MTLPixelFormatRGBA16Float;
		sd.colorProcessingMode = MTLFXSpatialScalerColorProcessingModeHDR;
		assert([MTLFXSpatialScalerDescriptor supportsDevice:dev]);
		id<MTLFXSpatialScaler> sc = [sd newSpatialScalerWithDevice:dev];
		assert(sc != nil && [sc isKindOfClass:[M3CSpatialScaler class]]);

		MTLTextureDescriptor *inTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:128 height:128 mipmapped:NO];
		inTd.usage = sc.colorTextureUsage | MTLTextureUsageShaderRead;
		inTd.storageMode = MTLStorageModeManaged;
		id<MTLTexture> inTex = [dev newTextureWithDescriptor:inTd];

		// Fill top-left 64x64 active content with bright HDR values (R=4.0 on right half, 0.25 on left; G=1.5; B=0.5)
		__fp16 *inData = calloc(128 * 128 * 4, sizeof(__fp16));
		for (int y = 0; y < 64; y++) {
			for (int x = 0; x < 64; x++) {
				int idx = (y * 128 + x) * 4;
				inData[idx + 0] = (__fp16)(x < 32 ? 0.25f : 4.0f);
				inData[idx + 1] = (__fp16)1.5f;
				inData[idx + 2] = (__fp16)0.5f;
				inData[idx + 3] = (__fp16)1.0f;
			}
		}
		[inTex replaceRegion:MTLRegionMake2D(0, 0, 128, 128) mipmapLevel:0 withBytes:inData bytesPerRow:128 * 8];
		free(inData);

		MTLTextureDescriptor *outTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:256 height:256 mipmapped:NO];
		outTd.usage = sc.outputTextureUsage | MTLTextureUsageShaderRead;
		outTd.storageMode = MTLStorageModePrivate;
		id<MTLTexture> outTex = [dev newTextureWithDescriptor:outTd];

		MTLTextureDescriptor *rdTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:256 height:256 mipmapped:NO];
		rdTd.storageMode = MTLStorageModeManaged;
		id<MTLTexture> rdTex = [dev newTextureWithDescriptor:rdTd];

		sc.colorTexture = inTex;
		sc.outputTexture = outTex;
		sc.inputContentWidth = 64;   // Dynamic resolution!
		sc.inputContentHeight = 64;
		sc.fence = [dev newFence];

		id<MTLCommandBuffer> cb = [q commandBuffer];
		// Prime fence via empty compute encoder so waitForFence does not stall.
		id<MTLComputeCommandEncoder> initF = [cb computeCommandEncoder];
		[initF updateFence:sc.fence];
		[initF endEncoding];
		[sc encodeToCommandBuffer:cb];
		id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
		[blit copyFromTexture:outTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0) sourceSize:MTLSizeMake(256,256,1)
		            toTexture:rdTex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
		[blit synchronizeResource:rdTex];
		[blit endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		assert(cb.status == MTLCommandBufferStatusCompleted);

		__fp16 outData[256 * 256 * 4];
		[rdTex getBytes:outData bytesPerRow:256 * 8 fromRegion:MTLRegionMake2D(0, 0, 256, 256) mipmapLevel:0];
		int iL = (128 * 256 + 32) * 4;
		int iR = (128 * 256 + 224) * 4;
		float rL = (float)outData[iL], rR = (float)outData[iR], gR = (float)outData[iR + 1], bR = (float)outData[iR + 2];
		assert(fabsf(rL - 0.25f) < 0.05f && fabsf(rR - 4.0f) < 0.15f && fabsf(gR - 1.5f) < 0.1f && fabsf(bR - 0.5f) < 0.05f);
		printf("    HDR + DynamicRes(64->256) + Fence: leftR=%.2f rightHDR=(%.2f,%.2f,%.2f) [PASS]\n", rL, rR, gR, bR);
	}

	// 4b. RGBA8Unorm_sRGB (tests RenderTarget fragment fallback path!)
	{
		MTLFXSpatialScalerDescriptor *sd = [MTLFXSpatialScalerDescriptor new];
		sd.inputWidth = 64; sd.inputHeight = 64;
		sd.outputWidth = 128; sd.outputHeight = 128;
		sd.colorTextureFormat = MTLPixelFormatRGBA8Unorm_sRGB;
		sd.outputTextureFormat = MTLPixelFormatRGBA8Unorm_sRGB;
		sd.colorProcessingMode = MTLFXSpatialScalerColorProcessingModeLinear;
		id<MTLFXSpatialScaler> sc = [sd newSpatialScalerWithDevice:dev];
		assert(sc != nil && (sc.outputTextureUsage & MTLTextureUsageRenderTarget) != 0);

		MTLTextureDescriptor *inTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm_sRGB width:64 height:64 mipmapped:NO];
		inTd.usage = sc.colorTextureUsage;
		inTd.storageMode = MTLStorageModeManaged;
		id<MTLTexture> inTex = [dev newTextureWithDescriptor:inTd];
		uint8_t solid[64 * 64 * 4];
		for (int i = 0; i < 64 * 64; i++) { solid[i*4]=180; solid[i*4+1]=90; solid[i*4+2]=220; solid[i*4+3]=255; }
		[inTex replaceRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0 withBytes:solid bytesPerRow:64 * 4];

		MTLTextureDescriptor *outTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm_sRGB width:128 height:128 mipmapped:NO];
		outTd.usage = sc.outputTextureUsage;
		outTd.storageMode = MTLStorageModePrivate;
		id<MTLTexture> outTex = [dev newTextureWithDescriptor:outTd];

		MTLTextureDescriptor *rdTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm_sRGB width:128 height:128 mipmapped:NO];
		rdTd.storageMode = MTLStorageModeManaged;
		id<MTLTexture> rdTex = [dev newTextureWithDescriptor:rdTd];

		sc.colorTexture = inTex;
		sc.outputTexture = outTex;
		id<MTLCommandBuffer> cb = [q commandBuffer];
		[sc encodeToCommandBuffer:cb];
		id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
		[blit copyFromTexture:outTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0) sourceSize:MTLSizeMake(128,128,1)
		            toTexture:rdTex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
		[blit synchronizeResource:rdTex];
		[blit endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		uint8_t px[4] = {0};
		[rdTex getBytes:px bytesPerRow:128 * 4 fromRegion:MTLRegionMake2D(64, 64, 1, 1) mipmapLevel:0];
		assert(abs((int)px[0] - 180) <= 3 && abs((int)px[1] - 90) <= 3 && abs((int)px[2] - 220) <= 3);
		printf("    RGBA8Unorm_sRGB (RenderTarget fallback): px=(%u,%u,%u) expected=(180,90,220) [PASS]\n", px[0], px[1], px[2]);
	}

	// 4c. Real-world Retina upscale benchmark: 1440x900 -> 2880x1800 (10 frames averaged after warmup)
	{
		MTLFXSpatialScalerDescriptor *sd = [MTLFXSpatialScalerDescriptor new];
		sd.inputWidth = 1440; sd.inputHeight = 900;
		sd.outputWidth = 2880; sd.outputHeight = 1800;
		sd.colorTextureFormat = MTLPixelFormatRGBA16Float;
		sd.outputTextureFormat = MTLPixelFormatRGBA16Float;
		sd.colorProcessingMode = MTLFXSpatialScalerColorProcessingModePerceptual;
		id<MTLFXSpatialScaler> sc = [sd newSpatialScalerWithDevice:dev];
		assert(sc != nil);

		MTLTextureDescriptor *inTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:1440 height:900 mipmapped:NO];
		inTd.usage = sc.colorTextureUsage;
		inTd.storageMode = MTLStorageModePrivate;
		id<MTLTexture> inTex = [dev newTextureWithDescriptor:inTd];

		MTLTextureDescriptor *outTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:2880 height:1800 mipmapped:NO];
		outTd.usage = sc.outputTextureUsage;
		outTd.storageMode = MTLStorageModePrivate;
		id<MTLTexture> outTex = [dev newTextureWithDescriptor:outTd];

		sc.colorTexture = inTex;
		sc.outputTexture = outTex;

		// Warmup
		{
			id<MTLCommandBuffer> cb = [q commandBuffer];
			[sc encodeToCommandBuffer:cb];
			[cb commit];
			[cb waitUntilCompleted];
		}
		const int frames = 10;
		double t0 = now_ms();
		for (int i = 0; i < frames; i++) {
			id<MTLCommandBuffer> cb = [q commandBuffer];
			[sc encodeToCommandBuffer:cb];
			[cb commit];
			[cb waitUntilCompleted];
		}
		double avgMs = (now_ms() - t0) / frames;
		printf("    Benchmark 1440x900 -> 2880x1800 Retina (RGBA16Float, Catmull-Rom+CAS): %.2f ms/frame [PASS]\n", avgMs);
	}
}

int main(void) {
	setvbuf(stdout, NULL, _IONBF, 0);
	@autoreleasepool {
		M3CConfig cfg = {
			.promote_mac2               = true,
			.promote_metal3             = true,
			.rewrite_shaders            = true,
			.sanitize_compile_options   = true,
			.enable_sw_io_fallback      = true,
			.force_sw_io                = true,
			.enable_sw_metalfx_fallback = true,
			.force_sw_metalfx           = true,
			.debug_logging              = false,
		};
		assert(m3c_install_with_config(&cfg));
		assert(m3c_is_installed());
		printf("libMetal3Compat v%s installed.\n", m3c_version());

		NSArray<id<MTLDevice>> *devices = MTLCopyAllDevices();
		assert(devices.count == 2);

		for (id<MTLDevice> dev in devices) {
			printf("\n====================================================================\n");
			printf("HARDWARE TEST: %s (%s)\n", dev.name.UTF8String, object_getClassName(dev));
			check_family_and_featureset(dev);
			check_msl3_atomic_float_and_bfloat(dev);
			check_sw_io_queue(dev);
			check_sw_metalfx_and_benchmark(dev);
		}

		M3CStats st = {0};
		m3c_get_stats(&st);
		printf("\n====================================================================\n");
		printf("STATS: promoted=%llu denied(system)=%llu shadersRewritten=%llu optsSanitized=%llu swIOQueues=%llu swMetalFX=%llu\n",
		       (unsigned long long)st.family_promoted,
		       (unsigned long long)st.family_denied,
		       (unsigned long long)st.shaders_rewritten,
		       (unsigned long long)st.options_sanitized,
		       (unsigned long long)st.sw_io_queues_created,
		       (unsigned long long)st.sw_metalfx_scalers_created);
		assert(st.family_promoted >= 4);
		assert(st.family_denied > 0); // Proves Apple Metal.framework internal calls were denied!
		assert(st.shaders_rewritten >= 2);
		assert(st.options_sanitized >= 2);
		assert(st.sw_io_queues_created >= 2);
		assert(st.sw_metalfx_scalers_created >= 6);
		puts("\nALL DUAL-GPU METAL 3 HARDWARE TESTS PASSED!");
	}
	return 0;
}
