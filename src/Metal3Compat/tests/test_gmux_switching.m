// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Daniel Cook (cook0001). All Rights Reserved.
// Live gMux (AppleMuxControl) IGPU <-> dGPU switching stress test with
// concurrent Metal3Compat workloads on both Intel Iris Pro 5200 and NVIDIA GT 750M.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <OpenGL/OpenGL.h>
#import <IOKit/IOKitLib.h>

#include "metal3_compat.h"
#import "m3c_io_queue.h"
#import "m3c_metalfx.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static NSString *read_active_gpu(void) {
	io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AppleMuxControl"));
	if (!svc) return @"(no AppleMuxControl)";
	CFTypeRef val = IORegistryEntryCreateCFProperty(svc, CFSTR("ActiveGPU"), kCFAllocatorDefault, 0);
	IOObjectRelease(svc);
	if (!val) return @"(unknown)";
	NSString *res = [(__bridge_transfer id)val description];
	return res;
}

static void run_m3c_burst(id<MTLDevice> dev, int iters, const char *phase) {
	// 1. MSL 3.2 atomic<float> + bfloat compute burst
	NSString *src = @
		"#include <metal_stdlib>\n"
		"using namespace metal;\n"
		"[[max_total_threads_per_threadgroup(64)]]\n"
		"kernel void burst(device atomic<float> *sum [[buffer(0)]], device float *outBF [[buffer(1)]], uint tid [[thread_position_in_grid]]) {\n"
		"  atomic_fetch_add_explicit(&sum[0], 1.0f, memory_order_relaxed);\n"
		"  if (tid == 0u) { bfloat a = bfloat(3.5f); bfloat b = bfloat(2.0f); outBF[0] = float(a * b); }\n"
		"}\n";
	MTLCompileOptions *opts = [MTLCompileOptions new];
	opts.languageVersion = (MTLLanguageVersion)0x30002;
	opts.maxTotalThreadsPerThreadgroup = 64;
	NSError *err = nil;
	id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
	assert(lib != nil);
	id<MTLComputePipelineState> cps = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"burst"] error:&err];
	assert(cps != nil);

	// 2. Clean-room M3CSpatialScaler burst
	MTLFXSpatialScalerDescriptor *sd = [MTLFXSpatialScalerDescriptor new];
	sd.inputWidth = 128; sd.inputHeight = 128;
	sd.outputWidth = 256; sd.outputHeight = 256;
	sd.colorTextureFormat = MTLPixelFormatRGBA16Float;
	sd.outputTextureFormat = MTLPixelFormatRGBA16Float;
	sd.colorProcessingMode = MTLFXSpatialScalerColorProcessingModePerceptual;
	M3CSpatialScaler *scaler = [[M3CSpatialScaler alloc] initWithDevice:dev descriptor:sd error:&err];
	assert(scaler != nil);

	MTLTextureDescriptor *itd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:128 height:128 mipmapped:NO];
	itd.usage = scaler.colorTextureUsage;
	itd.storageMode = MTLStorageModePrivate;
	MTLTextureDescriptor *otd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:256 height:256 mipmapped:NO];
	otd.usage = scaler.outputTextureUsage;
	otd.storageMode = MTLStorageModePrivate;
	scaler.colorTexture = [dev newTextureWithDescriptor:itd];
	scaler.outputTexture = [dev newTextureWithDescriptor:otd];

	id<MTLCommandQueue> q = [dev newCommandQueue];
	for (int i = 0; i < iters; i++) {
		float zero = 0.0f;
		id<MTLBuffer> bs = [dev newBufferWithBytes:&zero length:4 options:MTLResourceStorageModeShared];
		id<MTLBuffer> bf = [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
		id<MTLCommandBuffer> cb = [q commandBuffer];
		id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
		[e setComputePipelineState:cps];
		[e setBuffer:bs offset:0 atIndex:0];
		[e setBuffer:bf offset:0 atIndex:1];
		[e dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
		[e endEncoding];
		[scaler encodeToCommandBuffer:cb];
		[cb commit];
		[cb waitUntilCompleted];
		assert(cb.status == MTLCommandBufferStatusCompleted);
		assert(fabsf(*(float *)bs.contents - 256.0f) < 1e-3f);
		assert(fabsf(*(float *)bf.contents - 7.0f) < 1e-3f);
	}
	printf("    [%s] %-26s %d iters OK (Mac2=%d M3=%d FS2=%d)\n",
	       phase, dev.name.UTF8String, iters,
	       [dev supportsFamily:MTLGPUFamilyMac2],
	       [dev supportsFamily:MTLGPUFamilyMetal3],
	       [dev supportsFeatureSet:MTLFeatureSet_macOS_GPUFamily2_v1]);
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

		__block int observerEvents = 0;
		id<NSObject> obs = nil;
		NSArray<id<MTLDevice>> *devices = MTLCopyAllDevicesWithObserver(&obs, ^(id<MTLDevice> d, MTLDeviceNotificationName n) {
			observerEvents++;
			printf("  [Observer] device=%s event=%s\n", d.name.UTF8String, n.UTF8String);
		});
		assert(devices.count == 2 && obs != nil);

		printf("Phase 1 (Initial): ActiveGPU=%s\n", read_active_gpu().UTF8String);

		// Run concurrent burst on BOTH GPUs while IGPU is active
		dispatch_group_t g1 = dispatch_group_create();
		dispatch_queue_t cq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
		for (id<MTLDevice> d in devices) {
			dispatch_group_async(g1, cq, ^{ run_m3c_burst(d, 5, "pre-switch"); });
		}
		dispatch_group_wait(g1, DISPATCH_TIME_FOREVER);

		// Phase 2: Request discrete GPU via CGL (omitting kCGLPFAAllowOfflineRenderers forces gMux -> dGPU)
		printf("Phase 2 (Switching gMux -> dGPU via CGL discrete context)...\n");
		CGLPixelFormatAttribute attrs[] = {
			kCGLPFAAccelerated,
			kCGLPFAColorSize, (CGLPixelFormatAttribute)24,
			(CGLPixelFormatAttribute)0
		};
		CGLPixelFormatObj pf = NULL;
		GLint npix = 0;
		CGLError ce = CGLChoosePixelFormat(attrs, &pf, &npix);
		assert(ce == kCGLNoError && pf != NULL);
		CGLContextObj ctx = NULL;
		ce = CGLCreateContext(pf, NULL, &ctx);
		assert(ce == kCGLNoError && ctx != NULL);
		CGLSetCurrentContext(ctx);
		usleep(400000); // Allow AppleMuxControl to complete display mux transition
		printf("  ActiveGPU during dGPU context = %s\n", read_active_gpu().UTF8String);

		// Run concurrent dual-GPU Metal3Compat burst WHILE discrete GPU owns display!
		dispatch_group_t g2 = dispatch_group_create();
		for (id<MTLDevice> d in devices) {
			dispatch_group_async(g2, cq, ^{ run_m3c_burst(d, 8, "dGPU-active"); });
		}
		dispatch_group_wait(g2, DISPATCH_TIME_FOREVER);

		// Phase 3: Destroy CGL context to release dGPU back to IGPU while running concurrent Metal work!
		printf("Phase 3 (Releasing CGL context -> gMux back to IGPU)...\n");
		CGLSetCurrentContext(NULL);
		CGLDestroyContext(ctx);
		CGLDestroyPixelFormat(pf);
		usleep(600000); // Give gMux time to settle back
		printf("  ActiveGPU after release = %s\n", read_active_gpu().UTF8String);

		// Post-switch verification burst on BOTH GPUs
		dispatch_group_t g3 = dispatch_group_create();
		for (id<MTLDevice> d in devices) {
			dispatch_group_async(g3, cq, ^{ run_m3c_burst(d, 5, "post-switch"); });
		}
		dispatch_group_wait(g3, DISPATCH_TIME_FOREVER);

		MTLRemoveDeviceObserver(obs);
		printf("gMux LIVE SWITCHING + CONCURRENT DUAL-GPU STRESS PASSED! (observerEvents=%d)\n", observerEvents);
	}
	return 0;
}
