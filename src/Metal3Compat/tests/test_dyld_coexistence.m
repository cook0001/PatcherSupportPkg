// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Daniel Cook (cook0001). All Rights Reserved.
// Unlinked target binary used to test REAL DYLD_INSERT_LIBRARIES injection,
// env-var gating, and dual-load-order coexistence with libAngleMetalCompat.dylib.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>

#include "metal3_compat.h"

#include <assert.h>
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef bool (*BoolFn)(void);
typedef void (*StatsFn)(M3CStats *);
typedef BOOL (*ProbeFn)(id, long);

int main(int argc, const char **argv) {
	setvbuf(stdout, NULL, _IONBF, 0);
	@autoreleasepool {
		const char *mode = argc > 1 ? argv[1] : "dormant";
		const char *chromeProbePath = argc > 2 ? argv[2] : NULL;

		BoolFn m3cInstalled = (BoolFn)dlsym(RTLD_DEFAULT, "m3c_is_installed");
		StatsFn m3cGetStats = (StatsFn)dlsym(RTLD_DEFAULT, "m3c_get_stats");
		BoolFn amfInstalled = (BoolFn)dlsym(RTLD_DEFAULT, "angle_metal_compat_is_installed");
		bool m3cOn = m3cInstalled ? m3cInstalled() : false;
		bool amfOn = amfInstalled ? amfInstalled() : false;
		printf("[%s] proc='%s' m3c_installed=%d amf_installed=%d\n",
		       mode, getprogname(), m3cOn, amfOn);

		NSArray<id<MTLDevice>> *devices = MTLCopyAllDevices();
		assert(devices.count == 2);

		ProbeFn chromeProbe = NULL;
		void *hChrome = NULL;
		if (chromeProbePath) {
			hChrome = dlopen(chromeProbePath, RTLD_NOW | RTLD_LOCAL);
			assert(hChrome != NULL);
			chromeProbe = (ProbeFn)dlsym(hChrome, "probe_supports_family");
			assert(chromeProbe != NULL);
		}

		for (id<MTLDevice> dev in devices) {
			BOOL mac1 = [dev supportsFamily:MTLGPUFamilyMac1];
			BOOL mac2 = [dev supportsFamily:MTLGPUFamilyMac2];
			BOOL m3   = [dev supportsFamily:MTLGPUFamilyMetal3];
			BOOL fs2  = [dev supportsFeatureSet:MTLFeatureSet_macOS_GPUFamily2_v1];
			BOOL chromeMac2 = chromeProbe ? chromeProbe(dev, MTLGPUFamilyMac2) : NO;
			printf("  %-26s Mac1=%d Mac2=%d Metal3=%d FS2=%d ChromeMac2=%d\n",
			       dev.name.UTF8String, mac1, mac2, m3, fs2, chromeMac2);

			assert(mac1 == YES);
			if (strcmp(mode, "dormant") == 0) {
				assert(!m3cOn);
				assert(mac2 == NO && m3 == NO && fs2 == NO);
			} else if (strcmp(mode, "m3c-only") == 0) {
				assert(m3cOn);
				assert(mac2 == YES && m3 == YES && fs2 == YES);
			} else if (strcmp(mode, "coexist") == 0) {
				assert(m3cOn && amfOn);
				// App binary gets Mac2+Metal3 from m3c; Chrome Framework caller gets Mac2 too!
				assert(mac2 == YES && m3 == YES && fs2 == YES && chromeMac2 == YES);
			} else if (strcmp(mode, "amf-only") == 0) {
				assert(!m3cOn && amfOn);
				// App binary is NOT an ANGLE caller, so Mac2=NO; Chrome Framework caller gets Mac2=YES!
				assert(mac2 == NO && chromeMac2 == YES);
			}

			// Verify shader compilation + options sanitization works in active modes without recursion
			if (strcmp(mode, "m3c-only") == 0 || strcmp(mode, "coexist") == 0) {
				NSString *src = @
					"#include <metal_stdlib>\n"
					"using namespace metal;\n"
					"[[max_total_threads_per_threadgroup(64)]]\n"
					"kernel void k(device atomic<float> *s [[buffer(0)]], device float4 *u [[buffer(1)]], constant uint *p [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
					"  atomic_fetch_add_explicit(&s[0], 1.0f, memory_order_relaxed);\n"
					"  if (i == 0) u[0] = unpack_snorm4x8_to_float(p[0]);\n"
					"}\n";
				MTLCompileOptions *opts = [MTLCompileOptions new];
				opts.languageVersion = (MTLLanguageVersion)0x30002;
				opts.maxTotalThreadsPerThreadgroup = 64;
				NSError *err = nil;
				id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
				// Neither AMF nor M3C may mutate caller-owned MTLCompileOptions.
				assert(opts.languageVersion == (MTLLanguageVersion)0x30002);
				assert(opts.maxTotalThreadsPerThreadgroup == 64);
				if (!lib) {
					fprintf(stderr, "  COMPILE FAIL (%s): %s\n", dev.name.UTF8String, err.localizedDescription.UTF8String);
					assert(false);
				}
				id<MTLComputePipelineState> cps = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k"] error:&err];
				if (!cps) {
					fprintf(stderr, "  PSO FAIL (%s): %s\n", dev.name.UTF8String, err.localizedDescription.UTF8String);
					assert(false);
				}
				float zero = 0.0f;
				uint32_t packed = 0x807F0081u;
				id<MTLBuffer> bs = [dev newBufferWithBytes:&zero length:4 options:MTLResourceStorageModeShared];
				id<MTLBuffer> bu = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
				id<MTLBuffer> bp = [dev newBufferWithBytes:&packed length:4 options:MTLResourceStorageModeShared];
				id<MTLCommandQueue> q = [dev newCommandQueue];
				id<MTLCommandBuffer> cb = [q commandBuffer];
				id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
				[e setComputePipelineState:cps];
				[e setBuffer:bs offset:0 atIndex:0];
				[e setBuffer:bu offset:0 atIndex:1];
				[e setBuffer:bp offset:0 atIndex:2];
				[e dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
				[e endEncoding];
				[cb commit];
				[cb waitUntilCompleted];
				float gotSum = *(float *)bs.contents;
				float *gotU = (float *)bu.contents;
				assert(fabsf(gotSum - 128.0f) < 1e-3f);
				assert(fabsf(gotU[0] + 1.0f) < 0.01f && fabsf(gotU[2] - 1.0f) < 0.01f);
				printf("    -> shader+opts+exec OK (sum=%.0f, unpack=(%.2f,%.2f,%.2f,%.2f))\n",
				       gotSum, gotU[0], gotU[1], gotU[2], gotU[3]);
			}
		}

		if (m3cOn && m3cGetStats) {
			M3CStats st = {0};
			m3cGetStats(&st);
			printf("  [M3CStats] promoted=%llu denied=%llu rewritten=%llu sanitized=%llu\n",
			       (unsigned long long)st.family_promoted,
			       (unsigned long long)st.family_denied,
			       (unsigned long long)st.shaders_rewritten,
			       (unsigned long long)st.options_sanitized);
			assert(st.family_promoted >= 4);
			assert(st.family_denied >= 2);
			assert(st.shaders_rewritten >= 2);
			if (!amfOn) {
				assert(st.options_sanitized >= 2);
			}
		}
		if (hChrome) dlclose(hChrome);
		printf("[%s] PASS\n", mode);
	}
	return 0;
}
