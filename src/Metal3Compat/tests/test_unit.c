// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Daniel Cook (cook0001). All Rights Reserved.

#include "m3c_policy.h"
#include "m3c_shader.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void test_policy(void) {
	assert(m3c_classify_device_class("MTLIGAccelDevice") == M3C_DEVICE_INTEL_MAC1);
	assert(m3c_classify_device_class("AppleIntelHD5000") == M3C_DEVICE_INTEL_MAC1);
	assert(m3c_classify_device_class("NVMTLDevice") == M3C_DEVICE_KEPLER);
	assert(m3c_classify_device_class("GeForceMTLDevice") == M3C_DEVICE_KEPLER);
	assert(m3c_classify_device_class("AMDMTLBronzeDevice") == M3C_DEVICE_OTHER);
	assert(m3c_classify_device_class(NULL) == M3C_DEVICE_OTHER);

	// System framework callers must be denied (fail closed).
	assert(m3c_is_system_framework_caller(NULL) == true);
	assert(m3c_is_system_framework_caller("") == true);
	assert(m3c_is_system_framework_caller("/System/Library/Frameworks/Metal.framework/Versions/A/Metal") == true);
	assert(m3c_is_system_framework_caller("/System/Library/Frameworks/QuartzCore.framework/QuartzCore") == true);
	assert(m3c_is_system_framework_caller("/System/Cryptexes/OS/System/Library/Frameworks/WebKit.framework/WebKit") == true);
	assert(m3c_is_system_framework_caller("/System/Volumes/Preboot/Cryptexes/OS/System/Library/Frameworks/WebKit.framework/WebKit") == true);
	assert(m3c_is_system_framework_caller("/usr/lib/libobjc.A.dylib") == true);
	assert(m3c_is_system_framework_caller("/custom/path/CoreImage") == true);
	assert(m3c_is_system_framework_caller("/custom/path/WebGPU") == true);

	// User app binaries and third-party dylibs are allowed.
	assert(m3c_is_system_framework_caller("/Applications/Blender.app/Contents/MacOS/Blender") == false);
	assert(m3c_is_system_framework_caller("/Users/tester/test_dual_gpu_hw") == false);
	assert(m3c_is_system_framework_caller("/Applications/Godot.app/Contents/Frameworks/libMoltenVK.dylib") == false);

	// Allowlist CSV parsing.
	assert(m3c_process_matches_allowlist("Blender", "Godot, Blender, DaVinci") == true);
	assert(m3c_process_matches_allowlist("Safari", "Godot, Blender") == false);
	assert(m3c_process_matches_allowlist("Anything", "*") == true);
	assert(m3c_process_matches_allowlist("Blender", "") == false);
	assert(m3c_process_matches_allowlist(NULL, "*") == false);
}

static void test_shader_atomic_float_and_bfloat(void) {
	const char *src =
		"#include <metal_stdlib>\n"
		"using namespace metal;\n"
		"[[max_total_threads_per_threadgroup(64)]]\n"
		"kernel void k(\n"
		"  device atomic<float> *af [[buffer(0)]],\n"
		"  device atomic<uint> *au [[buffer(1)]],\n"
		"  device bfloat *bf [[buffer(2)]],\n"
		"  device bfloat4 *bf4 [[buffer(3)]],\n"
		"  uint i [[thread_position_in_grid]]\n"
		") {\n"
		"  // atomic<float> bfloat comment should stay intact\n"
		"  atomic_fetch_add_explicit(&af[0], 1.0f, memory_order_relaxed);\n"
		"  atomic_fetch_add_explicit(&au[0], 1u, memory_order_relaxed);\n"
		"  bfloat x = bfloat(float(i));\n"
		"  bf[i] = x;\n"
		"  bf4[i] = bfloat4(1.0f, 2.0f, 3.0f, 4.0f);\n"
		"  float my_bfloat = 1.0f;\n"
		"  (void)my_bfloat;\n"
		"}\n";

	size_t out_len = 0;
	unsigned int applied = 0;
	char *rw = m3c_rewrite_metal_shader_source(src, M3C_SHADER_REWRITE_ALL_INTEL_MAC1, &out_len, &applied);
	assert(rw != NULL);
	assert(out_len == strlen(rw));
	assert(applied == (M3C_SHADER_REWRITE_STRIP_MAX_THREADS | M3C_SHADER_REWRITE_ATOMIC_FLOAT | M3C_SHADER_REWRITE_BFLOAT));

	// Rewritten types present; atomic<uint> and identifiers like my_bfloat untouched.
	assert(strstr(rw, "device metal::_m3c_atomic_float *af") != NULL);
	assert(strstr(rw, "device atomic<uint> *au") != NULL);
	assert(strstr(rw, "device metal::_m3c_bfloat *bf") != NULL);
	assert(strstr(rw, "device metal::_m3c_bfloat4 *bf4") != NULL);
	assert(strstr(rw, "float my_bfloat = 1.0f;") != NULL);
	assert(strstr(rw, "// atomic<float> bfloat comment should stay intact") != NULL);
	assert(strstr(rw, "max_total_threads_per_threadgroup") == NULL);
	assert(strstr(rw, "struct alignas(8) _m3c_bfloat3") != NULL);
	assert(strstr(rw, "struct alignas(8) _m3c_bfloat4") != NULL);
	assert(strstr(rw, "_m3c_bfloat() threadgroup = default;") != NULL);
	assert(strstr(rw, "static inline") == NULL);

	// Idempotent: re-running must return NULL.
	assert(m3c_rewrite_metal_shader_source(rw, M3C_SHADER_REWRITE_ALL_INTEL_MAC1, &out_len, &applied) == NULL);
	free(rw);

	// Multi-attribute stripping preserves quoted commas in sibling attributes.
	const char *quoted_attr =
		"#include <metal_stdlib>\n"
		"[[max_total_threads_per_threadgroup(64), user(\"a,b\")]]\n"
		"kernel void k() {}\n";
	char *rw_attr = m3c_rewrite_metal_shader_source(quoted_attr, M3C_SHADER_REWRITE_STRIP_MAX_THREADS, &out_len, &applied);
	assert(rw_attr != NULL && applied == M3C_SHADER_REWRITE_STRIP_MAX_THREADS);
	assert(strstr(rw_attr, "[[user(\"a,b\")]]") != NULL);
	assert(strstr(rw_attr, "max_total_threads_per_threadgroup") == NULL);
	free(rw_attr);

	// Fast path: plain shader untouched.
	const char *plain = "#include <metal_stdlib>\nkernel void k() {}\n";
	assert(m3c_rewrite_metal_shader_source(plain, M3C_SHADER_REWRITE_ALL_INTEL_MAC1, &out_len, &applied) == NULL);

	// atomic_float alias and whitespace inside atomic< float >.
	const char *alias =
		"#include <metal_stdlib>\n"
		"kernel void k(device metal::atomic_float *a [[buffer(0)]], device atomic< float > *b [[buffer(1)]]) {}\n";
	char *rw2 = m3c_rewrite_metal_shader_source(alias, M3C_SHADER_REWRITE_ATOMIC_FLOAT, &out_len, &applied);
	assert(rw2 != NULL && applied == M3C_SHADER_REWRITE_ATOMIC_FLOAT);
	assert(strstr(rw2, "device metal::_m3c_atomic_float *a") != NULL);
	assert(strstr(rw2, "device metal::_m3c_atomic_float *b") != NULL);
	free(rw2);
}

static void test_shader_unterminated_attributes(void) {
	// Untrusted source full of unterminated "[[" must not take quadratic time.
	static const char kAttr[] = "max_total_threads_per_threadgroup";
	const size_t n = 512u * 1024u;
	char *src = malloc(n + sizeof(kAttr));
	assert(src != NULL);
	memset(src, '[', n);
	memcpy(src + n, kAttr, sizeof(kAttr));
	size_t out_len = 0;
	unsigned int applied = 0;
	assert(m3c_rewrite_metal_shader_source(src, M3C_SHADER_REWRITE_STRIP_MAX_THREADS, &out_len, &applied) == NULL);
	free(src);

	// A source that is stripped completely must still return a terminated string.
	char *empty = m3c_rewrite_metal_shader_source(
		"[[max_total_threads_per_threadgroup(64)]]", M3C_SHADER_REWRITE_STRIP_MAX_THREADS, &out_len, &applied);
	assert(empty != NULL && out_len == 0 && empty[0] == '\0');
	free(empty);
}

int main(void) {
	test_policy();
	test_shader_unterminated_attributes();
	test_shader_atomic_float_and_bfloat();
	puts("test_unit passed.");
	return 0;
}
