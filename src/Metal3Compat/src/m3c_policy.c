// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Daniel Cook (cook0001). All Rights Reserved.

#include "m3c_policy.h"

#include <string.h>

static bool starts_with(const char *s, const char *prefix) {
	while (*prefix != '\0') {
		if (*s != *prefix)
			return false;
		++s;
		++prefix;
	}
	return true;
}

const char *m3c_path_basename(const char *path) {
	if (path == NULL)
		return "";
	const char *base = path;
	for (const char *p = path; *p != '\0'; ++p) {
		if (*p == '/' && p[1] != '\0')
			base = p + 1;
	}
	return base;
}

M3CDeviceKind m3c_classify_device_class(const char *objc_class_name) {
	if (objc_class_name == NULL || objc_class_name[0] == '\0')
		return M3C_DEVICE_OTHER;

	if (starts_with(objc_class_name, "NVMTL") ||
	    starts_with(objc_class_name, "GeForce")) {
		return M3C_DEVICE_KEPLER;
	}
	if (starts_with(objc_class_name, "MTLIG") ||
	    starts_with(objc_class_name, "AppleIntel")) {
		return M3C_DEVICE_INTEL_MAC1;
	}
	return M3C_DEVICE_OTHER;
}

bool m3c_is_system_framework_caller(const char *image_path) {
	if (image_path == NULL || image_path[0] == '\0')
		return true; // Fail closed when caller cannot be resolved.

	// Any binary under /System/Library/, a macOS Cryptex System/Library/, or
	// /usr/lib/ is a system framework/driver and must always observe true native
	// GPU family capabilities.
	if (starts_with(image_path, "/System/Library/") ||
	    starts_with(image_path, "/System/Cryptexes/OS/System/Library/") ||
	    starts_with(image_path, "/System/Volumes/Preboot/Cryptexes/OS/System/Library/") ||
	    starts_with(image_path, "/usr/lib/")) {
		return true;
	}

	const char *base = m3c_path_basename(image_path);
	static const char *const kBlockedSystemImages[] = {
		"Metal",
		"MetalFX",
		"MetalKit",
		"MetalPerformanceShaders",
		"MetalPerformanceShadersGraph",
		"MPSCore",
		"MPSNeuralNetwork",
		"MPSMatrix",
		"MPSImage",
		"MPSRayIntersector",
		"QuartzCore",
		"CoreImage",
		"CoreGraphics",
		"RenderBox",
		"SkyLight",
		"SceneKit",
		"SpriteKit",
		"ModelIO",
		"Vision",
		"CoreML",
		"Espresso",
		"WebGPU",
		"IOAccelerator",
		"AppleIntelHD5000GraphicsMTLDriver",
		"AppleIntelHD4000GraphicsMTLDriver",
		"AppleIntelBDWGraphicsMTLDriver",
		"GeForceMTLDriver",
		"libAngleMetalCompat.dylib",
		"libMetal3Compat.dylib",
	};
	for (size_t i = 0; i < sizeof(kBlockedSystemImages) / sizeof(kBlockedSystemImages[0]); ++i) {
		if (strcmp(base, kBlockedSystemImages[i]) == 0)
			return true;
	}
	return false;
}

bool m3c_process_matches_allowlist(const char *proc_name, const char *csv_allowlist) {
	if (proc_name == NULL || proc_name[0] == '\0' ||
	    csv_allowlist == NULL || csv_allowlist[0] == '\0') {
		return false;
	}

	const size_t proc_len = strlen(proc_name);
	const char *p = csv_allowlist;
	while (*p != '\0') {
		while (*p == ',' || *p == ' ' || *p == '\t')
			++p;
		if (*p == '\0')
			break;
		const char *start = p;
		while (*p != '\0' && *p != ',')
			++p;
		const char *end = p;
		while (end > start && (end[-1] == ' ' || end[-1] == '\t'))
			--end;
		const size_t tok_len = (size_t)(end - start);
		if (tok_len == 1 && start[0] == '*')
			return true;
		if (tok_len == proc_len && memcmp(start, proc_name, proc_len) == 0)
			return true;
	}
	return false;
}

bool m3c_should_log_milestone(uint64_t count) {
	if (count == 0)
		return false;
	if (count <= 10)
		return true;
	uint64_t power = 100;
	while (power <= count) {
		if (count == power)
			return true;
		if (power > UINT64_MAX / 10)
			break;
		power *= 10;
	}
	return false;
}
