// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Daniel Cook (cook0001). All Rights Reserved.

#ifndef M3C_POLICY_H
#define M3C_POLICY_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum M3CDeviceKind {
	M3C_DEVICE_OTHER = 0,
	M3C_DEVICE_INTEL_MAC1 = 1,
	M3C_DEVICE_KEPLER = 2
} M3CDeviceKind;

const char *m3c_path_basename(const char *path);

// Classifies an Objective-C MTLDevice subclass name so dual-GPU hosts apply Mac1
// compatibility only to the affected Intel/Kepler device instances.
M3CDeviceKind m3c_classify_device_class(const char *objc_class_name);

// Returns true if caller image is an Apple system graphics/ML framework that MUST
// always see true native hardware GPU family caps (preventing broken simdgroup or
// Mac2-only internal Metal/QuartzCore/CoreImage paths).
bool m3c_is_system_framework_caller(const char *image_path);

// Checks whether proc_name matches a comma-separated allowlist (or "*" wildcard).
bool m3c_process_matches_allowlist(const char *proc_name, const char *csv_allowlist);

// Power-of-10 milestone logger throttle.
bool m3c_should_log_milestone(uint64_t count);

#ifdef __cplusplus
}
#endif

#endif // M3C_POLICY_H
