// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Daniel Cook (cook0001). All Rights Reserved.
//
// libMetal3Compat: Clean-room userspace Metal 3 / MTLGPUFamilyMac2 compatibility
// layer for legacy MTLGPUFamilyMac1 (Metal 3802) Intel Haswell/Ivy/Broadwell and
// NVIDIA Kepler Macs running macOS 13 through macOS 26 Tahoe.

#ifndef METAL3_COMPAT_H
#define METAL3_COMPAT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define METAL3_COMPAT_ENABLE_ENV        "METAL3_COMPAT_ENABLE"
#define METAL3_COMPAT_DISABLE_ENV       "METAL3_COMPAT_DISABLE"
#define METAL3_COMPAT_APPS_ENV          "METAL3_COMPAT_APPS"
#define METAL3_COMPAT_PROMOTE_MAC2_ENV  "METAL3_COMPAT_PROMOTE_MAC2"
#define METAL3_COMPAT_PROMOTE_M3_ENV    "METAL3_COMPAT_PROMOTE_METAL3"
#define METAL3_COMPAT_FORCE_SW_IO_ENV   "METAL3_COMPAT_FORCE_SW_IO"
#define METAL3_COMPAT_FORCE_SW_MFX_ENV  "METAL3_COMPAT_FORCE_SW_METALFX"
#define METAL3_COMPAT_DEBUG_ENV         "METAL3_COMPAT_DEBUG"

typedef struct M3CConfig {
	bool promote_mac2;
	bool promote_metal3;
	bool rewrite_shaders;
	bool sanitize_compile_options;
	bool enable_sw_io_fallback;
	bool force_sw_io;
	bool enable_sw_metalfx_fallback;
	bool force_sw_metalfx;
	bool debug_logging;
} M3CConfig;

typedef struct M3CStats {
	uint64_t family_promoted;
	uint64_t family_denied;
	uint64_t shaders_rewritten;
	uint64_t options_sanitized;
	uint64_t sw_io_queues_created;
	uint64_t sw_metalfx_scalers_created;
} M3CStats;

__attribute__((visibility("default")))
const char *m3c_version(void);

__attribute__((visibility("default")))
bool m3c_install_with_config(const M3CConfig *cfg);

__attribute__((visibility("default")))
bool m3c_install_for_process(const char *proc_name);

__attribute__((visibility("default")))
bool m3c_is_installed(void);

__attribute__((visibility("default")))
void m3c_get_stats(M3CStats *out_stats);

#ifdef __cplusplus
}
#endif

#endif // METAL3_COMPAT_H
