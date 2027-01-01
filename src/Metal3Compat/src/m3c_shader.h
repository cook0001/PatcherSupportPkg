// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Daniel Cook (cook0001). All Rights Reserved.

#ifndef M3C_SHADER_H
#define M3C_SHADER_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
	M3C_SHADER_REWRITE_NONE              = 0u,
	M3C_SHADER_REWRITE_UNPACK_4X8        = 1u << 0,
	M3C_SHADER_REWRITE_STRIP_MAX_THREADS = 1u << 1,
	M3C_SHADER_REWRITE_ATOMIC_FLOAT      = 1u << 2,
	M3C_SHADER_REWRITE_BFLOAT            = 1u << 3,
	M3C_SHADER_REWRITE_ALL_KEPLER        =
		M3C_SHADER_REWRITE_STRIP_MAX_THREADS |
		M3C_SHADER_REWRITE_ATOMIC_FLOAT |
		M3C_SHADER_REWRITE_BFLOAT,
	M3C_SHADER_REWRITE_ALL_INTEL_MAC1    =
		M3C_SHADER_REWRITE_UNPACK_4X8 |
		M3C_SHADER_REWRITE_STRIP_MAX_THREADS |
		M3C_SHADER_REWRITE_ATOMIC_FLOAT |
		M3C_SHADER_REWRITE_BFLOAT,
};

// Rewrites Metal Shading Language (MSL) source for legacy Metal 3802 compilers.
// Returns a newly malloc()'d NUL-terminated buffer when at least one rewrite was
// applied (caller must free()), or NULL when source is unchanged, NULL, or on OOM.
char *m3c_rewrite_metal_shader_source(
	const char *source,
	unsigned int flags,
	size_t *out_len,
	unsigned int *out_applied_flags
);

#ifdef __cplusplus
}
#endif

#endif // M3C_SHADER_H
