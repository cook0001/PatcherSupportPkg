/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Daniel Cook (cook0001). All Rights Reserved.
 */

#include "KeplerNoInlineReroll.h"

#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef RTLD_FIRST
#define RTLD_FIRST 0x100
#endif

#define KEPLER_LLVM3802_PATH \
    "/System/Library/PrivateFrameworks/GPUCompiler.framework/Versions/3802/Libraries/libLLVM.dylib"
#define KEPLER_UPSTREAM_FALLBACK_PATH \
    "/System/Library/Extensions/GeForceAIRPlugin.bundle/Contents/MacOS/GeForceAIRPlugin_upstream.dylib"

/* Small shaders cannot contain a large multi-BB noinline UberShader chain;
 * skipping bitcode < 16 KB avoids parse overhead on ordinary shaders. */
#define KEPLER_MIN_BITCODE_SIZE 16384U

/* LLVMVerifierFailureAction::LLVMReturnStatusAction = 2 */
#define K_LLVM_VERIFY_RETURN_STATUS 2

typedef int (*t_build_serialized)(
    void *compiler,
    const void *req,
    size_t req_size,
    uint32_t options,
    const void *bc_data,
    uint32_t bc_size,
    void **out1,
    void **out2,
    void **out3,
    void **out4,
    void **out5,
    void **out6,
    char **out_err);

static pthread_once_t g_init_once = PTHREAD_ONCE_INIT;
static t_build_serialized g_upstream_build = NULL;
static KeplerLLVMAPI g_llvm;
static int g_llvm_ready = 0;

static void resolve_sibling_upstream(char *buf, size_t buf_sz) {
    Dl_info di;
    if (dladdr((void *)&g_init_once, &di) && di.dli_fname) {
        const char *slash = strrchr(di.dli_fname, '/');
        if (slash) {
            size_t dir_len = (size_t)(slash - di.dli_fname);
            const char *name = "/GeForceAIRPlugin_upstream.dylib";
            size_t name_len = strlen(name);
            if (dir_len + name_len + 1 <= buf_sz) {
                memcpy(buf, di.dli_fname, dir_len);
                memcpy(buf + dir_len, name, name_len + 1);
                return;
            }
        }
    }
    snprintf(buf, buf_sz, "%s", KEPLER_UPSTREAM_FALLBACK_PATH);
}

__attribute__((visibility("default")))
int MTLCompilerBuildRequestWithSerializedBitcode(
    void *compiler,
    const void *req,
    size_t req_size,
    uint32_t options,
    const void *bc_data,
    uint32_t bc_size,
    void **out1,
    void **out2,
    void **out3,
    void **out4,
    void **out5,
    void **out6,
    char **out_err);

static int is_llvm_bitcode_magic(const void *data, uint32_t size) {
    if (!data || size < 4) {
        return 0;
    }
    const uint8_t *b = (const uint8_t *)data;
    /* Raw LLVM bitcode ('B','C',0xc0,0xde) or Darwin bitcode wrapper (0x0B17C0DE little-endian). */
    return (b[0] == 'B' && b[1] == 'C' && b[2] == 0xc0 && b[3] == 0xde) ||
           (b[0] == 0xde && b[1] == 0xc0 && b[2] == 0x17 && b[3] == 0x0b);
}

static void kepler_interposer_init(void) {
    int flags = RTLD_NOW | RTLD_LOCAL | RTLD_FIRST;

    char upstream_path[PATH_MAX];
    resolve_sibling_upstream(upstream_path, sizeof(upstream_path));

    void *h_upstream = dlopen(upstream_path, flags);
    if (!h_upstream && strcmp(upstream_path, KEPLER_UPSTREAM_FALLBACK_PATH) != 0) {
        h_upstream = dlopen(KEPLER_UPSTREAM_FALLBACK_PATH, flags);
    }
    if (h_upstream) {
        t_build_serialized fn = (t_build_serialized)dlsym(
            h_upstream, "MTLCompilerBuildRequestWithSerializedBitcode");
        if (fn && fn != &MTLCompilerBuildRequestWithSerializedBitcode) {
            g_upstream_build = fn;
        }
    }

    void *h_llvm = dlopen(KEPLER_LLVM3802_PATH, flags);
    if (h_llvm && KeplerLoadLLVMAPI(h_llvm, &g_llvm) == 0) {
        g_llvm_ready = 1;
    }
}

__attribute__((visibility("default")))
int MTLCompilerBuildRequestWithSerializedBitcode(
    void *compiler,
    const void *req,
    size_t req_size,
    uint32_t options,
    const void *bc_data,
    uint32_t bc_size,
    void **out1,
    void **out2,
    void **out3,
    void **out4,
    void **out5,
    void **out6,
    char **out_err) {
    pthread_once(&g_init_once, kepler_interposer_init);

    if (!g_upstream_build) {
        if (out_err) {
            *out_err = strdup("KeplerAIRFix interposer could not load GeForceAIRPlugin_upstream.dylib");
        }
        return 1;
    }

    if (g_llvm_ready && bc_size >= KEPLER_MIN_BITCODE_SIZE &&
        is_llvm_bitcode_magic(bc_data, bc_size)) {
        LLVMContextRef ctx = g_llvm.ContextCreate();
        if (ctx) {
            LLVMMemoryBufferRef in_buf = g_llvm.CreateMemoryBufferWithMemoryRangeCopy(
                (const char *)bc_data, (size_t)bc_size, "kepler_air");
            LLVMModuleRef mod = NULL;
            char *parse_err = NULL;

            if (in_buf) {
                LLVMBool parse_failed = g_llvm.ParseBitcodeInContext(ctx, in_buf, &mod, &parse_err);
                if (parse_err) {
                    g_llvm.DisposeMessage(parse_err);
                }
                g_llvm.DisposeMemoryBuffer(in_buf);

                if (parse_failed && mod) {
                    g_llvm.DisposeModule(mod);
                    mod = NULL;
                }
                if (!parse_failed && mod) {
                    uint32_t calls_removed = 0;
                    int loops = Metal3802RerollNoInlineChains(&g_llvm, ctx, mod, &calls_removed);
                    if (loops > 0) {
                        char *verify_err = NULL;
                        LLVMBool bad = g_llvm.VerifyModule(
                            mod, K_LLVM_VERIFY_RETURN_STATUS, &verify_err);
                        if (verify_err) {
                            if (bad) {
                                fprintf(stderr,
                                        "KeplerAIRFix: module verification failed after reroll, falling back: %s\n",
                                        verify_err);
                            }
                            g_llvm.DisposeMessage(verify_err);
                        }
                        if (!bad) {
                            LLVMMemoryBufferRef out_buf = g_llvm.WriteBitcodeToMemoryBuffer(mod);
                            if (out_buf) {
                                const char *new_data = g_llvm.GetBufferStart(out_buf);
                                size_t new_size = g_llvm.GetBufferSize(out_buf);
                                if (new_data && new_size >= 4 && new_size <= UINT32_MAX) {
                                    fprintf(stderr,
                                            "KeplerAIRFix: rerolled %d noinline call chain(s) (-%u calls, %u -> %zu bytes)\n",
                                            loops, calls_removed, bc_size, new_size);
                                    int rc = g_upstream_build(
                                        compiler, req, req_size, options,
                                        new_data, (uint32_t)new_size,
                                        out1, out2, out3, out4, out5, out6, out_err);
                                    g_llvm.DisposeMemoryBuffer(out_buf);
                                    g_llvm.DisposeModule(mod);
                                    g_llvm.ContextDispose(ctx);
                                    return rc;
                                }
                                g_llvm.DisposeMemoryBuffer(out_buf);
                            }
                        }
                    }
                    g_llvm.DisposeModule(mod);
                }
            }
            g_llvm.ContextDispose(ctx);
        }
    }

    return g_upstream_build(
        compiler, req, req_size, options,
        bc_data, bc_size,
        out1, out2, out3, out4, out5, out6, out_err);
}
