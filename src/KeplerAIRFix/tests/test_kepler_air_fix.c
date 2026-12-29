/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Daniel Cook (cook0001). All Rights Reserved.
 */

#include "../KeplerNoInlineReroll.h"

#include <assert.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef LLVMBool (*t_parse_ir)(LLVMContextRef, LLVMMemoryBufferRef, LLVMModuleRef *, char **);
typedef char *(*t_print_mod)(LLVMModuleRef);

typedef void *(*t_mtl_create)(const void *, size_t);
typedef void (*t_mtl_set_helper)(void *, void *);
typedef void (*t_mtl_delete)(void *);
typedef void *(*t_create_helper)(void);
typedef int (*t_mtl_build)(
    void *, const void *, size_t, uint32_t, void *,
    void **, void **, void **, void **, void **, void **, const char **);

static KeplerLLVMAPI g_api;
static t_parse_ir g_parse_ir = NULL;
static t_print_mod g_print_mod = NULL;

static void build_16bb_helper_ir(char *buf, size_t sz) {
    int pos = snprintf(
        buf, sz,
        "define internal fastcc <4 x float> @apply_color_opcode_noinline("
        "i8 zeroext %%op, <4 x float> %%col, i32* %%idx, "
        "<4 x float> addrspace(2)* %%cp, i32 %%tex) noinline {\n"
        "entry:\n"
        "  switch i8 %%op, label %%b0 [");
    for (int i = 1; i < 16; i++) {
        pos += snprintf(buf + pos, sz - (size_t)pos, " i8 %d, label %%b%d", i, i);
    }
    pos += snprintf(buf + pos, sz - (size_t)pos, " ]\n");
    for (int i = 0; i < 16; i++) {
        pos += snprintf(
            buf + pos, sz - (size_t)pos,
            "b%d:\n"
            "  %%ld%d = load <4 x float>, <4 x float> addrspace(2)* %%cp, align 16\n"
            "  %%r%d = fadd fast <4 x float> %%col, %%ld%d\n"
            "  ret <4 x float> %%r%d\n",
            i, i, i, i, i);
    }
    snprintf(buf + pos, sz - (size_t)pos, "}\n\n");
}

static int run_ir_test(
    const char *name,
    const char *caller_ir,
    int expect_loops,
    uint32_t expect_removed,
    int verify_loop_str) {
    char helper[8192];
    build_16bb_helper_ir(helper, sizeof(helper));

    size_t total_len = strlen(helper) + strlen(caller_ir) + 1;
    char *full_ir = (char *)malloc(total_len);
    assert(full_ir != NULL);
    snprintf(full_ir, total_len, "%s%s", helper, caller_ir);

    LLVMContextRef ctx = g_api.ContextCreate();
    LLVMMemoryBufferRef mb = g_api.CreateMemoryBufferWithMemoryRangeCopy(
        full_ir, strlen(full_ir), name);
    LLVMModuleRef mod = NULL;
    char *err = NULL;
    LLVMBool prc = g_parse_ir(ctx, mb, &mod, &err);
    if (prc != 0 || !mod) {
        fprintf(stderr, "[FAIL] %s: parse IR failed: %s\n", name, err ? err : "(null)");
        free(full_ir);
        return 1;
    }
    if (err) {
        g_api.DisposeMessage(err);
    }
    /* Note: LLVMParseIRInContext takes ownership of mb on LLVM 3.9. */

    uint32_t removed = 0;
    int loops = Metal3802RerollNoInlineChains(&g_api, ctx, mod, &removed);

    char *verr = NULL;
    LLVMBool vbad = g_api.VerifyModule(mod, 2, &verr);
    if (vbad != 0) {
        fprintf(stderr, "[FAIL] %s: LLVMVerifyModule failed: %s\n", name, verr ? verr : "(null)");
        char *printed = g_print_mod(mod);
        if (printed) {
            fprintf(stderr, "%s\n", printed);
            g_api.DisposeMessage(printed);
        }
        if (verr) {
            g_api.DisposeMessage(verr);
        }
        g_api.DisposeModule(mod);
        g_api.ContextDispose(ctx);
        free(full_ir);
        return 1;
    }
    if (verr) {
        g_api.DisposeMessage(verr);
    }

    if (loops != expect_loops || removed != expect_removed) {
        fprintf(stderr, "[FAIL] %s: got loops=%d removed=%u, expected loops=%d removed=%u\n",
                name, loops, removed, expect_loops, expect_removed);
        g_api.DisposeModule(mod);
        g_api.ContextDispose(ctx);
        free(full_ir);
        return 1;
    }

    if (verify_loop_str) {
        char *printed = g_print_mod(mod);
        assert(printed != NULL);
        if (!strstr(printed, "kepler.reroll.hdr") || !strstr(printed, "kepler.reroll.exit")) {
            fprintf(stderr, "[FAIL] %s: expected reroll blocks in IR\n", name);
            g_api.DisposeMessage(printed);
            g_api.DisposeModule(mod);
            g_api.ContextDispose(ctx);
            free(full_ir);
            return 1;
        }
        g_api.DisposeMessage(printed);
    }

    /* Round-trip serialize + parse bitcode to verify bitcode emission integrity. */
    LLVMMemoryBufferRef out_bc = g_api.WriteBitcodeToMemoryBuffer(mod);
    assert(out_bc != NULL && g_api.GetBufferSize(out_bc) > 16);
    LLVMContextRef ctx2 = g_api.ContextCreate();
    LLVMModuleRef mod2 = NULL;
    char *err2 = NULL;
    LLVMBool bc_rc = g_api.ParseBitcodeInContext(ctx2, out_bc, &mod2, &err2);
    assert(bc_rc == 0 && mod2 != NULL);
    if (err2) {
        g_api.DisposeMessage(err2);
    }
    char *verr2 = NULL;
    assert(g_api.VerifyModule(mod2, 2, &verr2) == 0);
    if (verr2) {
        g_api.DisposeMessage(verr2);
    }
    g_api.DisposeModule(mod2);
    g_api.ContextDispose(ctx2);
    g_api.DisposeMemoryBuffer(out_bc);

    g_api.DisposeModule(mod);
    g_api.ContextDispose(ctx);
    free(full_ir);
    printf("[PASS] %s (loops=%d, calls_removed=%u)\n", name, loops, removed);
    return 0;
}

static int run_all_unit_tests(void) {
    int fails = 0;

    /* 1. Xgc-like two 6-call chains (base 0 stride 7, and base 42 from dominating block stride 7)
     * plus successor PHIs referencing the split blocks. */
    const char *xgc_like =
        "define <4 x float> @caller_two_chains("
        "<4 x float> %init, <4 x i8> %op0, <2 x i8> %op0e, <4 x i8> %op1, <2 x i8> %op1e, "
        "i32* %idx, <4 x float> addrspace(2)* %cp, i1 %cond) {\n"
        "entry:\n"
        "  %cp42 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 42\n"
        "  br i1 %cond, label %blk0, label %merge0\n"
        "blk0:\n"
        "  %o0 = extractelement <4 x i8> %op0, i64 0\n"
        "  %c0 = call fast fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o0, <4 x float> %init, i32* %idx, <4 x float> addrspace(2)* %cp, i32 0)\n"
        "  %o1 = extractelement <4 x i8> %op0, i64 1\n"
        "  %p1 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 7\n"
        "  %c1 = call fast fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o1, <4 x float> %c0, i32* %idx, <4 x float> addrspace(2)* %p1, i32 0)\n"
        "  %o2 = extractelement <4 x i8> %op0, i64 2\n"
        "  %p2 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 14\n"
        "  %c2 = call fast fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o2, <4 x float> %c1, i32* %idx, <4 x float> addrspace(2)* %p2, i32 0)\n"
        "  %o3 = extractelement <4 x i8> %op0, i64 3\n"
        "  %p3 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 21\n"
        "  %c3 = call fast fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o3, <4 x float> %c2, i32* %idx, <4 x float> addrspace(2)* %p3, i32 0)\n"
        "  %o4 = extractelement <2 x i8> %op0e, i64 0\n"
        "  %p4 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 28\n"
        "  %c4 = call fast fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o4, <4 x float> %c3, i32* %idx, <4 x float> addrspace(2)* %p4, i32 0)\n"
        "  %o5 = extractelement <2 x i8> %op0e, i64 1\n"
        "  %p5 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 35\n"
        "  %c5 = call fast fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o5, <4 x float> %c4, i32* %idx, <4 x float> addrspace(2)* %p5, i32 0)\n"
        "  br label %merge0\n"
        "merge0:\n"
        "  %m0 = phi <4 x float> [ %c5, %blk0 ], [ %init, %entry ]\n"
        "  %q0 = extractelement <4 x i8> %op1, i64 0\n"
        "  %d0 = call fast fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %q0, <4 x float> %m0, i32* %idx, <4 x float> addrspace(2)* %cp42, i32 1)\n"
        "  %q1 = extractelement <4 x i8> %op1, i64 1\n"
        "  %r1 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 49\n"
        "  %d1 = call fast fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %q1, <4 x float> %d0, i32* %idx, <4 x float> addrspace(2)* %r1, i32 1)\n"
        "  %q2 = extractelement <4 x i8> %op1, i64 2\n"
        "  %r2 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 56\n"
        "  %d2 = call fast fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %q2, <4 x float> %d1, i32* %idx, <4 x float> addrspace(2)* %r2, i32 1)\n"
        "  %q3 = extractelement <4 x i8> %op1, i64 3\n"
        "  %r3 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 63\n"
        "  %d3 = call fast fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %q3, <4 x float> %d2, i32* %idx, <4 x float> addrspace(2)* %r3, i32 1)\n"
        "  %q4 = extractelement <2 x i8> %op1e, i64 0\n"
        "  %r4 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 70\n"
        "  %d4 = call fast fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %q4, <4 x float> %d3, i32* %idx, <4 x float> addrspace(2)* %r4, i32 1)\n"
        "  %q5 = extractelement <2 x i8> %op1e, i64 1\n"
        "  %r5 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 77\n"
        "  %d5 = call fast fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %q5, <4 x float> %d4, i32* %idx, <4 x float> addrspace(2)* %r5, i32 1)\n"
        "  ret <4 x float> %d5\n"
        "}\n";
    fails += run_ir_test("xgc_two_6call_chains", xgc_like, 2, 10, 1);

    /* 2. Duplicate switch edges from split block to the same successor with PHI. */
    const char *dup_switch =
        "define <4 x float> @caller_dup_switch("
        "<4 x float> %init, <4 x i8> %ops, i32* %idx, <4 x float> addrspace(2)* %cp, i32 %sw) {\n"
        "entry:\n"
        "  %o0 = extractelement <4 x i8> %ops, i64 0\n"
        "  %c0 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o0, <4 x float> %init, i32* %idx, <4 x float> addrspace(2)* %cp, i32 0)\n"
        "  %o1 = extractelement <4 x i8> %ops, i64 1\n"
        "  %p1 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 7\n"
        "  %c1 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o1, <4 x float> %c0, i32* %idx, <4 x float> addrspace(2)* %p1, i32 0)\n"
        "  %o2 = extractelement <4 x i8> %ops, i64 2\n"
        "  %p2 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 14\n"
        "  %c2 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o2, <4 x float> %c1, i32* %idx, <4 x float> addrspace(2)* %p2, i32 0)\n"
        "  %o3 = extractelement <4 x i8> %ops, i64 3\n"
        "  %p3 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 21\n"
        "  %c3 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o3, <4 x float> %c2, i32* %idx, <4 x float> addrspace(2)* %p3, i32 0)\n"
        "  switch i32 %sw, label %done [ i32 0, label %done i32 1, label %alt ]\n"
        "alt:\n"
        "  br label %done\n"
        "done:\n"
        "  %res = phi <4 x float> [ %c3, %entry ], [ %c3, %entry ], [ %init, %alt ]\n"
        "  ret <4 x float> %res\n"
        "}\n";
    fails += run_ir_test("duplicate_switch_edge_phi", dup_switch, 1, 3, 1);

    /* 3. Negative: chain of 3 (< 4) must be left untouched. */
    const char *short_chain =
        "define <4 x float> @caller_short(<4 x float> %init, <4 x i8> %ops, i32* %idx, <4 x float> addrspace(2)* %cp) {\n"
        "entry:\n"
        "  %o0 = extractelement <4 x i8> %ops, i64 0\n"
        "  %c0 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o0, <4 x float> %init, i32* %idx, <4 x float> addrspace(2)* %cp, i32 0)\n"
        "  %o1 = extractelement <4 x i8> %ops, i64 1\n"
        "  %p1 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 7\n"
        "  %c1 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o1, <4 x float> %c0, i32* %idx, <4 x float> addrspace(2)* %p1, i32 0)\n"
        "  %o2 = extractelement <4 x i8> %ops, i64 2\n"
        "  %p2 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 14\n"
        "  %c2 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o2, <4 x float> %c1, i32* %idx, <4 x float> addrspace(2)* %p2, i32 0)\n"
        "  ret <4 x float> %c2\n"
        "}\n";
    fails += run_ir_test("negative_short_chain_3", short_chain, 0, 0, 0);

    /* 4. Negative: intermediate call result escapes (extra use). */
    const char *escaped_mid =
        "define <4 x float> @caller_escaped(<4 x float> %init, <4 x i8> %ops, i32* %idx, <4 x float> addrspace(2)* %cp) {\n"
        "entry:\n"
        "  %o0 = extractelement <4 x i8> %ops, i64 0\n"
        "  %c0 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o0, <4 x float> %init, i32* %idx, <4 x float> addrspace(2)* %cp, i32 0)\n"
        "  %o1 = extractelement <4 x i8> %ops, i64 1\n"
        "  %p1 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 7\n"
        "  %c1 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o1, <4 x float> %c0, i32* %idx, <4 x float> addrspace(2)* %p1, i32 0)\n"
        "  %o2 = extractelement <4 x i8> %ops, i64 2\n"
        "  %p2 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 14\n"
        "  %c2 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o2, <4 x float> %c1, i32* %idx, <4 x float> addrspace(2)* %p2, i32 0)\n"
        "  %o3 = extractelement <4 x i8> %ops, i64 3\n"
        "  %p3 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 21\n"
        "  %c3 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o3, <4 x float> %c2, i32* %idx, <4 x float> addrspace(2)* %p3, i32 0)\n"
        "  %sum = fadd <4 x float> %c3, %c1\n"
        "  ret <4 x float> %sum\n"
        "}\n";
    fails += run_ir_test("negative_escaped_intermediate", escaped_mid, 0, 0, 0);

    /* 5. Negative: side-effecting store interleaved between calls. */
    const char *interleaved_store =
        "define <4 x float> @caller_store(<4 x float> %init, <4 x i8> %ops, i32* %idx, <4 x float> addrspace(2)* %cp) {\n"
        "entry:\n"
        "  %o0 = extractelement <4 x i8> %ops, i64 0\n"
        "  %c0 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o0, <4 x float> %init, i32* %idx, <4 x float> addrspace(2)* %cp, i32 0)\n"
        "  store i32 1, i32* %idx, align 4\n"
        "  %o1 = extractelement <4 x i8> %ops, i64 1\n"
        "  %p1 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 7\n"
        "  %c1 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o1, <4 x float> %c0, i32* %idx, <4 x float> addrspace(2)* %p1, i32 0)\n"
        "  %o2 = extractelement <4 x i8> %ops, i64 2\n"
        "  %p2 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 14\n"
        "  %c2 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o2, <4 x float> %c1, i32* %idx, <4 x float> addrspace(2)* %p2, i32 0)\n"
        "  %o3 = extractelement <4 x i8> %ops, i64 3\n"
        "  %p3 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 21\n"
        "  %c3 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o3, <4 x float> %c2, i32* %idx, <4 x float> addrspace(2)* %p3, i32 0)\n"
        "  ret <4 x float> %c3\n"
        "}\n";
    fails += run_ir_test("negative_interleaved_store", interleaved_store, 0, 0, 0);

    /* 6. Negative: non-constant GEP stride (0, 7, 15, 21). */
    const char *bad_stride =
        "define <4 x float> @caller_bad_stride(<4 x float> %init, <4 x i8> %ops, i32* %idx, <4 x float> addrspace(2)* %cp) {\n"
        "entry:\n"
        "  %o0 = extractelement <4 x i8> %ops, i64 0\n"
        "  %c0 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o0, <4 x float> %init, i32* %idx, <4 x float> addrspace(2)* %cp, i32 0)\n"
        "  %o1 = extractelement <4 x i8> %ops, i64 1\n"
        "  %p1 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 7\n"
        "  %c1 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o1, <4 x float> %c0, i32* %idx, <4 x float> addrspace(2)* %p1, i32 0)\n"
        "  %o2 = extractelement <4 x i8> %ops, i64 2\n"
        "  %p2 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 15\n"
        "  %c2 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o2, <4 x float> %c1, i32* %idx, <4 x float> addrspace(2)* %p2, i32 0)\n"
        "  %o3 = extractelement <4 x i8> %ops, i64 3\n"
        "  %p3 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 21\n"
        "  %c3 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o3, <4 x float> %c2, i32* %idx, <4 x float> addrspace(2)* %p3, i32 0)\n"
        "  ret <4 x float> %c3\n"
        "}\n";
    fails += run_ir_test("negative_nonconstant_stride", bad_stride, 0, 0, 0);

    /* 7. Self-looping block whose own PHIs are both init_chain and gep_root. */
    const char *self_loop_phi =
        "define <4 x float> @caller_self_loop("
        "<4 x float> %init, <4 x i8> %ops, i32* %idx, <4 x float> addrspace(2)* %cp, i1 %keep) {\n"
        "entry:\n"
        "  br label %loop\n"
        "loop:\n"
        "  %acc = phi <4 x float> [ %init, %entry ], [ %c3, %loop ]\n"
        "  %ptr = phi <4 x float> addrspace(2)* [ %cp, %entry ], [ %next_ptr, %loop ]\n"
        "  %o0 = extractelement <4 x i8> %ops, i64 0\n"
        "  %c0 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o0, <4 x float> %acc, i32* %idx, <4 x float> addrspace(2)* %ptr, i32 0)\n"
        "  %o1 = extractelement <4 x i8> %ops, i64 1\n"
        "  %p1 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %ptr, i64 7\n"
        "  %c1 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o1, <4 x float> %c0, i32* %idx, <4 x float> addrspace(2)* %p1, i32 0)\n"
        "  %o2 = extractelement <4 x i8> %ops, i64 2\n"
        "  %p2 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %ptr, i64 14\n"
        "  %c2 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o2, <4 x float> %c1, i32* %idx, <4 x float> addrspace(2)* %p2, i32 0)\n"
        "  %o3 = extractelement <4 x i8> %ops, i64 3\n"
        "  %p3 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %ptr, i64 21\n"
        "  %c3 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o3, <4 x float> %c2, i32* %idx, <4 x float> addrspace(2)* %p3, i32 0)\n"
        "  %next_ptr = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %ptr, i64 28\n"
        "  br i1 %keep, label %loop, label %done\n"
        "done:\n"
        "  ret <4 x float> %c3\n"
        "}\n";
    fails += run_ir_test("self_loop_phi_chain_and_gep_root", self_loop_phi, 1, 3, 1);

    /* 8. 1-BB noinline trampoline wrapping a 17-BB internal helper (mirrors unspecialized
     * QuartzCore fixed_frag_* UberShaders where apply_color_opcode_noinline tail-calls
     * apply_color_opcode before front-end inlining). */
    const char *trampoline_half =
        "define internal fastcc <4 x half> @apply_color_opcode_impl("
        "i8 zeroext %op, <4 x half> %col, <4 x half> addrspace(2)* %cp) {\n"
        "entry:\n"
        "  switch i8 %op, label %b0 ["
        " i8 1, label %b1 i8 2, label %b2 i8 3, label %b3 i8 4, label %b4"
        " i8 5, label %b5 i8 6, label %b6 i8 7, label %b7 i8 8, label %b8"
        " i8 9, label %b9 i8 10, label %b10 i8 11, label %b11 i8 12, label %b12"
        " i8 13, label %b13 i8 14, label %b14 i8 15, label %b15 ]\n"
        "b0: %v0 = load <4 x half>, <4 x half> addrspace(2)* %cp, align 8\n  %r0 = fadd fast <4 x half> %col, %v0\n  ret <4 x half> %r0\n"
        "b1: %v1 = load <4 x half>, <4 x half> addrspace(2)* %cp, align 8\n  %r1 = fadd fast <4 x half> %col, %v1\n  ret <4 x half> %r1\n"
        "b2: %v2 = load <4 x half>, <4 x half> addrspace(2)* %cp, align 8\n  %r2 = fadd fast <4 x half> %col, %v2\n  ret <4 x half> %r2\n"
        "b3: %v3 = load <4 x half>, <4 x half> addrspace(2)* %cp, align 8\n  %r3 = fadd fast <4 x half> %col, %v3\n  ret <4 x half> %r3\n"
        "b4: %v4 = load <4 x half>, <4 x half> addrspace(2)* %cp, align 8\n  %r4 = fadd fast <4 x half> %col, %v4\n  ret <4 x half> %r4\n"
        "b5: %v5 = load <4 x half>, <4 x half> addrspace(2)* %cp, align 8\n  %r5 = fadd fast <4 x half> %col, %v5\n  ret <4 x half> %r5\n"
        "b6: %v6 = load <4 x half>, <4 x half> addrspace(2)* %cp, align 8\n  %r6 = fadd fast <4 x half> %col, %v6\n  ret <4 x half> %r6\n"
        "b7: %v7 = load <4 x half>, <4 x half> addrspace(2)* %cp, align 8\n  %r7 = fadd fast <4 x half> %col, %v7\n  ret <4 x half> %r7\n"
        "b8: %v8 = load <4 x half>, <4 x half> addrspace(2)* %cp, align 8\n  %r8 = fadd fast <4 x half> %col, %v8\n  ret <4 x half> %r8\n"
        "b9: %v9 = load <4 x half>, <4 x half> addrspace(2)* %cp, align 8\n  %r9 = fadd fast <4 x half> %col, %v9\n  ret <4 x half> %r9\n"
        "b10: %v10 = load <4 x half>, <4 x half> addrspace(2)* %cp, align 8\n  %r10 = fadd fast <4 x half> %col, %v10\n  ret <4 x half> %r10\n"
        "b11: %v11 = load <4 x half>, <4 x half> addrspace(2)* %cp, align 8\n  %r11 = fadd fast <4 x half> %col, %v11\n  ret <4 x half> %r11\n"
        "b12: %v12 = load <4 x half>, <4 x half> addrspace(2)* %cp, align 8\n  %r12 = fadd fast <4 x half> %col, %v12\n  ret <4 x half> %r12\n"
        "b13: %v13 = load <4 x half>, <4 x half> addrspace(2)* %cp, align 8\n  %r13 = fadd fast <4 x half> %col, %v13\n  ret <4 x half> %r13\n"
        "b14: %v14 = load <4 x half>, <4 x half> addrspace(2)* %cp, align 8\n  %r14 = fadd fast <4 x half> %col, %v14\n  ret <4 x half> %r14\n"
        "b15: %v15 = load <4 x half>, <4 x half> addrspace(2)* %cp, align 8\n  %r15 = fadd fast <4 x half> %col, %v15\n  ret <4 x half> %r15\n"
        "}\n"
        "define internal fastcc <4 x half> @trampoline_noinline("
        "i8 zeroext %op, <4 x half> %col, <4 x half> addrspace(2)* %cp) noinline {\n"
        "entry:\n"
        "  %r = tail call fast fastcc <4 x half> @apply_color_opcode_impl(i8 zeroext %op, <4 x half> %col, <4 x half> addrspace(2)* %cp)\n"
        "  ret <4 x half> %r\n"
        "}\n"
        "define <4 x half> @caller_trampoline(<4 x half> %init, <4 x i8> %ops4, <2 x i8> %ops2, <4 x half> addrspace(2)* %cp) {\n"
        "entry:\n"
        "  %o0 = extractelement <4 x i8> %ops4, i64 0\n"
        "  %c0 = call fast fastcc <4 x half> @trampoline_noinline(i8 zeroext %o0, <4 x half> %init, <4 x half> addrspace(2)* %cp)\n"
        "  %o1 = extractelement <4 x i8> %ops4, i64 1\n"
        "  %p1 = getelementptr inbounds <4 x half>, <4 x half> addrspace(2)* %cp, i64 7\n"
        "  %c1 = call fast fastcc <4 x half> @trampoline_noinline(i8 zeroext %o1, <4 x half> %c0, <4 x half> addrspace(2)* %p1)\n"
        "  %o2 = extractelement <4 x i8> %ops4, i64 2\n"
        "  %p2 = getelementptr inbounds <4 x half>, <4 x half> addrspace(2)* %cp, i64 14\n"
        "  %c2 = call fast fastcc <4 x half> @trampoline_noinline(i8 zeroext %o2, <4 x half> %c1, <4 x half> addrspace(2)* %p2)\n"
        "  %o3 = extractelement <4 x i8> %ops4, i64 3\n"
        "  %p3 = getelementptr inbounds <4 x half>, <4 x half> addrspace(2)* %cp, i64 21\n"
        "  %c3 = call fast fastcc <4 x half> @trampoline_noinline(i8 zeroext %o3, <4 x half> %c2, <4 x half> addrspace(2)* %p3)\n"
        "  %o4 = extractelement <2 x i8> %ops2, i64 0\n"
        "  %p4 = getelementptr inbounds <4 x half>, <4 x half> addrspace(2)* %cp, i64 28\n"
        "  %c4 = call fast fastcc <4 x half> @trampoline_noinline(i8 zeroext %o4, <4 x half> %c3, <4 x half> addrspace(2)* %p4)\n"
        "  %o5 = extractelement <2 x i8> %ops2, i64 1\n"
        "  %p5 = getelementptr inbounds <4 x half>, <4 x half> addrspace(2)* %cp, i64 35\n"
        "  %c5 = call fast fastcc <4 x half> @trampoline_noinline(i8 zeroext %o5, <4 x half> %c4, <4 x half> addrspace(2)* %p5)\n"
        "  ret <4 x half> %c5\n"
        "}\n";
    fails += run_ir_test("noinline_trampoline_wrapper_half4", trampoline_half, 1, 5, 1);

    /* 9. Safety: indirect function-pointer call, ConstantExpr bitcast callee, and inline asm
     * (plus a noinline wrapper calling a function pointer) must never crash IsAFunction guards. */
    const char *indirect_calls =
        "declare void @raw_target(i8*)\n"
        "define internal <4 x float> @noinline_indirect_trampoline("
        "i8 zeroext %op, <4 x float> %col, <4 x float> (<4 x float>)* %fp) noinline {\n"
        "entry:\n"
        "  %r = call <4 x float> %fp(<4 x float> %col)\n"
        "  ret <4 x float> %r\n"
        "}\n"
        "define <4 x float> @caller_indirect(<4 x float> %v, <4 x float> (<4 x float>)* %fp) {\n"
        "entry:\n"
        "  %a = call <4 x float> %fp(<4 x float> %v)\n"
        "  call void bitcast (void (i8*)* @raw_target to void (i32*)*)(i32* null)\n"
        "  call void asm sideeffect \"\", \"\"()\n"
        "  %b = call <4 x float> @noinline_indirect_trampoline(i8 zeroext 1, <4 x float> %a, <4 x float> (<4 x float>)* %fp)\n"
        "  ret <4 x float> %b\n"
        "}\n";
    fails += run_ir_test("indirect_call_bitcast_and_asm_safety", indirect_calls, 0, 0, 0);

    /* 10. Two separate 4-call chains inside the SAME basic block, using non-inbounds GEPs. */
    const char *two_chains_same_bb =
        "define <4 x float> @caller_same_bb("
        "<4 x float> %init, <4 x i8> %ops, i32* %idx, <4 x float> addrspace(2)* %cp) {\n"
        "entry:\n"
        "  %o0 = extractelement <4 x i8> %ops, i64 0\n"
        "  %c0 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o0, <4 x float> %init, i32* %idx, <4 x float> addrspace(2)* %cp, i32 0)\n"
        "  %o1 = extractelement <4 x i8> %ops, i64 1\n"
        "  %p1 = getelementptr <4 x float>, <4 x float> addrspace(2)* %cp, i64 7\n"
        "  %c1 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o1, <4 x float> %c0, i32* %idx, <4 x float> addrspace(2)* %p1, i32 0)\n"
        "  %o2 = extractelement <4 x i8> %ops, i64 2\n"
        "  %p2 = getelementptr <4 x float>, <4 x float> addrspace(2)* %cp, i64 14\n"
        "  %c2 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o2, <4 x float> %c1, i32* %idx, <4 x float> addrspace(2)* %p2, i32 0)\n"
        "  %o3 = extractelement <4 x i8> %ops, i64 3\n"
        "  %p3 = getelementptr <4 x float>, <4 x float> addrspace(2)* %cp, i64 21\n"
        "  %c3 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o3, <4 x float> %c2, i32* %idx, <4 x float> addrspace(2)* %p3, i32 0)\n"
        "  %sep = fadd <4 x float> %c3, %init\n"
        "  %q0 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 42\n"
        "  %d0 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o0, <4 x float> %sep, i32* %idx, <4 x float> addrspace(2)* %q0, i32 1)\n"
        "  %q1 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 49\n"
        "  %d1 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o1, <4 x float> %d0, i32* %idx, <4 x float> addrspace(2)* %q1, i32 1)\n"
        "  %q2 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 56\n"
        "  %d2 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o2, <4 x float> %d1, i32* %idx, <4 x float> addrspace(2)* %q2, i32 1)\n"
        "  %q3 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 63\n"
        "  %d3 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o3, <4 x float> %d2, i32* %idx, <4 x float> addrspace(2)* %q3, i32 1)\n"
        "  ret <4 x float> %d3\n"
        "}\n";
    fails += run_ir_test("non_inbounds_gep_and_two_chains_same_bb", two_chains_same_bb, 2, 6, 1);

    /* 11. Negative: mismatched call-site align attribute on strided GEP parameter. */
    const char *mismatched_align =
        "define <4 x float> @caller_align_mismatch("
        "<4 x float> %init, <4 x i8> %ops, i32* %idx, <4 x float> addrspace(2)* %cp) {\n"
        "entry:\n"
        "  %o0 = extractelement <4 x i8> %ops, i64 0\n"
        "  %c0 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o0, <4 x float> %init, i32* %idx, <4 x float> addrspace(2)* align 32 %cp, i32 0)\n"
        "  %o1 = extractelement <4 x i8> %ops, i64 1\n"
        "  %p1 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 7\n"
        "  %c1 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o1, <4 x float> %c0, i32* %idx, <4 x float> addrspace(2)* align 16 %p1, i32 0)\n"
        "  %o2 = extractelement <4 x i8> %ops, i64 2\n"
        "  %p2 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 14\n"
        "  %c2 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o2, <4 x float> %c1, i32* %idx, <4 x float> addrspace(2)* align 16 %p2, i32 0)\n"
        "  %o3 = extractelement <4 x i8> %ops, i64 3\n"
        "  %p3 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 21\n"
        "  %c3 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o3, <4 x float> %c2, i32* %idx, <4 x float> addrspace(2)* align 16 %p3, i32 0)\n"
        "  ret <4 x float> %c3\n"
        "}\n";
    fails += run_ir_test("negative_mismatched_callsite_align", mismatched_align, 0, 0, 0);

    /* 12. Two directly chained 4-call sequences with a stride jump (0..21 non-inbounds,
     * then 42..63 inbounds) and no separator instruction between c3 and d0. */
    const char *adjacent_stride_jump =
        "define <4 x float> @caller_adjacent_jump("
        "<4 x float> %init, <4 x i8> %ops, i32* %idx, <4 x float> addrspace(2)* %cp) {\n"
        "entry:\n"
        "  %o0 = extractelement <4 x i8> %ops, i64 0\n"
        "  %c0 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o0, <4 x float> %init, i32* %idx, <4 x float> addrspace(2)* %cp, i32 0)\n"
        "  %o1 = extractelement <4 x i8> %ops, i64 1\n"
        "  %p1 = getelementptr <4 x float>, <4 x float> addrspace(2)* %cp, i64 7\n"
        "  %c1 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o1, <4 x float> %c0, i32* %idx, <4 x float> addrspace(2)* %p1, i32 0)\n"
        "  %o2 = extractelement <4 x i8> %ops, i64 2\n"
        "  %p2 = getelementptr <4 x float>, <4 x float> addrspace(2)* %cp, i64 14\n"
        "  %c2 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o2, <4 x float> %c1, i32* %idx, <4 x float> addrspace(2)* %p2, i32 0)\n"
        "  %o3 = extractelement <4 x i8> %ops, i64 3\n"
        "  %p3 = getelementptr <4 x float>, <4 x float> addrspace(2)* %cp, i64 21\n"
        "  %c3 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o3, <4 x float> %c2, i32* %idx, <4 x float> addrspace(2)* %p3, i32 0)\n"
        "  %q0 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 42\n"
        "  %d0 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o0, <4 x float> %c3, i32* %idx, <4 x float> addrspace(2)* %q0, i32 0)\n"
        "  %q1 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 49\n"
        "  %d1 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o1, <4 x float> %d0, i32* %idx, <4 x float> addrspace(2)* %q1, i32 0)\n"
        "  %q2 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 56\n"
        "  %d2 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o2, <4 x float> %d1, i32* %idx, <4 x float> addrspace(2)* %q2, i32 0)\n"
        "  %q3 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %cp, i64 63\n"
        "  %d3 = call fastcc <4 x float> @apply_color_opcode_noinline(i8 zeroext %o3, <4 x float> %d2, i32* %idx, <4 x float> addrspace(2)* %q3, i32 0)\n"
        "  ret <4 x float> %d3\n"
        "}\n";
    fails += run_ir_test("adjacent_chains_with_stride_jump", adjacent_stride_jump, 2, 6, 1);

    return fails;
}

static int run_real_xgc_test(const char *bc_path, const char *helper_path, const char *plugin_path) {
    FILE *f = fopen(bc_path, "rb");
    if (!f) {
        fprintf(stderr, "[FAIL] real_xgc: cannot open %s\n", bc_path);
        return 1;
    }
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *raw = (char *)malloc((size_t)fsz);
    assert(raw != NULL);
    assert(fread(raw, 1, (size_t)fsz, f) == (size_t)fsz);
    fclose(f);

    LLVMContextRef ctx = g_api.ContextCreate();
    LLVMMemoryBufferRef in_mb = g_api.CreateMemoryBufferWithMemoryRangeCopy(raw, (size_t)fsz, "xgc");
    free(raw);
    LLVMModuleRef mod = NULL;
    char *err = NULL;
    assert(g_api.ParseBitcodeInContext(ctx, in_mb, &mod, &err) == 0 && mod != NULL);
    if (err) {
        g_api.DisposeMessage(err);
    }
    g_api.DisposeMemoryBuffer(in_mb);

    uint32_t removed = 0;
    int loops = Metal3802RerollNoInlineChains(&g_api, ctx, mod, &removed);
    if (loops != 2 || removed != 10) {
        fprintf(stderr, "[FAIL] real_xgc: expected loops=2 removed=10, got loops=%d removed=%u\n",
                loops, removed);
        return 1;
    }
    char *verr = NULL;
    if (g_api.VerifyModule(mod, 2, &verr) != 0) {
        fprintf(stderr, "[FAIL] real_xgc: VerifyModule failed: %s\n", verr ? verr : "(null)");
        return 1;
    }
    if (verr) {
        g_api.DisposeMessage(verr);
    }

    /* Round-trip bitcode and compile with real GeForceAIRPlugin_real.dylib! */
    LLVMMemoryBufferRef out_mb = g_api.WriteBitcodeToMemoryBuffer(mod);
    assert(out_mb != NULL);
    const char *bc_out = g_api.GetBufferStart(out_mb);
    size_t bc_out_sz = g_api.GetBufferSize(out_mb);

    LLVMContextRef ctx2 = g_api.ContextCreate();
    LLVMMemoryBufferRef mb2 = g_api.CreateMemoryBufferWithMemoryRangeCopy(bc_out, bc_out_sz, "xgc2");
    LLVMModuleRef mod2 = NULL;
    char *err2 = NULL;
    assert(g_api.ParseBitcodeInContext(ctx2, mb2, &mod2, &err2) == 0 && mod2 != NULL);
    if (err2) {
        g_api.DisposeMessage(err2);
    }
    g_api.DisposeMemoryBuffer(mb2);
    g_api.DisposeMemoryBuffer(out_mb);
    g_api.DisposeModule(mod);
    g_api.ContextDispose(ctx);

    void *h_helper = dlopen(helper_path, RTLD_NOW | RTLD_LOCAL);
    void *h_plug = dlopen(plugin_path, RTLD_NOW | RTLD_LOCAL);
    assert(h_helper && h_plug);

    t_mtl_create fn_create = (t_mtl_create)dlsym(h_plug, "MTLCompilerCreate");
    t_mtl_set_helper fn_set_helper = (t_mtl_set_helper)dlsym(h_plug, "MTLCompilerSetHelper");
    t_mtl_delete fn_delete = (t_mtl_delete)dlsym(h_plug, "MTLCompilerDelete");
    t_mtl_build fn_build = (t_mtl_build)dlsym(h_plug, "MTLCompilerBuildRequestWithOptions");
    t_create_helper fn_mk_helper = (t_create_helper)dlsym(h_helper, "createCompilerHelper");
    assert(fn_create && fn_set_helper && fn_delete && fn_build && fn_mk_helper);

    uint32_t cfg[11];
    memset(cfg, 0, sizeof(cfg));
    cfg[0] = 0x21;
    cfg[1] = 0x300; /* SM 3.0 GK104 */
    void *compiler = fn_create(cfg, sizeof(cfg));
    void *helper = fn_mk_helper();
    assert(compiler && helper);
    fn_set_helper(compiler, helper);

    struct __attribute__((packed)) {
        uint64_t hdr;
        uint64_t next1;
        uint32_t tag1;
        uint32_t pad1;
        uint32_t func_type;
        uint32_t pad1b;
        uint64_t next2;
        uint32_t tag2;
        uint32_t pad2;
        uint32_t flags;
        uint32_t pad2b;
    } req;
    memset(&req, 0, sizeof(req));
    req.next1 = 24;
    req.tag1 = 1;
    req.func_type = 3; /* fragment */
    req.next2 = 0;
    req.tag2 = 2;
    req.flags = 0;

    void *o1 = NULL, *o2 = NULL, *o3 = NULL, *o4 = NULL, *o5 = NULL, *o6 = NULL;
    const char *oerr = NULL;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int brc = fn_build(compiler, &req, sizeof(req), 0, mod2, &o1, &o2, &o3, &o4, &o5, &o6, &oerr);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double dt = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) / 1e9;

    if (brc != 0 || !o1 || (size_t)o2 < 100000) {
        fprintf(stderr, "[FAIL] real_xgc_compile: rc=%d dt=%.2fs o1=%p sz=%zu err=%s\n",
                brc, dt, o1, (size_t)o2, oerr ? oerr : "(none)");
        return 1;
    }

    /* Verify Kepler SPH qword[1] == 0 (flat call-free shader, no ABI callstack). */
    const uint8_t *blob = (const uint8_t *)o1;
    size_t blob_sz = (size_t)o2;
    size_t pos = 8;
    int checked_sph = 0;
    while (pos + 16 <= blob_sz) {
        uint64_t nxt = 0;
        uint32_t tag = 0, sz = 0;
        memcpy(&nxt, blob + pos, 8);
        memcpy(&tag, blob + pos + 8, 4);
        memcpy(&sz, blob + pos + 12, 4);
        if (tag == 0x10005 && sz >= 16) {
            uint64_t sph0 = 0, sph1 = 0;
            memcpy(&sph0, blob + pos + 16, 8);
            memcpy(&sph1, blob + pos + 24, 8);
            assert((sph0 & 0xffffU) == 0xd462U);
            assert(sph1 == 0);
            checked_sph = 1;
        }
        if (nxt == 0) {
            break;
        }
        pos += (size_t)nxt;
    }
    assert(checked_sph == 1);

    printf("[PASS] real_xgc_kepler_compile (loops=%d, calls_removed=%u, bc=%zu B, sass=%zu B, %.2fs, flat SPH)\n",
           loops, removed, bc_out_sz, blob_sz, dt);
    fn_delete(compiler);
    g_api.DisposeModule(mod2);
    g_api.ContextDispose(ctx2);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <PatcherSupportPkg-root> [xgc.bc helper.dylib plugin_real.dylib]\n", argv[0]);
        return 2;
    }
    char llvm_path[1024];
    snprintf(llvm_path, sizeof(llvm_path),
             "%s/Universal-Binaries/12.7.6/System/Library/PrivateFrameworks/GPUCompiler.framework/Versions/3802/Libraries/libLLVM.dylib",
             argv[1]);

    void *h_llvm = dlopen(llvm_path, RTLD_NOW | RTLD_GLOBAL);
    if (!h_llvm) {
        fprintf(stderr, "dlopen %s failed: %s\n", llvm_path, dlerror());
        return 1;
    }
    if (KeplerLoadLLVMAPI(h_llvm, &g_api) != 0) {
        fprintf(stderr, "KeplerLoadLLVMAPI failed\n");
        return 1;
    }
    g_parse_ir = (t_parse_ir)dlsym(h_llvm, "LLVMParseIRInContext");
    g_print_mod = (t_print_mod)dlsym(h_llvm, "LLVMPrintModuleToString");
    assert(g_parse_ir && g_print_mod);

    int fails = run_all_unit_tests();
    if (argc >= 5) {
        fails += run_real_xgc_test(argv[2], argv[3], argv[4]);
    }
    if (fails == 0) {
        printf("ALL TESTS PASSED\n");
    }
    return fails ? 1 : 0;
}
