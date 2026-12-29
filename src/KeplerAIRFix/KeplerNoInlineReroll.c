/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Daniel Cook (cook0001). All Rights Reserved.
 */

#include "KeplerNoInlineReroll.h"

#include <dlfcn.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

/* Verified against macOS 12.7.6 GPUCompiler 3802 libLLVM.dylib (LLVM 3.9 C API). */
enum {
    K_LLVM_VOID_TYPE_KIND = 0,
    K_LLVM_INTEGER_TYPE_KIND = 8,
    K_LLVM_POINTER_TYPE_KIND = 12,

    K_LLVM_OP_GEP = 29,
    K_LLVM_OP_TRUNC = 30,
    K_LLVM_OP_ZEXT = 31,
    K_LLVM_OP_SEXT = 32,
    K_LLVM_OP_BITCAST = 41,
    K_LLVM_OP_ICMP = 42,
    K_LLVM_OP_CALL = 45,
    K_LLVM_OP_SELECT = 46,
    K_LLVM_OP_EXTRACT_ELEMENT = 50,
    K_LLVM_OP_INSERT_ELEMENT = 51,
    K_LLVM_OP_SHUFFLE_VECTOR = 52,
    K_LLVM_OP_EXTRACT_VALUE = 53,
    K_LLVM_OP_INSERT_VALUE = 54,

    K_LLVM_INT_EQ = 32,
    K_LLVM_ATTR_FUNCTION_INDEX = 0xffffffffU,

    K_MIN_CALLEE_BBS = 16,
    K_MIN_CHAIN_LEN = 4,
    K_MAX_CHAIN_LEN = 32,
    K_MAX_PARAMS = 32,
};

typedef enum {
    PARAM_INVALID = 0,
    PARAM_CHAIN,
    PARAM_INVARIANT,
    PARAM_GEP_STRIDE,
    PARAM_SELECT,
} ParamKind;

typedef struct {
    ParamKind kind;
    LLVMValueRef gep_root;
    LLVMTypeRef gep_idx_ty;
    int64_t gep_base;
    int64_t gep_stride;
    int gep_all_inbounds;
} ParamPlan;

#define LOAD_SYM(field, sym)                                     \
    do {                                                         \
        *(void **)(&api->field) = dlsym(llvm_handle, #sym);      \
        if (!api->field) {                                       \
            memset(api, 0, sizeof(*api));                        \
            return -1;                                           \
        }                                                        \
    } while (0)

int KeplerLoadLLVMAPI(void *llvm_handle, KeplerLLVMAPI *api) {
    if (!llvm_handle || !api) {
        return -1;
    }
    memset(api, 0, sizeof(*api));

    LOAD_SYM(ContextCreate, LLVMContextCreate);
    LOAD_SYM(ContextDispose, LLVMContextDispose);
    LOAD_SYM(CreateMemoryBufferWithMemoryRangeCopy, LLVMCreateMemoryBufferWithMemoryRangeCopy);
    LOAD_SYM(DisposeMemoryBuffer, LLVMDisposeMemoryBuffer);
    LOAD_SYM(GetBufferStart, LLVMGetBufferStart);
    LOAD_SYM(GetBufferSize, LLVMGetBufferSize);
    LOAD_SYM(ParseBitcodeInContext, LLVMParseBitcodeInContext);
    LOAD_SYM(WriteBitcodeToMemoryBuffer, LLVMWriteBitcodeToMemoryBuffer);
    LOAD_SYM(DisposeModule, LLVMDisposeModule);
    LOAD_SYM(DisposeMessage, LLVMDisposeMessage);
    LOAD_SYM(VerifyModule, LLVMVerifyModule);

    LOAD_SYM(GetEnumAttributeKindForName, LLVMGetEnumAttributeKindForName);
    LOAD_SYM(GetEnumAttributeAtIndex, LLVMGetEnumAttributeAtIndex);
    LOAD_SYM(GetCallSiteEnumAttribute, LLVMGetCallSiteEnumAttribute);

    LOAD_SYM(GetFirstFunction, LLVMGetFirstFunction);
    LOAD_SYM(GetNextFunction, LLVMGetNextFunction);
    LOAD_SYM(GetValueName, LLVMGetValueName);
    LOAD_SYM(CountParams, LLVMCountParams);
    LOAD_SYM(CountBasicBlocks, LLVMCountBasicBlocks);

    LOAD_SYM(GetFirstBasicBlock, LLVMGetFirstBasicBlock);
    LOAD_SYM(GetNextBasicBlock, LLVMGetNextBasicBlock);
    LOAD_SYM(AppendBasicBlockInContext, LLVMAppendBasicBlockInContext);
    LOAD_SYM(MoveBasicBlockAfter, LLVMMoveBasicBlockAfter);
    LOAD_SYM(GetBasicBlockTerminator, LLVMGetBasicBlockTerminator);
    LOAD_SYM(GetNumSuccessors, LLVMGetNumSuccessors);
    LOAD_SYM(GetSuccessor, LLVMGetSuccessor);

    LOAD_SYM(GetFirstInstruction, LLVMGetFirstInstruction);
    LOAD_SYM(GetNextInstruction, LLVMGetNextInstruction);
    LOAD_SYM(GetInstructionParent, LLVMGetInstructionParent);
    LOAD_SYM(GetInstructionOpcode, LLVMGetInstructionOpcode);
    LOAD_SYM(InstructionRemoveFromParent, LLVMInstructionRemoveFromParent);
    LOAD_SYM(InstructionEraseFromParent, LLVMInstructionEraseFromParent);
    LOAD_SYM(InstructionClone, LLVMInstructionClone);

    LOAD_SYM(IsACallInst, LLVMIsACallInst);
    LOAD_SYM(IsAFunction, LLVMIsAFunction);
    LOAD_SYM(IsAGetElementPtrInst, LLVMIsAGetElementPtrInst);
    LOAD_SYM(IsAConstantInt, LLVMIsAConstantInt);
    LOAD_SYM(IsAPHINode, LLVMIsAPHINode);
    LOAD_SYM(IsInBounds, LLVMIsInBounds);

    LOAD_SYM(GetCalledValue, LLVMGetCalledValue);
    LOAD_SYM(GetNumArgOperands, LLVMGetNumArgOperands);
    LOAD_SYM(GetInstructionCallConv, LLVMGetInstructionCallConv);
    LOAD_SYM(IsTailCall, LLVMIsTailCall);

    LOAD_SYM(GetNumOperands, LLVMGetNumOperands);
    LOAD_SYM(GetOperand, LLVMGetOperand);
    LOAD_SYM(SetOperand, LLVMSetOperand);

    LOAD_SYM(GetFirstUse, LLVMGetFirstUse);
    LOAD_SYM(GetNextUse, LLVMGetNextUse);
    LOAD_SYM(GetUser, LLVMGetUser);
    LOAD_SYM(ReplaceAllUsesWith, LLVMReplaceAllUsesWith);

    LOAD_SYM(TypeOf, LLVMTypeOf);
    LOAD_SYM(GetTypeKind, LLVMGetTypeKind);
    LOAD_SYM(GetElementType, LLVMGetElementType);
    LOAD_SYM(GetReturnType, LLVMGetReturnType);
    LOAD_SYM(Int32TypeInContext, LLVMInt32TypeInContext);
    LOAD_SYM(Int64TypeInContext, LLVMInt64TypeInContext);
    LOAD_SYM(ConstInt, LLVMConstInt);
    LOAD_SYM(ConstIntGetSExtValue, LLVMConstIntGetSExtValue);

    LOAD_SYM(CountIncoming, LLVMCountIncoming);
    LOAD_SYM(GetIncomingValue, LLVMGetIncomingValue);
    LOAD_SYM(GetIncomingBlock, LLVMGetIncomingBlock);
    LOAD_SYM(AddIncoming, LLVMAddIncoming);

    LOAD_SYM(CreateBuilderInContext, LLVMCreateBuilderInContext);
    LOAD_SYM(DisposeBuilder, LLVMDisposeBuilder);
    LOAD_SYM(PositionBuilderBefore, LLVMPositionBuilderBefore);
    LOAD_SYM(PositionBuilderAtEnd, LLVMPositionBuilderAtEnd);
    LOAD_SYM(InsertIntoBuilder, LLVMInsertIntoBuilder);

    LOAD_SYM(BuildBr, LLVMBuildBr);
    LOAD_SYM(BuildCondBr, LLVMBuildCondBr);
    LOAD_SYM(BuildPhi, LLVMBuildPhi);
    LOAD_SYM(BuildAdd, LLVMBuildAdd);
    LOAD_SYM(BuildMul, LLVMBuildMul);
    LOAD_SYM(BuildZExt, LLVMBuildZExt);
    LOAD_SYM(BuildICmp, LLVMBuildICmp);
    LOAD_SYM(BuildSelect, LLVMBuildSelect);
    LOAD_SYM(BuildGEP, LLVMBuildGEP);
    LOAD_SYM(BuildInBoundsGEP, LLVMBuildInBoundsGEP);

    return 0;
}

#undef LOAD_SYM

static int is_pure_interleaved_opcode(int op) {
    switch (op) {
    case K_LLVM_OP_GEP:
    case K_LLVM_OP_TRUNC:
    case K_LLVM_OP_ZEXT:
    case K_LLVM_OP_SEXT:
    case K_LLVM_OP_BITCAST:
    case K_LLVM_OP_ICMP:
    case K_LLVM_OP_SELECT:
    case K_LLVM_OP_EXTRACT_ELEMENT:
    case K_LLVM_OP_INSERT_ELEMENT:
    case K_LLVM_OP_SHUFFLE_VECTOR:
    case K_LLVM_OP_EXTRACT_VALUE:
    case K_LLVM_OP_INSERT_VALUE:
        return 1;
    default:
        return 0;
    }
}

static unsigned count_effective_bbs_rec(
    const KeplerLLVMAPI *api,
    LLVMValueRef fn,
    unsigned depth,
    LLVMValueRef *visited,
    unsigned *nvisited) {
    if (!fn || !api->IsAFunction(fn) || !api->GetFirstBasicBlock(fn)) {
        return 0;
    }
    for (unsigned i = 0; i < *nvisited; i++) {
        if (visited[i] == fn) {
            return 0;
        }
    }
    if (*nvisited >= 16) {
        return 0;
    }
    visited[(*nvisited)++] = fn;

    unsigned total = api->CountBasicBlocks(fn);
    if (total >= K_MIN_CALLEE_BBS || depth == 0) {
        return total;
    }

    for (LLVMBasicBlockRef bb = api->GetFirstBasicBlock(fn); bb; bb = api->GetNextBasicBlock(bb)) {
        for (LLVMValueRef inst = api->GetFirstInstruction(bb); inst; inst = api->GetNextInstruction(inst)) {
            if (!api->IsACallInst(inst)) {
                continue;
            }
            LLVMValueRef sub = api->GetCalledValue(inst);
            if (sub && api->IsAFunction(sub) && api->GetFirstBasicBlock(sub)) {
                total += count_effective_bbs_rec(api, sub, depth - 1, visited, nvisited);
                if (total >= K_MIN_CALLEE_BBS) {
                    return total;
                }
            }
        }
    }
    return total;
}

static int is_reroll_callee(
    const KeplerLLVMAPI *api,
    LLVMValueRef fn,
    unsigned noinline_kind) {
    if (!fn || !api->IsAFunction(fn) || !api->GetFirstBasicBlock(fn)) {
        return 0;
    }
    unsigned nparams = api->CountParams(fn);
    if (nparams < 2 || nparams > K_MAX_PARAMS) {
        return 0;
    }

    int flagged = 0;
    if (noinline_kind != 0 &&
        api->GetEnumAttributeAtIndex(fn, K_LLVM_ATTR_FUNCTION_INDEX, noinline_kind) != NULL) {
        flagged = 1;
    } else {
        const char *name = api->GetValueName(fn);
        if (name && strstr(name, "apply_color_opcode_noinline") != NULL) {
            flagged = 1;
        }
    }
    if (!flagged) {
        return 0;
    }

    LLVMTypeRef fn_ptr_ty = api->TypeOf(fn);
    LLVMTypeRef fn_ty = api->GetElementType(fn_ptr_ty);
    LLVMTypeRef ret_ty = api->GetReturnType(fn_ty);
    int ret_kind = api->GetTypeKind(ret_ty);
    if (ret_kind == K_LLVM_VOID_TYPE_KIND || ret_kind == K_LLVM_POINTER_TYPE_KIND) {
        return 0;
    }

    /* Count effective BBs up to 2 call hops so thin noinline trampolines (such as
     * unspecialized QuartzCore fixed_frag_* wrappers calling apply_color_opcode)
     * are recognized before forced inlining expands them. */
    LLVMValueRef visited[16];
    unsigned nvisited = 0;
    if (count_effective_bbs_rec(api, fn, 2, visited, &nvisited) < K_MIN_CALLEE_BBS) {
        return 0;
    }
    return 1;
}

static int uses_any_call(
    const KeplerLLVMAPI *api,
    LLVMValueRef inst,
    LLVMValueRef *calls,
    unsigned ncalls) {
    int nops = api->GetNumOperands(inst);
    for (int o = 0; o < nops; o++) {
        LLVMValueRef op = api->GetOperand(inst, (unsigned)o);
        for (unsigned k = 0; k < ncalls; k++) {
            if (op == calls[k]) {
                return 1;
            }
        }
    }
    return 0;
}

static int has_single_use_by(
    const KeplerLLVMAPI *api,
    LLVMValueRef val,
    LLVMValueRef expected_user) {
    LLVMUseRef u = api->GetFirstUse(val);
    if (!u) {
        return 0;
    }
    if (api->GetUser(u) != expected_user) {
        return 0;
    }
    if (api->GetNextUse(u) != NULL) {
        return 0;
    }
    return 1;
}

static int decompose_single_index_gep(
    const KeplerLLVMAPI *api,
    LLVMValueRef val,
    LLVMValueRef *out_root,
    int64_t *out_idx,
    LLVMTypeRef *out_idx_ty,
    int *out_was_gep) {
    LLVMTypeRef val_ty = api->TypeOf(val);
    if (api->GetTypeKind(val_ty) != K_LLVM_POINTER_TYPE_KIND) {
        return 0;
    }
    if (api->IsAGetElementPtrInst(val) && api->GetNumOperands(val) == 2) {
        LLVMValueRef base = api->GetOperand(val, 0);
        LLVMValueRef idx = api->GetOperand(val, 1);
        if (base != val && api->TypeOf(base) == val_ty && api->IsAConstantInt(idx)) {
            LLVMTypeRef idx_ty = api->TypeOf(idx);
            if (api->GetTypeKind(idx_ty) == K_LLVM_INTEGER_TYPE_KIND) {
                *out_root = base;
                *out_idx = (int64_t)api->ConstIntGetSExtValue(idx);
                *out_idx_ty = idx_ty;
                *out_was_gep = 1;
                return 1;
            }
        }
    }
    *out_root = val;
    *out_idx = 0;
    *out_idx_ty = NULL;
    *out_was_gep = 0;
    return 1;
}

static int classify_params(
    const KeplerLLVMAPI *api,
    LLVMContextRef ctx,
    LLVMValueRef *calls,
    unsigned ncalls,
    unsigned nargs,
    unsigned chain_param,
    unsigned align_kind,
    unsigned deref_kind,
    unsigned nonnull_kind,
    ParamPlan *plans) {
    LLVMTypeRef ret_ty = api->TypeOf(calls[0]);
    LLVMTypeRef i32_ty = api->Int32TypeInContext(ctx);
    LLVMTypeRef i64_ty = api->Int64TypeInContext(ctx);
    for (unsigned p = 0; p < nargs; p++) {
        memset(&plans[p], 0, sizeof(plans[p]));
        LLVMValueRef arg0 = api->GetOperand(calls[0], p);
        LLVMTypeRef ty0 = api->TypeOf(arg0);

        if (p == chain_param) {
            if (ty0 != ret_ty) {
                return 0;
            }
            for (unsigned k = 1; k < ncalls; k++) {
                if (api->GetOperand(calls[k], p) != calls[k - 1]) {
                    return 0;
                }
            }
            plans[p].kind = PARAM_CHAIN;
            continue;
        }

        int all_same = 1;
        for (unsigned k = 1; k < ncalls; k++) {
            if (api->GetOperand(calls[k], p) != arg0) {
                all_same = 0;
                break;
            }
        }
        if (all_same) {
            plans[p].kind = PARAM_INVARIANT;
            continue;
        }

        if (api->GetTypeKind(ty0) == K_LLVM_POINTER_TYPE_KIND) {
            /* Do not widen call-site pointer attributes cloned from calls[0] onto
             * subsequent iterations if align/dereferenceable/nonnull differ. */
            unsigned attr_idx = p + 1;
            LLVMAttributeRef a0 = align_kind ? api->GetCallSiteEnumAttribute(calls[0], attr_idx, align_kind) : NULL;
            LLVMAttributeRef d0 = deref_kind ? api->GetCallSiteEnumAttribute(calls[0], attr_idx, deref_kind) : NULL;
            LLVMAttributeRef n0 = nonnull_kind ? api->GetCallSiteEnumAttribute(calls[0], attr_idx, nonnull_kind) : NULL;
            for (unsigned k = 1; k < ncalls; k++) {
                if ((align_kind && api->GetCallSiteEnumAttribute(calls[k], attr_idx, align_kind) != a0) ||
                    (deref_kind && api->GetCallSiteEnumAttribute(calls[k], attr_idx, deref_kind) != d0) ||
                    (nonnull_kind && api->GetCallSiteEnumAttribute(calls[k], attr_idx, nonnull_kind) != n0)) {
                    return 0;
                }
            }

            LLVMValueRef root0 = NULL;
            LLVMTypeRef idx_ty = NULL;
            int64_t idxs[K_MAX_CHAIN_LEN];
            int any_gep = 0;
            int all_inbounds = 1;
            int ok = 1;

            for (unsigned k = 0; k < ncalls; k++) {
                LLVMValueRef argk = api->GetOperand(calls[k], p);
                LLVMValueRef rk = NULL;
                LLVMTypeRef tk = NULL;
                int was_gep = 0;
                if (!decompose_single_index_gep(
                        api, argk, &rk, &idxs[k], &tk, &was_gep)) {
                    ok = 0;
                    break;
                }
                if (k == 0) {
                    root0 = rk;
                } else if (rk != root0) {
                    ok = 0;
                    break;
                }
                if (was_gep) {
                    any_gep = 1;
                    if (!api->IsInBounds(argk)) {
                        all_inbounds = 0;
                    }
                    if (!idx_ty) {
                        idx_ty = tk;
                    } else if (tk != idx_ty) {
                        ok = 0;
                        break;
                    }
                }
            }
            if (!ok || !any_gep || !idx_ty) {
                return 0;
            }
            if (idx_ty != i32_ty && idx_ty != i64_ty) {
                return 0;
            }
            int64_t stride = 0;
            if (__builtin_sub_overflow(idxs[1], idxs[0], &stride) || stride == 0) {
                return 0;
            }
            for (unsigned k = 2; k < ncalls; k++) {
                int64_t diff = 0;
                if (__builtin_sub_overflow(idxs[k], idxs[k - 1], &diff) || diff != stride) {
                    return 0;
                }
            }
            /* Guard idx_base + (ncalls - 1) * stride against 64-bit wraparound. */
            int64_t span = 0;
            int64_t end_idx = 0;
            if (__builtin_mul_overflow((int64_t)(ncalls - 1), stride, &span) ||
                __builtin_add_overflow(idxs[0], span, &end_idx)) {
                return 0;
            }
            if (idx_ty == i32_ty &&
                (idxs[0] < INT32_MIN || idxs[0] > INT32_MAX ||
                 stride < INT32_MIN || stride > INT32_MAX ||
                 end_idx < INT32_MIN || end_idx > INT32_MAX)) {
                return 0;
            }
            plans[p].kind = PARAM_GEP_STRIDE;
            plans[p].gep_root = root0;
            plans[p].gep_idx_ty = idx_ty;
            plans[p].gep_base = idxs[0];
            plans[p].gep_stride = stride;
            plans[p].gep_all_inbounds = all_inbounds;
            continue;
        }

        /* Non-pointer varying scalar/vector value: select over iteration index. */
        for (unsigned k = 1; k < ncalls; k++) {
            if (api->TypeOf(api->GetOperand(calls[k], p)) != ty0) {
                return 0;
            }
        }
        plans[p].kind = PARAM_SELECT;
    }
    return 1;
}

static int rewrite_phis_for_edge(
    const KeplerLLVMAPI *api,
    LLVMBuilderRef builder,
    LLVMBasicBlockRef succ,
    LLVMBasicBlockRef old_pred,
    LLVMBasicBlockRef new_pred) {
    /* Collect matching PHIs first so replacement/erasure never invalidates iteration. */
    size_t cap = 16;
    size_t count = 0;
    LLVMValueRef *phis = (LLVMValueRef *)malloc(cap * sizeof(LLVMValueRef));
    if (!phis) {
        return -1;
    }

    for (LLVMValueRef inst = api->GetFirstInstruction(succ);
         inst && api->IsAPHINode(inst);
         inst = api->GetNextInstruction(inst)) {
        unsigned nin = api->CountIncoming(inst);
        int matches = 0;
        for (unsigned i = 0; i < nin; i++) {
            if (api->GetIncomingBlock(inst, i) == old_pred) {
                matches = 1;
                break;
            }
        }
        if (!matches) {
            continue;
        }
        if (count == cap) {
            cap *= 2;
            LLVMValueRef *grown = (LLVMValueRef *)realloc(phis, cap * sizeof(LLVMValueRef));
            if (!grown) {
                free(phis);
                return -1;
            }
            phis = grown;
        }
        phis[count++] = inst;
    }

    for (size_t idx = 0; idx < count; idx++) {
        LLVMValueRef old_phi = phis[idx];
        unsigned nin = api->CountIncoming(old_phi);
        api->PositionBuilderBefore(builder, old_phi);
        LLVMValueRef new_phi = api->BuildPhi(builder, api->TypeOf(old_phi), "");
        for (unsigned i = 0; i < nin; i++) {
            LLVMValueRef val = api->GetIncomingValue(old_phi, i);
            LLVMBasicBlockRef blk = api->GetIncomingBlock(old_phi, i);
            if (blk == old_pred) {
                blk = new_pred;
            }
            api->AddIncoming(new_phi, &val, &blk, 1);
        }
        api->ReplaceAllUsesWith(old_phi, new_phi);
        api->InstructionEraseFromParent(old_phi);
    }

    free(phis);
    return 0;
}

static LLVMBasicBlockRef reroll_chain_in_block(
    const KeplerLLVMAPI *api,
    LLVMContextRef ctx,
    LLVMBuilderRef builder,
    LLVMValueRef caller_fn,
    LLVMBasicBlockRef orig_bb,
    LLVMValueRef *calls,
    unsigned ncalls,
    unsigned nargs,
    unsigned chain_param,
    const ParamPlan *plans) {
    LLVMBasicBlockRef hdr_bb = api->AppendBasicBlockInContext(ctx, caller_fn, "kepler.reroll.hdr");
    LLVMBasicBlockRef exit_bb = api->AppendBasicBlockInContext(ctx, caller_fn, "kepler.reroll.exit");
    api->MoveBasicBlockAfter(hdr_bb, orig_bb);
    api->MoveBasicBlockAfter(exit_bb, hdr_bb);

    /* Move all instructions strictly after calls[ncalls - 1] into exit_bb. */
    api->PositionBuilderAtEnd(builder, exit_bb);
    LLVMValueRef tail = api->GetNextInstruction(calls[ncalls - 1]);
    while (tail != NULL) {
        LLVMValueRef next_tail = api->GetNextInstruction(tail);
        api->InstructionRemoveFromParent(tail);
        api->InsertIntoBuilder(builder, tail);
        tail = next_tail;
    }

    /* Update successor PHIs that previously received control from orig_bb. */
    LLVMValueRef term = api->GetBasicBlockTerminator(exit_bb);
    unsigned nsucc = term ? api->GetNumSuccessors(term) : 0;
    for (unsigned s = 0; s < nsucc; s++) {
        LLVMBasicBlockRef succ = api->GetSuccessor(term, s);
        int dup = 0;
        for (unsigned prev = 0; prev < s; prev++) {
            if (api->GetSuccessor(term, prev) == succ) {
                dup = 1;
                break;
            }
        }
        if (!dup) {
            if (rewrite_phis_for_edge(api, builder, succ, orig_bb, exit_bb) != 0) {
                return NULL;
            }
        }
    }

    /* Terminate orig_bb with a branch into the loop header. All pure interleaved
     * instructions (such as extractelement for opcodes 1..N-1) remain in orig_bb
     * before this branch and therefore strictly dominate hdr_bb. */
    api->PositionBuilderAtEnd(builder, orig_bb);
    api->BuildBr(builder, hdr_bb);

    /* Build loop header with induction variable i in [0, ncalls) and carried chain value. */
    LLVMTypeRef i32_ty = api->Int32TypeInContext(ctx);
    LLVMTypeRef ret_ty = api->TypeOf(calls[0]);
    LLVMValueRef zero_i32 = api->ConstInt(i32_ty, 0, 0);
    LLVMValueRef one_i32 = api->ConstInt(i32_ty, 1, 0);
    LLVMValueRef limit_i32 = api->ConstInt(i32_ty, ncalls, 0);
    LLVMValueRef init_chain = api->GetOperand(calls[0], chain_param);

    api->PositionBuilderAtEnd(builder, hdr_bb);
    LLVMValueRef i_phi = api->BuildPhi(builder, i32_ty, "kepler.reroll.i");
    LLVMValueRef c_phi = api->BuildPhi(builder, ret_ty, "kepler.reroll.c");
    api->AddIncoming(i_phi, &zero_i32, &orig_bb, 1);
    api->AddIncoming(c_phi, &init_chain, &orig_bb, 1);

    /* Clone calls[0] to preserve fast-math flags, calling convention, tail flag,
     * metadata, and call-site attributes verbatim, then replace varying operands. */
    LLVMValueRef new_call = api->InstructionClone(calls[0]);

    /* Track dead GEPs in orig_bb to clean up after erasing the old calls. */
    LLVMValueRef old_geps[K_MAX_PARAMS * K_MAX_CHAIN_LEN];
    unsigned n_old_geps = 0;

    for (unsigned p = 0; p < nargs; p++) {
        switch (plans[p].kind) {
        case PARAM_CHAIN:
            api->SetOperand(new_call, p, c_phi);
            break;
        case PARAM_INVARIANT:
            break;
        case PARAM_GEP_STRIDE: {
            /* Re-derive gep_root from calls[0] after rewrite_phis_for_edge so a
             * self-loop PHI replaced in orig_bb never leaves a stale pointer. */
            LLVMValueRef live_root = plans[p].gep_root;
            int64_t unused_idx = 0;
            LLVMTypeRef unused_ty = NULL;
            int unused_was_gep = 0;
            decompose_single_index_gep(
                api, api->GetOperand(calls[0], p),
                &live_root, &unused_idx, &unused_ty, &unused_was_gep);

            for (unsigned k = 0; k < ncalls; k++) {
                LLVMValueRef g = api->GetOperand(calls[k], p);
                if (api->IsAGetElementPtrInst(g) &&
                    api->GetInstructionParent(g) == orig_bb &&
                    n_old_geps < (K_MAX_PARAMS * K_MAX_CHAIN_LEN)) {
                    int seen = 0;
                    for (unsigned d = 0; d < n_old_geps; d++) {
                        if (old_geps[d] == g) {
                            seen = 1;
                            break;
                        }
                    }
                    if (!seen) {
                        old_geps[n_old_geps++] = g;
                    }
                }
            }
            LLVMTypeRef idx_ty = plans[p].gep_idx_ty;
            LLVMValueRef idx_i = (idx_ty == i32_ty)
                ? i_phi
                : api->BuildZExt(builder, i_phi, idx_ty, "kepler.reroll.idx");
            LLVMValueRef stride_c = api->ConstInt(idx_ty, (unsigned long long)plans[p].gep_stride, 1);
            LLVMValueRef scaled = api->BuildMul(builder, idx_i, stride_c, "kepler.reroll.off");
            LLVMValueRef final_idx = scaled;
            if (plans[p].gep_base != 0) {
                LLVMValueRef base_c = api->ConstInt(idx_ty, (unsigned long long)plans[p].gep_base, 1);
                final_idx = api->BuildAdd(builder, base_c, scaled, "kepler.reroll.pos");
            }
            LLVMValueRef gep = plans[p].gep_all_inbounds
                ? api->BuildInBoundsGEP(builder, live_root, &final_idx, 1, "kepler.reroll.ptr")
                : api->BuildGEP(builder, live_root, &final_idx, 1, "kepler.reroll.ptr");
            api->SetOperand(new_call, p, gep);
            break;
        }
        case PARAM_SELECT: {
            LLVMValueRef sel = api->GetOperand(calls[0], p);
            for (unsigned k = 1; k < ncalls; k++) {
                LLVMValueRef kc = api->ConstInt(i32_ty, k, 0);
                LLVMValueRef eq = api->BuildICmp(builder, K_LLVM_INT_EQ, i_phi, kc, "");
                sel = api->BuildSelect(builder, eq, api->GetOperand(calls[k], p), sel, "");
            }
            api->SetOperand(new_call, p, sel);
            break;
        }
        default:
            break;
        }
    }

    api->InsertIntoBuilder(builder, new_call);
    LLVMValueRef i_next = api->BuildAdd(builder, i_phi, one_i32, "kepler.reroll.next");
    LLVMValueRef done = api->BuildICmp(builder, K_LLVM_INT_EQ, i_next, limit_i32, "kepler.reroll.done");
    api->BuildCondBr(builder, done, exit_bb, hdr_bb);

    api->AddIncoming(i_phi, &i_next, &hdr_bb, 1);
    api->AddIncoming(c_phi, &new_call, &hdr_bb, 1);

    /* Replace final call result and erase the unrolled calls in reverse order. */
    api->ReplaceAllUsesWith(calls[ncalls - 1], new_call);
    for (unsigned k = ncalls; k > 0; k--) {
        api->InstructionEraseFromParent(calls[k - 1]);
    }
    for (unsigned g = 0; g < n_old_geps; g++) {
        if (api->GetFirstUse(old_geps[g]) == NULL) {
            api->InstructionEraseFromParent(old_geps[g]);
        }
    }

    return exit_bb;
}

static int find_chain_from_call(
    const KeplerLLVMAPI *api,
    LLVMValueRef first_call,
    LLVMValueRef callee,
    LLVMValueRef *calls,
    unsigned *out_ncalls,
    unsigned *out_nargs,
    unsigned *out_chain_param) {
    unsigned nargs = api->CountParams(callee);
    if (api->GetNumArgOperands(first_call) != nargs) {
        return 0;
    }

    unsigned cc0 = api->GetInstructionCallConv(first_call);
    LLVMBool tail0 = api->IsTailCall(first_call);
    LLVMValueRef term = api->GetBasicBlockTerminator(api->GetInstructionParent(first_call));

    calls[0] = first_call;
    unsigned ncalls = 1;
    int chain_param = -1;

    LLVMValueRef cur = api->GetNextInstruction(first_call);
    while (cur && cur != term && ncalls < K_MAX_CHAIN_LEN) {
        if (api->IsACallInst(cur)) {
            if (api->GetCalledValue(cur) != callee ||
                api->GetNumArgOperands(cur) != nargs ||
                api->GetInstructionCallConv(cur) != cc0 ||
                api->IsTailCall(cur) != tail0) {
                break;
            }
            if (!has_single_use_by(api, calls[ncalls - 1], cur)) {
                break;
            }

            /* Ensure calls[ncalls - 1] appears in exactly one arg position (the chain param)
             * and no earlier calls[0..ncalls - 2] appear anywhere in cur. */
            int matched_param = -1;
            int valid_chain_step = 1;
            for (unsigned p = 0; p < nargs; p++) {
                LLVMValueRef op = api->GetOperand(cur, p);
                if (op == calls[ncalls - 1]) {
                    if (matched_param >= 0) {
                        valid_chain_step = 0;
                        break;
                    }
                    matched_param = (int)p;
                } else {
                    for (unsigned prev = 0; prev + 1 < ncalls; prev++) {
                        if (op == calls[prev]) {
                            valid_chain_step = 0;
                            break;
                        }
                    }
                    if (!valid_chain_step) {
                        break;
                    }
                }
            }
            if (!valid_chain_step || matched_param < 0) {
                break;
            }
            if (chain_param < 0) {
                chain_param = matched_param;
            } else if (matched_param != chain_param) {
                break;
            }

            calls[ncalls++] = cur;
        } else {
            int op = api->GetInstructionOpcode(cur);
            if (!is_pure_interleaved_opcode(op) || uses_any_call(api, cur, calls, ncalls)) {
                break;
            }
        }
        cur = api->GetNextInstruction(cur);
    }

    if (ncalls < K_MIN_CHAIN_LEN || chain_param < 0) {
        return 0;
    }

    *out_ncalls = ncalls;
    *out_nargs = nargs;
    *out_chain_param = (unsigned)chain_param;
    return 1;
}

int Metal3802RerollNoInlineChains(
    const KeplerLLVMAPI *api,
    LLVMContextRef ctx,
    LLVMModuleRef mod,
    uint32_t *out_calls_removed) {
    if (out_calls_removed) {
        *out_calls_removed = 0;
    }
    if (!api || !ctx || !mod) {
        return -1;
    }

    unsigned noinline_kind = api->GetEnumAttributeKindForName("noinline", 8);
    unsigned align_kind = api->GetEnumAttributeKindForName("align", 5);
    unsigned deref_kind = api->GetEnumAttributeKindForName("dereferenceable", 15);
    unsigned nonnull_kind = api->GetEnumAttributeKindForName("nonnull", 7);

    /* Quick scan: skip module completely if no defined function qualifies as a target callee. */
    int has_any_callee = 0;
    for (LLVMValueRef fn = api->GetFirstFunction(mod); fn; fn = api->GetNextFunction(fn)) {
        if (is_reroll_callee(api, fn, noinline_kind)) {
            has_any_callee = 1;
            break;
        }
    }
    if (!has_any_callee) {
        return 0;
    }

    LLVMBuilderRef builder = api->CreateBuilderInContext(ctx);
    if (!builder) {
        return -1;
    }

    int loops_created = 0;
    uint32_t calls_removed = 0;

    for (LLVMValueRef fn = api->GetFirstFunction(mod); fn; fn = api->GetNextFunction(fn)) {
        if (!api->GetFirstBasicBlock(fn)) {
            continue;
        }

        LLVMBasicBlockRef bb = api->GetFirstBasicBlock(fn);
        while (bb) {
            LLVMBasicBlockRef next_bb = api->GetNextBasicBlock(bb);
            int split_happened = 0;

            for (LLVMValueRef inst = api->GetFirstInstruction(bb); inst; ) {
                LLVMValueRef next_inst = api->GetNextInstruction(inst);
                if (api->IsACallInst(inst)) {
                    LLVMValueRef callee = api->GetCalledValue(inst);
                    if (callee && callee != fn && api->IsAFunction(callee) &&
                        is_reroll_callee(api, callee, noinline_kind)) {
                        LLVMValueRef calls[K_MAX_CHAIN_LEN];
                        unsigned ncalls = 0;
                        unsigned nargs = 0;
                        unsigned chain_param = 0;
                        ParamPlan plans[K_MAX_PARAMS];

                        if (find_chain_from_call(api, inst, callee, calls, &ncalls, &nargs, &chain_param)) {
                            /* If two adjacent chains feed directly into each other with a stride jump,
                             * trim to the longest valid prefix (>= K_MIN_CHAIN_LEN); the remainder
                             * moves to exit_bb and is scanned on the next iteration. */
                            int classified = 0;
                            while (ncalls >= K_MIN_CHAIN_LEN) {
                                if (classify_params(api, ctx, calls, ncalls, nargs, chain_param,
                                                    align_kind, deref_kind, nonnull_kind, plans)) {
                                    classified = 1;
                                    break;
                                }
                                ncalls--;
                            }
                            if (classified) {
                                LLVMBasicBlockRef exit_bb = reroll_chain_in_block(
                                    api, ctx, builder, fn, bb, calls, ncalls, nargs, chain_param, plans);
                                if (!exit_bb) {
                                    api->DisposeBuilder(builder);
                                    return -1;
                                }
                                loops_created++;
                                calls_removed += (ncalls - 1);
                                /* Continue scanning exit_bb for any additional chains from the original block. */
                                bb = exit_bb;
                                split_happened = 1;
                                break;
                            }
                        }
                    }
                }
                inst = next_inst;
            }

            if (!split_happened) {
                bb = next_bb;
            }
        }
    }

    api->DisposeBuilder(builder);

    if (out_calls_removed) {
        *out_calls_removed = calls_removed;
    }
    return loops_created;
}
