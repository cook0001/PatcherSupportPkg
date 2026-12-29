/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Daniel Cook (cook0001). All Rights Reserved.
 */

#ifndef KEPLER_NOINLINE_REROLL_H
#define KEPLER_NOINLINE_REROLL_H

#include <stddef.h>
#include <stdint.h>

typedef struct LLVMOpaqueContext *LLVMContextRef;
typedef struct LLVMOpaqueModule *LLVMModuleRef;
typedef struct LLVMOpaqueType *LLVMTypeRef;
typedef struct LLVMOpaqueValue *LLVMValueRef;
typedef struct LLVMOpaqueBasicBlock *LLVMBasicBlockRef;
typedef struct LLVMOpaqueBuilder *LLVMBuilderRef;
typedef struct LLVMOpaqueMemoryBuffer *LLVMMemoryBufferRef;
typedef struct LLVMOpaqueUse *LLVMUseRef;
typedef struct LLVMOpaqueAttributeRef *LLVMAttributeRef;

typedef int LLVMBool;

typedef struct KeplerLLVMAPI {
    LLVMContextRef (*ContextCreate)(void);
    void (*ContextDispose)(LLVMContextRef);
    LLVMMemoryBufferRef (*CreateMemoryBufferWithMemoryRangeCopy)(const char *, size_t, const char *);
    void (*DisposeMemoryBuffer)(LLVMMemoryBufferRef);
    const char *(*GetBufferStart)(LLVMMemoryBufferRef);
    size_t (*GetBufferSize)(LLVMMemoryBufferRef);
    LLVMBool (*ParseBitcodeInContext)(LLVMContextRef, LLVMMemoryBufferRef, LLVMModuleRef *, char **);
    LLVMMemoryBufferRef (*WriteBitcodeToMemoryBuffer)(LLVMModuleRef);
    void (*DisposeModule)(LLVMModuleRef);
    void (*DisposeMessage)(char *);
    LLVMBool (*VerifyModule)(LLVMModuleRef, int, char **);

    unsigned (*GetEnumAttributeKindForName)(const char *, size_t);
    LLVMAttributeRef (*GetEnumAttributeAtIndex)(LLVMValueRef, unsigned, unsigned);
    LLVMAttributeRef (*GetCallSiteEnumAttribute)(LLVMValueRef, unsigned, unsigned);

    LLVMValueRef (*GetFirstFunction)(LLVMModuleRef);
    LLVMValueRef (*GetNextFunction)(LLVMValueRef);
    const char *(*GetValueName)(LLVMValueRef);
    unsigned (*CountParams)(LLVMValueRef);
    unsigned (*CountBasicBlocks)(LLVMValueRef);

    LLVMBasicBlockRef (*GetFirstBasicBlock)(LLVMValueRef);
    LLVMBasicBlockRef (*GetNextBasicBlock)(LLVMBasicBlockRef);
    LLVMBasicBlockRef (*AppendBasicBlockInContext)(LLVMContextRef, LLVMValueRef, const char *);
    void (*MoveBasicBlockAfter)(LLVMBasicBlockRef, LLVMBasicBlockRef);
    LLVMValueRef (*GetBasicBlockTerminator)(LLVMBasicBlockRef);
    unsigned (*GetNumSuccessors)(LLVMValueRef);
    LLVMBasicBlockRef (*GetSuccessor)(LLVMValueRef, unsigned);

    LLVMValueRef (*GetFirstInstruction)(LLVMBasicBlockRef);
    LLVMValueRef (*GetNextInstruction)(LLVMValueRef);
    LLVMBasicBlockRef (*GetInstructionParent)(LLVMValueRef);
    int (*GetInstructionOpcode)(LLVMValueRef);
    void (*InstructionRemoveFromParent)(LLVMValueRef);
    void (*InstructionEraseFromParent)(LLVMValueRef);
    LLVMValueRef (*InstructionClone)(LLVMValueRef);

    LLVMValueRef (*IsACallInst)(LLVMValueRef);
    LLVMValueRef (*IsAFunction)(LLVMValueRef);
    LLVMValueRef (*IsAGetElementPtrInst)(LLVMValueRef);
    LLVMValueRef (*IsAConstantInt)(LLVMValueRef);
    LLVMValueRef (*IsAPHINode)(LLVMValueRef);
    LLVMBool (*IsInBounds)(LLVMValueRef);

    LLVMValueRef (*GetCalledValue)(LLVMValueRef);
    unsigned (*GetNumArgOperands)(LLVMValueRef);
    unsigned (*GetInstructionCallConv)(LLVMValueRef);
    LLVMBool (*IsTailCall)(LLVMValueRef);

    int (*GetNumOperands)(LLVMValueRef);
    LLVMValueRef (*GetOperand)(LLVMValueRef, unsigned);
    void (*SetOperand)(LLVMValueRef, unsigned, LLVMValueRef);

    LLVMUseRef (*GetFirstUse)(LLVMValueRef);
    LLVMUseRef (*GetNextUse)(LLVMUseRef);
    LLVMValueRef (*GetUser)(LLVMUseRef);
    void (*ReplaceAllUsesWith)(LLVMValueRef, LLVMValueRef);

    LLVMTypeRef (*TypeOf)(LLVMValueRef);
    int (*GetTypeKind)(LLVMTypeRef);
    LLVMTypeRef (*GetElementType)(LLVMTypeRef);
    LLVMTypeRef (*GetReturnType)(LLVMTypeRef);
    LLVMTypeRef (*Int32TypeInContext)(LLVMContextRef);
    LLVMTypeRef (*Int64TypeInContext)(LLVMContextRef);
    LLVMValueRef (*ConstInt)(LLVMTypeRef, unsigned long long, LLVMBool);
    long long (*ConstIntGetSExtValue)(LLVMValueRef);

    unsigned (*CountIncoming)(LLVMValueRef);
    LLVMValueRef (*GetIncomingValue)(LLVMValueRef, unsigned);
    LLVMBasicBlockRef (*GetIncomingBlock)(LLVMValueRef, unsigned);
    void (*AddIncoming)(LLVMValueRef, LLVMValueRef *, LLVMBasicBlockRef *, unsigned);

    LLVMBuilderRef (*CreateBuilderInContext)(LLVMContextRef);
    void (*DisposeBuilder)(LLVMBuilderRef);
    void (*PositionBuilderBefore)(LLVMBuilderRef, LLVMValueRef);
    void (*PositionBuilderAtEnd)(LLVMBuilderRef, LLVMBasicBlockRef);
    void (*InsertIntoBuilder)(LLVMBuilderRef, LLVMValueRef);

    LLVMValueRef (*BuildBr)(LLVMBuilderRef, LLVMBasicBlockRef);
    LLVMValueRef (*BuildCondBr)(LLVMBuilderRef, LLVMValueRef, LLVMBasicBlockRef, LLVMBasicBlockRef);
    LLVMValueRef (*BuildPhi)(LLVMBuilderRef, LLVMTypeRef, const char *);
    LLVMValueRef (*BuildAdd)(LLVMBuilderRef, LLVMValueRef, LLVMValueRef, const char *);
    LLVMValueRef (*BuildMul)(LLVMBuilderRef, LLVMValueRef, LLVMValueRef, const char *);
    LLVMValueRef (*BuildZExt)(LLVMBuilderRef, LLVMValueRef, LLVMTypeRef, const char *);
    LLVMValueRef (*BuildICmp)(LLVMBuilderRef, int, LLVMValueRef, LLVMValueRef, const char *);
    LLVMValueRef (*BuildSelect)(LLVMBuilderRef, LLVMValueRef, LLVMValueRef, LLVMValueRef, const char *);
    LLVMValueRef (*BuildGEP)(LLVMBuilderRef, LLVMValueRef, LLVMValueRef *, unsigned, const char *);
    LLVMValueRef (*BuildInBoundsGEP)(LLVMBuilderRef, LLVMValueRef, LLVMValueRef *, unsigned, const char *);
} KeplerLLVMAPI;

/* Populate api by resolving symbols from an already-opened 3802 libLLVM.dylib handle. */
int KeplerLoadLLVMAPI(void *llvm_handle, KeplerLLVMAPI *api);

/*
 * Re-roll chains of >= 4 consecutive calls to complex noinline helpers (such as
 * QuartzCore's UberShader::apply_color_opcode_noinline) into bounded loops so
 * GeForceAIRPlugin_real's forced-inlining pass only inlines one copy per chain.
 *
 * Returns the number of call chains converted to loops (0 if unchanged, <0 on error).
 * If out_calls_removed is non-NULL, stores total call sites eliminated.
 */
int Metal3802RerollNoInlineChains(
    const KeplerLLVMAPI *api,
    LLVMContextRef ctx,
    LLVMModuleRef mod,
    uint32_t *out_calls_removed);

#endif /* KEPLER_NOINLINE_REROLL_H */
