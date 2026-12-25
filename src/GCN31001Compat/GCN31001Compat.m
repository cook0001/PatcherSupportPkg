// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Daniel Cook (cook0001). All Rights Reserved.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dlfcn.h>
#import <mach-o/dyld.h>
#import <mach-o/loader.h>
#import <objc/message.h>
#import <objc/runtime.h>
#import <pthread.h>
#import <stdatomic.h>
#import <stdbool.h>
#import <stdint.h>
#import <string.h>

static const uint8_t kBronzeDriverUUID[16] = {
    0x2c, 0x80, 0x15, 0xb2, 0x28, 0x99, 0x51, 0x20,
    0x93, 0xfa, 0xd0, 0x71, 0x12, 0x14, 0x25, 0xf9,
};

static const NSInteger kTargetOSMajor = 26;

static const size_t kTahoeRenderPipelineTailSize = 0x308;
static const size_t kTahoeComputePipelineTailSize = 0xf0;
static const size_t kTahoeColorAttachmentTailSize = 0x8;
static const size_t kTahoeRenderPassTailSize = 0xd0;
static const size_t kTahoeTextureTailSize = 0xd8;

static const size_t kMontereyRenderPipelineSize = 0x190;
static const size_t kMontereyComputePipelineSize = 0xa8;
static const size_t kMontereyColorAttachmentSize = 0x8;
static const size_t kMontereyRenderPassSize = 0xc0;
static const size_t kMontereyTextureSize = 0xc0;

static const uint64_t kDefaultResolvedTextureUsage = 0x17ULL;

typedef struct {
    IMP origNewArchive;
    IMP origSupportsArchives;
} ArchiveContext;

static pthread_mutex_t gInstallLock = PTHREAD_MUTEX_INITIALIZER;
static bool gBronzeHooksInstalled = false;
static bool gArchiveHooksInstalled = false;
static bool gDyldCallbackRegistered = false;

static _Atomic uintptr_t gBronzeTextStart = 0;
static _Atomic uintptr_t gBronzeTextEnd = 0;

static SEL gNativePrivateSel = NULL;
static Class gRenderPipelineClass = Nil;
static Class gComputePipelineClass = Nil;
static Class gColorAttachmentClass = Nil;
static Class gRenderPassClass = Nil;
static Class gTextureClass = Nil;

static IMP gOrigTextureDescriptorPrivate = NULL;

static char gArchiveContextKey;
static char gArchitectureKey;
static char gDescriptorViewKey;
static char gTextureViewKey;

static bool matchMachHeader(const struct mach_header_64 *hdr, uintptr_t *textStartOut, uintptr_t *textEndOut) {
    if (!hdr || hdr->magic != MH_MAGIC_64 || hdr->cputype != CPU_TYPE_X86_64) {
        return false;
    }

    const uint8_t *base = (const uint8_t *)(hdr + 1);
    const uint8_t *end = base + hdr->sizeofcmds;
    const uint8_t *cursor = base;

    bool uuidMatched = false;
    uintptr_t textStart = 0;
    uintptr_t textEnd = 0;

    for (uint32_t i = 0; i < hdr->ncmds; i++) {
        if (cursor + sizeof(struct load_command) > end) {
            return false;
        }
        const struct load_command *lc = (const struct load_command *)cursor;
        if (lc->cmdsize < sizeof(struct load_command) || cursor + lc->cmdsize > end) {
            return false;
        }
        if (lc->cmd == LC_UUID && lc->cmdsize == sizeof(struct uuid_command)) {
            const struct uuid_command *uc = (const struct uuid_command *)lc;
            if (memcmp(uc->uuid, kBronzeDriverUUID, sizeof(kBronzeDriverUUID)) == 0) {
                uuidMatched = true;
            }
        } else if (lc->cmd == LC_SEGMENT_64 && lc->cmdsize >= sizeof(struct segment_command_64)) {
            const struct segment_command_64 *seg = (const struct segment_command_64 *)lc;
            if (strncmp(seg->segname, "__TEXT", 16) == 0 && seg->vmsize > 0) {
                textStart = (uintptr_t)hdr;
                textEnd = textStart + (uintptr_t)seg->vmsize;
            }
        }
        cursor += lc->cmdsize;
    }

    if (!uuidMatched || textStart == 0 || textEnd <= textStart) {
        return false;
    }
    if (textStartOut) {
        *textStartOut = textStart;
    }
    if (textEndOut) {
        *textEndOut = textEnd;
    }
    return true;
}

static bool hasExpectedPrivateTailSize(Class cls, size_t expectedSize) {
    if (!cls) {
        return false;
    }
    Ivar ivar = class_getInstanceVariable(cls, "_private");
    if (!ivar) {
        return false;
    }
    ptrdiff_t offset = ivar_getOffset(ivar);
    size_t instanceSize = class_getInstanceSize(cls);
    return offset >= 0 && instanceSize >= (size_t)offset && (instanceSize - (size_t)offset) == expectedSize;
}

static bool isMethodInherited(Class cls, SEL sel) {
    unsigned int count = 0;
    Method *methods = class_copyMethodList(cls, &count);
    bool inherited = true;
    for (unsigned int i = 0; i < count; i++) {
        if (method_getName(methods[i]) == sel) {
            inherited = false;
            break;
        }
    }
    free(methods);
    return inherited;
}

static ArchiveContext *findArchiveContext(id device) {
    for (Class cls = object_getClass(device); cls != Nil; cls = class_getSuperclass(cls)) {
        NSValue *boxed = objc_getAssociatedObject(cls, &gArchiveContextKey);
        if (boxed) {
            return (ArchiveContext *)[boxed pointerValue];
        }
    }
    return NULL;
}

static BOOL hasArchiveTarget(id device) {
    NSNumber *cached = objc_getAssociatedObject(device, &gArchitectureKey);
    if (cached) {
        return [cached boolValue];
    }

    BOOL supported = NO;
    SEL archSel = sel_registerName("architecture");
    if ([device respondsToSelector:archSel]) {
        id arch = ((id (*)(id, SEL))objc_msgSend)(device, archSel);
        if (arch && [arch respondsToSelector:@selector(name)]) {
            NSString *name = ((NSString *(*)(id, SEL))objc_msgSend)(arch, @selector(name));
            if (name && [name length] > 0 && [name caseInsensitiveCompare:@"unknown"] != NSOrderedSame) {
                supported = YES;
            }
        }
    }

    objc_setAssociatedObject(device, &gArchitectureKey, @(supported), OBJC_ASSOCIATION_RETAIN);
    return supported;
}

static BOOL bronzeSupportsBinaryArchives(id self, SEL _cmd) {
    ArchiveContext *ctx = findArchiveContext(self);
    if (!ctx || !hasArchiveTarget(self)) {
        return NO;
    }
    return ((BOOL (*)(id, SEL))ctx->origSupportsArchives)(self, _cmd);
}

static id bronzeNewBinaryArchive(id self, SEL _cmd, id descriptor, NSError *__autoreleasing *error) {
    ArchiveContext *ctx = findArchiveContext(self);
    if (ctx && hasArchiveTarget(self)) {
        return ((id (*)(id, SEL, id, NSError *__autoreleasing *))ctx->origNewArchive)(self, _cmd, descriptor, error);
    }

    if (error) {
        NSURL *url = descriptor ? ((NSURL *(*)(id, SEL))objc_msgSend)(descriptor, @selector(url)) : nil;
        NSInteger code = url ? 1 : 3;
        *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                     code:code
                                 userInfo:@{
                                     NSLocalizedDescriptionKey:
                                         @"The native Metal stack has no binary-archive target for this GPU. Compile the pipeline from AIR."
                                 }];
    }
    return nil;
}

static uint8_t *associatedViewBytes(id obj, const void *key, size_t length) {
    NSMutableData *data = objc_getAssociatedObject(obj, key);
    if (!data || [data length] != length) {
        data = [[NSMutableData alloc] initWithLength:length];
        objc_setAssociatedObject(obj, key, data, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
    return (uint8_t *)[data mutableBytes];
}

static const void *bronzeDescriptorPrivate(id self, SEL _cmd) {
    (void)_cmd;

    if (gColorAttachmentClass && [self isKindOfClass:gColorAttachmentClass]) {
        uint64_t blendEnabled = ((BOOL (*)(id, SEL))objc_msgSend)(self, @selector(isBlendingEnabled)) ? 1ULL : 0ULL;
        uint64_t rgbOp = ((NSUInteger (*)(id, SEL))objc_msgSend)(self, @selector(rgbBlendOperation)) & 0x7ULL;
        uint64_t alphaOp = ((NSUInteger (*)(id, SEL))objc_msgSend)(self, @selector(alphaBlendOperation)) & 0x7ULL;
        uint64_t srcRGB = ((NSUInteger (*)(id, SEL))objc_msgSend)(self, @selector(sourceRGBBlendFactor)) & 0x1fULL;
        uint64_t srcAlpha = ((NSUInteger (*)(id, SEL))objc_msgSend)(self, @selector(sourceAlphaBlendFactor)) & 0x1fULL;
        uint64_t dstRGB = ((NSUInteger (*)(id, SEL))objc_msgSend)(self, @selector(destinationRGBBlendFactor)) & 0x1fULL;
        uint64_t dstAlpha = ((NSUInteger (*)(id, SEL))objc_msgSend)(self, @selector(destinationAlphaBlendFactor)) & 0x1fULL;
        uint64_t writeMask = ((NSUInteger (*)(id, SEL))objc_msgSend)(self, @selector(writeMask)) & 0xfULL;
        uint64_t pixelFormat = ((NSUInteger (*)(id, SEL))objc_msgSend)(self, @selector(pixelFormat));

        uint64_t packed = blendEnabled
            | (rgbOp << 1)
            | (alphaOp << 4)
            | (srcRGB << 7)
            | (srcAlpha << 12)
            | (dstRGB << 17)
            | (dstAlpha << 22)
            | (writeMask << 27)
            | (pixelFormat << 36);

        @synchronized(self) {
            uint8_t *dst = associatedViewBytes(self, &gDescriptorViewKey, kMontereyColorAttachmentSize);
            memcpy(dst, &packed, sizeof(packed));
            return dst;
        }
    }

    const uint8_t *src = ((const uint8_t *(*)(id, SEL))objc_msgSend)(self, gNativePrivateSel);
    if (!src) {
        return NULL;
    }

    if (gRenderPipelineClass && [self isKindOfClass:gRenderPipelineClass]) {
        @synchronized(self) {
            uint8_t *dst = associatedViewBytes(self, &gDescriptorViewKey, kMontereyRenderPipelineSize);
            memcpy(dst + 0x00, src + 0x00, 0xa0);
            memcpy(dst + 0xa0, src + 0xb0, 0x68);

            // Tahoe uses 2-bit fields at +0xe0 for states Monterey packs as 1-bit flags at +0xd0.
            uint64_t flags = 0;
            memcpy(&flags, src + 0xe0, sizeof(flags));
            uint64_t translatedFlags = ((flags >> 4) << 2)
                | ((flags & 0xcULL) ? 2ULL : 0ULL)
                | ((flags & 0x3ULL) ? 1ULL : 0ULL);
            memcpy(dst + 0xd0, &translatedFlags, sizeof(translatedFlags));

            memcpy(dst + 0x108, src + 0x198, 0x18);
            memcpy(dst + 0x120, src + 0x1b8, 0x48);
            memcpy(dst + 0x168, src + 0x210, 0x10);
            memcpy(dst + 0x178, src + 0x230, 0x12);
            return dst;
        }
    }

    if (gComputePipelineClass && [self isKindOfClass:gComputePipelineClass]) {
        @synchronized(self) {
            uint8_t *dst = associatedViewBytes(self, &gDescriptorViewKey, kMontereyComputePipelineSize);
            memcpy(dst + 0x00, src + 0x00, 0x28);
            memcpy(dst + 0x28, src + 0x30, 0x21);
            memcpy(dst + 0x50, src + 0x68, 0x18);
            memcpy(dst + 0x68, src + 0x88, 0x18);
            memcpy(dst + 0x88, src + 0xa0, 0x20);
            return dst;
        }
    }

    if (gRenderPassClass && [self isKindOfClass:gRenderPassClass]) {
        @synchronized(self) {
            uint8_t *dst = associatedViewBytes(self, &gDescriptorViewKey, kMontereyRenderPassSize);
            // Tahoe inserts a 1-byte field at +0x29, shifting ditherEnabled (+0x2a) and openGLModeEnabled (+0x2b).
            memcpy(dst + 0x00, src + 0x00, 0x29);
            dst[0x29] = src[0x2a];
            dst[0x2a] = src[0x2b];
            dst[0x2b] = 0;
            memcpy(dst + 0x30, src + 0x30, 0x90);
            return dst;
        }
    }

    return src;
}

static const void *bronzeTextureDescriptorPrivate(id self, SEL _cmd) {
    const uint8_t *src = ((const uint8_t *(*)(id, SEL))gOrigTextureDescriptorPrivate)(self, _cmd);
    if (!src) {
        return NULL;
    }

    uintptr_t caller = (uintptr_t)__builtin_return_address(0);
    uintptr_t start = atomic_load_explicit(&gBronzeTextStart, memory_order_acquire);
    uintptr_t end = atomic_load_explicit(&gBronzeTextEnd, memory_order_acquire);
    if (caller < start || caller >= end) {
        return src;
    }

    @synchronized(self) {
        uint8_t *dst = associatedViewBytes(self, &gTextureViewKey, kMontereyTextureSize);
        // Tahoe inserts 0x18 bytes at +0xa8, shifting resolvedUsage/cpuCacheMode/storageMode to +0xc0/+0xc8/+0xd0.
        memcpy(dst, src, 0xa8);

        uint64_t resolvedUsage = 0;
        memcpy(&resolvedUsage, src + 0xc0, sizeof(resolvedUsage));
        if (resolvedUsage == 0) {
            uint64_t rawUsage = 0;
            memcpy(&rawUsage, src + 0x68, sizeof(rawUsage));
            resolvedUsage = rawUsage ? rawUsage : kDefaultResolvedTextureUsage;
        }
        memcpy(dst + 0xa8, &resolvedUsage, sizeof(resolvedUsage));
        memcpy(dst + 0xb0, src + 0xc8, 0x10);
        return dst;
    }
}

static void installArchiveHooksLocked(Class deviceClass) {
    if (gArchiveHooksInstalled || !deviceClass) {
        return;
    }
    if (objc_getAssociatedObject(deviceClass, &gArchiveContextKey) != nil) {
        gArchiveHooksInstalled = true;
        return;
    }

    SEL newArchiveSel = @selector(newBinaryArchiveWithDescriptor:error:);
    SEL supportsArchivesSel = sel_registerName("supportsBinaryArchives");
    Method newArchiveMethod = class_getInstanceMethod(deviceClass, newArchiveSel);
    Method supportsArchivesMethod = class_getInstanceMethod(deviceClass, supportsArchivesSel);
    if (!newArchiveMethod || !supportsArchivesMethod) {
        return;
    }
    if (!isMethodInherited(deviceClass, newArchiveSel) || !isMethodInherited(deviceClass, supportsArchivesSel)) {
        return;
    }

    ArchiveContext *ctx = calloc(1, sizeof(ArchiveContext));
    if (!ctx) {
        return;
    }
    ctx->origNewArchive = method_getImplementation(newArchiveMethod);
    ctx->origSupportsArchives = method_getImplementation(supportsArchivesMethod);

    objc_setAssociatedObject(deviceClass, &gArchiveContextKey, [NSValue valueWithPointer:ctx], OBJC_ASSOCIATION_RETAIN);
    BOOL addedNew = class_addMethod(deviceClass, newArchiveSel, (IMP)bronzeNewBinaryArchive, method_getTypeEncoding(newArchiveMethod));
    BOOL addedSupports = class_addMethod(deviceClass, supportsArchivesSel, (IMP)bronzeSupportsBinaryArchives, method_getTypeEncoding(supportsArchivesMethod));
    if (addedNew && addedSupports) {
        gArchiveHooksInstalled = true;
    }
}

static void installDescriptorHooksLocked(void) {
    if (gBronzeHooksInstalled) {
        return;
    }

    const void *shimKey = (const void *)sel_registerName("_metal31001BronzeCompatInstalled");
    if (objc_getAssociatedObject([NSObject class], shimKey) != nil) {
        gBronzeHooksInstalled = true;
        return;
    }

    gNativePrivateSel = sel_registerName("_descriptorPrivate");
    Class renderClass = objc_getClass("MTLRenderPipelineDescriptorInternal");
    Class computeClass = objc_getClass("MTLComputePipelineDescriptorInternal");
    Class colorClass = objc_getClass("MTLRenderPipelineColorAttachmentDescriptorInternal");
    Class renderPassClass = objc_getClass("MTLRenderPassDescriptorInternal");
    Class textureClass = objc_getClass("MTLTextureDescriptorInternal");

    if (!hasExpectedPrivateTailSize(renderClass, kTahoeRenderPipelineTailSize) ||
        !hasExpectedPrivateTailSize(computeClass, kTahoeComputePipelineTailSize) ||
        !hasExpectedPrivateTailSize(colorClass, kTahoeColorAttachmentTailSize)) {
        return;
    }

    Method nativeRenderMethod = class_getInstanceMethod(renderClass, gNativePrivateSel);
    if (!nativeRenderMethod ||
        !class_getInstanceMethod(computeClass, gNativePrivateSel) ||
        !class_getInstanceMethod(colorClass, gNativePrivateSel)) {
        return;
    }

    gRenderPipelineClass = renderClass;
    gComputePipelineClass = computeClass;
    gColorAttachmentClass = colorClass;

    if (hasExpectedPrivateTailSize(renderPassClass, kTahoeRenderPassTailSize) &&
        class_getInstanceMethod(renderPassClass, gNativePrivateSel)) {
        gRenderPassClass = renderPassClass;
    }

    SEL bronzeSel = sel_registerName("_metal31001BronzeDescriptorPrivate");
    const char *encoding = method_getTypeEncoding(nativeRenderMethod);
    if (!class_addMethod([NSObject class], bronzeSel, (IMP)bronzeDescriptorPrivate, encoding)) {
        Method existing = class_getInstanceMethod([NSObject class], bronzeSel);
        if (existing) {
            method_setImplementation(existing, (IMP)bronzeDescriptorPrivate);
        }
    }

    if (hasExpectedPrivateTailSize(textureClass, kTahoeTextureTailSize)) {
        SEL texPrivSel = sel_registerName("descriptorPrivate");
        Method texMethod = class_getInstanceMethod(textureClass, texPrivSel);
        if (texMethod) {
            gTextureClass = textureClass;
            gOrigTextureDescriptorPrivate = method_getImplementation(texMethod);
            if (!class_addMethod(textureClass, texPrivSel, (IMP)bronzeTextureDescriptorPrivate, method_getTypeEncoding(texMethod))) {
                method_setImplementation(texMethod, (IMP)bronzeTextureDescriptorPrivate);
            }
        }
    }

    objc_setAssociatedObject([NSObject class], shimKey, @YES, OBJC_ASSOCIATION_RETAIN);
    gBronzeHooksInstalled = true;
}

static bool tryInstallForLoadedBronzeLocked(void) {
    Class deviceClass = objc_getClass("BronzeMtlDevice");
    if (!deviceClass) {
        return false;
    }

    Method initMethod = class_getInstanceMethod(deviceClass, sel_registerName("initWithAcceleratorPort:"));
    if (!initMethod) {
        return false;
    }
    IMP initImp = method_getImplementation(initMethod);
    if (!initImp) {
        return false;
    }

    Dl_info info;
    memset(&info, 0, sizeof(info));
    if (!dladdr((const void *)initImp, &info) || !info.dli_fbase) {
        return false;
    }

    uintptr_t textStart = 0;
    uintptr_t textEnd = 0;
    if (!matchMachHeader((const struct mach_header_64 *)info.dli_fbase, &textStart, &textEnd)) {
        return false;
    }

    atomic_store_explicit(&gBronzeTextStart, textStart, memory_order_release);
    atomic_store_explicit(&gBronzeTextEnd, textEnd, memory_order_release);

    installArchiveHooksLocked(deviceClass);
    installDescriptorHooksLocked();
    return true;
}

static void onDyldImageAdded(const struct mach_header *mh, intptr_t vmaddrSlide) {
    (void)vmaddrSlide;
    uintptr_t textStart = 0;
    uintptr_t textEnd = 0;
    if (!matchMachHeader((const struct mach_header_64 *)mh, &textStart, &textEnd)) {
        return;
    }

    @autoreleasepool {
        pthread_mutex_lock(&gInstallLock);
        atomic_store_explicit(&gBronzeTextStart, textStart, memory_order_release);
        atomic_store_explicit(&gBronzeTextEnd, textEnd, memory_order_release);
        installDescriptorHooksLocked();
        Class deviceClass = objc_getClass("BronzeMtlDevice");
        if (deviceClass) {
            installArchiveHooksLocked(deviceClass);
        }
        pthread_mutex_unlock(&gInstallLock);
    }
}

__attribute__((constructor))
static void installLegacyBronzeCompat(void) {
    @autoreleasepool {
        NSOperatingSystemVersion os = [[NSProcessInfo processInfo] operatingSystemVersion];
        if (os.majorVersion != kTargetOSMajor) {
            return;
        }

        pthread_mutex_lock(&gInstallLock);
        bool installed = tryInstallForLoadedBronzeLocked();
        if (!installed && !gDyldCallbackRegistered) {
            gDyldCallbackRegistered = true;
            _dyld_register_func_for_add_image(onDyldImageAdded);
        }
        pthread_mutex_unlock(&gInstallLock);
    }
}
