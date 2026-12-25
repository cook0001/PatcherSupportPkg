// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Daniel Cook (cook0001). All Rights Reserved.

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>
#import <objc/message.h>
#import <objc/runtime.h>
#import <stdint.h>
#import <stdio.h>
#import <stdlib.h>
#import <string.h>

#define CHECK(cond, fmt, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: " fmt "\n", ##__VA_ARGS__); \
        return 1; \
    } \
} while (0)

static id<MTLDevice> pickHeadlessBronzeDevice(void) {
    NSArray<id<MTLDevice>> *devs = MTLCopyAllDevices();
    for (id<MTLDevice> d in devs) {
        if (d.isHeadless && strcmp(class_getName(object_getClass(d)), "BronzeMtlDevice") == 0) {
            return d;
        }
    }
    for (id<MTLDevice> d in devs) {
        if (strcmp(class_getName(object_getClass(d)), "BronzeMtlDevice") == 0) {
            return d;
        }
    }
    return nil;
}

typedef struct {
    int shR;
    int shW;
    int rt;
    int pfV;
    uint64_t compMgr;
    uint64_t htile;
    uint64_t cmask;
    uint64_t fmask;
} BronzeTexMeta;

static BronzeTexMeta readBronzeTexMeta(id<MTLTexture> tex) {
    BronzeTexMeta out = {0};
    Class cls = object_getClass(tex);
    Ivar iv = class_getInstanceVariable(cls, "m_members");
    if (!iv) return out;
    const uint8_t *m = ((const uint8_t *)(__bridge const void *)tex) + ivar_getOffset(iv);
    uint64_t flags = 0;
    memcpy(&flags, m + 0x08, 8);
    out.shR = (int)((flags >> 26) & 1);
    out.shW = (int)((flags >> 27) & 1);
    out.rt  = (int)((flags >> 28) & 1);
    out.pfV = (int)((flags >> 29) & 1);
    memcpy(&out.compMgr, m + 0x20, 8);
    memcpy(&out.htile,   m + 0x30, 8);
    memcpy(&out.cmask,   m + 0x40, 8);
    memcpy(&out.fmask,   m + 0x48, 8);
    return out;
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = pickHeadlessBronzeDevice();
        CHECK(dev != nil, "BronzeMtlDevice not found");

        // 1. Non-Bronze caller must still receive raw Tahoe MTLTextureDescriptorPrivate*
        MTLTextureDescriptor *iso = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                       width:64 height:64 mipmapped:NO];
        iso.storageMode = MTLStorageModePrivate;
        iso.cpuCacheMode = MTLCPUCacheModeWriteCombined;
        iso.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        BOOL validated = ((BOOL (*)(id, SEL, id))objc_msgSend)(iso, sel_registerName("validateWithDevice:"), dev);
        CHECK(validated, "validateWithDevice: failed");
        const uint8_t *rawTex = ((const uint8_t *(*)(id, SEL))objc_msgSend)(iso, sel_registerName("descriptorPrivate"));
        uint64_t a8 = 0, c0 = 0, c8 = 0, d0 = 0;
        memcpy(&a8, rawTex + 0xa8, 8);
        memcpy(&c0, rawTex + 0xc0, 8);
        memcpy(&c8, rawTex + 0xc8, 8);
        memcpy(&d0, rawTex + 0xd0, 8);
        CHECK(a8 == 0 && c0 == 5 && c8 == 1 && d0 == 2,
              "Non-Bronze caller isolation broken: +a8=%llu +c0=%llu +c8=%llu +d0=%llu", a8, c0, c8, d0);

        // 2. BronzeMtlTexture metadata & usage invariants across all texture types
        MTLTextureDescriptor *dPriv = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:256 height:256 mipmapped:NO];
        dPriv.storageMode = MTLStorageModePrivate;
        dPriv.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        BronzeTexMeta mPriv = readBronzeTexMeta([dev newTextureWithDescriptor:dPriv]);
        CHECK(mPriv.shR == 1 && mPriv.rt == 1 && mPriv.compMgr != 0 && mPriv.cmask != 0,
              "private2D meta mismatch: shR=%d rt=%d compMgr=%llx cmask=%llx", mPriv.shR, mPriv.rt, mPriv.compMgr, mPriv.cmask);

        MTLTextureDescriptor *dUnk = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:128 height:128 mipmapped:NO];
        dUnk.storageMode = MTLStorageModePrivate;
        dUnk.usage = MTLTextureUsageUnknown;
        BronzeTexMeta mUnk = readBronzeTexMeta([dev newTextureWithDescriptor:dUnk]);
        CHECK(mUnk.shR == 1 && mUnk.shW == 1 && mUnk.rt == 1 && mUnk.pfV == 1,
              "unknown-usage texture did not resolve to 0x17");

        MTLTextureDescriptor *dDS = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float_Stencil8 width:256 height:256 mipmapped:NO];
        dDS.storageMode = MTLStorageModePrivate;
        dDS.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        BronzeTexMeta mDS = readBronzeTexMeta([dev newTextureWithDescriptor:dDS]);
        CHECK(mDS.shR == 1 && mDS.rt == 1 && mDS.compMgr != 0 && mDS.htile != 0,
              "depth32s8 meta mismatch: shR=%d rt=%d htile=%llx", mDS.shR, mDS.rt, mDS.htile);

        MTLTextureDescriptor *dMS = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:256 height:256 mipmapped:NO];
        dMS.textureType = MTLTextureType2DMultisample;
        dMS.sampleCount = 4;
        dMS.storageMode = MTLStorageModePrivate;
        dMS.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        id<MTLTexture> tMS = [dev newTextureWithDescriptor:dMS];
        BronzeTexMeta mMS = readBronzeTexMeta(tMS);
        CHECK(mMS.shR == 1 && mMS.rt == 1 && mMS.compMgr != 0 && mMS.cmask != 0 && mMS.fmask != 0,
              "msaa4x meta mismatch: shR=%d rt=%d cmask=%llx fmask=%llx", mMS.shR, mMS.rt, mMS.cmask, mMS.fmask);

        // 3. Reused descriptor mutation test (no stale cache)
        MTLTextureDescriptor *dReuse = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:64 height:64 mipmapped:NO];
        dReuse.storageMode = MTLStorageModeShared;
        dReuse.usage = MTLTextureUsageShaderRead;
        BronzeTexMeta mR1 = readBronzeTexMeta([dev newTextureWithDescriptor:dReuse]);
        dReuse.storageMode = MTLStorageModePrivate;
        dReuse.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderWrite;
        BronzeTexMeta mR2 = readBronzeTexMeta([dev newTextureWithDescriptor:dReuse]);
        CHECK(mR1.shR == 1 && mR1.rt == 0 && mR2.shR == 0 && mR2.shW == 1 && mR2.rt == 1 && mR2.cmask != 0,
              "reused descriptor stale state detected");

        // 4. Heap texture size & alignment (must include CMASK / HTILE & tiled alignment)
        MTLTextureDescriptor *dHeapBGRA = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:1024 height:1024 mipmapped:NO];
        dHeapBGRA.storageMode = MTLStorageModePrivate;
        dHeapBGRA.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        MTLSizeAndAlign saBGRA = [dev heapTextureSizeAndAlignWithDescriptor:dHeapBGRA];
        CHECK(saBGRA.size > 0x400000 && saBGRA.align >= 32768,
              "heapSizeAlign BGRA8 RT under-allocated: size=0x%lx align=%lu", (unsigned long)saBGRA.size, (unsigned long)saBGRA.align);

        MTLTextureDescriptor *dHeapDS = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float_Stencil8 width:1024 height:1024 mipmapped:NO];
        dHeapDS.storageMode = MTLStorageModePrivate;
        dHeapDS.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        MTLSizeAndAlign saDS = [dev heapTextureSizeAndAlignWithDescriptor:dHeapDS];
        CHECK(saDS.size > 0x500000 && saDS.align >= 32768,
              "heapSizeAlign Depth32S8 RT missing HTILE: size=0x%lx align=%lu", (unsigned long)saDS.size, (unsigned long)saDS.align);

        // 5. MTLRenderPassDescriptorInternal translation
        MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        ((void (*)(id, SEL, BOOL))objc_msgSend)(rpd, sel_registerName("setFineGrainedBackgroundVisibilityEnabled:"), YES);
        ((void (*)(id, SEL, BOOL))objc_msgSend)(rpd, sel_registerName("setDitherEnabled:"), YES);
        ((void (*)(id, SEL, BOOL))objc_msgSend)(rpd, sel_registerName("setOpenGLModeEnabled:"), YES);
        const uint8_t *rpdRaw = ((const uint8_t *(*)(id, SEL))objc_msgSend)(rpd, sel_registerName("_descriptorPrivate"));
        const uint8_t *rpdBrz = ((const uint8_t *(*)(id, SEL))objc_msgSend)(rpd, sel_registerName("_metal31001BronzeDescriptorPrivate"));
        CHECK(rpdRaw != rpdBrz && rpdRaw[0x2a] == 1 && rpdRaw[0x2b] == 1 &&
              rpdBrz[0x28] == 1 && rpdBrz[0x29] == 1 && rpdBrz[0x2a] == 1 && rpdBrz[0x2b] == 0,
              "MTLRenderPassDescriptor translation mismatch");

        // 6. MTLSamplerDescriptor hardware register verification (borderColor W3[31:30] & reductionMode W0[30:29])
        for (NSUInteger bc = 0; bc <= 2; bc++) {
            MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
            sd.sAddressMode = MTLSamplerAddressModeClampToBorderColor;
            sd.borderColor = (MTLSamplerBorderColor)bc;
            id<MTLSamplerState> ss = [dev newSamplerStateWithDescriptor:sd];
            Ivar sIv = class_getInstanceVariable(object_getClass(ss), "m_samplerConsts");
            uint32_t w3 = 0;
            memcpy(&w3, ((const uint8_t *)(__bridge const void *)ss) + ivar_getOffset(sIv) + 12, 4);
            CHECK(((w3 >> 30) & 3u) == (uint32_t)bc,
                  "MTLSampler borderColor=%lu W3 mismatch: 0x%08x", (unsigned long)bc, w3);
        }
        SEL setReductionSel = sel_registerName("setReductionMode:");
        if ([MTLSamplerDescriptor instancesRespondToSelector:setReductionSel]) {
            for (NSUInteger rm = 0; rm <= 2; rm++) {
                MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
                ((void (*)(id, SEL, NSUInteger))objc_msgSend)(sd, setReductionSel, rm);
                id<MTLSamplerState> ss = [dev newSamplerStateWithDescriptor:sd];
                Ivar sIv = class_getInstanceVariable(object_getClass(ss), "m_samplerConsts");
                uint32_t w0 = 0;
                memcpy(&w0, ((const uint8_t *)(__bridge const void *)ss) + ivar_getOffset(sIv), 4);
                CHECK(((w0 >> 29) & 3u) == (uint32_t)rm,
                      "MTLSampler reductionMode=%lu W0 mismatch: 0x%08x", (unsigned long)rm, w0);
            }
        }

        // 7. End-to-end 4x MSAA per-sample [[sample_mask]] -> IOSurface resolve + texture2d_ms.read()
        NSString *src =
            @"#include <metal_stdlib>\n"
            @"using namespace metal;\n"
            @"struct VOut { float4 pos [[position]]; };\n"
            @"vertex VOut vs(uint vid [[vertex_id]]) {\n"
            @"  float2 p[4] = {{-1,-1},{1,-1},{-1,1},{1,1}};\n"
            @"  VOut o; o.pos = float4(p[vid], 0.5, 1.0); return o;\n"
            @"}\n"
            @"struct FOut { float4 c [[color(0)]]; uint m [[sample_mask]]; };\n"
            @"fragment FOut fs_masked(constant float4 &c [[buffer(0)]], constant uint &m [[buffer(1)]]) { return {c, m}; }\n"
            @"fragment float4 fs_ms_sample(VOut in [[stage_in]], texture2d_ms<float> ms [[texture(0)]], constant uint &s [[buffer(0)]]) {\n"
            @"  return ms.read(uint2(in.pos.xy), s);\n"
            @"}\n";
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
        CHECK(lib != nil, "shader compile failed: %s", err.description.UTF8String);

        MTLRenderPipelineDescriptor *p1 = [MTLRenderPipelineDescriptor new];
        p1.vertexFunction = [lib newFunctionWithName:@"vs"];
        p1.fragmentFunction = [lib newFunctionWithName:@"fs_masked"];
        p1.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        p1.rasterSampleCount = 4;
        id<MTLRenderPipelineState> psoMasked = [dev newRenderPipelineStateWithDescriptor:p1 error:&err];
        CHECK(psoMasked != nil, "psoMasked failed");

        MTLRenderPipelineDescriptor *p2 = [MTLRenderPipelineDescriptor new];
        p2.vertexFunction = [lib newFunctionWithName:@"vs"];
        p2.fragmentFunction = [lib newFunctionWithName:@"fs_ms_sample"];
        p2.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        id<MTLRenderPipelineState> psoRead = [dev newRenderPipelineStateWithDescriptor:p2 error:&err];
        CHECK(psoRead != nil, "psoRead failed");

        NSDictionary *sprops = @{
            (id)kIOSurfaceWidth: @256,
            (id)kIOSurfaceHeight: @256,
            (id)kIOSurfaceBytesPerElement: @4,
            (id)kIOSurfacePixelFormat: @(0x42475241u),
        };
        id surfObj = CFBridgingRelease(IOSurfaceCreate((__bridge CFDictionaryRef)sprops));
        CHECK(surfObj != nil, "IOSurfaceCreate failed");
        IOSurfaceRef surf = (__bridge IOSurfaceRef)surfObj;
        MTLTextureDescriptor *dIOS = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:256 height:256 mipmapped:NO];
        dIOS.storageMode = MTLStorageModeShared;
        dIOS.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        id<MTLTexture> tIOS = [dev newTextureWithDescriptor:dIOS iosurface:surf plane:0];
        BronzeTexMeta mIOS = readBronzeTexMeta(tIOS);
        CHECK(mIOS.shR == 1 && mIOS.rt == 1, "IOSurface usage flags not set");

        id<MTLTexture> tOut = [dev newTextureWithDescriptor:dPriv];
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLBuffer> rb = [dev newBufferWithLength:256 * 256 * 4 options:MTLResourceStorageModeShared];
        size_t mid = (128 * 256 + 128) * 4;

        float cols[4][4] = {{1,0,0,1}, {0,1,0,1}, {0,0,1,1}, {1,1,1,1}};
        uint8_t expect[4][4] = {{0,0,255,255}, {0,255,0,255}, {255,0,0,255}, {255,255,255,255}};

        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor *rp1 = [MTLRenderPassDescriptor renderPassDescriptor];
        rp1.colorAttachments[0].texture = tMS;
        rp1.colorAttachments[0].resolveTexture = tIOS;
        rp1.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp1.colorAttachments[0].storeAction = MTLStoreActionStoreAndMultisampleResolve;
        id<MTLRenderCommandEncoder> enc1 = [cb renderCommandEncoderWithDescriptor:rp1];
        [enc1 setRenderPipelineState:psoMasked];
        for (uint32_t s = 0; s < 4; s++) {
            uint32_t mask = 1u << s;
            [enc1 setFragmentBytes:cols[s] length:sizeof(cols[s]) atIndex:0];
            [enc1 setFragmentBytes:&mask length:sizeof(mask) atIndex:1];
            [enc1 drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
        }
        [enc1 endEncoding];
        id<MTLBlitCommandEncoder> bl1 = [cb blitCommandEncoder];
        [bl1 copyFromTexture:tIOS sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0) sourceSize:MTLSizeMake(256,256,1)
                    toBuffer:rb destinationOffset:0 destinationBytesPerRow:256*4 destinationBytesPerImage:256*256*4];
        [bl1 endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted, "MSAA pass failed");
        const uint8_t *px = (const uint8_t *)rb.contents;
        CHECK(px[mid] >= 127 && px[mid] <= 128 && px[mid+1] >= 127 && px[mid+1] <= 128 &&
              px[mid+2] >= 127 && px[mid+2] <= 128 && px[mid+3] == 255,
              "MSAA HW resolve -> IOSurface wrong: (%u,%u,%u,%u)", px[mid], px[mid+1], px[mid+2], px[mid+3]);

        for (uint32_t s = 0; s < 4; s++) {
            id<MTLCommandBuffer> cbs = [q commandBuffer];
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = tOut;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> enc = [cbs renderCommandEncoderWithDescriptor:rp];
            [enc setRenderPipelineState:psoRead];
            [enc setFragmentTexture:tMS atIndex:0];
            [enc setFragmentBytes:&s length:sizeof(s) atIndex:0];
            [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
            [enc endEncoding];
            id<MTLBlitCommandEncoder> bl = [cbs blitCommandEncoder];
            [bl copyFromTexture:tOut sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0) sourceSize:MTLSizeMake(256,256,1)
                       toBuffer:rb destinationOffset:0 destinationBytesPerRow:256*4 destinationBytesPerImage:256*256*4];
            [bl endEncoding];
            [cbs commit];
            [cbs waitUntilCompleted];
            CHECK(cbs.status == MTLCommandBufferStatusCompleted, "texture2d_ms.read sample %u failed", s);
            CHECK(memcmp(px + mid, expect[s], 4) == 0,
                  "sample %u mismatch: got (%u,%u,%u,%u)", s, px[mid], px[mid+1], px[mid+2], px[mid+3]);
        }

        // 8. 8-thread concurrent texture creation stress
        dispatch_group_t grp = dispatch_group_create();
        dispatch_queue_t conc = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        __block int32_t created = 0;
        for (int t = 0; t < 8; t++) {
            dispatch_group_async(grp, conc, ^{
                @autoreleasepool {
                    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:64 height:64 mipmapped:NO];
                    int ok = 0;
                    for (int i = 0; i < 500; i++) {
                        d.storageMode = (i & 1) ? MTLStorageModePrivate : MTLStorageModeShared;
                        d.usage = (i & 1) ? (MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead) : MTLTextureUsageShaderRead;
                        if ([dev newTextureWithDescriptor:d] != nil) ok++;
                    }
                    __sync_fetch_and_add(&created, ok);
                }
            });
        }
        dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
        CHECK(created == 4000, "concurrent stress created %d/4000", created);

        printf("PASS: all 8 GCN31001Compat verification suites passed on %s\n", dev.name.UTF8String);
        return 0;
    }
}
