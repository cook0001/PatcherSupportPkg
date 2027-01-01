// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Daniel Cook (cook0001). All Rights Reserved.
//
// Hardware-independent ASan+UBSan runtime regression tests for libMetal3Compat:
// exercises ICB guarding (Mac1 vs native Mac2 Intel vs other), MTLCompileOptions
// sanitization (including non-NSCopying options), and per-device MTLIO pairing.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <objc/message.h>
#import <objc/runtime.h>

#include "metal3_compat.h"
#import "m3c_io_queue.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef BOOL (*SupportsFamilyIMP)(id, SEL, long);
typedef id (*NewLibSyncIMP)(id, SEL, NSString *, id, NSError **);
typedef id (*NewIOQueueIMP)(id, SEL, id, NSError **);
typedef id (*NewIOFileIMP)(id, SEL, NSURL *, NSError **);

static SupportsFamilyIMP g_real_supports_family = NULL;
static NewLibSyncIMP g_real_new_lib_sync = NULL;
static NewIOQueueIMP g_real_new_io_queue = NULL;
static NewIOFileIMP g_real_new_io_file = NULL;

static id g_last_lib_options = nil;
static NSString *g_last_lib_source = nil;
static NSObject *g_native_io_queue_sentinel = nil;
static NSObject *g_native_io_file_sentinel = nil;
static NSObject *g_dummy_cmd_queue = nil;

static id g_mock_icb_sentinel = nil;
static BOOL g_mac2_maxcount_called = NO;
static BOOL g_mac2_should_throw = NO;

@interface M3CTestNonCopyingOptions : NSObject
@property (nonatomic) MTLLanguageVersion languageVersion;
@property (nonatomic) NSUInteger maxTotalThreadsPerThreadgroup;
@end

@implementation M3CTestNonCopyingOptions
@end

static BOOL mock_is_test_device(id obj) {
	if (!obj) return NO;
	const char *name = object_getClassName(obj);
	return strstr(name, "_M3CTest") != NULL;
}

static BOOL bridge_supports_family(id self, SEL _cmd, long family) {
	if (mock_is_test_device(self)) {
		SEL s = sel_registerName("_test_nativeSupportsFamily:");
		if ([self respondsToSelector:s]) {
			return ((BOOL (*)(id, SEL, long))objc_msgSend)(self, s, family);
		}
		return NO;
	}
	return g_real_supports_family ? g_real_supports_family(self, _cmd, family) : NO;
}

static id bridge_new_lib_sync(id self, SEL _cmd, NSString *source, id options, NSError **error) {
	if (mock_is_test_device(self)) {
		[g_last_lib_source release];
		g_last_lib_source = [source retain];
		[g_last_lib_options release];
		g_last_lib_options = [options retain];
		if (error) *error = nil;
		return [[NSObject alloc] init];
	}
	return g_real_new_lib_sync ? g_real_new_lib_sync(self, _cmd, source, options, error) : nil;
}

static id bridge_new_io_queue(id self, SEL _cmd, id desc, NSError **error) {
	if (mock_is_test_device(self)) {
		SEL s = sel_registerName("_test_hasNativeIO");
		if ([self respondsToSelector:s] && ((BOOL (*)(id, SEL))objc_msgSend)(self, s)) {
			return [g_native_io_queue_sentinel retain];
		}
		if (error) *error = nil;
		return nil;
	}
	return g_real_new_io_queue ? g_real_new_io_queue(self, _cmd, desc, error) : nil;
}

static id bridge_new_io_file(id self, SEL _cmd, NSURL *url, NSError **error) {
	if (mock_is_test_device(self)) {
		SEL s = sel_registerName("_test_hasNativeIO");
		if ([self respondsToSelector:s] && ((BOOL (*)(id, SEL))objc_msgSend)(self, s)) {
			return [g_native_io_file_sentinel retain];
		}
		if (error) *error = nil;
		return nil;
	}
	return g_real_new_io_file ? g_real_new_io_file(self, _cmd, url, error) : nil;
}

static void mock_dealloc(id self, SEL _cmd) {
	(void)_cmd;
	// Mock MTLIOAccelDevice instances have zeroed superclass ivars; dispose directly
	// without invoking -[MTLIOAccelDevice dealloc] on uninitialized accelerator state.
	object_dispose(self);
}

static id mock_new_cmd_queue(id self, SEL _cmd) {
	(void)self;
	(void)_cmd;
	return [g_dummy_cmd_queue retain];
}

static BOOL mac1_native_family(id self, SEL _cmd, long family) {
	(void)self; (void)_cmd;
	return family == MTLGPUFamilyMac1;
}

static BOOL mac2_native_family(id self, SEL _cmd, long family) {
	(void)self; (void)_cmd;
	return family == MTLGPUFamilyMac1 || family == MTLGPUFamilyMac2;
}

static BOOL io_no(id self, SEL _cmd) { (void)self; (void)_cmd; return NO; }
static BOOL io_yes(id self, SEL _cmd) { (void)self; (void)_cmd; return YES; }

static uint64_t reg_id_kepler(id self, SEL _cmd) { (void)self; (void)_cmd; return 0x1001ULL; }
static uint64_t reg_id_intel_mac1(id self, SEL _cmd) { (void)self; (void)_cmd; return 0x1002ULL; }
static uint64_t reg_id_intel_mac2(id self, SEL _cmd) { (void)self; (void)_cmd; return 0x2001ULL; }
static uint64_t reg_id_other(id self, SEL _cmd) { (void)self; (void)_cmd; return 0x3001ULL; }

static id intel_mac1_maxcount_throws(id self, SEL _cmd, id desc, NSUInteger maxCount, MTLResourceOptions opts) {
	(void)self; (void)_cmd; (void)desc; (void)maxCount; (void)opts;
	@throw [NSException exceptionWithName:NSInvalidArgumentException reason:@"mac1 icb unsupported" userInfo:nil];
}

static id intel_mac2_maxcount(id self, SEL _cmd, id desc, NSUInteger maxCount, MTLResourceOptions opts) {
	(void)self; (void)_cmd; (void)desc; (void)maxCount; (void)opts;
	g_mac2_maxcount_called = YES;
	if (g_mac2_should_throw) {
		@throw [NSException exceptionWithName:NSInvalidArgumentException reason:@"native mac2 validation error" userInfo:nil];
	}
	return [g_mock_icb_sentinel retain];
}

static id other_icb_passthrough(id self, SEL _cmd, id desc, NSUInteger maxCount, MTLResourceOptions opts) {
	(void)self; (void)_cmd; (void)desc; (void)maxCount; (void)opts;
	return [g_mock_icb_sentinel retain];
}

static Class make_mock_device_class(
	Class superCls,
	const char *name,
	IMP nativeFamilyImp,
	IMP hasNativeIOImp,
	IMP regIdImp
) {
	Class cls = objc_allocateClassPair(superCls, name, 0);
	assert(cls != Nil);
	assert(class_addMethod(cls, sel_registerName("dealloc"), (IMP)mock_dealloc, "v@:"));
	assert(class_addMethod(cls, sel_registerName("_test_nativeSupportsFamily:"), nativeFamilyImp, "c@:q"));
	assert(class_addMethod(cls, sel_registerName("_test_hasNativeIO"), hasNativeIOImp, "c@:"));
	assert(class_addMethod(cls, @selector(registryID), regIdImp, "Q@:"));
	assert(class_addMethod(cls, @selector(newCommandQueue), (IMP)mock_new_cmd_queue, "@@:"));
	return cls;
}

int main(void) {
	NSAutoreleasePool *pool = [[NSAutoreleasePool alloc] init];

	g_native_io_queue_sentinel = [[NSObject alloc] init];
	g_native_io_file_sentinel = [[NSObject alloc] init];
	g_dummy_cmd_queue = [[NSObject alloc] init];
	g_mock_icb_sentinel = [[NSObject alloc] init];

	Class baseDev = objc_getClass("_MTLDevice");
	Class ioDev = objc_getClass("MTLIOAccelDevice");
	assert(baseDev != Nil && ioDev != Nil);

	// Install test bridges BEFORE m3c_install_with_config so libMetal3Compat chains to them.
	Method mFam = class_getInstanceMethod(baseDev, @selector(supportsFamily:));
	assert(mFam != NULL);
	g_real_supports_family = (SupportsFamilyIMP)method_setImplementation(mFam, (IMP)bridge_supports_family);

	Method mLib = class_getInstanceMethod(baseDev, @selector(newLibraryWithSource:options:error:));
	assert(mLib != NULL);
	g_real_new_lib_sync = (NewLibSyncIMP)method_setImplementation(mLib, (IMP)bridge_new_lib_sync);

	Method mIOQ = class_getInstanceMethod(ioDev, @selector(newIOCommandQueueWithDescriptor:error:));
	assert(mIOQ != NULL);
	g_real_new_io_queue = (NewIOQueueIMP)method_setImplementation(mIOQ, (IMP)bridge_new_io_queue);

	Method mIOF = class_getInstanceMethod(ioDev, @selector(newIOFileHandleWithURL:error:));
	assert(mIOF != NULL);
	g_real_new_io_file = (NewIOFileIMP)method_setImplementation(mIOF, (IMP)bridge_new_io_file);

	// Register mock subclasses covering every device category.
	Class clsKeplerMac1 = make_mock_device_class(ioDev, "NVMTLDevice_M3CTest", (IMP)mac1_native_family, (IMP)io_no, (IMP)reg_id_kepler);
	objc_registerClassPair(clsKeplerMac1);

	Class clsIntelMac1 = make_mock_device_class(ioDev, "MTLIGAccelDevice_Mac1_M3CTest", (IMP)mac1_native_family, (IMP)io_no, (IMP)reg_id_intel_mac1);
	assert(class_addMethod(clsIntelMac1, sel_registerName("newIndirectCommandBufferWithDescriptor:maxCount:options:"),
	                       (IMP)intel_mac1_maxcount_throws, "@@:@QQ"));
	objc_registerClassPair(clsIntelMac1);

	Class clsIntelMac2 = make_mock_device_class(ioDev, "MTLIGAccelDevice_Mac2_M3CTest", (IMP)mac2_native_family, (IMP)io_yes, (IMP)reg_id_intel_mac2);
	assert(class_addMethod(clsIntelMac2, sel_registerName("newIndirectCommandBufferWithDescriptor:maxCount:options:"),
	                       (IMP)intel_mac2_maxcount, "@@:@QQ"));
	objc_registerClassPair(clsIntelMac2);

	Class clsOther = make_mock_device_class(ioDev, "AMDMTLBronzeDevice_M3CTest", (IMP)mac2_native_family, (IMP)io_yes, (IMP)reg_id_other);
	assert(class_addMethod(clsOther, sel_registerName("newIndirectCommandBufferWithDescriptor:maxCount:options:"),
	                       (IMP)other_icb_passthrough, "@@:@QQ"));
	objc_registerClassPair(clsOther);

	M3CConfig cfg = {
		.promote_mac2               = true,
		.promote_metal3             = true,
		.rewrite_shaders            = true,
		.sanitize_compile_options   = true,
		.enable_sw_io_fallback      = true,
		.force_sw_io                = false,
		.enable_sw_metalfx_fallback = true,
		.force_sw_metalfx           = false,
		.debug_logging              = false,
	};
	assert(m3c_install_with_config(&cfg));
	assert(m3c_is_installed());

	id devKepler = class_createInstance(clsKeplerMac1, 0);
	id devIntelMac1 = class_createInstance(clsIntelMac1, 0);
	id devIntelMac2 = class_createInstance(clsIntelMac2, 0);
	id devOther = class_createInstance(clsOther, 0);

	// 1. Family promotion: legacy Mac1 promoted, native Mac2 Intel and Other untouched.
	assert([devKepler supportsFamily:MTLGPUFamilyMac2] == YES);
	assert([devKepler supportsFamily:MTLGPUFamilyMetal3] == YES);
	assert([devIntelMac1 supportsFamily:MTLGPUFamilyMac2] == YES);
	assert([devIntelMac2 supportsFamily:MTLGPUFamilyMac2] == YES);
	assert([devIntelMac2 supportsFamily:MTLGPUFamilyMetal3] == NO);
	assert([devOther supportsFamily:MTLGPUFamilyMac2] == YES);
	assert([devOther supportsFamily:MTLGPUFamilyMetal3] == NO);

	// 2. ICB guard:
	//    - Kepler Mac1 without maxCount: returns nil without exception.
	//    - Intel Mac1 whose maxCount: throws returns nil without exception.
	//    - Native Mac2 Intel (MTLIGAccelDevice) is NOT intercepted: exceptions propagate!
	MTLIndirectCommandBufferDescriptor *icbDesc = [[MTLIndirectCommandBufferDescriptor alloc] init];
	icbDesc.commandTypes = MTLIndirectCommandTypeDraw;
	icbDesc.inheritBuffers = NO;
	icbDesc.inheritPipelineState = YES;

	id keplerIcb = [devKepler newIndirectCommandBufferWithDescriptor:icbDesc maxCommandCount:16 options:0];
	assert(keplerIcb == nil);

	id intelMac1Icb = [devIntelMac1 newIndirectCommandBufferWithDescriptor:icbDesc maxCommandCount:16 options:0];
	assert(intelMac1Icb == nil);

	g_mac2_maxcount_called = NO;
	g_mac2_should_throw = YES;
	BOOL mac2Threw = NO;
	@try {
		(void)[devIntelMac2 newIndirectCommandBufferWithDescriptor:icbDesc maxCommandCount:0 options:0];
	} @catch (NSException *ex) {
		mac2Threw = [ex.name isEqualToString:NSInvalidArgumentException];
	}
	assert(g_mac2_maxcount_called == YES && mac2Threw == YES);
	[icbDesc release];

	// 3. MTLCompileOptions sanitization:
	//    - Mac1 clamps MSL > 3.1 to 3.1, clears maxTotalThreads & requiredThreads, does not mutate caller.
	//    - Non-NSCopying options object does not throw NSInvalidArgumentException.
	//    - Native Mac2 Intel passes exact original options pointer untouched.
	NSError *err = nil;
	NSString *plainShader = @"#include <metal_stdlib>\nkernel void k() {}\n";

	MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
	opts.languageVersion = (MTLLanguageVersion)0x30002;
	SEL mtgSet = sel_registerName("setMaxTotalThreadsPerThreadgroup:");
	SEL mtgGet = sel_registerName("maxTotalThreadsPerThreadgroup");
	if ([opts respondsToSelector:mtgSet]) {
		((void (*)(id, SEL, NSUInteger))objc_msgSend)(opts, mtgSet, 64);
	}
	SEL reqSet = sel_registerName("setRequiredThreadsPerThreadgroup:");
	SEL reqGet = sel_registerName("requiredThreadsPerThreadgroup");
	if ([opts respondsToSelector:reqSet]) {
		MTLSize rtg = { 4, 2, 1 };
		((void (*)(id, SEL, MTLSize))objc_msgSend)(opts, reqSet, rtg);
	}

	id lib1 = [devIntelMac1 newLibraryWithSource:plainShader options:opts error:&err];
	assert(lib1 != nil);
	assert(g_last_lib_options != opts);
	assert(((MTLCompileOptions *)g_last_lib_options).languageVersion == (MTLLanguageVersion)0x30001);
	if ([g_last_lib_options respondsToSelector:mtgGet]) {
		assert(((NSUInteger (*)(id, SEL))objc_msgSend)(g_last_lib_options, mtgGet) == 0);
	}
	if ([g_last_lib_options respondsToSelector:reqGet]) {
#if defined(__x86_64__)
		MTLSize gotRtg = ((MTLSize (*)(id, SEL))objc_msgSend_stret)(g_last_lib_options, reqGet);
#else
		MTLSize gotRtg = ((MTLSize (*)(id, SEL))objc_msgSend)(g_last_lib_options, reqGet);
#endif
		assert(gotRtg.width == 0 && gotRtg.height == 0 && gotRtg.depth == 0);
	}
	assert(opts.languageVersion == (MTLLanguageVersion)0x30002);
	[lib1 release];

	// Non-NSCopying options on Mac1 must pass through without crashing on -copy.
	M3CTestNonCopyingOptions *nonCopy = [[M3CTestNonCopyingOptions alloc] init];
	nonCopy.languageVersion = (MTLLanguageVersion)0x30002;
	nonCopy.maxTotalThreadsPerThreadgroup = 64;
	id libNC = [devKepler newLibraryWithSource:plainShader options:(MTLCompileOptions *)nonCopy error:&err];
	assert(libNC != nil);
	assert(g_last_lib_options == nonCopy);
	[libNC release];
	[nonCopy release];

	// Native Mac2 Intel must NOT have options sanitized.
	id libMac2 = [devIntelMac2 newLibraryWithSource:plainShader options:opts error:&err];
	assert(libMac2 != nil);
	assert(g_last_lib_options == opts);
	[libMac2 release];
	[opts release];

	// 4. Per-device MTLIO isolation (heterogeneous native Mac2 + legacy Mac1 in both orders).
	NSString *tmpPath = [NSString stringWithFormat:@"/tmp/m3c_test_runtime_%d.bin", getpid()];
	const char sample[] = "0123456789abcdef";
	assert([[NSData dataWithBytes:sample length:sizeof(sample) - 1] writeToFile:tmpPath atomically:YES]);
	NSURL *tmpURL = [NSURL fileURLWithPath:tmpPath];
	MTLIOCommandQueueDescriptor *ioDesc = [[MTLIOCommandQueueDescriptor alloc] init];

	// Order A -> B: native device succeeds first, then Mac1 device must STILL use M3CIO*.
	id qMac2 = [devIntelMac2 newIOCommandQueueWithDescriptor:ioDesc error:&err];
	assert(qMac2 == g_native_io_queue_sentinel);
	[qMac2 release];

	if (@available(macOS 14.0, *)) {
		id fhKepler = [devKepler newIOFileHandleWithURL:tmpURL error:&err];
		assert(fhKepler != nil && [fhKepler isKindOfClass:[M3CIOFileHandle class]]);
		[fhKepler release];
	}

	id qKepler = [devKepler newIOCommandQueueWithDescriptor:ioDesc error:&err];
	assert(qKepler != nil && [qKepler isKindOfClass:[M3CIOCommandQueue class]]);
	[qKepler release];

	// Native device must STILL get native file handles even after Mac1 fell back to SW IO.
	if (@available(macOS 14.0, *)) {
		id fhMac2 = [devIntelMac2 newIOFileHandleWithURL:tmpURL error:&err];
		assert(fhMac2 == g_native_io_file_sentinel);
		[fhMac2 release];
	}

	// Order B -> A (fresh install): Mac1 fails native IO first, native Other must still get native IO.
	assert(m3c_install_with_config(&cfg));
	id qIntelMac1 = [devIntelMac1 newIOCommandQueueWithDescriptor:ioDesc error:&err];
	assert(qIntelMac1 != nil && [qIntelMac1 isKindOfClass:[M3CIOCommandQueue class]]);
	[qIntelMac1 release];

	if (@available(macOS 14.0, *)) {
		id fhOther = [devOther newIOFileHandleWithURL:tmpURL error:&err];
		assert(fhOther == g_native_io_file_sentinel);
		[fhOther release];
	}

	id qOther = [devOther newIOCommandQueueWithDescriptor:ioDesc error:&err];
	assert(qOther == g_native_io_queue_sentinel);
	[qOther release];

	unlink(tmpPath.UTF8String);

	// 5. M3CIOFileHandle security regressions:
	//    - Opening a FIFO must fail immediately (O_NONBLOCK) with MTLIOErrorURLInvalid.
	//    - A corrupt 0xbadc0fee LZ4 container must fail instead of falling through to raw LZ4_RAW.
	NSString *fifoPath = [NSString stringWithFormat:@"/tmp/m3c_test_fifo_%d", getpid()];
	unlink(fifoPath.UTF8String);
	assert(mkfifo(fifoPath.UTF8String, 0600) == 0);
	err = nil;
	M3CIOFileHandle *fifoFH = [[M3CIOFileHandle alloc] initWithURL:[NSURL fileURLWithPath:fifoPath]
	                                                    compressed:NO
	                                             compressionMethod:MTLIOCompressionMethodLZFSE
	                                                         error:&err];
	assert(fifoFH == nil && err != nil && err.code == MTLIOErrorURLInvalid);
	unlink(fifoPath.UTF8String);

	NSString *badContPath = [NSString stringWithFormat:@"/tmp/m3c_test_badcont_%d.bin", getpid()];
	uint8_t badCont[48] = {0};
	uint32_t badMagic = 0xbadc0feeU;
	uint64_t badChunkSz = 4096ULL, badNumChunks = 1ULL;
	uint64_t badFlags = 0ULL, badOff = 999999ULL, badLen = 64ULL; // OOB chunk offset
	memcpy(badCont + 0, &badMagic, 4);
	memcpy(badCont + 8, &badChunkSz, 8);
	memcpy(badCont + 16, &badNumChunks, 8);
	memcpy(badCont + 24, &badFlags, 8);
	memcpy(badCont + 32, &badOff, 8);
	memcpy(badCont + 40, &badLen, 8);
	assert([[NSData dataWithBytes:badCont length:sizeof(badCont)] writeToFile:badContPath atomically:YES]);
	M3CIOFileHandle *badFH = [[M3CIOFileHandle alloc] initWithURL:[NSURL fileURLWithPath:badContPath]
	                                                   compressed:YES
	                                            compressionMethod:MTLIOCompressionMethodLZ4
	                                                        error:&err];
	assert(badFH != nil);
	uint8_t outByte = 0;
	err = nil;
	assert([badFH readBytes:&outByte length:1 atOffset:0 error:&err] == NO && err != nil);
	[badFH release];
	unlink(badContPath.UTF8String);

	[ioDesc release];
	[g_last_lib_source release];
	[g_last_lib_options release];
	[devKepler release];
	[devIntelMac1 release];
	[devIntelMac2 release];
	[devOther release];
	[g_native_io_queue_sentinel release];
	[g_native_io_file_sentinel release];
	[g_dummy_cmd_queue release];
	[g_mock_icb_sentinel release];

	[pool drain];
	puts("test_runtime passed.");
	return 0;
}
