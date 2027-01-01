// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Daniel Cook (cook0001). All Rights Reserved.
//
// Unified runtime installer for libMetal3Compat.dylib:
//   - Caller-scoped MTLGPUFamilyMac2 / MTLGPUFamilyMetal3 & NVMTLDevice supportsFeatureSet:
//     (strictly denying Apple system frameworks so Metal/QuartzCore/CoreImage never take
//      broken native Mac2/simdgroup paths)
//   - MSL 3.x shader rewriter (unpack_4x8, max_total_threads_per_threadgroup, atomic<float>, bfloat)
//   - Non-mutating MTLCompileOptions sanitizer (clamps MSL > 3.1 to 3.1, clears maxTotalThreads on Mac1)
//     plus macOS 13-15 MTLCompileOptionsInternal selector backfills when absent
//   - Fail-safe software MTLIOCommandQueue / MTLIOFileHandle fallback
//   - Fail-safe clean-room compute MTLFXSpatialScaler fallback

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>

#include "metal3_compat.h"
#include "m3c_policy.h"
#include "m3c_shader.h"
#import "m3c_io_queue.h"
#import "m3c_metalfx.h"

#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M3C_VERSION
#define M3C_VERSION "0.1.0"
#endif

enum {
	kM3CFamilyMac1            = 2001L,
	kM3CFamilyMac2            = 2002L,
	kM3CFamilyMetal3          = 5001L,
	kM3CFeatureSetMacGPU2v1   = 10005UL,
	kM3CLanguageVersion3_1    = 0x30001UL,
	kM3CMathModeSafe          = 0L,
	kM3CMathModeFast          = 2L,
	kM3CCallerCacheShift      = 7,
	kM3CCallerCacheSize       = 1 << kM3CCallerCacheShift,
	kM3CCallerCacheMask       = kM3CCallerCacheSize - 1,
};

#define kM3CCallerPcMask   ((uint64_t)0x0000FFFFFFFFFFFFULL)
#define kM3CCallerTagMask  ((uint64_t)0x7FFFFFFFFFFFFFFFULL)
#define kM3CCallerSysBit   ((uint64_t)1ULL << 63)
#define kM3CCallerMaxEpoch ((uint64_t)0x7FFFULL)

typedef const char *(*DyldImagePathFn)(const void *);
typedef BOOL (*SupportsFamilyFn)(id, SEL, long);
typedef BOOL (*SupportsFSFn)(id, SEL, unsigned long);
typedef NS_RETURNS_RETAINED id (*InitAccelFn)(__attribute__((ns_consumed)) id, SEL, unsigned int);

enum {
	kCfgPromoteMac2          = 1u << 0,
	kCfgPromoteMetal3        = 1u << 1,
	kCfgRewriteShaders       = 1u << 2,
	kCfgSanitizeOptions      = 1u << 3,
	kCfgEnableSwIO           = 1u << 4,
	kCfgForceSwIO            = 1u << 5,
	kCfgEnableSwMetalFX      = 1u << 6,
	kCfgForceSwMetalFX       = 1u << 7,
	kCfgDebugLogging         = 1u << 8,
};

enum {
	kNativeIOUnknown = 0,
	kNativeIOAvailable = 1,
	kNativeIOUseSW = 2,
	kM3CDeviceIOCacheSize = 16,
};

typedef struct M3CDeviceIOEntry {
	uint64_t key;
	int state;
} M3CDeviceIOEntry;

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static atomic_bool g_installed = false;
static atomic_uint_fast32_t g_cfg_bits = 0;

static atomic_uint_fast64_t g_family_promoted = 0;
static atomic_uint_fast64_t g_family_denied = 0;
static atomic_uint_fast64_t g_shaders_rewritten = 0;
static atomic_uint_fast64_t g_options_sanitized = 0;
static atomic_uint_fast64_t g_sw_io_queues = 0;
static atomic_uint_fast64_t g_sw_metalfx_scalers = 0;
static atomic_uint_fast64_t g_icb_guarded = 0;

static atomic_uint_fast64_t g_unload_epoch = 1;
static atomic_uint_fast64_t g_caller_cache[kM3CCallerCacheSize];
static DyldImagePathFn g_dyld_image_path_fn = NULL;
static dispatch_once_t g_dyld_once;

static atomic_bool g_nv_fs_hooked = false;
static M3CDeviceIOEntry g_device_io_cache[kM3CDeviceIOCacheSize];
static size_t g_device_io_cache_count = 0;
static atomic_uintptr_t g_orig_supports_family_imp = 0;
static atomic_uintptr_t g_orig_base_fs_imp = 0;
static atomic_uintptr_t g_orig_nv_fs_imp = 0;
static atomic_uintptr_t g_orig_init_accel_imp = 0;

static SEL g_orig_new_lib_sync = NULL;
static SEL g_orig_new_lib_async = NULL;
static SEL g_orig_new_io_queue = NULL;
static SEL g_orig_new_io_file = NULL;
static SEL g_orig_new_io_file_comp = NULL;
static SEL g_orig_new_io_handle = NULL;
static SEL g_orig_new_io_handle_comp = NULL;
static SEL g_orig_new_icb = NULL;
static SEL g_orig_mfx_supports = NULL;
static SEL g_orig_mfx_new_scaler = NULL;

static inline bool cfg_has(uint32_t bit) {
	return (atomic_load_explicit(&g_cfg_bits, memory_order_acquire) & bit) != 0;
}

static uint32_t pack_config_bits(const M3CConfig *cfg) {
	uint32_t bits = 0;
	if (cfg->promote_mac2)               bits |= kCfgPromoteMac2;
	if (cfg->promote_metal3)             bits |= kCfgPromoteMetal3;
	if (cfg->rewrite_shaders)            bits |= kCfgRewriteShaders;
	if (cfg->sanitize_compile_options)   bits |= kCfgSanitizeOptions;
	if (cfg->enable_sw_io_fallback)      bits |= kCfgEnableSwIO;
	if (cfg->force_sw_io)                bits |= kCfgForceSwIO;
	if (cfg->enable_sw_metalfx_fallback) bits |= kCfgEnableSwMetalFX;
	if (cfg->force_sw_metalfx)           bits |= kCfgForceSwMetalFX;
	if (cfg->debug_logging)              bits |= kCfgDebugLogging;
	return bits;
}

static bool env_is_one(const char *name) {
	const char *v = getenv(name);
	return v != NULL && v[0] == '1' && v[1] == '\0';
}

static bool env_is_zero(const char *name) {
	const char *v = getenv(name);
	return v != NULL && v[0] == '0' && v[1] == '\0';
}

static void on_image_removed(const struct mach_header *mh, intptr_t slide) {
	(void)mh;
	(void)slide;
	atomic_fetch_add_explicit(&g_unload_epoch, 1, memory_order_acq_rel);
	for (size_t i = 0; i < kM3CCallerCacheSize; ++i)
		atomic_store_explicit(&g_caller_cache[i], 0, memory_order_release);
}

static bool swizzle_method(Class cls, SEL orig_sel, SEL saved_sel, IMP repl, const char *fallback_enc);
static bool swizzle_direct_imp(Class cls, SEL orig_sel, bool own_only, IMP repl, atomic_uintptr_t *orig_slot);
static void hook_late_classes_locked(void);
static BOOL m3c_supports_family(id self, SEL _cmd, long family);
static BOOL m3c_base_supports_featureset(id self, SEL _cmd, unsigned long featureSet);
static BOOL m3c_nv_supports_featureset(id self, SEL _cmd, unsigned long featureSet);

static void on_image_added(const struct mach_header *mh, intptr_t slide) {
	(void)mh;
	(void)slide;
	if (!atomic_load_explicit(&g_installed, memory_order_acquire))
		return;
	pthread_mutex_lock(&g_lock);
	hook_late_classes_locked();
	pthread_mutex_unlock(&g_lock);
}

static void init_dyld_once(void) {
	dispatch_once(&g_dyld_once, ^{
		g_dyld_image_path_fn = (DyldImagePathFn)dlsym(RTLD_DEFAULT, "dyld_image_path_containing_address");
		_dyld_register_func_for_remove_image(on_image_removed);
		_dyld_register_func_for_add_image(on_image_added);
	});
}

static const char *resolve_caller_path(const void *pc) {
	if (!pc) return NULL;
	if (g_dyld_image_path_fn) return g_dyld_image_path_fn(pc);
	Dl_info di;
	di.dli_fname = NULL;
	return dladdr(pc, &di) != 0 ? di.dli_fname : NULL;
}

static size_t caller_slot(uint64_t pc) {
	uint64_t h = pc * 11400714819323198485ULL;
	return (size_t)((h >> (64 - kM3CCallerCacheShift)) & kM3CCallerCacheMask);
}

static bool is_system_caller_cached(const void *caller_pc, const char **out_path) {
	const uint64_t pc_val = (uint64_t)(uintptr_t)caller_pc;
	if (pc_val != 0 && pc_val <= kM3CCallerPcMask) {
		const uint64_t epoch = atomic_load_explicit(&g_unload_epoch, memory_order_acquire);
		if (epoch <= kM3CCallerMaxEpoch) {
			const size_t slot = caller_slot(pc_val);
			const uint64_t tag = (epoch << 48) | pc_val;
			const uint64_t entry = atomic_load_explicit(&g_caller_cache[slot], memory_order_relaxed);
			if ((entry & kM3CCallerTagMask) == tag) {
				if (out_path) *out_path = NULL;
				return (entry & kM3CCallerSysBit) != 0;
			}
			const char *path = resolve_caller_path(caller_pc);
			const bool is_sys = m3c_is_system_framework_caller(path);
			if (out_path) *out_path = path;
			if (atomic_load_explicit(&g_unload_epoch, memory_order_acquire) == epoch) {
				atomic_store_explicit(&g_caller_cache[slot], tag | (is_sys ? kM3CCallerSysBit : 0ULL), memory_order_release);
			}
			return is_sys;
		}
	}
	const char *path = resolve_caller_path(caller_pc);
	if (out_path) *out_path = path;
	return m3c_is_system_framework_caller(path);
}

// If an ANGLE-only compat shim (libAngleMetalCompat.dylib or PatcherSupportPkg's
// in-driver supportsFamily: hook) loaded after m3c_constructor and stacked itself
// above m3c_supports_family, restore m3c_supports_family as the outermost IMP
// while preserving our original g_orig_supports_family_imp. Resolve caller image
// paths outside g_lock to avoid lock-order inversion with dyld's image lock.
static void reassert_supports_family_if_needed(void) {
	if (!cfg_has(kCfgPromoteMac2))
		return;
	if (atomic_load_explicit(&g_orig_supports_family_imp, memory_order_acquire) == 0)
		return;
	Class baseDev = objc_getClass("_MTLDevice");
	if (!baseDev)
		return;
	Method m = class_getInstanceMethod(baseDev, @selector(supportsFamily:));
	if (!m)
		return;
	IMP cur = method_getImplementation(m);
	if (cur == (IMP)m3c_supports_family)
		return;
	const char *path = resolve_caller_path((const void *)cur);
	if (!path)
		return;
	const char *base = m3c_path_basename(path);
	const bool is_known_angle_shim =
		strcmp(base, "libAngleMetalCompat.dylib") == 0 ||
		strcmp(base, "AppleIntelHD5000GraphicsMTLDriver") == 0 ||
		strcmp(base, "AppleIntelHD4000GraphicsMTLDriver") == 0 ||
		strcmp(base, "AppleIntelBDWGraphicsMTLDriver") == 0 ||
		strcmp(base, "GeForceMTLDriver") == 0;
	if (is_known_angle_shim) {
		pthread_mutex_lock(&g_lock);
		if (method_getImplementation(m) == cur) {
			(void)method_setImplementation(m, (IMP)m3c_supports_family);
		}
		pthread_mutex_unlock(&g_lock);
	}
}

static void hook_nv_featureset_locked(Class cls) {
	if (!cls || atomic_load_explicit(&g_nv_fs_hooked, memory_order_relaxed))
		return;
	// Only install a dedicated hook on NVMTLDevice if it directly overrides
	// supportsFeatureSet: (otherwise _MTLDevice's hook already handles it).
	(void)swizzle_direct_imp(
		cls,
		@selector(supportsFeatureSet:),
		true,
		(IMP)m3c_nv_supports_featureset,
		&g_orig_nv_fs_imp
	);
	atomic_store_explicit(&g_nv_fs_hooked, true, memory_order_release);
}

static void ensure_nv_featureset_hooked(Class cls) {
	if (!cls || atomic_load_explicit(&g_nv_fs_hooked, memory_order_acquire))
		return;
	pthread_mutex_lock(&g_lock);
	hook_nv_featureset_locked(cls);
	pthread_mutex_unlock(&g_lock);
}

static NS_RETURNS_RETAINED id m3c_init_with_accel_port(__attribute__((ns_consumed)) id self, SEL _cmd, unsigned int port) {
	InitAccelFn orig = (InitAccelFn)atomic_load_explicit(&g_orig_init_accel_imp, memory_order_acquire);
	id res = orig ? orig(self, _cmd, port) : nil;
	if (res) {
		reassert_supports_family_if_needed();
		if (!atomic_load_explicit(&g_nv_fs_hooked, memory_order_acquire) &&
		    m3c_classify_device_class(object_getClassName(res)) == M3C_DEVICE_KEPLER) {
			ensure_nv_featureset_hooked(object_getClass(res));
		}
	}
	return res;
}

static bool is_legacy_mac1_device(id dev, M3CDeviceKind *out_kind) {
	const char *cls_name = object_getClassName(dev);
	M3CDeviceKind kind = m3c_classify_device_class(cls_name);
	if (out_kind) *out_kind = kind;
	if (kind == M3C_DEVICE_OTHER) return false;
	if (kind == M3C_DEVICE_KEPLER && !atomic_load_explicit(&g_nv_fs_hooked, memory_order_acquire)) {
		ensure_nv_featureset_hooked(object_getClass(dev));
	}

	SupportsFamilyFn orig = (SupportsFamilyFn)atomic_load_explicit(&g_orig_supports_family_imp, memory_order_acquire);
	if (!orig) return false;
	if (orig(dev, @selector(supportsFamily:), kM3CFamilyMac2)) return false;
	return orig(dev, @selector(supportsFamily:), kM3CFamilyMac1) ? true : false;
}

// ============================================================================
// MTLDevice hooks
// ============================================================================

__attribute__((noinline))
static BOOL m3c_supports_family(id self, SEL _cmd, long family) {
	void *caller_pc = __builtin_return_address(0);

	SupportsFamilyFn orig = (SupportsFamilyFn)atomic_load_explicit(&g_orig_supports_family_imp, memory_order_acquire);
	const BOOL native = orig ? orig(self, _cmd, family) : NO;
	if (native) return YES;

	const bool want_promote =
		(family == kM3CFamilyMac2 && cfg_has(kCfgPromoteMac2)) ||
		(family == kM3CFamilyMetal3 && cfg_has(kCfgPromoteMetal3));
	if (!want_promote) return NO;

	M3CDeviceKind kind = M3C_DEVICE_OTHER;
	if (!is_legacy_mac1_device(self, &kind)) return NO;

	const char *path = NULL;
	const bool is_sys = is_system_caller_cached(caller_pc, &path);
	const bool allow = !is_sys;
	uint64_t n = atomic_fetch_add_explicit(allow ? &g_family_promoted : &g_family_denied, 1, memory_order_relaxed) + 1;
	if (cfg_has(kCfgDebugLogging) && m3c_should_log_milestone(n)) {
		const char *p = path ? path : resolve_caller_path(caller_pc);
		fprintf(stderr, "[Metal3Compat] supportsFamily:%ld %s #%llu device=%s caller=%s\n",
		        family, allow ? "ALLOW" : "DENY", (unsigned long long)n,
		        object_getClassName(self), p ? m3c_path_basename(p) : "(unknown)");
	}
	return allow ? YES : NO;
}

static BOOL m3c_supports_featureset_common(
	id self,
	SEL _cmd,
	unsigned long featureSet,
	void *caller_pc,
	SupportsFSFn orig_imp
) {
	const BOOL native = orig_imp ? orig_imp(self, _cmd, featureSet) : NO;
	if (native || !cfg_has(kCfgPromoteMac2) || featureSet != kM3CFeatureSetMacGPU2v1)
		return native;

	M3CDeviceKind kind = M3C_DEVICE_OTHER;
	if (!is_legacy_mac1_device(self, &kind)) return NO;

	const char *path = NULL;
	const bool is_sys = is_system_caller_cached(caller_pc, &path);
	if (cfg_has(kCfgDebugLogging)) {
		const char *p = path ? path : resolve_caller_path(caller_pc);
		fprintf(stderr, "[Metal3Compat] supportsFeatureSet:%lu %s device=%s caller=%s\n",
		        featureSet, is_sys ? "DENY" : "ALLOW",
		        object_getClassName(self), p ? m3c_path_basename(p) : "(unknown)");
	}
	return is_sys ? NO : YES;
}

__attribute__((noinline))
static BOOL m3c_base_supports_featureset(id self, SEL _cmd, unsigned long featureSet) {
	void *caller_pc = __builtin_return_address(0);
	SupportsFSFn orig = (SupportsFSFn)atomic_load_explicit(&g_orig_base_fs_imp, memory_order_acquire);
	return m3c_supports_featureset_common(self, _cmd, featureSet, caller_pc, orig);
}

__attribute__((noinline))
static BOOL m3c_nv_supports_featureset(id self, SEL _cmd, unsigned long featureSet) {
	void *caller_pc = __builtin_return_address(0);
	SupportsFSFn orig = (SupportsFSFn)atomic_load_explicit(&g_orig_nv_fs_imp, memory_order_acquire);
	return m3c_supports_featureset_common(self, _cmd, featureSet, caller_pc, orig);
}

static unsigned int rewrite_flags_for_device(id dev) {
	if (!cfg_has(kCfgRewriteShaders)) return M3C_SHADER_REWRITE_NONE;
	M3CDeviceKind kind = M3C_DEVICE_OTHER;
	if (!is_legacy_mac1_device(dev, &kind)) return M3C_SHADER_REWRITE_NONE;
	if (kind == M3C_DEVICE_INTEL_MAC1) return M3C_SHADER_REWRITE_ALL_INTEL_MAC1;
	if (kind == M3C_DEVICE_KEPLER) return M3C_SHADER_REWRITE_ALL_KEPLER;
	return M3C_SHADER_REWRITE_NONE;
}

static NSString *maybe_rewrite_source(id dev, NSString *source) {
	if (!source) return source;
	unsigned int flags = rewrite_flags_for_device(dev);
	if (flags == M3C_SHADER_REWRITE_NONE) return source;

	const char *utf8 = source.UTF8String;
	if (!utf8) return source;

	size_t out_len = 0;
	unsigned int applied = 0;
	char *rewritten = m3c_rewrite_metal_shader_source(utf8, flags, &out_len, &applied);
	if (!rewritten) return source;

	NSString *res = [[NSString alloc] initWithBytes:rewritten length:out_len encoding:NSUTF8StringEncoding];
	free(rewritten);
	if (!res) return source;

	uint64_t n = atomic_fetch_add_explicit(&g_shaders_rewritten, 1, memory_order_relaxed) + 1;
	if (cfg_has(kCfgDebugLogging) && m3c_should_log_milestone(n)) {
		fprintf(stderr, "[Metal3Compat] rewriteShader #%llu device=%s flags=0x%x\n",
		        (unsigned long long)n, object_getClassName(dev), applied);
	}
	return res;
}

static MTLCompileOptions *maybe_sanitize_options(id dev, MTLCompileOptions *options) {
	if (!options || !cfg_has(kCfgSanitizeOptions)) return options;
	M3CDeviceKind kind = M3C_DEVICE_OTHER;
	if (!is_legacy_mac1_device(dev, &kind)) return options;

	SEL langGet = @selector(languageVersion);
	SEL langSet = @selector(setLanguageVersion:);
	BOOL clampLang = NO;
	if ([options respondsToSelector:langGet] && [options respondsToSelector:langSet]) {
		if (((unsigned long (*)(id, SEL))objc_msgSend)(options, langGet) > kM3CLanguageVersion3_1)
			clampLang = YES;
	}
	BOOL clearMaxTG = NO;
	SEL mtgGet = sel_registerName("maxTotalThreadsPerThreadgroup");
	SEL mtgSet = sel_registerName("setMaxTotalThreadsPerThreadgroup:");
	if ([options respondsToSelector:mtgGet] && [options respondsToSelector:mtgSet]) {
		if (((NSUInteger (*)(id, SEL))objc_msgSend)(options, mtgGet) != 0)
			clearMaxTG = YES;
	}
	BOOL clearReqTG = NO;
	SEL reqGet = sel_registerName("requiredThreadsPerThreadgroup");
	SEL reqSet = sel_registerName("setRequiredThreadsPerThreadgroup:");
	if ([options respondsToSelector:reqGet] && [options respondsToSelector:reqSet]) {
#if defined(__x86_64__)
		MTLSize rtg = ((MTLSize (*)(id, SEL))objc_msgSend_stret)(options, reqGet);
#else
		MTLSize rtg = ((MTLSize (*)(id, SEL))objc_msgSend)(options, reqGet);
#endif
		if (rtg.width != 0 || rtg.height != 0 || rtg.depth != 0)
			clearReqTG = YES;
	}

	if (!clampLang && !clearMaxTG && !clearReqTG) return options;
	if (![options respondsToSelector:@selector(copyWithZone:)]) return options;

	MTLCompileOptions *copy = [options copy];
	if (!copy) return options;
	if (clampLang && [copy respondsToSelector:langSet]) {
		((void (*)(id, SEL, MTLLanguageVersion))objc_msgSend)(copy, langSet, (MTLLanguageVersion)kM3CLanguageVersion3_1);
	}
	if (clearMaxTG && [copy respondsToSelector:mtgSet]) {
		((void (*)(id, SEL, NSUInteger))objc_msgSend)(copy, mtgSet, 0);
	}
	if (clearReqTG && [copy respondsToSelector:reqSet]) {
		MTLSize zero = { 0, 0, 0 };
		((void (*)(id, SEL, MTLSize))objc_msgSend)(copy, reqSet, zero);
	}
	uint64_t n = atomic_fetch_add_explicit(&g_options_sanitized, 1, memory_order_relaxed) + 1;
	if (cfg_has(kCfgDebugLogging) && m3c_should_log_milestone(n)) {
		fprintf(stderr, "[Metal3Compat] sanitizeOptions #%llu device=%s clampLang=%d clearMaxTG=%d clearReqTG=%d\n",
		        (unsigned long long)n, object_getClassName(dev),
		        clampLang ? 1 : 0, clearMaxTG ? 1 : 0, clearReqTG ? 1 : 0);
	}
	return copy;
}

static NS_RETURNS_RETAINED id m3c_new_library_sync(id self, SEL _cmd, NSString *source, MTLCompileOptions *options, NSError *__autoreleasing *error) {
	(void)_cmd;
	NSString *src = maybe_rewrite_source(self, source);
	MTLCompileOptions *opts = maybe_sanitize_options(self, options);
	typedef NS_RETURNS_RETAINED id (*Fn)(id, SEL, id, id, NSError *__autoreleasing *);
	return ((Fn)objc_msgSend)(self, g_orig_new_lib_sync, src, opts, error);
}

static void m3c_new_library_async(id self, SEL _cmd, NSString *source, MTLCompileOptions *options, MTLNewLibraryCompletionHandler handler) {
	(void)_cmd;
	NSString *src = maybe_rewrite_source(self, source);
	MTLCompileOptions *opts = maybe_sanitize_options(self, options);
	typedef void (*Fn)(id, SEL, id, id, id);
	((Fn)objc_msgSend)(self, g_orig_new_lib_async, src, opts, handler);
}

// ============================================================================
// MTLIOCommandQueue / MTLIOFileHandle fallback hooks
// ============================================================================

static uint64_t device_io_key(id dev) {
	if (!dev) return 0;
	SEL regSel = @selector(registryID);
	if ([dev respondsToSelector:regSel]) {
		uint64_t rid = ((uint64_t (*)(id, SEL))objc_msgSend)(dev, regSel);
		if (rid != 0) return rid;
	}
	return (uint64_t)(uintptr_t)dev;
}

static int get_device_io_state(id dev) {
	const uint64_t key = device_io_key(dev);
	if (key == 0) return kNativeIOUnknown;
	int st = kNativeIOUnknown;
	pthread_mutex_lock(&g_lock);
	for (size_t i = 0; i < g_device_io_cache_count; ++i) {
		if (g_device_io_cache[i].key == key) {
			st = g_device_io_cache[i].state;
			break;
		}
	}
	pthread_mutex_unlock(&g_lock);
	return st;
}

static void set_device_io_state(id dev, int state) {
	const uint64_t key = device_io_key(dev);
	if (key == 0) return;
	pthread_mutex_lock(&g_lock);
	for (size_t i = 0; i < g_device_io_cache_count; ++i) {
		if (g_device_io_cache[i].key == key) {
			g_device_io_cache[i].state = state;
			pthread_mutex_unlock(&g_lock);
			return;
		}
	}
	if (g_device_io_cache_count < kM3CDeviceIOCacheSize) {
		g_device_io_cache[g_device_io_cache_count].key = key;
		g_device_io_cache[g_device_io_cache_count].state = state;
		++g_device_io_cache_count;
	} else {
		memmove(&g_device_io_cache[0], &g_device_io_cache[1],
		        (kM3CDeviceIOCacheSize - 1) * sizeof(g_device_io_cache[0]));
		g_device_io_cache[kM3CDeviceIOCacheSize - 1].key = key;
		g_device_io_cache[kM3CDeviceIOCacheSize - 1].state = state;
	}
	pthread_mutex_unlock(&g_lock);
}

// Keep MTLIOFileHandle and MTLIOCommandQueue paired per device so heterogeneous
// GPUs (e.g., legacy Mac1 + native Mac2) never cross-contaminate native vs SW IO.
static bool should_use_sw_io_for_handle(id dev) {
	if (cfg_has(kCfgForceSwIO)) return true;
	if (!cfg_has(kCfgEnableSwIO)) return false;

	const int st = get_device_io_state(dev);
	if (st == kNativeIOUseSW) return true;
	if (st == kNativeIOAvailable) return false;

	if (is_legacy_mac1_device(dev, NULL) && g_orig_new_io_queue &&
	    [dev respondsToSelector:g_orig_new_io_queue]) {
		typedef NS_RETURNS_RETAINED id (*Fn)(id, SEL, id, NSError *__autoreleasing *);
		MTLIOCommandQueueDescriptor *probeDesc = [MTLIOCommandQueueDescriptor new];
		NSError *probeErr = nil;
		id probeQ = ((Fn)objc_msgSend)(dev, g_orig_new_io_queue, probeDesc, &probeErr);
		const int resolved = probeQ ? kNativeIOAvailable : kNativeIOUseSW;
		set_device_io_state(dev, resolved);
		return resolved == kNativeIOUseSW;
	}
	return false;
}

static NS_RETURNS_RETAINED id<MTLIOCommandQueue> m3c_new_io_queue(id self, SEL _cmd, MTLIOCommandQueueDescriptor *desc, NSError *__autoreleasing *error) {
	(void)_cmd;
	const bool forceSw = cfg_has(kCfgForceSwIO);
	const bool enableSw = cfg_has(kCfgEnableSwIO);
	if (!forceSw && g_orig_new_io_queue && [self respondsToSelector:g_orig_new_io_queue]) {
		typedef NS_RETURNS_RETAINED id (*Fn)(id, SEL, id, NSError *__autoreleasing *);
		NSError *nativeErr = nil;
		id native = ((Fn)objc_msgSend)(self, g_orig_new_io_queue, desc, &nativeErr);
		if (native) {
			set_device_io_state(self, kNativeIOAvailable);
			return native;
		}
		if (!enableSw) {
			if (error) *error = nativeErr;
			return nil;
		}
		set_device_io_state(self, kNativeIOUseSW);
	}
	if (!enableSw && !forceSw) return nil;
	id<MTLIOCommandQueue> sw = [[M3CIOCommandQueue alloc] initWithDevice:self descriptor:desc error:error];
	if (sw) atomic_fetch_add_explicit(&g_sw_io_queues, 1, memory_order_relaxed);
	return sw;
}

static NS_RETURNS_RETAINED id<MTLIOFileHandle> m3c_new_io_file_common(id self, SEL origSel, NSURL *url, NSError *__autoreleasing *error) {
	const bool forceSw = cfg_has(kCfgForceSwIO);
	const bool enableSw = cfg_has(kCfgEnableSwIO);
	if (!should_use_sw_io_for_handle(self) && origSel && [self respondsToSelector:origSel]) {
		typedef NS_RETURNS_RETAINED id (*Fn)(id, SEL, id, NSError *__autoreleasing *);
		NSError *nativeErr = nil;
		id native = ((Fn)objc_msgSend)(self, origSel, url, &nativeErr);
		if (native) return native;
		if (!enableSw) {
			if (error) *error = nativeErr;
			return nil;
		}
	}
	if (!enableSw && !forceSw) return nil;
	return [[M3CIOFileHandle alloc] initWithURL:url compressed:NO compressionMethod:MTLIOCompressionMethodLZFSE error:error];
}

static NS_RETURNS_RETAINED id<MTLIOFileHandle> m3c_new_io_file_comp_common(id self, SEL origSel, NSURL *url, MTLIOCompressionMethod method, NSError *__autoreleasing *error) {
	const bool forceSw = cfg_has(kCfgForceSwIO);
	const bool enableSw = cfg_has(kCfgEnableSwIO);
	if (!should_use_sw_io_for_handle(self) && origSel && [self respondsToSelector:origSel]) {
		typedef NS_RETURNS_RETAINED id (*Fn)(id, SEL, id, MTLIOCompressionMethod, NSError *__autoreleasing *);
		NSError *nativeErr = nil;
		id native = ((Fn)objc_msgSend)(self, origSel, url, method, &nativeErr);
		if (native) return native;
		if (!enableSw) {
			if (error) *error = nativeErr;
			return nil;
		}
	}
	if (!enableSw && !forceSw) return nil;
	return [[M3CIOFileHandle alloc] initWithURL:url compressed:YES compressionMethod:method error:error];
}

static NS_RETURNS_RETAINED id<MTLIOFileHandle> m3c_new_io_file(id self, SEL _cmd, NSURL *url, NSError *__autoreleasing *error) {
	(void)_cmd;
	return m3c_new_io_file_common(self, g_orig_new_io_file, url, error);
}

static NS_RETURNS_RETAINED id<MTLIOFileHandle> m3c_new_io_file_comp(id self, SEL _cmd, NSURL *url, MTLIOCompressionMethod method, NSError *__autoreleasing *error) {
	(void)_cmd;
	return m3c_new_io_file_comp_common(self, g_orig_new_io_file_comp, url, method, error);
}

static NS_RETURNS_RETAINED id<MTLIOFileHandle> m3c_new_io_handle(id self, SEL _cmd, NSURL *url, NSError *__autoreleasing *error) {
	(void)_cmd;
	return m3c_new_io_file_common(self, g_orig_new_io_handle, url, error);
}

static NS_RETURNS_RETAINED id<MTLIOFileHandle> m3c_new_io_handle_comp(id self, SEL _cmd, NSURL *url, MTLIOCompressionMethod method, NSError *__autoreleasing *error) {
	(void)_cmd;
	return m3c_new_io_file_comp_common(self, g_orig_new_io_handle_comp, url, method, error);
}

// ============================================================================
// Defensive Indirect Command Buffer (ICB) guard for promoted Mac1 devices
// ============================================================================

static NS_RETURNS_RETAINED id<MTLIndirectCommandBuffer> m3c_new_icb(
	id self,
	SEL _cmd,
	MTLIndirectCommandBufferDescriptor *desc,
	NSUInteger maxCount,
	MTLResourceOptions options
) {
	(void)_cmd;
	if (!g_orig_new_icb || ![self respondsToSelector:g_orig_new_icb]) return nil;
	typedef NS_RETURNS_RETAINED id (*Fn)(id, SEL, id, NSUInteger, MTLResourceOptions);
	if (is_legacy_mac1_device(self, NULL)) {
		// MTLIOAccelDevice forwards newIndirectCommandBufferWithDescriptor:maxCommandCount:options:
		// to internal selector newIndirectCommandBufferWithDescriptor:maxCount:options:, which
		// legacy 3802 Mac1 drivers (e.g., NVMTLDevice) do not implement. Guard legacy Mac1 devices
		// only, leaving native Mac2 Intel (MTLIGAccelDevice) and other GPUs untouched.
		SEL internalSel = sel_registerName("newIndirectCommandBufferWithDescriptor:maxCount:options:");
		if (![self respondsToSelector:internalSel]) {
			uint64_t n = atomic_fetch_add_explicit(&g_icb_guarded, 1, memory_order_relaxed) + 1;
			if (cfg_has(kCfgDebugLogging) && m3c_should_log_milestone(n)) {
				fprintf(stderr, "[Metal3Compat] guardICB #%llu device=%s (missing maxCount: selector)\n",
				        (unsigned long long)n, object_getClassName(self));
			}
			return nil;
		}
		@try {
			return ((Fn)objc_msgSend)(self, g_orig_new_icb, desc, maxCount, options);
		} @catch (NSException *ex) {
			uint64_t n = atomic_fetch_add_explicit(&g_icb_guarded, 1, memory_order_relaxed) + 1;
			if (cfg_has(kCfgDebugLogging) && m3c_should_log_milestone(n)) {
				fprintf(stderr, "[Metal3Compat] guardICB #%llu device=%s caught=%s\n",
				        (unsigned long long)n, object_getClassName(self),
				        ex.name ? ex.name.UTF8String : "(unknown)");
			}
			return nil;
		}
	}
	return ((Fn)objc_msgSend)(self, g_orig_new_icb, desc, maxCount, options);
}

// ============================================================================
// MetalFX Spatial Scaler fallback hooks
// ============================================================================

static BOOL m3c_metalfx_supports_device(id self, SEL _cmd, id<MTLDevice> device) {
	(void)_cmd;
	const bool forceSw = cfg_has(kCfgForceSwMetalFX);
	const bool enableSw = cfg_has(kCfgEnableSwMetalFX);
	if (!forceSw && g_orig_mfx_supports) {
		typedef BOOL (*Fn)(id, SEL, id);
		if (((Fn)objc_msgSend)(self, g_orig_mfx_supports, device))
			return YES;
	}
	if (enableSw || forceSw) {
		return [M3CSpatialScaler supportsDevice:device];
	}
	return NO;
}

static NS_RETURNS_RETAINED id<MTLFXSpatialScaler> m3c_metalfx_new_scaler(id self, SEL _cmd, id<MTLDevice> device) {
	(void)_cmd;
	const bool forceSw = cfg_has(kCfgForceSwMetalFX);
	const bool enableSw = cfg_has(kCfgEnableSwMetalFX);
	if (!forceSw && g_orig_mfx_new_scaler) {
		typedef NS_RETURNS_RETAINED id (*Fn)(id, SEL, id);
		id native = ((Fn)objc_msgSend)(self, g_orig_mfx_new_scaler, device);
		if (native) return native;
	}
	if (enableSw || forceSw) {
		id<MTLFXSpatialScaler> sw = [[M3CSpatialScaler alloc] initWithDevice:device descriptor:self error:nil];
		if (sw) atomic_fetch_add_explicit(&g_sw_metalfx_scalers, 1, memory_order_relaxed);
		return sw;
	}
	return nil;
}

// ============================================================================
// Missing MTLCompileOptionsInternal macOS 13-15 selector backfills
// ============================================================================

static void m3c_set_math_mode(id self, SEL _cmd, long mode) {
	(void)_cmd;
	SEL s = sel_registerName("setFastMathEnabled:");
	if ([self respondsToSelector:s]) {
		((void (*)(id, SEL, BOOL))objc_msgSend)(self, s, mode == kM3CMathModeFast ? YES : NO);
	}
}
static long m3c_get_math_mode(id self, SEL _cmd) {
	(void)_cmd;
	SEL s = sel_registerName("fastMathEnabled");
	if ([self respondsToSelector:s]) {
		return ((BOOL (*)(id, SEL))objc_msgSend)(self, s) ? kM3CMathModeFast : kM3CMathModeSafe;
	}
	return kM3CMathModeSafe;
}
static void m3c_set_long_noop(id self, SEL _cmd, long v) { (void)self; (void)_cmd; (void)v; }
static long m3c_get_long_zero(id self, SEL _cmd) { (void)self; (void)_cmd; return 0L; }
static void m3c_set_ulong_noop(id self, SEL _cmd, unsigned long v) { (void)self; (void)_cmd; (void)v; }
static unsigned long m3c_get_ulong_zero(id self, SEL _cmd) { (void)self; (void)_cmd; return 0UL; }
static void m3c_set_bool_noop(id self, SEL _cmd, BOOL v) { (void)self; (void)_cmd; (void)v; }
static BOOL m3c_get_bool_no(id self, SEL _cmd) { (void)self; (void)_cmd; return NO; }
static void m3c_set_mtlsize_noop(id self, SEL _cmd, MTLSize sz) { (void)self; (void)_cmd; (void)sz; }
static MTLSize m3c_get_mtlsize_zero(id self, SEL _cmd) { (void)self; (void)_cmd; return MTLSizeMake(0, 0, 0); }

static void install_missing_method(Class cls, const char *sel_name, IMP imp, const char *enc) {
	SEL s = sel_registerName(sel_name);
	if (class_getInstanceMethod(cls, s) == NULL)
		(void)class_addMethod(cls, s, imp, enc);
}

static Method find_own_method(Class cls, SEL sel) {
	unsigned int count = 0;
	Method *methods = class_copyMethodList(cls, &count);
	Method found = NULL;
	for (unsigned int i = 0; i < count; ++i) {
		if (method_getName(methods[i]) == sel) {
			found = methods[i];
			break;
		}
	}
	free(methods);
	return found;
}

static bool swizzle_direct_imp(Class cls, SEL orig_sel, bool own_only, IMP repl, atomic_uintptr_t *orig_slot) {
	if (!cls || !orig_slot) return false;
	if (atomic_load_explicit(orig_slot, memory_order_acquire) != 0) return true;
	Method m = own_only ? find_own_method(cls, orig_sel) : class_getInstanceMethod(cls, orig_sel);
	if (!m) return false;
	IMP orig_imp = method_getImplementation(m);
	if (!orig_imp || orig_imp == repl) return false;
	atomic_store_explicit(orig_slot, (uintptr_t)orig_imp, memory_order_release);
	(void)method_setImplementation(m, repl);
	return true;
}

static bool swizzle_method(Class cls, SEL orig_sel, SEL saved_sel, IMP repl, const char *fallback_enc) {
	if (!cls) return false;
	if (find_own_method(cls, saved_sel) != NULL) return true;
	Method m = class_getInstanceMethod(cls, orig_sel);
	if (!m) return false;
	IMP orig_imp = method_getImplementation(m);
	if (!orig_imp) return false;
	const char *enc = method_getTypeEncoding(m) ?: fallback_enc;
	if (!class_addMethod(cls, saved_sel, orig_imp, enc)) return false;
	if (!class_addMethod(cls, orig_sel, repl, enc))
		(void)method_setImplementation(m, repl);
	return true;
}

static void install_compile_options_backfills(void) {
	Class co = objc_getClass("MTLCompileOptionsInternal");
	if (!co) return;
	install_missing_method(co, "setMathMode:", (IMP)m3c_set_math_mode, "v@:q");
	install_missing_method(co, "mathMode", (IMP)m3c_get_math_mode, "q@:");
	install_missing_method(co, "setMathFloatingPointFunctions:", (IMP)m3c_set_long_noop, "v@:q");
	install_missing_method(co, "mathFloatingPointFunctions", (IMP)m3c_get_long_zero, "q@:");
	install_missing_method(co, "setOptimizationLevel:", (IMP)m3c_set_long_noop, "v@:q");
	install_missing_method(co, "optimizationLevel", (IMP)m3c_get_long_zero, "q@:");
	install_missing_method(co, "setMaxTotalThreadsPerThreadgroup:", (IMP)m3c_set_ulong_noop, "v@:Q");
	install_missing_method(co, "maxTotalThreadsPerThreadgroup", (IMP)m3c_get_ulong_zero, "Q@:");
	install_missing_method(co, "setEnableLogging:", (IMP)m3c_set_bool_noop, "v@:c");
	install_missing_method(co, "enableLogging", (IMP)m3c_get_bool_no, "c@:");
	install_missing_method(co, "setAllowReferencingUndefinedSymbols:", (IMP)m3c_set_bool_noop, "v@:c");
	install_missing_method(co, "allowReferencingUndefinedSymbols", (IMP)m3c_get_bool_no, "c@:");
	install_missing_method(co, "setCompileSymbolVisibility:", (IMP)m3c_set_long_noop, "v@:q");
	install_missing_method(co, "compileSymbolVisibility", (IMP)m3c_get_long_zero, "q@:");
	install_missing_method(co, "setRequiredThreadsPerThreadgroup:", (IMP)m3c_set_mtlsize_noop, "v@:{?=QQQ}");
	install_missing_method(co, "requiredThreadsPerThreadgroup", (IMP)m3c_get_mtlsize_zero, "{?=QQQ}@:");
}

// ============================================================================
// Public C API
// ============================================================================

const char *m3c_version(void) {
	return M3C_VERSION;
}

static void hook_late_classes_locked(void) {
	Class nvDev = objc_getClass("NVMTLDevice");
	if (nvDev) {
		hook_nv_featureset_locked(nvDev);
	}
	Class mfxDesc = objc_getClass("MTLFXSpatialScalerDescriptor");
	if (mfxDesc) {
		(void)swizzle_method(object_getClass(mfxDesc), @selector(supportsDevice:), g_orig_mfx_supports, (IMP)m3c_metalfx_supports_device, "c@:@");
		(void)swizzle_method(mfxDesc, @selector(newSpatialScalerWithDevice:), g_orig_mfx_new_scaler, (IMP)m3c_metalfx_new_scaler, "@@:@");
	}
}

bool m3c_install_with_config(const M3CConfig *cfg) {
	if (!cfg) return false;
	if (env_is_one(METAL3_COMPAT_DISABLE_ENV)) return false;

	init_dyld_once();

	pthread_mutex_lock(&g_lock);
	atomic_store_explicit(&g_cfg_bits, pack_config_bits(cfg), memory_order_release);
	g_device_io_cache_count = 0;

	if (!g_orig_new_lib_sync)        g_orig_new_lib_sync        = sel_registerName("_m3c_orig_newLibraryWithSource:options:error:");
	if (!g_orig_new_lib_async)       g_orig_new_lib_async       = sel_registerName("_m3c_orig_newLibraryWithSource:options:completionHandler:");
	if (!g_orig_new_io_queue)        g_orig_new_io_queue        = sel_registerName("_m3c_orig_newIOCommandQueueWithDescriptor:error:");
	if (!g_orig_new_io_file)         g_orig_new_io_file         = sel_registerName("_m3c_orig_newIOFileHandleWithURL:error:");
	if (!g_orig_new_io_file_comp)    g_orig_new_io_file_comp    = sel_registerName("_m3c_orig_newIOFileHandleWithURL:compressionMethod:error:");
	if (!g_orig_new_io_handle)       g_orig_new_io_handle       = sel_registerName("_m3c_orig_newIOHandleWithURL:error:");
	if (!g_orig_new_io_handle_comp)  g_orig_new_io_handle_comp  = sel_registerName("_m3c_orig_newIOHandleWithURL:compressionMethod:error:");
	if (!g_orig_new_icb)             g_orig_new_icb             = sel_registerName("_m3c_orig_newIndirectCommandBufferWithDescriptor:maxCommandCount:options:");
	if (!g_orig_mfx_supports)        g_orig_mfx_supports        = sel_registerName("_m3c_orig_supportsDevice:");
	if (!g_orig_mfx_new_scaler)      g_orig_mfx_new_scaler      = sel_registerName("_m3c_orig_newSpatialScalerWithDevice:");

	Class baseDev = objc_getClass("_MTLDevice");
	bool ok = swizzle_direct_imp(baseDev, @selector(supportsFamily:), false, (IMP)m3c_supports_family, &g_orig_supports_family_imp);
	if (ok) {
		(void)swizzle_direct_imp(baseDev, @selector(supportsFeatureSet:), false, (IMP)m3c_base_supports_featureset, &g_orig_base_fs_imp);
		(void)swizzle_method(baseDev, @selector(newLibraryWithSource:options:error:), g_orig_new_lib_sync, (IMP)m3c_new_library_sync, "@@:@@^@");
		(void)swizzle_method(baseDev, @selector(newLibraryWithSource:options:completionHandler:), g_orig_new_lib_async, (IMP)m3c_new_library_async, "v@:@@@");

		Class ioDev = objc_getClass("MTLIOAccelDevice") ?: baseDev;
		(void)swizzle_direct_imp(ioDev, sel_registerName("initWithAcceleratorPort:"), false, (IMP)m3c_init_with_accel_port, &g_orig_init_accel_imp);
		(void)swizzle_method(ioDev, @selector(newIOCommandQueueWithDescriptor:error:), g_orig_new_io_queue, (IMP)m3c_new_io_queue, "@@:@^@");
		(void)swizzle_method(ioDev, @selector(newIOFileHandleWithURL:error:), g_orig_new_io_file, (IMP)m3c_new_io_file, "@@:@^@");
		(void)swizzle_method(ioDev, @selector(newIOFileHandleWithURL:compressionMethod:error:), g_orig_new_io_file_comp, (IMP)m3c_new_io_file_comp, "@@:@q^@");
		(void)swizzle_method(ioDev, sel_registerName("newIOHandleWithURL:error:"), g_orig_new_io_handle, (IMP)m3c_new_io_handle, "@@:@^@");
		(void)swizzle_method(ioDev, sel_registerName("newIOHandleWithURL:compressionMethod:error:"), g_orig_new_io_handle_comp, (IMP)m3c_new_io_handle_comp, "@@:@q^@");
		(void)swizzle_method(ioDev, @selector(newIndirectCommandBufferWithDescriptor:maxCommandCount:options:), g_orig_new_icb, (IMP)m3c_new_icb, "@@:@QQ");

		install_compile_options_backfills();
		hook_late_classes_locked();

		atomic_store_explicit(&g_installed, true, memory_order_release);
	}

	pthread_mutex_unlock(&g_lock);
	return ok;
}

bool m3c_install_for_process(const char *proc_name) {
	if (env_is_one(METAL3_COMPAT_DISABLE_ENV)) return false;

	const bool explicit_enable = env_is_one(METAL3_COMPAT_ENABLE_ENV);
	const char *apps = getenv(METAL3_COMPAT_APPS_ENV);
	if (!explicit_enable && !m3c_process_matches_allowlist(proc_name, apps))
		return false;

	M3CConfig cfg = {
		.promote_mac2               = !env_is_zero(METAL3_COMPAT_PROMOTE_MAC2_ENV),
		.promote_metal3             = env_is_one(METAL3_COMPAT_PROMOTE_M3_ENV),
		.rewrite_shaders            = true,
		.sanitize_compile_options   = true,
		.enable_sw_io_fallback      = true,
		.force_sw_io                = env_is_one(METAL3_COMPAT_FORCE_SW_IO_ENV),
		.enable_sw_metalfx_fallback = true,
		.force_sw_metalfx           = env_is_one(METAL3_COMPAT_FORCE_SW_MFX_ENV),
		.debug_logging              = env_is_one(METAL3_COMPAT_DEBUG_ENV),
	};
	return m3c_install_with_config(&cfg);
}

bool m3c_is_installed(void) {
	return atomic_load_explicit(&g_installed, memory_order_acquire);
}

void m3c_get_stats(M3CStats *out_stats) {
	if (!out_stats) return;
	out_stats->family_promoted            = atomic_load_explicit(&g_family_promoted, memory_order_relaxed);
	out_stats->family_denied              = atomic_load_explicit(&g_family_denied, memory_order_relaxed);
	out_stats->shaders_rewritten          = atomic_load_explicit(&g_shaders_rewritten, memory_order_relaxed);
	out_stats->options_sanitized          = atomic_load_explicit(&g_options_sanitized, memory_order_relaxed);
	out_stats->sw_io_queues_created       = atomic_load_explicit(&g_sw_io_queues, memory_order_relaxed);
	out_stats->sw_metalfx_scalers_created = atomic_load_explicit(&g_sw_metalfx_scalers, memory_order_relaxed);
}

__attribute__((constructor))
static void m3c_constructor(void) {
	(void)m3c_install_for_process(getprogname());
}
