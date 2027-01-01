// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Daniel Cook (cook0001). All Rights Reserved.
//
// Standalone C11 MSL 3.x -> Metal 3802 shader source rewriter and polyfill injector.
// Handles:
//   1. Intel Mac1 unpack_{snorm,unorm}4x8_to_float bitwise replacements
//   2. [[max_total_threads_per_threadgroup(N)]] stripping (multi-attribute safe)
//   3. MSL 3.0 atomic<float> / atomic_float software CAS polyfill over atomic<uint>
//   4. MSL 3.1 bfloat / bfloat2 / bfloat3 / bfloat4 software IEEE 754 bf16 polyfill

#include "m3c_shader.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static const char kIncludeMetalStdlib[] = "#include <metal_stdlib>\n";

static const char kSnormSentinel[] = "_m3c_unpack_snorm4x8_to_float";
static const char kUnormSentinel[] = "_m3c_unpack_unorm4x8_to_float";
static const char kAtomicFloatSentinel[] = "_m3c_atomic_float";
static const char kBfloatSentinel[] = "_m3c_bfloat";

static const char kSnormHelper[] =
	"inline metal::float4 _m3c_unpack_snorm4x8_to_float(uint x) {\n"
	"  metal::uint4 u = metal::uint4(x & 0xffu, (x >> 8u) & 0xffu, (x >> 16u) & 0xffu, x >> 24u);\n"
	"  metal::int4 b = metal::int4(u) - metal::int4((u & 0x80u) << 1u);\n"
	"  return metal::max(metal::float4(b) / 127.0f, -1.0f);\n"
	"}\n";

static const char kUnormHelper[] =
	"inline metal::float4 _m3c_unpack_unorm4x8_to_float(uint x) {\n"
	"  metal::uint4 u = metal::uint4(x & 0xffu, (x >> 8u) & 0xffu, (x >> 16u) & 0xffu, x >> 24u);\n"
	"  return metal::float4(u) / 255.0f;\n"
	"}\n";

// Type-safe 4-byte wrapper in namespace metal so ADL resolves all standard
// atomic_*_explicit calls on atomic<float> without colliding with atomic<uint/int>.
static const char kAtomicFloatHelper[] =
	"namespace metal {\n"
	"struct _m3c_atomic_float { metal::atomic<uint> _bits; };\n"
	"inline float atomic_load_explicit(device const _m3c_atomic_float *o, memory_order m) {\n"
	"  (void)m;\n"
	"  return as_type<float>(atomic_load_explicit(&const_cast<device _m3c_atomic_float *>(o)->_bits, memory_order_relaxed));\n"
	"}\n"
	"inline float atomic_load_explicit(threadgroup const _m3c_atomic_float *o, memory_order m) {\n"
	"  (void)m;\n"
	"  return as_type<float>(atomic_load_explicit(&const_cast<threadgroup _m3c_atomic_float *>(o)->_bits, memory_order_relaxed));\n"
	"}\n"
	"inline void atomic_store_explicit(device _m3c_atomic_float *o, float v, memory_order m) {\n"
	"  (void)m;\n"
	"  atomic_store_explicit(&o->_bits, as_type<uint>(v), memory_order_relaxed);\n"
	"}\n"
	"inline void atomic_store_explicit(threadgroup _m3c_atomic_float *o, float v, memory_order m) {\n"
	"  (void)m;\n"
	"  atomic_store_explicit(&o->_bits, as_type<uint>(v), memory_order_relaxed);\n"
	"}\n"
	"inline float atomic_exchange_explicit(device _m3c_atomic_float *o, float v, memory_order m) {\n"
	"  (void)m;\n"
	"  return as_type<float>(atomic_exchange_explicit(&o->_bits, as_type<uint>(v), memory_order_relaxed));\n"
	"}\n"
	"inline float atomic_exchange_explicit(threadgroup _m3c_atomic_float *o, float v, memory_order m) {\n"
	"  (void)m;\n"
	"  return as_type<float>(atomic_exchange_explicit(&o->_bits, as_type<uint>(v), memory_order_relaxed));\n"
	"}\n"
	"inline bool atomic_compare_exchange_weak_explicit(device _m3c_atomic_float *o, thread float *exp, float des, memory_order s, memory_order f) {\n"
	"  (void)s; (void)f;\n"
	"  uint eu = as_type<uint>(*exp);\n"
	"  bool ok = atomic_compare_exchange_weak_explicit(&o->_bits, &eu, as_type<uint>(des), memory_order_relaxed, memory_order_relaxed);\n"
	"  *exp = as_type<float>(eu);\n"
	"  return ok;\n"
	"}\n"
	"inline bool atomic_compare_exchange_weak_explicit(threadgroup _m3c_atomic_float *o, thread float *exp, float des, memory_order s, memory_order f) {\n"
	"  (void)s; (void)f;\n"
	"  uint eu = as_type<uint>(*exp);\n"
	"  bool ok = atomic_compare_exchange_weak_explicit(&o->_bits, &eu, as_type<uint>(des), memory_order_relaxed, memory_order_relaxed);\n"
	"  if (!ok) eu = atomic_load_explicit(&o->_bits, memory_order_relaxed);\n"
	"  *exp = as_type<float>(eu);\n"
	"  return ok;\n"
	"}\n"
	"inline float atomic_fetch_add_explicit(device _m3c_atomic_float *o, float v, memory_order m) {\n"
	"  (void)m;\n"
	"  while (true) {\n"
	"    uint old = atomic_load_explicit(&o->_bits, memory_order_relaxed);\n"
	"    uint exp = old;\n"
	"    if (atomic_compare_exchange_weak_explicit(&o->_bits, &exp, as_type<uint>(as_type<float>(old) + v), memory_order_relaxed, memory_order_relaxed))\n"
	"      return as_type<float>(old);\n"
	"  }\n"
	"}\n"
	"inline float atomic_fetch_add_explicit(threadgroup _m3c_atomic_float *o, float v, memory_order m) {\n"
	"  (void)m;\n"
	"  while (true) {\n"
	"    uint old = atomic_load_explicit(&o->_bits, memory_order_relaxed);\n"
	"    uint exp = old;\n"
	"    if (atomic_compare_exchange_weak_explicit(&o->_bits, &exp, as_type<uint>(as_type<float>(old) + v), memory_order_relaxed, memory_order_relaxed))\n"
	"      return as_type<float>(old);\n"
	"  }\n"
	"}\n"
	"inline float atomic_fetch_sub_explicit(device _m3c_atomic_float *o, float v, memory_order m) {\n"
	"  return atomic_fetch_add_explicit(o, -v, m);\n"
	"}\n"
	"inline float atomic_fetch_sub_explicit(threadgroup _m3c_atomic_float *o, float v, memory_order m) {\n"
	"  return atomic_fetch_add_explicit(o, -v, m);\n"
	"}\n"
	"inline float atomic_fetch_min_explicit(device _m3c_atomic_float *o, float v, memory_order m) {\n"
	"  (void)m;\n"
	"  while (true) {\n"
	"    uint old = atomic_load_explicit(&o->_bits, memory_order_relaxed);\n"
	"    float fo = as_type<float>(old);\n"
	"    float fn = fmin(fo, v);\n"
	"    if (as_type<uint>(fn) == old) return fo;\n"
	"    uint exp = old;\n"
	"    if (atomic_compare_exchange_weak_explicit(&o->_bits, &exp, as_type<uint>(fn), memory_order_relaxed, memory_order_relaxed)) return fo;\n"
	"  }\n"
	"}\n"
	"inline float atomic_fetch_min_explicit(threadgroup _m3c_atomic_float *o, float v, memory_order m) {\n"
	"  (void)m;\n"
	"  while (true) {\n"
	"    uint old = atomic_load_explicit(&o->_bits, memory_order_relaxed);\n"
	"    float fo = as_type<float>(old);\n"
	"    float fn = fmin(fo, v);\n"
	"    if (as_type<uint>(fn) == old) return fo;\n"
	"    uint exp = old;\n"
	"    if (atomic_compare_exchange_weak_explicit(&o->_bits, &exp, as_type<uint>(fn), memory_order_relaxed, memory_order_relaxed)) return fo;\n"
	"  }\n"
	"}\n"
	"inline float atomic_fetch_max_explicit(device _m3c_atomic_float *o, float v, memory_order m) {\n"
	"  (void)m;\n"
	"  while (true) {\n"
	"    uint old = atomic_load_explicit(&o->_bits, memory_order_relaxed);\n"
	"    float fo = as_type<float>(old);\n"
	"    float fn = fmax(fo, v);\n"
	"    if (as_type<uint>(fn) == old) return fo;\n"
	"    uint exp = old;\n"
	"    if (atomic_compare_exchange_weak_explicit(&o->_bits, &exp, as_type<uint>(fn), memory_order_relaxed, memory_order_relaxed)) return fo;\n"
	"  }\n"
	"}\n"
	"inline float atomic_fetch_max_explicit(threadgroup _m3c_atomic_float *o, float v, memory_order m) {\n"
	"  (void)m;\n"
	"  while (true) {\n"
	"    uint old = atomic_load_explicit(&o->_bits, memory_order_relaxed);\n"
	"    float fo = as_type<float>(old);\n"
	"    float fn = fmax(fo, v);\n"
	"    if (as_type<uint>(fn) == old) return fo;\n"
	"    uint exp = old;\n"
	"    if (atomic_compare_exchange_weak_explicit(&o->_bits, &exp, as_type<uint>(fn), memory_order_relaxed, memory_order_relaxed)) return fo;\n"
	"  }\n"
	"}\n"
	"}\n";

// Exact 2-byte IEEE 754 bfloat16 polyfill with round-to-nearest-even conversion
// plus 2/3/4-lane ABI-aligned vector wrappers compatible with Metal 3802 compilers.
static const char kBfloatHelper[] =
	"namespace metal {\n"
	"inline ushort _m3c_f32_to_bf16(float f) {\n"
	"  uint u = as_type<uint>(f);\n"
	"  if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {\n"
	"    return ushort((u >> 16u) | 0x0040u);\n"
	"  }\n"
	"  uint lsb = (u >> 16u) & 1u;\n"
	"  return ushort((u + 0x7fffu + lsb) >> 16u);\n"
	"}\n"
	"inline float _m3c_bf16_to_f32(ushort b) {\n"
	"  return as_type<float>(uint(b) << 16u);\n"
	"}\n"
	"struct _m3c_bfloat {\n"
	"  ushort _bits;\n"
	"  _m3c_bfloat() thread = default;\n"
	"  _m3c_bfloat() threadgroup = default;\n"
	"  _m3c_bfloat(float f) : _bits(_m3c_f32_to_bf16(f)) {}\n"
	"  _m3c_bfloat(half h) : _bits(_m3c_f32_to_bf16(float(h))) {}\n"
	"  _m3c_bfloat(int v) : _bits(_m3c_f32_to_bf16(float(v))) {}\n"
	"  _m3c_bfloat(uint v) : _bits(_m3c_f32_to_bf16(float(v))) {}\n"
	"  operator float() const { return _m3c_bf16_to_f32(_bits); }\n"
	"  operator float() const device { return _m3c_bf16_to_f32(_bits); }\n"
	"  operator float() const constant { return _m3c_bf16_to_f32(_bits); }\n"
	"  operator float() const threadgroup { return _m3c_bf16_to_f32(_bits); }\n"
	"  _m3c_bfloat operator-() const { _m3c_bfloat r; r._bits = _bits ^ 0x8000u; return r; }\n"
	"  thread _m3c_bfloat &operator+=(_m3c_bfloat rhs) thread { _bits = _m3c_f32_to_bf16(float(*this) + float(rhs)); return *this; }\n"
	"  thread _m3c_bfloat &operator-=(_m3c_bfloat rhs) thread { _bits = _m3c_f32_to_bf16(float(*this) - float(rhs)); return *this; }\n"
	"  thread _m3c_bfloat &operator*=(_m3c_bfloat rhs) thread { _bits = _m3c_f32_to_bf16(float(*this) * float(rhs)); return *this; }\n"
	"  thread _m3c_bfloat &operator/=(_m3c_bfloat rhs) thread { _bits = _m3c_f32_to_bf16(float(*this) / float(rhs)); return *this; }\n"
	"};\n"
	"inline _m3c_bfloat operator+(_m3c_bfloat a, _m3c_bfloat b) { return _m3c_bfloat(float(a) + float(b)); }\n"
	"inline _m3c_bfloat operator-(_m3c_bfloat a, _m3c_bfloat b) { return _m3c_bfloat(float(a) - float(b)); }\n"
	"inline _m3c_bfloat operator*(_m3c_bfloat a, _m3c_bfloat b) { return _m3c_bfloat(float(a) * float(b)); }\n"
	"inline _m3c_bfloat operator/(_m3c_bfloat a, _m3c_bfloat b) { return _m3c_bfloat(float(a) / float(b)); }\n"
	"inline float operator+(_m3c_bfloat a, float b) { return float(a) + b; }\n"
	"inline float operator+(float a, _m3c_bfloat b) { return a + float(b); }\n"
	"inline float operator-(_m3c_bfloat a, float b) { return float(a) - b; }\n"
	"inline float operator-(float a, _m3c_bfloat b) { return a - float(b); }\n"
	"inline float operator*(_m3c_bfloat a, float b) { return float(a) * b; }\n"
	"inline float operator*(float a, _m3c_bfloat b) { return a * float(b); }\n"
	"inline float operator/(_m3c_bfloat a, float b) { return float(a) / b; }\n"
	"inline float operator/(float a, _m3c_bfloat b) { return a / float(b); }\n"
	"struct alignas(4) _m3c_bfloat2 {\n"
	"  _m3c_bfloat x; _m3c_bfloat y;\n"
	"  _m3c_bfloat2() thread = default;\n"
	"  _m3c_bfloat2() threadgroup = default;\n"
	"  _m3c_bfloat2(_m3c_bfloat s) : x(s), y(s) {}\n"
	"  _m3c_bfloat2(float s) : x(s), y(s) {}\n"
	"  _m3c_bfloat2(_m3c_bfloat a, _m3c_bfloat b) : x(a), y(b) {}\n"
	"  _m3c_bfloat2(float a, float b) : x(a), y(b) {}\n"
	"  _m3c_bfloat2(float2 v) : x(v.x), y(v.y) {}\n"
	"  operator float2() const { return float2(float(x), float(y)); }\n"
	"  operator float2() const device { return float2(float(x), float(y)); }\n"
	"  operator float2() const constant { return float2(float(x), float(y)); }\n"
	"  operator float2() const threadgroup { return float2(float(x), float(y)); }\n"
	"};\n"
	"struct alignas(8) _m3c_bfloat3 {\n"
	"  _m3c_bfloat x; _m3c_bfloat y; _m3c_bfloat z;\n"
	"  _m3c_bfloat3() thread = default;\n"
	"  _m3c_bfloat3() threadgroup = default;\n"
	"  _m3c_bfloat3(_m3c_bfloat s) : x(s), y(s), z(s) {}\n"
	"  _m3c_bfloat3(float s) : x(s), y(s), z(s) {}\n"
	"  _m3c_bfloat3(_m3c_bfloat a, _m3c_bfloat b, _m3c_bfloat c) : x(a), y(b), z(c) {}\n"
	"  _m3c_bfloat3(float a, float b, float c) : x(a), y(b), z(c) {}\n"
	"  _m3c_bfloat3(float3 v) : x(v.x), y(v.y), z(v.z) {}\n"
	"  operator float3() const { return float3(float(x), float(y), float(z)); }\n"
	"  operator float3() const device { return float3(float(x), float(y), float(z)); }\n"
	"  operator float3() const constant { return float3(float(x), float(y), float(z)); }\n"
	"  operator float3() const threadgroup { return float3(float(x), float(y), float(z)); }\n"
	"};\n"
	"struct alignas(8) _m3c_bfloat4 {\n"
	"  _m3c_bfloat x; _m3c_bfloat y; _m3c_bfloat z; _m3c_bfloat w;\n"
	"  _m3c_bfloat4() thread = default;\n"
	"  _m3c_bfloat4() threadgroup = default;\n"
	"  _m3c_bfloat4(_m3c_bfloat s) : x(s), y(s), z(s), w(s) {}\n"
	"  _m3c_bfloat4(float s) : x(s), y(s), z(s), w(s) {}\n"
	"  _m3c_bfloat4(_m3c_bfloat a, _m3c_bfloat b, _m3c_bfloat c, _m3c_bfloat d) : x(a), y(b), z(c), w(d) {}\n"
	"  _m3c_bfloat4(float a, float b, float c, float d) : x(a), y(b), z(c), w(d) {}\n"
	"  _m3c_bfloat4(float4 v) : x(v.x), y(v.y), z(v.z), w(v.w) {}\n"
	"  operator float4() const { return float4(float(x), float(y), float(z), float(w)); }\n"
	"  operator float4() const device { return float4(float(x), float(y), float(z), float(w)); }\n"
	"  operator float4() const constant { return float4(float(x), float(y), float(z), float(w)); }\n"
	"  operator float4() const threadgroup { return float4(float(x), float(y), float(z), float(w)); }\n"
	"};\n"
	"inline _m3c_bfloat2 operator+(_m3c_bfloat2 a, _m3c_bfloat2 b) { return _m3c_bfloat2(float2(a) + float2(b)); }\n"
	"inline _m3c_bfloat2 operator-(_m3c_bfloat2 a, _m3c_bfloat2 b) { return _m3c_bfloat2(float2(a) - float2(b)); }\n"
	"inline _m3c_bfloat2 operator*(_m3c_bfloat2 a, _m3c_bfloat2 b) { return _m3c_bfloat2(float2(a) * float2(b)); }\n"
	"inline _m3c_bfloat2 operator/(_m3c_bfloat2 a, _m3c_bfloat2 b) { return _m3c_bfloat2(float2(a) / float2(b)); }\n"
	"inline _m3c_bfloat3 operator+(_m3c_bfloat3 a, _m3c_bfloat3 b) { return _m3c_bfloat3(float3(a) + float3(b)); }\n"
	"inline _m3c_bfloat3 operator-(_m3c_bfloat3 a, _m3c_bfloat3 b) { return _m3c_bfloat3(float3(a) - float3(b)); }\n"
	"inline _m3c_bfloat3 operator*(_m3c_bfloat3 a, _m3c_bfloat3 b) { return _m3c_bfloat3(float3(a) * float3(b)); }\n"
	"inline _m3c_bfloat3 operator/(_m3c_bfloat3 a, _m3c_bfloat3 b) { return _m3c_bfloat3(float3(a) / float3(b)); }\n"
	"inline _m3c_bfloat4 operator+(_m3c_bfloat4 a, _m3c_bfloat4 b) { return _m3c_bfloat4(float4(a) + float4(b)); }\n"
	"inline _m3c_bfloat4 operator-(_m3c_bfloat4 a, _m3c_bfloat4 b) { return _m3c_bfloat4(float4(a) - float4(b)); }\n"
	"inline _m3c_bfloat4 operator*(_m3c_bfloat4 a, _m3c_bfloat4 b) { return _m3c_bfloat4(float4(a) * float4(b)); }\n"
	"inline _m3c_bfloat4 operator/(_m3c_bfloat4 a, _m3c_bfloat4 b) { return _m3c_bfloat4(float4(a) / float4(b)); }\n"
	"}\n";

typedef struct StrBuf {
	char *data;
	size_t len;
	size_t cap;
	bool oom;
} StrBuf;

static bool sb_reserve(StrBuf *sb, size_t extra) {
	if (sb->oom)
		return false;
	if (extra > SIZE_MAX - sb->len - 1) {
		sb->oom = true;
		return false;
	}
	const size_t needed = sb->len + extra + 1;
	if (needed <= sb->cap)
		return true;
	size_t new_cap = sb->cap ? sb->cap : 256;
	while (new_cap < needed) {
		if (new_cap > SIZE_MAX / 2) {
			new_cap = needed;
			break;
		}
		new_cap *= 2;
	}
	char *next = (char *)realloc(sb->data, new_cap);
	if (next == NULL) {
		sb->oom = true;
		return false;
	}
	sb->data = next;
	sb->cap = new_cap;
	return true;
}

static bool sb_append_mem(StrBuf *sb, const char *mem, size_t n) {
	if (n == 0)
		return !sb->oom;
	if (!sb_reserve(sb, n))
		return false;
	memcpy(sb->data + sb->len, mem, n);
	sb->len += n;
	sb->data[sb->len] = '\0';
	return true;
}

static bool sb_append_cstr(StrBuf *sb, const char *s) {
	return sb_append_mem(sb, s, strlen(s));
}

static bool sb_append_char(StrBuf *sb, char c) {
	return sb_append_mem(sb, &c, 1);
}

static bool is_ident_char(char c) {
	return (c >= 'a' && c <= 'z') ||
	       (c >= 'A' && c <= 'Z') ||
	       (c >= '0' && c <= '9') ||
	       c == '_';
}

static bool is_space_or_tab(char c) { return c == ' ' || c == '\t'; }
static bool is_ws(char c) {
	return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v';
}

static size_t skip_line_comment(const char *s, size_t len, size_t i) {
	i += 2;
	while (i < len && s[i] != '\n') ++i;
	if (i < len && s[i] == '\n') ++i;
	return i;
}

static size_t skip_block_comment(const char *s, size_t len, size_t i) {
	i += 2;
	while (i + 1 < len && !(s[i] == '*' && s[i + 1] == '/')) ++i;
	return (i + 1 < len) ? i + 2 : len;
}

static size_t skip_quoted(const char *s, size_t len, size_t i, char quote) {
	++i;
	while (i < len) {
		if (s[i] == '\\' && i + 1 < len) {
			i += 2;
			continue;
		}
		if (s[i] == quote)
			return i + 1;
		++i;
	}
	return len;
}

static bool match_include_metal_stdlib(const char *s, size_t len, size_t line_start, size_t *out_after) {
	size_t p = line_start;
	while (p < len && is_space_or_tab(s[p])) ++p;
	if (p >= len || s[p] != '#') return false;
	++p;
	while (p < len && is_space_or_tab(s[p])) ++p;
	if (p + 7 > len || memcmp(s + p, "include", 7) != 0) return false;
	p += 7;
	if (p >= len || (!is_space_or_tab(s[p]) && s[p] != '<')) return false;
	while (p < len && is_space_or_tab(s[p])) ++p;
	static const char kHdr[] = "<metal_stdlib>";
	if (p + sizeof(kHdr) - 1 > len || memcmp(s + p, kHdr, sizeof(kHdr) - 1) != 0)
		return false;
	p += sizeof(kHdr) - 1;
	while (p < len && s[p] != '\n') ++p;
	if (p < len && s[p] == '\n') ++p;
	*out_after = p;
	return true;
}

static bool is_max_threads_attr_item(const char *s, size_t start, size_t end) {
	static const char kAttr[] = "max_total_threads_per_threadgroup";
	const size_t alen = sizeof(kAttr) - 1;
	while (start < end && is_ws(s[start])) ++start;
	while (end > start && is_ws(s[end - 1])) --end;
	if (end - start <= alen || memcmp(s + start, kAttr, alen) != 0) return false;
	size_t p = start + alen;
	while (p < end && is_ws(s[p])) ++p;
	if (p >= end || s[p] != '(') return false;
	int depth = 0;
	while (p < end) {
		if (s[p] == '(') ++depth;
		else if (s[p] == ')') {
			--depth;
			if (depth == 0) { ++p; break; }
		}
		++p;
	}
	if (depth != 0) return false;
	while (p < end && is_ws(s[p])) ++p;
	return p == end;
}

// Bounds the search for "]]": otherwise source made of unterminated "[[" scans to the
// end of the file from every position (quadratic time). Real attributes are far shorter.
#define M3C_MAX_ATTR_LEN 1024U

static bool try_strip_max_threads_block(const char *s, size_t len, size_t idx, StrBuf *sb, size_t *out_next) {
	const size_t scan_end = (len - idx > M3C_MAX_ATTR_LEN) ? idx + M3C_MAX_ATTR_LEN : len;
	size_t p = idx + 2;
	int paren_depth = 0;
	size_t close_idx = SIZE_MAX;
	while (p + 1 < scan_end) {
		if (s[p] == '/' && s[p + 1] == '/') { p = skip_line_comment(s, scan_end, p); continue; }
		if (s[p] == '/' && s[p + 1] == '*') { p = skip_block_comment(s, scan_end, p); continue; }
		if (s[p] == '"' || s[p] == '\'') { p = skip_quoted(s, scan_end, p, s[p]); continue; }
		if (s[p] == '(') { ++paren_depth; ++p; continue; }
		if (s[p] == ')') { if (paren_depth > 0) --paren_depth; ++p; continue; }
		if (paren_depth == 0 && s[p] == ']' && s[p + 1] == ']') { close_idx = p; break; }
		++p;
	}
	if (close_idx == SIZE_MAX) return false;

	bool has_target = false;
	for (size_t cur = idx + 2, item_start = cur, depth = 0; cur <= close_idx; ) {
		if (cur < close_idx) {
			if (cur + 1 < close_idx && s[cur] == '/' && s[cur + 1] == '/') {
				cur = skip_line_comment(s, close_idx, cur);
				continue;
			}
			if (cur + 1 < close_idx && s[cur] == '/' && s[cur + 1] == '*') {
				cur = skip_block_comment(s, close_idx, cur);
				continue;
			}
			if (s[cur] == '"' || s[cur] == '\'') {
				cur = skip_quoted(s, close_idx, cur, s[cur]);
				continue;
			}
		}
		bool sep = (cur == close_idx);
		if (!sep) {
			if (s[cur] == '(') ++depth;
			else if (s[cur] == ')' && depth > 0) --depth;
			else if (depth == 0 && s[cur] == ',') sep = true;
		}
		if (sep) {
			if (is_max_threads_attr_item(s, item_start, cur)) { has_target = true; break; }
			item_start = cur + 1;
		}
		++cur;
	}
	if (!has_target) return false;

	size_t kept = 0;
	for (size_t cur = idx + 2, item_start = cur, depth = 0; cur <= close_idx; ) {
		if (cur < close_idx) {
			if (cur + 1 < close_idx && s[cur] == '/' && s[cur + 1] == '/') {
				cur = skip_line_comment(s, close_idx, cur);
				continue;
			}
			if (cur + 1 < close_idx && s[cur] == '/' && s[cur + 1] == '*') {
				cur = skip_block_comment(s, close_idx, cur);
				continue;
			}
			if (s[cur] == '"' || s[cur] == '\'') {
				cur = skip_quoted(s, close_idx, cur, s[cur]);
				continue;
			}
		}
		bool sep = (cur == close_idx);
		if (!sep) {
			if (s[cur] == '(') ++depth;
			else if (s[cur] == ')' && depth > 0) --depth;
			else if (depth == 0 && s[cur] == ',') sep = true;
		}
		if (sep) {
			size_t ts = item_start, te = cur;
			while (ts < te && is_ws(s[ts])) ++ts;
			while (te > ts && is_ws(s[te - 1])) --te;
			if (te > ts && !is_max_threads_attr_item(s, ts, te)) {
				(void)sb_append_mem(sb, kept == 0 ? "[[" : ", ", 2);
				(void)sb_append_mem(sb, s + ts, te - ts);
				++kept;
			}
			item_start = cur + 1;
		}
		++cur;
	}
	if (kept > 0) {
		(void)sb_append_mem(sb, "]]", 2);
	} else if (idx > 0 && close_idx + 2 < len &&
	           is_ident_char(s[idx - 1]) && is_ident_char(s[close_idx + 2])) {
		(void)sb_append_char(sb, ' ');
	}
	*out_next = close_idx + 2;
	return true;
}

static bool valid_token_prefix(const char *s, size_t idx) {
	if (idx == 0) return true;
	const char prev = s[idx - 1];
	if (is_ident_char(prev) || prev == '.' || prev == ':' || prev == '>')
		return false;
	return true;
}

static bool try_match_unpack_call(const char *s, size_t len, size_t idx, size_t *out_consumed, const char **out_repl, bool *out_is_snorm) {
	if (!valid_token_prefix(s, idx)) return false;
	size_t p = idx;
	if (p + 7 <= len && memcmp(s + p, "metal::", 7) == 0) p += 7;
	static const char kSnorm[] = "unpack_snorm4x8_to_float";
	static const char kUnorm[] = "unpack_unorm4x8_to_float";
	const size_t nlen = sizeof(kSnorm) - 1;
	if (p + nlen <= len && memcmp(s + p, kSnorm, nlen) == 0) {
		*out_repl = "_m3c_unpack_snorm4x8_to_float";
		*out_is_snorm = true;
	} else if (p + nlen <= len && memcmp(s + p, kUnorm, nlen) == 0) {
		*out_repl = "_m3c_unpack_unorm4x8_to_float";
		*out_is_snorm = false;
	} else {
		return false;
	}
	const size_t after = p + nlen;
	if (after < len && is_ident_char(s[after])) return false;
	size_t q = after;
	while (q < len && is_ws(s[q])) ++q;
	if (q >= len || s[q] != '(') return false;
	*out_consumed = after - idx;
	return true;
}

// Matches `[metal::]atomic<float>` (with optional whitespace inside <>) or `[metal::]atomic_float`.
static bool try_match_atomic_float_type(const char *s, size_t len, size_t idx, size_t *out_consumed) {
	if (!valid_token_prefix(s, idx)) return false;
	size_t p = idx;
	if (p + 7 <= len && memcmp(s + p, "metal::", 7) == 0) p += 7;

	if (p + 12 <= len && memcmp(s + p, "atomic_float", 12) == 0) {
		const size_t after = p + 12;
		if (after < len && is_ident_char(s[after])) return false;
		*out_consumed = after - idx;
		return true;
	}

	if (p + 6 <= len && memcmp(s + p, "atomic", 6) == 0) {
		size_t q = p + 6;
		if (q < len && is_ident_char(s[q])) return false;
		while (q < len && is_ws(s[q])) ++q;
		if (q >= len || s[q] != '<') return false;
		++q;
		while (q < len && is_ws(s[q])) ++q;
		if (q + 5 > len || memcmp(s + q, "float", 5) != 0) return false;
		q += 5;
		if (q < len && is_ident_char(s[q])) return false;
		while (q < len && is_ws(s[q])) ++q;
		if (q >= len || s[q] != '>') return false;
		++q;
		*out_consumed = q - idx;
		return true;
	}
	return false;
}

// Matches `[metal::]bfloat`, `bfloat2`, `bfloat3`, `bfloat4`.
static bool try_match_bfloat_type(const char *s, size_t len, size_t idx, size_t *out_consumed, const char **out_repl) {
	if (!valid_token_prefix(s, idx)) return false;
	size_t p = idx;
	if (p + 7 <= len && memcmp(s + p, "metal::", 7) == 0) p += 7;
	if (p + 6 > len || memcmp(s + p, "bfloat", 6) != 0) return false;

	size_t after = p + 6;
	const char *repl = "metal::_m3c_bfloat";
	if (after < len && (s[after] == '2' || s[after] == '3' || s[after] == '4')) {
		if (s[after] == '2') repl = "metal::_m3c_bfloat2";
		else if (s[after] == '3') repl = "metal::_m3c_bfloat3";
		else repl = "metal::_m3c_bfloat4";
		++after;
	}
	if (after < len && is_ident_char(s[after])) return false;
	*out_consumed = after - idx;
	*out_repl = repl;
	return true;
}

char *m3c_rewrite_metal_shader_source(
	const char *source,
	unsigned int flags,
	size_t *out_len,
	unsigned int *out_applied_flags
) {
	if (out_len) *out_len = 0;
	if (out_applied_flags) *out_applied_flags = M3C_SHADER_REWRITE_NONE;
	if (source == NULL || flags == M3C_SHADER_REWRITE_NONE) return NULL;

	const bool want_unpack =
		(flags & M3C_SHADER_REWRITE_UNPACK_4X8) != 0 &&
		(strstr(source, "unpack_snorm4x8_to_float") != NULL ||
		 strstr(source, "unpack_unorm4x8_to_float") != NULL);
	const bool want_strip =
		(flags & M3C_SHADER_REWRITE_STRIP_MAX_THREADS) != 0 &&
		strstr(source, "max_total_threads_per_threadgroup") != NULL;
	const bool want_atomic_f =
		(flags & M3C_SHADER_REWRITE_ATOMIC_FLOAT) != 0 &&
		(strstr(source, "atomic") != NULL && strstr(source, "float") != NULL);
	const bool want_bfloat =
		(flags & M3C_SHADER_REWRITE_BFLOAT) != 0 &&
		strstr(source, "bfloat") != NULL;

	if (!want_unpack && !want_strip && !want_atomic_f && !want_bfloat)
		return NULL;

	const size_t len = strlen(source);
	const bool has_snorm = strstr(source, kSnormSentinel) != NULL;
	const bool has_unorm = strstr(source, kUnormSentinel) != NULL;
	const bool has_af = strstr(source, kAtomicFloatSentinel) != NULL;
	const bool has_bf = strstr(source, kBfloatSentinel) != NULL;

	StrBuf out = { NULL, 0, 0, false };
	if (!sb_reserve(&out, len + 2048))
		return NULL;
	out.data[0] = '\0'; // Stripping can leave nothing to append; stay NUL-terminated.

	unsigned int applied = M3C_SHADER_REWRITE_NONE;
	bool used_snorm = false, used_unorm = false, used_af = false, used_bf = false;
	bool found_include = false;
	size_t include_out_pos = 0;
	bool at_line_start = true;

	size_t i = 0;
	while (i < len && !out.oom) {
		if (at_line_start && !found_include) {
			size_t after_inc = 0;
			if (match_include_metal_stdlib(source, len, i, &after_inc)) {
				(void)sb_append_mem(&out, source + i, after_inc - i);
				include_out_pos = out.len;
				found_include = true;
				i = after_inc;
				at_line_start = true;
				continue;
			}
		}

		if (i + 1 < len && source[i] == '/' && source[i + 1] == '/') {
			size_t next = skip_line_comment(source, len, i);
			(void)sb_append_mem(&out, source + i, next - i);
			at_line_start = (next > i && source[next - 1] == '\n');
			i = next;
			continue;
		}
		if (i + 1 < len && source[i] == '/' && source[i + 1] == '*') {
			size_t next = skip_block_comment(source, len, i);
			(void)sb_append_mem(&out, source + i, next - i);
			at_line_start = (next > i && source[next - 1] == '\n');
			i = next;
			continue;
		}
		if (source[i] == '"' || source[i] == '\'') {
			size_t next = skip_quoted(source, len, i, source[i]);
			(void)sb_append_mem(&out, source + i, next - i);
			at_line_start = false;
			i = next;
			continue;
		}

		if (want_strip && i + 1 < len && source[i] == '[' && source[i + 1] == '[') {
			size_t next = 0;
			if (try_strip_max_threads_block(source, len, i, &out, &next)) {
				applied |= M3C_SHADER_REWRITE_STRIP_MAX_THREADS;
				at_line_start = false;
				i = next;
				continue;
			}
		}

		if (want_unpack && (source[i] == 'm' || source[i] == 'u')) {
			size_t consumed = 0;
			const char *repl = NULL;
			bool is_snorm = false;
			if (try_match_unpack_call(source, len, i, &consumed, &repl, &is_snorm)) {
				(void)sb_append_cstr(&out, repl);
				applied |= M3C_SHADER_REWRITE_UNPACK_4X8;
				if (is_snorm) used_snorm = true;
				else used_unorm = true;
				at_line_start = false;
				i += consumed;
				continue;
			}
		}

		if (want_atomic_f && (source[i] == 'm' || source[i] == 'a')) {
			size_t consumed = 0;
			if (try_match_atomic_float_type(source, len, i, &consumed)) {
				(void)sb_append_cstr(&out, "metal::_m3c_atomic_float");
				applied |= M3C_SHADER_REWRITE_ATOMIC_FLOAT;
				used_af = true;
				at_line_start = false;
				i += consumed;
				continue;
			}
		}

		if (want_bfloat && (source[i] == 'm' || source[i] == 'b')) {
			size_t consumed = 0;
			const char *repl = NULL;
			if (try_match_bfloat_type(source, len, i, &consumed, &repl)) {
				(void)sb_append_cstr(&out, repl);
				applied |= M3C_SHADER_REWRITE_BFLOAT;
				used_bf = true;
				at_line_start = false;
				i += consumed;
				continue;
			}
		}

		const char c = source[i++];
		(void)sb_append_char(&out, c);
		if (c == '\n') at_line_start = true;
		else if (!is_space_or_tab(c) && c != '\r') at_line_start = false;
	}

	if (out.oom || applied == M3C_SHADER_REWRITE_NONE) {
		free(out.data);
		return NULL;
	}

	const bool emit_snorm = used_snorm && !has_snorm;
	const bool emit_unorm = used_unorm && !has_unorm;
	const bool emit_af = used_af && !has_af;
	const bool emit_bf = used_bf && !has_bf;

	if (emit_snorm || emit_unorm || emit_af || emit_bf) {
		const size_t inc_len = found_include ? 0 : (sizeof(kIncludeMetalStdlib) - 1);
		const size_t nl_len = (found_include && include_out_pos > 0 && out.data[include_out_pos - 1] != '\n') ? 1 : 0;
		const size_t sn_len = emit_snorm ? (sizeof(kSnormHelper) - 1) : 0;
		const size_t un_len = emit_unorm ? (sizeof(kUnormHelper) - 1) : 0;
		const size_t af_len = emit_af ? (sizeof(kAtomicFloatHelper) - 1) : 0;
		const size_t bf_len = emit_bf ? (sizeof(kBfloatHelper) - 1) : 0;
		const size_t splice_len = inc_len + nl_len + sn_len + un_len + af_len + bf_len;
		const size_t splice_pos = found_include ? include_out_pos : 0;

		if (!sb_reserve(&out, splice_len)) {
			free(out.data);
			return NULL;
		}
		memmove(out.data + splice_pos + splice_len, out.data + splice_pos, out.len - splice_pos + 1);
		size_t cur = splice_pos;
		if (inc_len) { memcpy(out.data + cur, kIncludeMetalStdlib, inc_len); cur += inc_len; }
		if (nl_len) { out.data[cur++] = '\n'; }
		if (sn_len) { memcpy(out.data + cur, kSnormHelper, sn_len); cur += sn_len; }
		if (un_len) { memcpy(out.data + cur, kUnormHelper, un_len); cur += un_len; }
		if (af_len) { memcpy(out.data + cur, kAtomicFloatHelper, af_len); cur += af_len; }
		if (bf_len) { memcpy(out.data + cur, kBfloatHelper, bf_len); }
		out.len += splice_len;
	}

	if (out_len) *out_len = out.len;
	if (out_applied_flags) *out_applied_flags = applied;
	return out.data;
}
