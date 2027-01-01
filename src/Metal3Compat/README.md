# Metal3Compat (`libMetal3Compat.dylib`)

Clean-room userspace Metal 3 / `MTLGPUFamilyMac2` compatibility layer for legacy `MTLGPUFamilyMac1` (Metal 3802) Intel (Ivy Bridge / Haswell / Broadwell) and NVIDIA Kepler Macs running macOS 13 through macOS 26 Tahoe.

## What It Provides

1. **Caller-Scoped `MTLGPUFamilyMac2` / `MTLGPUFamilyMetal3` & `supportsFeatureSet:` Promotion** (`src/m3c_policy.c`, `src/m3c_runtime.m`)
   - Direct-IMP swizzling on `_MTLDevice` (`supportsFamily:`, `supportsFeatureSet:`) and `NVMTLDevice` (`supportsFeatureSet:` — overridden directly on NVIDIA Kepler) including lazy `dyld` image loads and load-order-independent coexistence with `libAngleMetalCompat.dylib` and PatcherSupportPkg in-driver shims.
   - Strictly denies promotion to Apple system frameworks (`/System/Library/*`, `/usr/lib/*`, `Metal`, `QuartzCore`, `CoreImage`, `RenderBox`, `SkyLight`, `MetalPerformanceShaders*`, `WebGPU`, GPU drivers) via a lock-free 64-bit dyld-epoch caller cache so macOS never takes broken native Mac2/simdgroup paths.
2. **MSL 3.x -> Metal 3802 Shader Rewriter & Polyfills** (`src/m3c_shader.c`)
   - Strips `[[max_total_threads_per_threadgroup(N)]]` (multi-attribute safe).
   - Replaces `metal::unpack_{snorm,unorm}4x8_to_float` with bitwise helpers on Intel Mac1.
   - Polyfills **MSL 3.0 `atomic<float>` / `atomic_float`** (`device` and `threadgroup`, load/store/exchange/CAS/fetch_add/fetch_sub/fetch_min/fetch_max) via Kepler-safe `metal::_m3c_atomic_float` CAS loops over `atomic<uint>` (reloading observed values on every failure to avoid Kepler's `threadgroup` CAS expected-writeback bug).
   - Polyfills **MSL 3.1 `bfloat` / `bfloat2` / `bfloat3` / `bfloat4`** with exact 2-byte storage and IEEE 754 round-to-nearest-even `float32 <-> bfloat16` conversion.
3. **Non-Mutating `MTLCompileOptions` Sanitizer, ICB Guard & Selector Backfills** (`src/m3c_runtime.m`)
   - Clamps `languageVersion > MTLLanguageVersion3_1` (e.g., MSL 3.2 `0x30002`) down to `MTLLanguageVersion3_1` on a `[options copy]` (guarded by `copyWithZone:`).
   - Clears `maxTotalThreadsPerThreadgroup` and `requiredThreadsPerThreadgroup` on Mac1 devices so unpatched `libIGIL-Metal.dylib` does not stall/fail on `air.max_work_group_size`.
   - Guards `-[MTLIOAccelDevice newIndirectCommandBufferWithDescriptor:maxCommandCount:options:]` on legacy Mac1 devices (`NVMTLDevice` / Mac1 `MTLIGAccelDevice`) so probing Indirect Command Buffers returns `nil` cleanly instead of throwing `NSInvalidArgumentException`, while leaving native `MTLGPUFamilyMac2` Intel and non-legacy GPUs untouched.
   - Conditionally backfills macOS 13–15 `MTLCompileOptionsInternal` properties when absent.
4. **Fail-Safe Per-Device Parallel Software `MTLIOCommandQueue` Fallback** (`src/m3c_io_queue.m`)
   - Full `MTLIOCommandQueue`, `MTLIOCommandBuffer`, and `MTLIOFileHandle` implementation using POSIX `pread`, GCD serial/concurrent queues, multi-core `dispatch_apply` chunk decompression via Apple `Compression.framework` (Apple's `0xbadc0fee` chunked `MTLIOCompressionContext` container including raw `COMPRESSION_LZ4_RAW` blocks, plus raw LZFSE/LZ4/LZMA/ZLIB streams), `MTLBlitCommandEncoder`, and `MTLSharedEvent` sync.
   - Tracks native-vs-software `MTLIO` availability per device (`registryID`) so heterogeneous dual-GPU / eGPU setups never mix native and software handles; falls back automatically when native returns `nil` or when `METAL3_COMPAT_FORCE_SW_IO=1`.
5. **Fail-Safe Single-Pass Clean-Room `MTLFXSpatialScaler` Fallback** (`src/m3c_metalfx.m`)
   - Pure MSL 2.4 single-pass 5-tap hardware-bilinear Catmull-Rom bicubic upsampler + inline Contrast-Adaptive Sharpening (CAS) with local anti-ringing clamp, pure FP32 math (avoiding Haswell/Kepler FP16 emulation overhead), `16x8` threadgroups, Metal function-constant color-space specialization, and **zero intermediate texture VRAM allocation** for both `ShaderWrite` compute and `RenderTarget` (sRGB) outputs.
   - Supports `Perceptual`, `Linear`, and reversible-tonemapped `HDR` modes, dynamic `inputContentWidth`/`inputContentHeight`, and `MTLFence`.
   - Verified on `MacBookPro11,3` at **42.0–42.1 dB PSNR** vs Apple Native MetalFX and **1.55x–3.76x faster** (`5.38–6.58 ms/f` Retina 2880x1800 RGBA16Float on Intel Iris Pro 5200 and NVIDIA GeForce GT 750M).

## Environment Controls

| Variable | Effect |
| --- | --- |
| `METAL3_COMPAT_ENABLE=1` | Force-enable in the current process (e.g., with `DYLD_INSERT_LIBRARIES`) |
| `METAL3_COMPAT_DISABLE=1` | Kill switch |
| `METAL3_COMPAT_APPS=App1,App2` | Comma-separated process name allowlist (`*` matches any process) |
| `METAL3_COMPAT_PROMOTE_MAC2=0` | Disable `MTLGPUFamilyMac2` / `MTLFeatureSet_macOS_GPUFamily2_v1` promotion |
| `METAL3_COMPAT_PROMOTE_METAL3=1` | Opt-in to `MTLGPUFamilyMetal3` promotion for non-system callers |
| `METAL3_COMPAT_FORCE_SW_IO=1` | Force software `M3CIOCommandQueue` instead of native `MTLIOAccelIOCommandQueue` |
| `METAL3_COMPAT_FORCE_SW_METALFX=1` | Force clean-room `M3CSpatialScaler` instead of native `MetalFX` |
| `METAL3_COMPAT_DEBUG=1` | Milestone debug logging to `stderr` |

## Installing & Testing (Prebuilt RC Archive)

`libMetal3Compat.dylib` is a pure userspace compatibility library — no root-volume modification or kext installation is required to test it.

1. Download `Metal3Compat-<version>.zip` and `SHA256SUMS.txt` from the GitHub pre-release page and verify the checksum:

```sh
shasum -a 256 -c SHA256SUMS.txt --ignore-missing
unzip -q Metal3Compat-<version>.zip
cd Metal3Compat-<version>
```

If downloaded via browser or AirDrop, clear the quarantine attribute on the local test binaries first:

```sh
xattr -dr com.apple.quarantine .
```

2. Run the bundled hardware verification suites on a Metal 3802 Mac1 Mac (Intel Ivy Bridge / Haswell / Broadwell and/or NVIDIA Kepler):

```sh
./test_dual_gpu_hw
./test_comprehensive_stress
./test_gmux_switching          # dual-GPU gMux MacBook Pro only
```

3. Test `DYLD_INSERT_LIBRARIES` injection with a third-party app or benchmark (e.g., [MetalStressBench](https://github.com/cook0001/MetalStressBench)) — works on ad-hoc signed / non-Library-Validation binaries:

```sh
METAL3_COMPAT_ENABLE=1 METAL3_COMPAT_PROMOTE_METAL3=1 METAL3_COMPAT_DEBUG=1 \
  DYLD_INSERT_LIBRARIES="$PWD/libMetal3Compat.dylib" \
  /path/to/AppOrBenchmark
```

4. Test coexistence with `libAngleMetalCompat.dylib` in both load orders:

```sh
METAL3_COMPAT_ENABLE=1 METAL3_COMPAT_PROMOTE_METAL3=1 \
  DYLD_INSERT_LIBRARIES="$PWD/libMetal3Compat.dylib:/path/to/libAngleMetalCompat.dylib" \
  ./test_dyld_coexistence coexist
METAL3_COMPAT_ENABLE=1 METAL3_COMPAT_PROMOTE_METAL3=1 \
  DYLD_INSERT_LIBRARIES="/path/to/libAngleMetalCompat.dylib:$PWD/libMetal3Compat.dylib" \
  ./test_dyld_coexistence coexist
```

## Building & Testing

```sh
make all         # Build build/libMetal3Compat.dylib (x86_64)
make test        # Run ASan + UBSan C11 policy, shader rewriter, and ObjC runtime tests
make analyze     # Run clang static analyzer (-analyzer-werror) across all sources
make test-hw     # Run live dual-GPU hardware verification suite
make test-stress # Run IO edge-case, MSL 3.x torture, PSNR & Retina benchmark suite
```
