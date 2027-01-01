// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Daniel Cook (cook0001). All Rights Reserved.
//
// Ultra-fast clean-room single-pass implementation of Apple's MTLFXSpatialScaler
// tuned for Metal 3802 Intel Haswell/Ivy/Broadwell and NVIDIA Kepler GPUs:
//   - Single-pass 5-tap hardware-bilinear Catmull-Rom bicubic upsampling (covers
//     the 12-tap cubic footprint in 5 fixed-function TMU fetches with pure native
//     FP32 FMA math — avoiding FP16 emulation overhead on Haswell Gen7.5 & Kepler).
//   - Inline Contrast-Adaptive Sharpening (CAS) with local anti-ringing clamp.
//   - Metal Function Constant specialization for Perceptual / Linear / HDR modes.
//   - Zero intermediate texture allocation (0 extra VRAM) for BOTH Compute
//     (ShaderWrite) AND RenderTarget (sRGB / non-ShaderWrite) outputs!

#import "m3c_metalfx.h"

#include <stdint.h>

typedef struct M3CScalerParams {
	uint32_t outputWidth;
	uint32_t outputHeight;
	float    scaleX;
	float    scaleY;
	float    invTexWidth;
	float    invTexHeight;
	float    maxCoordX;
	float    maxCoordY;
	float    sharpness;
	uint32_t pad0;
	uint32_t pad1;
	uint32_t pad2;
} M3CScalerParams;

static NSString *const kM3CMetalFXShaderSource = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"constant uint kColorMode [[function_constant(0)]];\n"
"\n"
"struct M3CScalerParams {\n"
"  uint  outputWidth;\n"
"  uint  outputHeight;\n"
"  float scaleX;\n"
"  float scaleY;\n"
"  float invTexWidth;\n"
"  float invTexHeight;\n"
"  float maxCoordX;\n"
"  float maxCoordY;\n"
"  float sharpness;\n"
"  uint  pad0;\n"
"  uint  pad1;\n"
"  uint  pad2;\n"
"};\n"
"\n"
"static inline float m3c_max3(float3 c) { return max(c.r, max(c.g, c.b)); }\n"
"static inline float m3c_min3(float3 c) { return min(c.r, min(c.g, c.b)); }\n"
"\n"
"static inline float3 m3c_to_working(float3 c) {\n"
"  if (kColorMode == 1u) {\n"
"    return sqrt(max(c, float3(0.0f)));\n"
"  }\n"
"  if (kColorMode == 2u) {\n"
"    float3 p = max(c, float3(0.0f));\n"
"    return p / (1.0f + m3c_max3(p));\n"
"  }\n"
"  return c;\n"
"}\n"
"\n"
"static inline float3 m3c_from_working(float3 c) {\n"
"  if (kColorMode == 1u) {\n"
"    float3 s = saturate(c);\n"
"    return s * s;\n"
"  }\n"
"  if (kColorMode == 2u) {\n"
"    float3 s = max(c, float3(0.0f));\n"
"    return s / max(1.0f - m3c_max3(s), 1e-4f);\n"
"  }\n"
"  return saturate(c);\n"
"}\n"
"\n"
"static inline float4 m3c_sample_clamped(\n"
"  texture2d<float, access::sample> tex,\n"
"  sampler s,\n"
"  float2 pxCoord,\n"
"  float2 maxCoord,\n"
"  float2 invTexSize\n"
") {\n"
"  float2 uv = clamp(pxCoord, float2(0.5f), maxCoord) * invTexSize;\n"
"  float4 v = tex.sample(s, uv);\n"
"  return float4(m3c_to_working(v.rgb), v.a);\n"
"}\n"
"\n"
"static inline float4 m3c_upscale_pixel(\n"
"  texture2d<float, access::sample> inTex,\n"
"  float2 gidF,\n"
"  constant M3CScalerParams &p\n"
") {\n"
"  constexpr sampler linSamp(coord::normalized, address::clamp_to_edge, filter::linear);\n"
"\n"
"  float2 invTex = float2(p.invTexWidth, p.invTexHeight);\n"
"  float2 maxC   = float2(p.maxCoordX, p.maxCoordY);\n"
"\n"
"  // Map output pixel center to continuous input texel coordinates.\n"
"  float2 tc  = (gidF + 0.5f) * float2(p.scaleX, p.scaleY);\n"
"  float2 tc1 = floor(tc - 0.5f) + 0.5f;\n"
"  float2 f   = tc - tc1;\n"
"\n"
"  // Exact Catmull-Rom cubic weights.\n"
"  float2 f2  = f * f;\n"
"  float2 f3  = f2 * f;\n"
"  float2 w0  = f2 - 0.5f * (f3 + f);\n"
"  float2 w1  = 1.5f * f3 - 2.5f * f2 + 1.0f;\n"
"  float2 w3  = 0.5f * (f3 - f2);\n"
"  float2 w2  = 1.0f - w0 - w1 - w3;\n"
"\n"
"  float2 w12   = w1 + w2;\n"
"  float2 tc12  = tc1 + (w2 / w12);\n"
"  float2 tc0   = tc1 - 1.0f;\n"
"  float2 tc3   = tc1 + 2.0f;\n"
"\n"
"  // 5 hardware-bilinear TMU fetches covering the 12-tap cross footprint.\n"
"  float4 sN = m3c_sample_clamped(inTex, linSamp, float2(tc12.x, tc0.y ), maxC, invTex);\n"
"  float4 sW = m3c_sample_clamped(inTex, linSamp, float2(tc0.x,  tc12.y), maxC, invTex);\n"
"  float4 sC = m3c_sample_clamped(inTex, linSamp, float2(tc12.x, tc12.y), maxC, invTex);\n"
"  float4 sE = m3c_sample_clamped(inTex, linSamp, float2(tc3.x,  tc12.y), maxC, invTex);\n"
"  float4 sS = m3c_sample_clamped(inTex, linSamp, float2(tc12.x, tc3.y ), maxC, invTex);\n"
"\n"
"  float wN = w12.x * w0.y;\n"
"  float wW = w0.x  * w12.y;\n"
"  float wC = w12.x * w12.y;\n"
"  float wE = w3.x  * w12.y;\n"
"  float wS = w12.x * w3.y;\n"
"  float invSum = 1.0f / (wC + wN + wW + wE + wS);\n"
"\n"
"  float4 bicubic = (sC * wC + sN * wN + sW * wW + sE * wE + sS * wS) * invSum;\n"
"\n"
"  // Anti-ringing clamp against the 5-tap cross neighborhood.\n"
"  float3 mn = min(min(min(sN.rgb, sS.rgb), min(sW.rgb, sE.rgb)), sC.rgb);\n"
"  float3 mx = max(max(max(sN.rgb, sS.rgb), max(sW.rgb, sE.rgb)), sC.rgb);\n"
"  float3 col = clamp(bicubic.rgb, mn, mx);\n"
"\n"
"  // Subtle inline Contrast-Adaptive Sharpening (CAS) reusing the 5 taps in registers.\n"
"  if (p.sharpness > 0.001f) {\n"
"    float3 hiLimit = (1.0f - mx) / max(mx, float3(1e-4f));\n"
"    float3 loLimit = mn / max(1.0f - mn, float3(1e-4f));\n"
"    float amp = saturate(m3c_min3(min(hiLimit, loLimit)));\n"
"    float weight = (-saturate(p.sharpness) * 0.14f) * sqrt(amp);\n"
"    float3 sharp = (col + weight * (sN.rgb + sS.rgb + sW.rgb + sE.rgb)) / (1.0f + 4.0f * weight);\n"
"    col = clamp(sharp, mn, mx);\n"
"  }\n"
"\n"
"  return float4(m3c_from_working(col), saturate(bicubic.a));\n"
"}\n"
"\n"
"kernel void m3c_spatial_compute(\n"
"  texture2d<float, access::sample> inTex  [[texture(0)]],\n"
"  texture2d<float, access::write>  outTex [[texture(1)]],\n"
"  constant M3CScalerParams &params        [[buffer(0)]],\n"
"  uint2 gid                               [[thread_position_in_grid]]\n"
") {\n"
"  if (gid.x >= params.outputWidth || gid.y >= params.outputHeight) return;\n"
"  outTex.write(m3c_upscale_pixel(inTex, float2(gid), params), gid);\n"
"}\n"
"\n"
"struct M3CFSVert { float4 pos [[position]]; };\n"
"vertex M3CFSVert m3c_spatial_vs(uint vid [[vertex_id]]) {\n"
"  float2 p[3] = { float2(-1.0f, -1.0f), float2(3.0f, -1.0f), float2(-1.0f, 3.0f) };\n"
"  M3CFSVert o;\n"
"  o.pos = float4(p[vid], 0.0f, 1.0f);\n"
"  return o;\n"
"}\n"
"fragment float4 m3c_spatial_fs(\n"
"  M3CFSVert in [[stage_in]],\n"
"  texture2d<float, access::sample> inTex [[texture(0)]],\n"
"  constant M3CScalerParams &params       [[buffer(0)]]\n"
") {\n"
"  return m3c_upscale_pixel(inTex, floor(in.pos.xy), params);\n"
"}\n";

static BOOL is_srgb_pixel_format(MTLPixelFormat fmt) {
	switch (fmt) {
		case MTLPixelFormatR8Unorm_sRGB:
		case MTLPixelFormatRG8Unorm_sRGB:
		case MTLPixelFormatRGBA8Unorm_sRGB:
		case MTLPixelFormatBGRA8Unorm_sRGB:
		case MTLPixelFormatBGR10_XR_sRGB:
		case MTLPixelFormatBGRA10_XR_sRGB:
			return YES;
		default:
			return NO;
	}
}

@implementation M3CSpatialScaler {
	id<MTLDevice> _device;
	id<MTLComputePipelineState> _computePSO;
	id<MTLRenderPipelineState> _renderPSO;

	MTLPixelFormat _colorTextureFormat;
	MTLPixelFormat _outputTextureFormat;
	NSUInteger _inputWidth;
	NSUInteger _inputHeight;
	NSUInteger _outputWidth;
	NSUInteger _outputHeight;
	MTLFXSpatialScalerColorProcessingMode _colorProcessingMode;
	MTLTextureUsage _outputTextureUsage;
}

@synthesize inputContentWidth = _inputContentWidth;
@synthesize inputContentHeight = _inputContentHeight;
@synthesize colorTexture = _colorTexture;
@synthesize outputTexture = _outputTexture;
@synthesize fence = _fence;
@synthesize sharpness = _sharpness;
@synthesize outputHeight = _outputHeight;

- (MTLTextureUsage)colorTextureUsage { return MTLTextureUsageShaderRead; }
- (MTLTextureUsage)outputTextureUsage { return _outputTextureUsage; }
- (MTLPixelFormat)colorTextureFormat { return _colorTextureFormat; }
- (MTLPixelFormat)outputTextureFormat { return _outputTextureFormat; }
- (NSUInteger)inputWidth { return _inputWidth; }
- (NSUInteger)inputHeight { return _inputHeight; }
- (NSUInteger)outputWidth { return _outputWidth; }
- (MTLFXSpatialScalerColorProcessingMode)colorProcessingMode { return _colorProcessingMode; }

+ (BOOL)supportsDevice:(id<MTLDevice>)device {
	if (!device) return NO;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
	return [device supportsFamily:MTLGPUFamilyMac1] ||
	       [device supportsFamily:MTLGPUFamilyMac2] ||
	       [device supportsFamily:MTLGPUFamilyCommon1];
#pragma clang diagnostic pop
}

- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                             descriptor:(MTLFXSpatialScalerDescriptor *)descriptor
                                  error:(NSError **)error {
	self = [super init];
	if (!self) return nil;

	if (!device || !descriptor ||
	    descriptor.inputWidth == 0 || descriptor.inputHeight == 0 ||
	    descriptor.outputWidth == 0 || descriptor.outputHeight == 0 ||
	    descriptor.colorTextureFormat == MTLPixelFormatInvalid ||
	    descriptor.outputTextureFormat == MTLPixelFormatInvalid) {
		return nil;
	}

	_device = device;
	_colorTextureFormat = descriptor.colorTextureFormat;
	_outputTextureFormat = descriptor.outputTextureFormat;
	_inputWidth = descriptor.inputWidth;
	_inputHeight = descriptor.inputHeight;
	_outputWidth = descriptor.outputWidth;
	_outputHeight = descriptor.outputHeight;
	_inputContentWidth = descriptor.inputWidth;
	_inputContentHeight = descriptor.inputHeight;
	_colorProcessingMode = descriptor.colorProcessingMode;
	_sharpness = 0.35f;

	BOOL needsRenderOutput = is_srgb_pixel_format(_outputTextureFormat);
	_outputTextureUsage = needsRenderOutput ? MTLTextureUsageRenderTarget : MTLTextureUsageShaderWrite;

	MTLCompileOptions *opts = [MTLCompileOptions new];
	opts.languageVersion = MTLLanguageVersion2_4;
	opts.fastMathEnabled = YES;
	NSError *localErr = nil;
	id<MTLLibrary> lib = [device newLibraryWithSource:kM3CMetalFXShaderSource options:opts error:&localErr];
	if (!lib) {
		if (error) *error = localErr;
		return nil;
	}

	uint32_t modeVal = (uint32_t)_colorProcessingMode;
	MTLFunctionConstantValues *fcv = [MTLFunctionConstantValues new];
	[fcv setConstantValue:&modeVal type:MTLDataTypeUInt atIndex:0];

	if (!needsRenderOutput) {
		id<MTLFunction> computeFn = [lib newFunctionWithName:@"m3c_spatial_compute" constantValues:fcv error:&localErr];
		if (computeFn) {
			_computePSO = [device newComputePipelineStateWithFunction:computeFn error:&localErr];
		}
		if (!_computePSO) {
			if (error) *error = localErr;
			return nil;
		}
	}

	// Single-pass RenderTarget PSO (zero intermediate VRAM!) for sRGB or RenderTarget-only outputs.
	id<MTLFunction> vsFn = [lib newFunctionWithName:@"m3c_spatial_vs"];
	id<MTLFunction> fsFn = [lib newFunctionWithName:@"m3c_spatial_fs" constantValues:fcv error:&localErr];
	if (vsFn && fsFn) {
		MTLRenderPipelineDescriptor *rpd = [MTLRenderPipelineDescriptor new];
		rpd.vertexFunction = vsFn;
		rpd.fragmentFunction = fsFn;
		rpd.colorAttachments[0].pixelFormat = _outputTextureFormat;
		_renderPSO = [device newRenderPipelineStateWithDescriptor:rpd error:&localErr];
	}
	if (needsRenderOutput && !_renderPSO) {
		if (error) *error = localErr;
		return nil;
	}

	return self;
}

- (void)encodeToCommandBuffer:(id<MTLCommandBuffer>)commandBuffer {
	if (!commandBuffer || !_colorTexture || !_outputTexture) return;

	NSUInteger texW = _colorTexture.width;
	NSUInteger texH = _colorTexture.height;
	NSUInteger contentW = _inputContentWidth > 0 ? MIN(_inputContentWidth, texW) : texW;
	NSUInteger contentH = _inputContentHeight > 0 ? MIN(_inputContentHeight, texH) : texH;
	NSUInteger outW = MIN(_outputWidth, _outputTexture.width);
	NSUInteger outH = MIN(_outputHeight, _outputTexture.height);
	if (contentW == 0 || contentH == 0 || outW == 0 || outH == 0) return;

	M3CScalerParams params;
	params.outputWidth  = (uint32_t)outW;
	params.outputHeight = (uint32_t)outH;
	params.scaleX       = (float)contentW / (float)outW;
	params.scaleY       = (float)contentH / (float)outH;
	params.invTexWidth  = 1.0f / (float)texW;
	params.invTexHeight = 1.0f / (float)texH;
	params.maxCoordX    = (float)contentW - 0.5f;
	params.maxCoordY    = (float)contentH - 0.5f;
	params.sharpness    = _sharpness;
	params.pad0 = 0;
	params.pad1 = 0;
	params.pad2 = 0;

	BOOL canComputeWrite = (_computePSO != nil) && ((_outputTexture.usage & MTLTextureUsageShaderWrite) != 0);
	if (canComputeWrite) {
		MTLSize tg = MTLSizeMake(16, 8, 1);
		MTLSize grid = MTLSizeMake((outW + tg.width - 1) / tg.width,
		                           (outH + tg.height - 1) / tg.height,
		                           1);
		id<MTLComputeCommandEncoder> enc = [commandBuffer computeCommandEncoder];
		enc.label = @"M3CSpatialScaler.CatmullRomCAS";
		if (_fence) {
			[enc waitForFence:_fence];
		}
		[enc setComputePipelineState:_computePSO];
		[enc setTexture:_colorTexture atIndex:0];
		[enc setTexture:_outputTexture atIndex:1];
		[enc setBytes:&params length:sizeof(params) atIndex:0];
		[enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
		if (_fence) {
			[enc updateFence:_fence];
		}
		[enc endEncoding];
	} else if (_renderPSO != nil) {
		MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
		rp.colorAttachments[0].texture = _outputTexture;
		rp.colorAttachments[0].loadAction = (outW == _outputTexture.width && outH == _outputTexture.height)
			? MTLLoadActionDontCare
			: MTLLoadActionLoad;
		rp.colorAttachments[0].storeAction = MTLStoreActionStore;
		id<MTLRenderCommandEncoder> rEnc = [commandBuffer renderCommandEncoderWithDescriptor:rp];
		rEnc.label = @"M3CSpatialScaler.CatmullRomCAS.Render";
		if (_fence) {
			[rEnc waitForFence:_fence beforeStages:MTLRenderStageFragment];
		}
		MTLViewport vp = { 0.0, 0.0, (double)outW, (double)outH, 0.0, 1.0 };
		MTLScissorRect sc = { 0, 0, outW, outH };
		[rEnc setViewport:vp];
		[rEnc setScissorRect:sc];
		[rEnc setRenderPipelineState:_renderPSO];
		[rEnc setFragmentTexture:_colorTexture atIndex:0];
		[rEnc setFragmentBytes:&params length:sizeof(params) atIndex:0];
		[rEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		if (_fence) {
			[rEnc updateFence:_fence afterStages:MTLRenderStageFragment];
		}
		[rEnc endEncoding];
	}
}

@end
