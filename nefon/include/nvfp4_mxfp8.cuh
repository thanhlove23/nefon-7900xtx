#pragma once

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace hf {

// ============================================================================
// Bit-Exact NVFP4 (FP4 E2M1 + FP8 E4M3FN block-16 + global outer scale)
// and MXFP8 (FP8 E4M3FN + UE8M0 block-32) Dequantization Primitives
// for both AMD HIP (gfx11/gfx12) and NVIDIA CUDA.
// ============================================================================

// Exact FP4 E2M1 -> float (nibble in 0..15; bit 3 = sign, bits 2:1 = exp, bit 0 = mant, bias = 1).
__host__ __device__ __forceinline__ float fp4_e2m1_to_f32(uint32_t nib) {
    constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 15u];
}

// Fast branchless FP4 E2M1 -> FP16 raw bits (uint16_t).
__host__ __device__ __forceinline__ uint16_t fp4_e2m1_to_f16_bits(uint32_t nib) {
    constexpr uint16_t kLut[16] = {
        0x0000u, 0x3800u, 0x3C00u, 0x3E00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u,
        0x8000u, 0xB800u, 0xBC00u, 0xBE00u, 0xC000u, 0xC200u, 0xC400u, 0xC600u
    };
    return kLut[nib & 15u];
}

// Exact FP8 E4M3FN -> float (1 sign, 4 exp bias=7, 3 mant; 0x7F/0xFF = NaN, no Inf).
__host__ __device__ __forceinline__ float fp8_e4m3fn_to_f32(uint8_t b) {
    const uint32_t sign = (static_cast<uint32_t>(b) >> 7) << 31;
    const uint32_t exp  = (static_cast<uint32_t>(b) >> 3) & 0xFu;
    const uint32_t mant = static_cast<uint32_t>(b) & 0x7u;
    if (exp == 0u) {
        if (mant == 0u) {
#ifdef __CUDA_ARCH__
            return __uint_as_float(sign);
#else
            union { uint32_t u; float f; } v{sign};
            return v.f;
#endif
        }
        // Subnormal: (-1)^s * mant * 2^-9
        const float mag = static_cast<float>(mant) * (1.0f / 512.0f);
        return sign ? -mag : mag;
    }
    if (exp == 15u && mant == 7u) {
        // E4M3FN NaN
#ifdef __CUDA_ARCH__
        return __uint_as_float(sign | 0x7FC00000u);
#else
        union { uint32_t u; float f; } v{sign | 0x7FC00000u};
        return v.f;
#endif
    }
    const uint32_t f32_bits = sign | ((exp + 120u) << 23) | (mant << 20);
#ifdef __CUDA_ARCH__
    return __uint_as_float(f32_bits);
#else
    union { uint32_t u; float f; } v{f32_bits};
    return v.f;
#endif
}

// Exact UE8M0 -> float: 2^(e - 127) for e in 0..254, NaN for e == 255.
__host__ __device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    const uint32_t bits = (e == 255u) ? 0x7FC00000u : (static_cast<uint32_t>(e) << 23);
#ifdef __CUDA_ARCH__
    return __uint_as_float(bits);
#else
    union { uint32_t u; float f; } v{bits};
    return v.f;
#endif
}

__device__ __forceinline__ uint32_t dequant_nvfp4x2_to_f16x2_bits(uint32_t lo_nib, uint32_t hi_nib, half2 sh2) {
    const uint32_t raw = static_cast<uint32_t>(fp4_e2m1_to_f16_bits(lo_nib)) |
                         (static_cast<uint32_t>(fp4_e2m1_to_f16_bits(hi_nib)) << 16);
    const half2 v = __hmul2(*reinterpret_cast<const half2*>(&raw), sh2);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// Unpack 8 NVFP4 weights (1 uint32_t = 4 packed bytes, low nibble first) scaled by `sc` -> uint4 (8 x half).
__device__ __forceinline__ uint4 dequant_nvfp4x8_to_f16x8(uint32_t packed, float sc) {
    const half2 sh2 = __float2half2_rn(sc);
    uint4 out;
    out.x = dequant_nvfp4x2_to_f16x2_bits(packed & 0xFu,        (packed >> 4)  & 0xFu, sh2);
    out.y = dequant_nvfp4x2_to_f16x2_bits((packed >> 8)  & 0xFu, (packed >> 12) & 0xFu, sh2);
    out.z = dequant_nvfp4x2_to_f16x2_bits((packed >> 16) & 0xFu, (packed >> 20) & 0xFu, sh2);
    out.w = dequant_nvfp4x2_to_f16x2_bits((packed >> 24) & 0xFu, (packed >> 28) & 0xFu, sh2);
    return out;
}

// Unpack 4 MXFP8 (E4M3FN) weights (1 uint32_t = 4 bytes) scaled by `sc` (UE8M0) -> uint2 (4 x half).
__device__ __forceinline__ uint2 dequant_mxfp8x4_to_f16x4(uint32_t packed, float sc) {
    const float f0 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(packed & 0xFFu)) * sc;
    const float f1 = fp8_e4m3fn_to_f32(static_cast<uint8_t>((packed >> 8) & 0xFFu)) * sc;
    const float f2 = fp8_e4m3fn_to_f32(static_cast<uint8_t>((packed >> 16) & 0xFFu)) * sc;
    const float f3 = fp8_e4m3fn_to_f32(static_cast<uint8_t>((packed >> 24) & 0xFFu)) * sc;
    half2 h0 = __floats2half2_rn(f0, f1);
    half2 h1 = __floats2half2_rn(f2, f3);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                      *reinterpret_cast<const uint32_t*>(&h1));
}

} // namespace hf
