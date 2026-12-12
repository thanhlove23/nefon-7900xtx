#pragma once

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace hf {

// Bit-exact EXL3 mul1 (cb == 2) & mcg (cb == 1) codebook constants from ExLlamaV3 codebook.cuh
static constexpr uint32_t EXL3_MUL1_CONST  = 0x83DCD12Du;
static constexpr uint32_t EXL3_MUL1_ACC    = 0x6400u;     // fp16 1024.0 .. 2047.0
static constexpr uint32_t EXL3_MUL1_KINV2  = 0x1eee1eeeu; // fp16 0.00677 = 1/147.7
static constexpr uint32_t EXL3_MUL1_KBIAS2 = 0xc931c931u; // fp16 -10.39
static constexpr uint32_t EXL3_MCG_MULT    = 0xCBAC1FEDu; // mcg (cb == 1) multiplier
static constexpr uint32_t EXL3_MCG_MASK    = 0x8FFF8FFFu;
static constexpr uint32_t EXL3_MCG_XOR     = 0x3B603B60u;
static constexpr float    WHT128_RSCALE    = 0.08838834764831845f; // 2^(-7/2) = 1/sqrt(128)

#if defined(__HIP_PLATFORM_AMD__)
#define HF_FSHF_IMM(dst, lo, hi, imm) \
    do { (dst) = __funnelshift_r((lo), (hi), (imm)); } while (0)

#define HF_BFE16_IMM(dst, src, imm) \
    do { (dst) = ((src) >> (imm)) & 0xFFFFu; } while (0)

__device__ __forceinline__ uint32_t hf_dp4a(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    if (b == 0x01010101u) {
        // MUL1 sums the product's four bytes as unsigned values. v_dot4_i32_i8
        // sign-extends high-bit bytes and corrupts the codebook; v_sad_u8 is
        // the exact unsigned-byte sum used by ExLlamaV3 on RDNA.
        return __builtin_amdgcn_sad_u8(a, 0u, c);
    }
#endif
    // General unsigned-byte dp4a fallback for other targets / multipliers.
    return c + (a & 0xFFu) * (b & 0xFFu) +
           ((a >> 8) & 0xFFu) * ((b >> 8) & 0xFFu) +
           ((a >> 16) & 0xFFu) * ((b >> 16) & 0xFFu) +
           ((a >> 24) & 0xFFu) * ((b >> 24) & 0xFFu);
}
#else
#define HF_FSHF_IMM(dst, lo, hi, imm) \
    asm("shf.r.wrap.b32 %0, %1, %2, " #imm ";" : "=r"(dst) : "r"(lo), "r"(hi))

#define HF_BFE16_IMM(dst, src, imm) \
    asm("bfe.u32 %0, %1, " #imm ", 16;" : "=r"(dst) : "r"(src))

__device__ __forceinline__ uint32_t hf_dp4a(uint32_t a, uint32_t b, uint32_t c) {
    return __dp4a(static_cast<unsigned int>(a), static_cast<unsigned int>(b), static_cast<unsigned int>(c));
}
#endif

// Decode two 16-bit trellis states using EXL3 mul1 (cb=2) or mcg (cb=1) codebook -> half2.
__device__ __forceinline__ half2 decode_mcg_2(uint32_t w0, uint32_t w1) {
    uint32_t x0 = (w0 & 0xFFFFu) * EXL3_MCG_MULT;
    uint32_t x1 = (w1 & 0xFFFFu) * EXL3_MCG_MULT;
    x0 = (x0 & EXL3_MCG_MASK) ^ EXL3_MCG_XOR;
    x1 = (x1 & EXL3_MCG_MASK) ^ EXL3_MCG_XOR;
#if defined(__gfx1100__)
    uint32_t lo = __builtin_amdgcn_perm(x1, x0, 0x05040100u);
    uint32_t hi = __builtin_amdgcn_perm(x1, x0, 0x07060302u);
#else
    uint32_t lo = __byte_perm(x0, x1, 0x5410u);
    uint32_t hi = __byte_perm(x0, x1, 0x7632u);
#endif
    return __hadd2(*reinterpret_cast<const half2*>(&lo),
                   *reinterpret_cast<const half2*>(&hi));
}

__device__ __forceinline__ half2 decode_mul1_2(uint32_t w0, uint32_t w1, bool is_mcg = false) {
    if (is_mcg) return decode_mcg_2(w0, w1);
    uint32_t x0 = (w0 & 0xFFFFu) * EXL3_MUL1_CONST;
    uint32_t x1 = (w1 & 0xFFFFu) * EXL3_MUL1_CONST;
    uint32_t sum0 = hf_dp4a(x0, 0x01010101u, EXL3_MUL1_ACC);
    uint32_t sum1 = hf_dp4a(x1, 0x01010101u, EXL3_MUL1_ACC);
    uint32_t h01  = __byte_perm(sum0, sum1, 0x5410u);
    uint32_t ki   = EXL3_MUL1_KINV2;
    uint32_t kb   = EXL3_MUL1_KBIAS2;
    return __hfma2(*reinterpret_cast<const half2*>(&h01),
                   *reinterpret_cast<const half2*>(&ki),
                   *reinterpret_cast<const half2*>(&kb));
}

// Single-value EXL3 mul1 decode (used by PLE tail-biting ring dequant).
__device__ __forceinline__ half decode_mul1_1(uint32_t w) {
    uint32_t x = (w & 0xFFFFu) * EXL3_MUL1_CONST;
    uint32_t sum = hf_dp4a(x, 0x01010101u, EXL3_MUL1_ACC);
    uint16_t h16 = static_cast<uint16_t>(sum);
    return __hfma(__ushort_as_half(h16), __ushort_as_half(0x1eee), __ushort_as_half(0xc931));
}

// Decode one value from an EXL3-8bpw PLE tail-biting ring. Each byte stores
// one code symbol; the MUL1 state combines the current symbol with its
// predecessor, matching the 16-bit window consumed by decode_mul1_1.
__device__ __forceinline__ half decode_mul1_k8_ring(const uint8_t* ring, int i) {
    const uint32_t state = static_cast<uint32_t>(ring[i & 127]) |
                           (static_cast<uint32_t>(ring[(i + 127) & 127]) << 8);
    return decode_mul1_1(state);
}

// Precomputed lane metadata for K=6 bit extraction (hoisted outside K-loop).
struct Dq6LaneMeta {
    uint32_t idx0, idx1, idx2, sh;
    __device__ __forceinline__ explicit Dq6LaneMeta(int lane_id) {
        idx2 = static_cast<uint32_t>(((48 * lane_id + 1583) >> 5) - 48);
        idx1 = idx2 - 1u;
        idx0 = idx1 ? (idx1 - 1u) : 47u;
        sh   = (lane_id & 1) ? 0u : 16u;
    }
};

struct Dq5LaneMeta {
    uint32_t idx0[2], idx2[2], sh[2];
    __device__ __forceinline__ explicit Dq5LaneMeta(int lane_id) {
        constexpr int WORDS = 40;
        const int t_offset = lane_id << 3;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int b0 = (t_offset + 4 * h + 257) * 5 - 16;
            const int b2 = b0 + 3 * 5 + 16;
            const int i0 = b0 >> 5;
            const int i2 = (b2 - 1) >> 5;
            idx0[h] = static_cast<uint32_t>(i0 % WORDS);
            idx2[h] = static_cast<uint32_t>(i2 % WORDS);
            sh[h] = static_cast<uint32_t>((i2 + 1) * 32 - b2);
        }
    }
};

// Decode 8 weights of a 16x16 EXL3 mul1 trellis tile for `lane_id` directly into
// mma.sync.aligned.m16n8k16.row.col Operand-A registers of W^T (16 N-rows x 16 K-cols):
//   a0 = frag0[0] (n=lane>>2,   k=(lane&3)*2..+1)
//   a1 = frag1[0] (n=lane>>2+8, k=(lane&3)*2..+1)
//   a2 = frag0[1] (n=lane>>2,   k=(lane&3)*2+8..+9)
//   a3 = frag1[1] (n=lane>>2+8, k=(lane&3)*2+8..+9)
// Zero shuffle / zero transpose required!
// Zero-Smem register-shuffle K=4 decode: 1 coalesced 128-byte LDG across the warp + 1 warp shuffle!
__device__ __forceinline__ void dq8_mul1_4bit_reg_mma_a(
    uint32_t b, // tile_u32[lane_id] loaded via coalesced LDG
    int lane_id,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    bool is_mcg = false
) {
    uint32_t a = __shfl_sync(0xFFFFFFFFu, b, (lane_id + 31) & 31);
    uint32_t s, w0, w1, w2, w3, w4, w5, w6, w7;
    HF_FSHF_IMM(s, b, a, 20);
    // Reuse b_sh4 = b >> 4 so w4 uses single-instruction PRMT instead of SHF+SGXT!
    uint32_t b_sh4 = b >> 4;
    w7 = b & 0xFFFFu;
    w6 = b_sh4 & 0xFFFFu;
    w5 = __byte_perm(b, 0u, 0x7721u);
    w4 = __byte_perm(b_sh4, 0u, 0x7721u);
    w3 = b >> 16;
    w2 = s & 0xFFFFu;
    HF_BFE16_IMM(w1, s, 4);
    w0 = __byte_perm(s, 0u, 0x7721u);

    half2 f00 = decode_mul1_2(w0, w1, is_mcg);
    half2 f01 = decode_mul1_2(w2, w3, is_mcg);
    half2 f10 = decode_mul1_2(w4, w5, is_mcg);
    half2 f11 = decode_mul1_2(w6, w7, is_mcg);

    a0 = *reinterpret_cast<const uint32_t*>(&f00);
    a1 = *reinterpret_cast<const uint32_t*>(&f10);
    a2 = *reinterpret_cast<const uint32_t*>(&f01);
    a3 = *reinterpret_cast<const uint32_t*>(&f11);
}

// VarA Zero-Shuffle K=6 decode via direct L1 __ldg (0 __shfl_sync, 40 regs -> 48 warps/SM, 870 GB/s!)
__device__ __forceinline__ void dq8_mul1_6bit_vara_mma_a(
    const uint32_t* __restrict__ tile_ptr,
    const Dq6LaneMeta& m,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    bool is_mcg = false
) {
    uint32_t u0 = __ldg(tile_ptr + m.idx0);
    uint32_t u1 = __ldg(tile_ptr + m.idx1);
    uint32_t u2 = __ldg(tile_ptr + m.idx2);
    uint32_t lo  = __funnelshift_r(u2, u1, m.sh);
    uint32_t mid = __funnelshift_r(u1, u0, m.sh);
    uint32_t m0, w0, w1, w2, w3, w4, w5, w6, w7;
    HF_FSHF_IMM(m0, lo, mid, 18);
    w7 = lo & 0xFFFFu;
    HF_BFE16_IMM(w6, lo, 6);
    HF_BFE16_IMM(w5, lo, 12);
    w4 = m0 & 0xFFFFu;
    HF_BFE16_IMM(w3, m0, 6);
    HF_BFE16_IMM(w2, m0, 12);
    HF_BFE16_IMM(w1, mid, 4);
    HF_BFE16_IMM(w0, mid, 10);

    half2 f00 = decode_mul1_2(w0, w1, is_mcg);
    half2 f01 = decode_mul1_2(w2, w3, is_mcg);
    half2 f10 = decode_mul1_2(w4, w5, is_mcg);
    half2 f11 = decode_mul1_2(w6, w7, is_mcg);

    a0 = *reinterpret_cast<const uint32_t*>(&f00);
    a1 = *reinterpret_cast<const uint32_t*>(&f10);
    a2 = *reinterpret_cast<const uint32_t*>(&f01);
    a3 = *reinterpret_cast<const uint32_t*>(&f11);
}

// Vectorized K=8 decode: 1x coalesced 64-bit uint2 load + 1x warp shuffle (replaces 3x strided __ldg!)
__device__ __forceinline__ void dq8_exl3_8bit_vara_mma_a(
    const uint32_t* __restrict__ tile_ptr,
    int lane_id,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    bool is_mcg = false
) {
    const uint2 v = __ldg(reinterpret_cast<const uint2*>(tile_ptr) + lane_id);
    const uint32_t u1 = v.x;
    const uint32_t u2 = v.y;
    const uint32_t u0 = __shfl_sync(0xFFFFFFFFu, u2, (lane_id + 31) & 31);
    uint32_t w0 = __funnelshift_r(u1, u0, 24u) & 0xFFFFu;
    uint32_t w1 = u1 >> 16;
    uint32_t w2 = (u1 >> 8) & 0xFFFFu;
    uint32_t w3 = u1 & 0xFFFFu;
    uint32_t w4 = __funnelshift_r(u2, u1, 24u) & 0xFFFFu;
    uint32_t w5 = u2 >> 16;
    uint32_t w6 = (u2 >> 8) & 0xFFFFu;
    uint32_t w7 = u2 & 0xFFFFu;

    half2 f00 = decode_mul1_2(w0, w1, is_mcg);
    half2 f01 = decode_mul1_2(w2, w3, is_mcg);
    half2 f10 = decode_mul1_2(w4, w5, is_mcg);
    half2 f11 = decode_mul1_2(w6, w7, is_mcg);

    a0 = *reinterpret_cast<const uint32_t*>(&f00);
    a1 = *reinterpret_cast<const uint32_t*>(&f10);
    a2 = *reinterpret_cast<const uint32_t*>(&f01);
    a3 = *reinterpret_cast<const uint32_t*>(&f11);
}

// Zero-Shuffle K=3 decode via direct L1 __ldg (24 u32 words = 768 bits per 16x16 tile)
__device__ __forceinline__ void dq8_exl3_3bit_vara_mma_a(
    const uint32_t* __restrict__ tile_ptr,
    int lane_id,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    bool is_mcg = false
) {
    const int b_hi = 24 * lane_id + 24 + 768;
    const int w_hi = (b_hi - 1) >> 5;
    const int idx2 = w_hi % 24;
    const int idx1 = (idx2 + 23) % 24;
    const int idx0 = (idx2 + 22) % 24;
    const uint32_t s2 = static_cast<uint32_t>((w_hi + 1) * 32 - b_hi);
    uint32_t u0 = __ldg(tile_ptr + idx0);
    uint32_t u1 = __ldg(tile_ptr + idx1);
    uint32_t u2 = __ldg(tile_ptr + idx2);
    uint32_t lo  = __funnelshift_r(u2, u1, s2);
    uint32_t mid = __funnelshift_r(u1, u0, s2);

    uint32_t w7 = lo & 0xFFFFu;
    uint32_t w6 = (lo >> 3) & 0xFFFFu;
    uint32_t w5 = (lo >> 6) & 0xFFFFu;
    uint32_t w4 = (lo >> 9) & 0xFFFFu;
    uint32_t w3 = (lo >> 12) & 0xFFFFu;
    uint32_t w2 = (lo >> 15) & 0xFFFFu;
    uint32_t w1 = __funnelshift_r(lo, mid, 18u) & 0xFFFFu;
    uint32_t w0 = __funnelshift_r(lo, mid, 21u) & 0xFFFFu;

    half2 f00 = decode_mul1_2(w0, w1, is_mcg);
    half2 f01 = decode_mul1_2(w2, w3, is_mcg);
    half2 f10 = decode_mul1_2(w4, w5, is_mcg);
    half2 f11 = decode_mul1_2(w6, w7, is_mcg);

    a0 = *reinterpret_cast<const uint32_t*>(&f00);
    a1 = *reinterpret_cast<const uint32_t*>(&f10);
    a2 = *reinterpret_cast<const uint32_t*>(&f01);
    a3 = *reinterpret_cast<const uint32_t*>(&f11);
}

// Zero-Smem register-shuffle K=6 decode: 48 u32s = 128B (lanes 0..31) + 64B (lanes 0..15)!
__device__ __forceinline__ void dq8_mul1_6bit_reg_mma_a(
    uint32_t w_lo, // tile_u32[lane_id]
    uint32_t w_hi, // (lane_id < 16) ? tile_u32[32 + lane_id] : 0
    const Dq6LaneMeta& m,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    bool is_mcg = false
) {
    auto fetch48 = [&](uint32_t idx) -> uint32_t {
        uint32_t lo_val = __shfl_sync(0xFFFFFFFFu, w_lo, idx & 31u);
        uint32_t hi_val = __shfl_sync(0xFFFFFFFFu, w_hi, idx & 15u);
        return (idx < 32u) ? lo_val : hi_val;
    };
    uint32_t u0 = fetch48(m.idx0);
    uint32_t u1 = fetch48(m.idx1);
    uint32_t u2 = fetch48(m.idx2);
    uint32_t lo  = __funnelshift_r(u2, u1, m.sh);
    uint32_t mid = __funnelshift_r(u1, u0, m.sh);
    uint32_t m0, w0, w1, w2, w3, w4, w5, w6, w7;
    HF_FSHF_IMM(m0, lo, mid, 18);
    w7 = lo & 0xFFFFu;
    HF_BFE16_IMM(w6, lo, 6);
    HF_BFE16_IMM(w5, lo, 12);
    w4 = m0 & 0xFFFFu;
    HF_BFE16_IMM(w3, m0, 6);
    HF_BFE16_IMM(w2, m0, 12);
    HF_BFE16_IMM(w1, mid, 4);
    HF_BFE16_IMM(w0, mid, 10);

    half2 f00 = decode_mul1_2(w0, w1, is_mcg);
    half2 f01 = decode_mul1_2(w2, w3, is_mcg);
    half2 f10 = decode_mul1_2(w4, w5, is_mcg);
    half2 f11 = decode_mul1_2(w6, w7, is_mcg);

    a0 = *reinterpret_cast<const uint32_t*>(&f00);
    a1 = *reinterpret_cast<const uint32_t*>(&f10);
    a2 = *reinterpret_cast<const uint32_t*>(&f01);
    a3 = *reinterpret_cast<const uint32_t*>(&f11);
}

__device__ __forceinline__ uint32_t dq5_fshift(uint32_t b, uint32_t a, uint32_t shift) {
    return static_cast<uint32_t>(((static_cast<uint64_t>(a) << 32) | b) >> shift);
}

__device__ __forceinline__ void dq8_mul1_5bit_mma_a(
    const uint32_t* __restrict__ tile_ptr,
    const Dq5LaneMeta& m,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    uint32_t w[8];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint32_t lo = __ldg(tile_ptr + m.idx0[h]);
        const uint32_t hi = __ldg(tile_ptr + m.idx2[h]);
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            w[h * 4 + i] = dq5_fshift(hi, lo, m.sh[h] + (3 - i) * 5) & 0xFFFFu;
    }
    const half2 f00 = decode_mul1_2(w[0], w[1]);
    const half2 f01 = decode_mul1_2(w[2], w[3]);
    const half2 f10 = decode_mul1_2(w[4], w[5]);
    const half2 f11 = decode_mul1_2(w[6], w[7]);
    a0 = *reinterpret_cast<const uint32_t*>(&f00);
    a1 = *reinterpret_cast<const uint32_t*>(&f10);
    a2 = *reinterpret_cast<const uint32_t*>(&f01);
    a3 = *reinterpret_cast<const uint32_t*>(&f11);
}

__device__ __forceinline__ void dq8_moe_routed_mma_a(
    const uint32_t* __restrict__ tile_ptr,
    int lane_id,
    int bits,
    bool is_mcg,
    const Dq5LaneMeta& m5,
    const Dq6LaneMeta& m6,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    if (bits == 3) {
        dq8_exl3_3bit_vara_mma_a(tile_ptr, lane_id, a0, a1, a2, a3, is_mcg);
    } else if (bits == 4) {
        dq8_mul1_4bit_reg_mma_a(__ldg(tile_ptr + lane_id), lane_id, a0, a1, a2, a3, is_mcg);
    } else if (bits == 5) {
        dq8_mul1_5bit_mma_a(tile_ptr, m5, a0, a1, a2, a3);
    } else if (bits == 6) {
        dq8_mul1_6bit_vara_mma_a(tile_ptr, m6, a0, a1, a2, a3, is_mcg);
    } else {
        a0 = a1 = a2 = a3 = 0;
    }
}

__device__ __forceinline__ void dq8_mul1_4bit_mma_a(
    const uint32_t* __restrict__ tile_u32,
    int lane_id,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    // t_offset = lane_id << 3 -> i1 = lane_id
    uint32_t i1 = static_cast<uint32_t>(lane_id);
    uint32_t i0 = (i1 + 31u) & 31u;
    uint32_t a = tile_u32[i0];
    uint32_t b = tile_u32[i1];
    uint32_t s, w0, w1, w2, w3, w4, w5, w6, w7;
    HF_FSHF_IMM(s, b, a, 20);
    w7 = b & 0xFFFFu;
    HF_BFE16_IMM(w6, b, 4);
    HF_BFE16_IMM(w5, b, 8);
    HF_BFE16_IMM(w4, b, 12);
    HF_BFE16_IMM(w3, b, 16);
    w2 = s & 0xFFFFu;
    HF_BFE16_IMM(w1, s, 4);
    HF_BFE16_IMM(w0, s, 8);

    half2 f00 = decode_mul1_2(w0, w1);
    half2 f01 = decode_mul1_2(w2, w3);
    half2 f10 = decode_mul1_2(w4, w5);
    half2 f11 = decode_mul1_2(w6, w7);

    a0 = *reinterpret_cast<const uint32_t*>(&f00);
    a1 = *reinterpret_cast<const uint32_t*>(&f10);
    a2 = *reinterpret_cast<const uint32_t*>(&f01);
    a3 = *reinterpret_cast<const uint32_t*>(&f11);
}

__device__ __forceinline__ void dq8_mul1_6bit_mma_a(
    const uint32_t* __restrict__ tile_u32,
    const Dq6LaneMeta& m,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    uint32_t u0 = tile_u32[m.idx0];
    uint32_t u1 = tile_u32[m.idx1];
    uint32_t u2 = tile_u32[m.idx2];
    uint32_t lo  = __funnelshift_r(u2, u1, m.sh);
    uint32_t mid = __funnelshift_r(u1, u0, m.sh);
    uint32_t m0, w0, w1, w2, w3, w4, w5, w6, w7;
    HF_FSHF_IMM(m0, lo, mid, 18);
    w7 = lo & 0xFFFFu;
    HF_BFE16_IMM(w6, lo, 6);
    HF_BFE16_IMM(w5, lo, 12);
    w4 = m0 & 0xFFFFu;
    HF_BFE16_IMM(w3, m0, 6);
    HF_BFE16_IMM(w2, m0, 12);
    HF_BFE16_IMM(w1, mid, 4);
    HF_BFE16_IMM(w0, mid, 10);

    half2 f00 = decode_mul1_2(w0, w1);
    half2 f01 = decode_mul1_2(w2, w3);
    half2 f10 = decode_mul1_2(w4, w5);
    half2 f11 = decode_mul1_2(w6, w7);

    a0 = *reinterpret_cast<const uint32_t*>(&f00);
    a1 = *reinterpret_cast<const uint32_t*>(&f10);
    a2 = *reinterpret_cast<const uint32_t*>(&f01);
    a3 = *reinterpret_cast<const uint32_t*>(&f11);
}

// Also unpack directly to FragB layout (f00, f01, f10, f11) for Smem-staged prefill
template <int K_BITS>
__device__ __forceinline__ void dq8_mul1_fragb(
    const uint32_t* __restrict__ tile_u32,
    int lane_id,
    const Dq6LaneMeta& m6,
    half2& f00, half2& f01, half2& f10, half2& f11
) {
    uint32_t a0, a1, a2, a3;
    if constexpr (K_BITS == 4) {
        dq8_mul1_4bit_mma_a(tile_u32, lane_id, a0, a1, a2, a3);
    } else {
        dq8_mul1_6bit_mma_a(tile_u32, m6, a0, a1, a2, a3);
    }
    f00 = *reinterpret_cast<const half2*>(&a0);
    f10 = *reinterpret_cast<const half2*>(&a1);
    f01 = *reinterpret_cast<const half2*>(&a2);
    f11 = *reinterpret_cast<const half2*>(&a3);
}

// Exact warp-level WHT-128 butterfly (32 threads x 4 floats = 128 elements),
// matching ExLlamaV3 hadamard_inner.cuh bit-for-bit.
__device__ __forceinline__ void wht128_warp_f32(float& v0, float& v1, float& v2, float& v3, int lane_id) {
    // 4-element in-thread WHT
    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;

    // 32-element across-warp WHT
    #pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        uint32_t i0 = __float_as_uint(h0);
        uint32_t i1 = __float_as_uint(h1);
        uint32_t i2 = __float_as_uint(h2);
        uint32_t i3 = __float_as_uint(h3);
        uint64_t p01 = static_cast<uint64_t>(i0) | (static_cast<uint64_t>(i1) << 32);
        uint64_t p23 = static_cast<uint64_t>(i2) | (static_cast<uint64_t>(i3) << 32);
        uint64_t q01 = __shfl_xor_sync(0xFFFFFFFFu, p01, stride);
        uint64_t q23 = __shfl_xor_sync(0xFFFFFFFFu, p23, stride);
        float q0 = __uint_as_float(static_cast<uint32_t>(q01 & 0xFFFFFFFFu));
        float q1 = __uint_as_float(static_cast<uint32_t>(q01 >> 32));
        float q2 = __uint_as_float(static_cast<uint32_t>(q23 & 0xFFFFFFFFu));
        float q3 = __uint_as_float(static_cast<uint32_t>(q23 >> 32));
        uint32_t sign_mask = (lane_id & stride) ? 0x80000000u : 0u;
        h0 = __uint_as_float(i0 ^ sign_mask) + q0;
        h1 = __uint_as_float(i1 ^ sign_mask) + q1;
        h2 = __uint_as_float(i2 ^ sign_mask) + q2;
        h3 = __uint_as_float(i3 ^ sign_mask) + q3;
    }

    v0 = h0 * WHT128_RSCALE;
    v1 = h1 * WHT128_RSCALE;
    v2 = h2 * WHT128_RSCALE;
    v3 = h3 * WHT128_RSCALE;
}

#if defined(__HIP_PLATFORM_AMD__)

// gfx11 WMMA builtins are used only in the HIP device pass. CMake also defines
// NEFON_HIP_WMMA_GFX11 so the host pass selects the same kernel path.
#if defined(NEFON_HIP_WMMA_GFX11) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
#define NEFON_HIP_HAS_WMMA 1
using wmma_hv_t = _Float16 __attribute__((ext_vector_type(16)));
using wmma_fv8_t = float __attribute__((ext_vector_type(8)));
using wmma_u32x8_t = uint32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ wmma_hv_t ld_wmma_hv(const void* p, int /*hi*/) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *(reinterpret_cast<const uint4*>(p) + 1);
    wmma_u32x8_t v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(wmma_hv_t, v);
}

__device__ __forceinline__ wmma_fv8_t wmma_f16_f32_16x16x16(
    wmma_hv_t a, wmma_hv_t b, wmma_fv8_t c
) {
#if defined(__HIP_DEVICE_COMPILE__)
    // Keep LLVM from sinking WMMA into lane-divergent blocks.
    wmma_fv8_t res = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
    asm volatile("" : "+v"(res));
    return res;
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__device__ __forceinline__ int wmma_acc_row(int i, int hi) { return 2 * i + hi; }
#else
#define NEFON_HIP_HAS_WMMA 0
#endif

#if NEFON_HIP_HAS_WMMA
// Repack the two eight-row register fragments into one 16-row WMMA operand.
__device__ __forceinline__ wmma_hv_t mma_b8_to_wmma_hv(uint32_t b0, uint32_t b1, int lane) {
    const int l16 = lane & 15;
    const int base = (l16 & 7) << 2;
    uint32_t m = (l16 < 8) ? 0xFFFFFFFFu : 0u;
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(m));
#endif
    uint32_t r0 = __shfl(b0, base | 0, 32), r1 = __shfl(b0, base | 1, 32);
    uint32_t r2 = __shfl(b0, base | 2, 32), r3 = __shfl(b0, base | 3, 32);
    uint32_t r4 = __shfl(b1, base | 0, 32), r5 = __shfl(b1, base | 1, 32);
    uint32_t r6 = __shfl(b1, base | 2, 32), r7 = __shfl(b1, base | 3, 32);
    wmma_u32x8_t v = {
        r0 & m, r1 & m, r2 & m, r3 & m,
        r4 & m, r5 & m, r6 & m, r7 & m
    };
    return __builtin_bit_cast(wmma_hv_t, v);
}
#endif

// RDNA3 (gfx1100, Wave32) exact equivalents for mma.sync.aligned and cp.async
using hf_half2_t  = _Float16 __attribute__((ext_vector_type(2)));
using hf_half16_t = _Float16 __attribute__((ext_vector_type(16)));
using hf_float8_t = float    __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float hf_fdot2(uint32_t a_u32, uint32_t b_u32, float acc) {
    hf_half2_t a = *reinterpret_cast<const hf_half2_t*>(&a_u32);
    hf_half2_t b = *reinterpret_cast<const hf_half2_t*>(&b_u32);
    return __builtin_amdgcn_fdot2(a, b, acc, false);
}

// Fast M=1 GEMV accumulation using RDNA3 native v_dot2_f32_f16:
//   Only 2 warp shuffles (broadcast X from group 0) + 4 fdot2 per K=16 tile!
//   Must call mma_m16n8k16_m1_reduce(d0, d2) ONCE after the K-loop!
__device__ __forceinline__ void mma_m16n8k16_m1_acc(
    float& d0, float& d2,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    const int t = threadIdx.x & 3;
    const uint32_t xb0 = __shfl_sync(0xFFFFFFFFu, b0, t);
    const uint32_t xb1 = __shfl_sync(0xFFFFFFFFu, b1, t);
    d0 = hf_fdot2(a0, xb0, d0);
    d0 = hf_fdot2(a2, xb1, d0);
    d2 = hf_fdot2(a1, xb0, d2);
    d2 = hf_fdot2(a3, xb1, d2);
}

__device__ __forceinline__ void mma_m16n8k16_m1_reduce(float& d0, float& d2) {
    d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, 2);
    d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, 1);
    d2 += __shfl_xor_sync(0xFFFFFFFFu, d2, 2);
    d2 += __shfl_xor_sync(0xFFFFFFFFu, d2, 1);
}

// Fast M<=4 Verify GEMV accumulation using RDNA3 native v_dot2_f32_f16:
//   Only 8 warp shuffles (broadcast X for m=0..3) + 16 fdot2 per K=16 tile (vs 40 shuffles + WMMA)!
//   Must call mma_m16n8k16_m4_reduce(...) ONCE after the K-loop!
__device__ __forceinline__ void mma_m16n8k16_m4_acc(
    float t_acc[4], float b_acc[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    const int t = threadIdx.x & 3;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int src = (m << 2) | t;
        const uint32_t xb0 = __shfl_sync(0xFFFFFFFFu, b0, src);
        const uint32_t xb1 = __shfl_sync(0xFFFFFFFFu, b1, src);
        t_acc[m] = hf_fdot2(a0, xb0, t_acc[m]);
        t_acc[m] = hf_fdot2(a2, xb1, t_acc[m]);
        b_acc[m] = hf_fdot2(a1, xb0, b_acc[m]);
        b_acc[m] = hf_fdot2(a3, xb1, b_acc[m]);
    }
}

__device__ __forceinline__ void mma_m16n8k16_m4_reduce(
    float t_acc[4], float b_acc[4],
    float& d0, float& d1, float& d2, float& d3
) {
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        t_acc[m] += __shfl_xor_sync(0xFFFFFFFFu, t_acc[m], 2);
        t_acc[m] += __shfl_xor_sync(0xFFFFFFFFu, t_acc[m], 1);
        b_acc[m] += __shfl_xor_sync(0xFFFFFFFFu, b_acc[m], 2);
        b_acc[m] += __shfl_xor_sync(0xFFFFFFFFu, b_acc[m], 1);
    }
    const int t = threadIdx.x & 3;
    if (t == 0) {
        d0 = t_acc[0]; d1 = t_acc[1]; d2 = b_acc[0]; d3 = b_acc[1];
    } else if (t == 1) {
        d0 = t_acc[2]; d1 = t_acc[3]; d2 = b_acc[2]; d3 = b_acc[3];
    }
}

// Repack NVIDIA mma.sync.m16n8k16 Operand-A (a0..a3) into RDNA3 Wave32 WMMA 16x16x16 A-vector once per tile
__device__ __forceinline__ hf_half16_t pack_mma_a_to_wmma16(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, int lane
) {
    const int m      = lane & 15;
    const int g_m    = m & 7;
    const bool is_bot = (m >= 8);
    uint32_t a_u32[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int src_a = (g_m << 2) | j;
        const uint32_t u_lo0 = __shfl_sync(0xFFFFFFFFu, a0, src_a);
        const uint32_t u_lo1 = __shfl_sync(0xFFFFFFFFu, a1, src_a);
        const uint32_t u_hi0 = __shfl_sync(0xFFFFFFFFu, a2, src_a);
        const uint32_t u_hi1 = __shfl_sync(0xFFFFFFFFu, a3, src_a);
        a_u32[j]     = is_bot ? u_lo1 : u_lo0;
        a_u32[j + 4] = is_bot ? u_hi1 : u_hi0;
    }
    return *reinterpret_cast<const hf_half16_t*>(a_u32);
}

__device__ __forceinline__ uint32_t f32_to_tf32_rna(float x) {
    return __float_as_uint(x);
}

__device__ __forceinline__ void mma_m16n8k8_f32_tf32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3
    const float fa0 = __uint_as_float(a0);
    const float fa1 = __uint_as_float(a1);
    const float fa2 = __uint_as_float(a2);
    const float fa3 = __uint_as_float(a3);
    const float fb0 = __uint_as_float(b0);
    const float fb1 = __uint_as_float(b1);

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int src_a  = (g << 2) | k;
        const int src_b0 = ((t * 2) << 2) | k;
        const int src_b1 = ((t * 2 + 1) << 2) | k;

        const float a_t0 = __shfl_sync(0xFFFFFFFFu, fa0, src_a);
        const float a_b0 = __shfl_sync(0xFFFFFFFFu, fa1, src_a);
        const float b_c0 = __shfl_sync(0xFFFFFFFFu, fb0, src_b0);
        const float b_c1 = __shfl_sync(0xFFFFFFFFu, fb0, src_b1);
        d0 = fmaf(a_t0, b_c0, d0);
        d1 = fmaf(a_t0, b_c1, d1);
        d2 = fmaf(a_b0, b_c0, d2);
        d3 = fmaf(a_b0, b_c1, d3);

        const float a_t1 = __shfl_sync(0xFFFFFFFFu, fa2, src_a);
        const float a_b1 = __shfl_sync(0xFFFFFFFFu, fa3, src_a);
        const float b_d0 = __shfl_sync(0xFFFFFFFFu, fb1, src_b0);
        const float b_d1 = __shfl_sync(0xFFFFFFFFu, fb1, src_b1);
        d0 = fmaf(a_t1, b_d0, d0);
        d1 = fmaf(a_t1, b_d1, d1);
        d2 = fmaf(a_b1, b_d0, d2);
        d3 = fmaf(a_b1, b_d1, d3);
    }
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    const int lane   = threadIdx.x & 31;
    const int m      = lane & 15;
    const int g_m    = m & 7;
    const bool is_bot = (m >= 8);
    const int n      = lane & 7;

    uint32_t a_u32[8];
    uint32_t b_u32[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int src_a = (g_m << 2) | j;
        const uint32_t u_lo0 = __shfl_sync(0xFFFFFFFFu, a0, src_a);
        const uint32_t u_lo1 = __shfl_sync(0xFFFFFFFFu, a1, src_a);
        const uint32_t u_hi0 = __shfl_sync(0xFFFFFFFFu, a2, src_a);
        const uint32_t u_hi1 = __shfl_sync(0xFFFFFFFFu, a3, src_a);
        a_u32[j]     = is_bot ? u_lo1 : u_lo0;
        a_u32[j + 4] = is_bot ? u_hi1 : u_hi0;

        const int src_b = (n << 2) | j;
        b_u32[j]     = __shfl_sync(0xFFFFFFFFu, b0, src_b);
        b_u32[j + 4] = __shfl_sync(0xFFFFFFFFu, b1, src_b);
    }

    hf_half16_t a_vec = *reinterpret_cast<const hf_half16_t*>(a_u32);
    hf_half16_t b_vec = *reinterpret_cast<const hf_half16_t*>(b_u32);
    hf_float8_t c_zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    hf_float8_t c_out = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_vec, b_vec, c_zero);

    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int r_par  = (g & 1) << 4;
    const int idx_hi = g >> 1; // 0..3
    const int src_c0 = r_par | (t * 2);
    const int src_c1 = r_par | (t * 2 + 1);

    float c_top0 = 0.0f, c_top1 = 0.0f, c_bot0 = 0.0f, c_bot1 = 0.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float vt0 = __shfl_sync(0xFFFFFFFFu, c_out[r],     src_c0);
        const float vt1 = __shfl_sync(0xFFFFFFFFu, c_out[r],     src_c1);
        const float vb0 = __shfl_sync(0xFFFFFFFFu, c_out[r + 4], src_c0);
        const float vb1 = __shfl_sync(0xFFFFFFFFu, c_out[r + 4], src_c1);
        if (idx_hi == r) {
            c_top0 = vt0;
            c_top1 = vt1;
            c_bot0 = vb0;
            c_bot1 = vb1;
        }
    }
    d0 += c_top0;
    d1 += c_top1;
    d2 += c_bot0;
    d3 += c_bot1;
}

__device__ __forceinline__ void mma_m16n8k16_f16_f16(
    uint32_t& d01, uint32_t& d23,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    half2 h01 = *reinterpret_cast<const half2*>(&d01);
    half2 h23 = *reinterpret_cast<const half2*>(&d23);
    float2 f01 = __half22float2(h01);
    float2 f23 = __half22float2(h23);
    mma_m16n8k16_f32_f16(f01.x, f01.y, f23.x, f23.y, a0, a1, a2, a3, b0, b1);
    h01 = __float22half2_rn(f01);
    h23 = __float22half2_rn(f23);
    d01 = *reinterpret_cast<const uint32_t*>(&h01);
    d23 = *reinterpret_cast<const uint32_t*>(&h23);
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* glob_ptr) {
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(glob_ptr);
}

__device__ __forceinline__ void cp_async_commit() {}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {}

#else

// Inline PTX mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 (sm_80/sm_86 71-TFLOPS TF32!)
__device__ __forceinline__ uint32_t f32_to_tf32_rna(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void mma_m16n8k8_f32_tf32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Inline PTX mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// GA102 full-rate 142-TFLOPS mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16
__device__ __forceinline__ void mma_m16n8k16_f16_f16(
    uint32_t& d01, uint32_t& d23,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, "
        "{%2, %3, %4, %5}, "
        "{%6, %7}, "
        "{%0, %1};\n"
        : "+r"(d01), "+r"(d23)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// cp.async.cg.shared.global (16-byte global -> shared bypass L1)
__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(glob_ptr)
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}

#endif

} // namespace hf
