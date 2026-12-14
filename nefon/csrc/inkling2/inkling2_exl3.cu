#include "inkling2_kernels.cuh"
#include "inkling2_moe.cuh"
#include "arena_allocator.cuh"
#include "exl3_sm86/mcg_codebook.cuh"

#include <cmath>
#include <stdexcept>

namespace hf {
namespace inkling2 {

namespace {

__device__ __forceinline__ float exl3_softcap(float x, float cap, float inv_cap) {
    return cap * tanhf(x * inv_cap);
}

__device__ __forceinline__ float exl3_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ __nv_bfloat16 exl3_swiglu_cap(
    float g, float u, float gate_cap, float inv_gate_cap, float up_cap, float inv_up_cap)
{
    return __float2bfloat16(exl3_silu(exl3_softcap(g, gate_cap, inv_gate_cap)) *
                            exl3_softcap(u, up_cap, inv_up_cap));
}

__device__ __forceinline__ float exl3_ring_decode_elem(
    const uint16_t* __restrict__ payload,
    int payload_words,
    int pmask,
    int K_bits,
    uint32_t sym_mask,
    float scale,
    int idx)
{
    uint32_t state = 0u;
    int filled = 0;
    int step = 0;
    while (filled < 16) {
        const int p = (idx - step) & pmask;
        const int bit = p * K_bits;
        const int widx = bit >> 4;
        const int boff = bit & 15;
        uint32_t w = static_cast<uint32_t>(payload[widx]);
        if (boff + K_bits > 16) {
            const int wnext = (widx + 1 < payload_words) ? (widx + 1) : 0;
            w |= static_cast<uint32_t>(payload[wnext]) << 16;
        }
        state |= (((w >> boff) & sym_mask) << filled);
        filled += K_bits;
        ++step;
    }
    return __half2float(decode_mul1_1(state & 0xFFFFu)) * scale;
}

// ============================================================================
// 1. BF16 <-> FP16 Conversion Helpers
// ============================================================================
__global__ __launch_bounds__(256)
void bf16_to_f16_kernel(const __nv_bfloat16* __restrict__ src, half* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(__bfloat162float(src[i]));
}

__global__ __launch_bounds__(256)
void f16_to_bf16_kernel(const half* __restrict__ src, __nv_bfloat16* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(__half2float(src[i]));
}

// GPU BF16 [N, K] -> symmetric group-32 Q4_0 quantizer (1 warp = 1 group of 32 elements).
__global__ __launch_bounds__(256)
void quantize_bf16_to_q4_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_w,
    __nv_bfloat16* __restrict__ dst_s,
    int N, int K)
{
    const int g_per_row = K >> 5;
    const int wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (wg >= N * g_per_row) return;
    const int lane = threadIdx.x & 31;
    const int base = wg << 5;

    const float v = __bfloat162float(src[base + lane]);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));

    const float sc = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    int q = __float2int_rn(v * inv);
    q = max(-7, min(7, q)) + 8;

    const int partner_q = __shfl_xor_sync(0xFFFFFFFFu, q, 1);
    if ((lane & 1) == 0) {
        dst_w[(wg << 4) + (lane >> 1)] = static_cast<uint8_t>((q & 0xF) | ((partner_q & 0xF) << 4));
    }
    if (lane == 0) {
        dst_s[wg] = __float2bfloat16(sc);
    }
}

// ============================================================================
// 2. Universal EXL3 (mul1, bits in 1..8) Dequantizer -> [N, K] BF16
//    Exact reconstruction of W = diag(svh) * WHT128_N * W_trellis * WHT128_K * diag(suh).
//    3-stage GPU pipeline (all 0-spill):
//      Stage A: unpack 16x16 trellis tiles -> [N, K] FP32
//      Stage B: in-place WHT-128 along K + multiply by suh[k]
//      Stage C: WHT-128 along N + multiply by svh[n] -> [N, K] BF16
// ============================================================================
__device__ __forceinline__ half dq1_mul1_anybits(
    const uint32_t* __restrict__ tile_u32,
    int t_offset,
    int bits)
{
    const int nw = bits * 8;
    const int b0 = t_offset * bits + bits - 16 + 256 * bits;
    const int b1 = b0 + 16;
    const int i0 = b0 >> 5;
    const int i1 = (b1 - 1) >> 5;
    const int s0 = ((i1 + 1) << 5) - b1;
    const uint32_t a = tile_u32[i0 % nw];
    const uint32_t b = tile_u32[i1 % nw];
    const uint32_t w = __funnelshift_r(b, a, s0) & 0xFFFFu;
    return decode_mul1_1(w);
}

// Stage A: 1 warp (32 threads) per 16x16 trellis tile -> unpacks 256 weights to [N, K] FP32.
// Grid: (N/16, K/16), Block: 32 threads.
__global__ __launch_bounds__(32)
void exl3_unpack_tiles_f32_kernel(
    const uint16_t* __restrict__ trellis, // [K/16, N/16, 16*bits]
    float* __restrict__ out_nk_f32,       // [N, K]
    int K,
    int N,
    int bits)
{
    const int nt = blockIdx.x;
    const int kt = blockIdx.y;
    const int n_tiles = N >> 4;
    const int lane = threadIdx.x; // 0..31

    const int tile_u32_cnt = bits * 8;
    const uint32_t* tile_u32 = reinterpret_cast<const uint32_t*>(trellis)
        + (static_cast<size_t>(kt) * n_tiles + nt) * tile_u32_cnt;

    const int n0 = (nt << 4) + (lane >> 2);
    const int k0 = (kt << 4) + ((lane & 3) << 1);

    if (bits == 4) {
        uint32_t a0, a1, a2, a3;
        dq8_mul1_4bit_mma_a(tile_u32, lane, a0, a1, a2, a3);
        const half2 f00 = *reinterpret_cast<const half2*>(&a0);
        const half2 f10 = *reinterpret_cast<const half2*>(&a1);
        const half2 f01 = *reinterpret_cast<const half2*>(&a2);
        const half2 f11 = *reinterpret_cast<const half2*>(&a3);
        out_nk_f32[static_cast<size_t>(n0) * K + k0 + 0]     = __low2float(f00);
        out_nk_f32[static_cast<size_t>(n0) * K + k0 + 1]     = __high2float(f00);
        out_nk_f32[static_cast<size_t>(n0) * K + k0 + 8]     = __low2float(f01);
        out_nk_f32[static_cast<size_t>(n0) * K + k0 + 9]     = __high2float(f01);
        out_nk_f32[static_cast<size_t>(n0 + 8) * K + k0 + 0] = __low2float(f10);
        out_nk_f32[static_cast<size_t>(n0 + 8) * K + k0 + 1] = __high2float(f10);
        out_nk_f32[static_cast<size_t>(n0 + 8) * K + k0 + 8] = __low2float(f11);
        out_nk_f32[static_cast<size_t>(n0 + 8) * K + k0 + 9] = __high2float(f11);
    } else if (bits == 6) {
        const Dq6LaneMeta m6(lane);
        uint32_t a0, a1, a2, a3;
        dq8_mul1_6bit_vara_mma_a(tile_u32, m6, a0, a1, a2, a3);
        const half2 f00 = *reinterpret_cast<const half2*>(&a0);
        const half2 f10 = *reinterpret_cast<const half2*>(&a1);
        const half2 f01 = *reinterpret_cast<const half2*>(&a2);
        const half2 f11 = *reinterpret_cast<const half2*>(&a3);
        out_nk_f32[static_cast<size_t>(n0) * K + k0 + 0]     = __low2float(f00);
        out_nk_f32[static_cast<size_t>(n0) * K + k0 + 1]     = __high2float(f00);
        out_nk_f32[static_cast<size_t>(n0) * K + k0 + 8]     = __low2float(f01);
        out_nk_f32[static_cast<size_t>(n0) * K + k0 + 9]     = __high2float(f01);
        out_nk_f32[static_cast<size_t>(n0 + 8) * K + k0 + 0] = __low2float(f10);
        out_nk_f32[static_cast<size_t>(n0 + 8) * K + k0 + 1] = __high2float(f10);
        out_nk_f32[static_cast<size_t>(n0 + 8) * K + k0 + 8] = __low2float(f11);
        out_nk_f32[static_cast<size_t>(n0 + 8) * K + k0 + 9] = __high2float(f11);
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float val = __half2float(dq1_mul1_anybits(tile_u32, lane * 8 + j, bits));
            const int n_loc = n0 + ((j >> 2) * 8);
            const int k_loc = k0 + (((j >> 1) & 1) * 8) + (j & 1);
            out_nk_f32[static_cast<size_t>(n_loc) * K + k_loc] = val;
        }
    }
}

// Stage B: WHT-128 along K + multiply by suh[k] (1 warp per 128-wide K-block of 1 row n).
__global__ __launch_bounds__(256)
void exl3_wht128_k_suh_kernel(
    float* __restrict__ w_nk,
    const half* __restrict__ suh,
    int K,
    int N)
{
    const int k_blks = K >> 7;
    const int wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (wg >= N * k_blks) return;
    const int n  = wg / k_blks;
    const int kb = wg - n * k_blks;
    const int lane = threadIdx.x & 31;
    const int col  = (kb << 7) + (lane << 2);

    float* row = w_nk + static_cast<size_t>(n) * K + col;
    float v0 = row[0], v1 = row[1], v2 = row[2], v3 = row[3];
    wht128_warp_f32(v0, v1, v2, v3, lane);

    const float s0 = __half2float(suh[col + 0]);
    const float s1 = __half2float(suh[col + 1]);
    const float s2 = __half2float(suh[col + 2]);
    const float s3 = __half2float(suh[col + 3]);
    row[0] = v0 * s0;
    row[1] = v1 * s1;
    row[2] = v2 * s2;
    row[3] = v3 * s3;
}

// Stage C: WHT-128 along N + multiply by svh[n] -> [N, K] BF16 (1 warp per 128-wide N-block of 1 col k).
__global__ __launch_bounds__(256)
void exl3_wht128_n_svh_to_bf16_kernel(
    const float* __restrict__ w_nk,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ out_bf16,
    int K,
    int N)
{
    const int n_blks = N >> 7;
    const int wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (wg >= K * n_blks) return;
    const int k  = wg / n_blks;
    const int nb = wg - k * n_blks;
    const int lane = threadIdx.x & 31;
    const int row0 = (nb << 7) + (lane << 2);

    float v0 = w_nk[static_cast<size_t>(row0 + 0) * K + k];
    float v1 = w_nk[static_cast<size_t>(row0 + 1) * K + k];
    float v2 = w_nk[static_cast<size_t>(row0 + 2) * K + k];
    float v3 = w_nk[static_cast<size_t>(row0 + 3) * K + k];
    wht128_warp_f32(v0, v1, v2, v3, lane);

    const float s0 = __half2float(svh[row0 + 0]);
    const float s1 = __half2float(svh[row0 + 1]);
    const float s2 = __half2float(svh[row0 + 2]);
    const float s3 = __half2float(svh[row0 + 3]);
    out_bf16[static_cast<size_t>(row0 + 0) * K + k] = __float2bfloat16(v0 * s0);
    out_bf16[static_cast<size_t>(row0 + 1) * K + k] = __float2bfloat16(v1 * s1);
    out_bf16[static_cast<size_t>(row0 + 2) * K + k] = __float2bfloat16(v2 * s2);
    out_bf16[static_cast<size_t>(row0 + 3) * K + k] = __float2bfloat16(v3 * s3);
}

// ============================================================================
// 3. ExLlamaV3 Tail-Biting Ring Embedding Dequantizer (embed.trellis + embed.signs)
//    Supports group_dim == 128 (WHT-128) and group_dim == 256 (WHT-256).
//    1 warp (32 threads) per (vocab_id, group in 0..groups-1).
// ============================================================================
__global__ __launch_bounds__(256)
void exl3_embed_dequant_bf16_kernel(
    const int16_t* __restrict__ trellis_rows, // [vocab, groups * (1 + group_dim * K_bits / 16)]
    const half* __restrict__ signs,           // [groups, group_dim]
    __nv_bfloat16* __restrict__ out_bf16,     // [vocab, hidden_size]
    int vocab_size,
    int hidden_size,
    int groups,
    int group_dim,
    int K_bits)
{
    const int wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (wg >= vocab_size * groups) return;
    const int v = wg / groups;
    const int g = wg - v * groups;
    const int lane = threadIdx.x & 31;

    const int payload_words = (group_dim * K_bits) >> 4;
    const int ring_words = 1 + payload_words;
    const uint16_t* ring = reinterpret_cast<const uint16_t*>(
        trellis_rows + static_cast<size_t>(wg) * ring_words);
    const float scale = __half2float(__ushort_as_half(ring[0]));
    const uint16_t* payload = ring + 1;
    const int pmask = group_dim - 1;
    const uint32_t sym_mask = (1u << K_bits) - 1u;

    const int d0 = lane << 2;
    float a0 = exl3_ring_decode_elem(payload, payload_words, pmask, K_bits, sym_mask, scale, d0 + 0);
    float a1 = exl3_ring_decode_elem(payload, payload_words, pmask, K_bits, sym_mask, scale, d0 + 1);
    float a2 = exl3_ring_decode_elem(payload, payload_words, pmask, K_bits, sym_mask, scale, d0 + 2);
    float a3 = exl3_ring_decode_elem(payload, payload_words, pmask, K_bits, sym_mask, scale, d0 + 3);
    wht128_warp_f32(a0, a1, a2, a3, lane);

    const half* s_ptr = signs + static_cast<size_t>(g) * group_dim;
    __nv_bfloat16* dst = out_bf16 + static_cast<size_t>(v) * hidden_size;

    if (group_dim == 256) {
        float b0 = exl3_ring_decode_elem(payload, payload_words, pmask, K_bits, sym_mask, scale, 128 + d0 + 0);
        float b1 = exl3_ring_decode_elem(payload, payload_words, pmask, K_bits, sym_mask, scale, 128 + d0 + 1);
        float b2 = exl3_ring_decode_elem(payload, payload_words, pmask, K_bits, sym_mask, scale, 128 + d0 + 2);
        float b3 = exl3_ring_decode_elem(payload, payload_words, pmask, K_bits, sym_mask, scale, 128 + d0 + 3);
        wht128_warp_f32(b0, b1, b2, b3, lane);

        constexpr float INV_SQRT2 = 0.7071067811865475f;
        const float l0 = (a0 + b0) * INV_SQRT2, h0 = (a0 - b0) * INV_SQRT2;
        const float l1 = (a1 + b1) * INV_SQRT2, h1 = (a1 - b1) * INV_SQRT2;
        const float l2 = (a2 + b2) * INV_SQRT2, h2 = (a2 - b2) * INV_SQRT2;
        const float l3 = (a3 + b3) * INV_SQRT2, h3 = (a3 - b3) * INV_SQRT2;

        const int c_lo = g * 256 + d0;
        if (c_lo + 0 < hidden_size) dst[c_lo + 0] = __float2bfloat16(l0 * __half2float(s_ptr[d0 + 0]));
        if (c_lo + 1 < hidden_size) dst[c_lo + 1] = __float2bfloat16(l1 * __half2float(s_ptr[d0 + 1]));
        if (c_lo + 2 < hidden_size) dst[c_lo + 2] = __float2bfloat16(l2 * __half2float(s_ptr[d0 + 2]));
        if (c_lo + 3 < hidden_size) dst[c_lo + 3] = __float2bfloat16(l3 * __half2float(s_ptr[d0 + 3]));

        const int c_hi = g * 256 + 128 + d0;
        if (c_hi + 0 < hidden_size) dst[c_hi + 0] = __float2bfloat16(h0 * __half2float(s_ptr[128 + d0 + 0]));
        if (c_hi + 1 < hidden_size) dst[c_hi + 1] = __float2bfloat16(h1 * __half2float(s_ptr[128 + d0 + 1]));
        if (c_hi + 2 < hidden_size) dst[c_hi + 2] = __float2bfloat16(h2 * __half2float(s_ptr[128 + d0 + 2]));
        if (c_hi + 3 < hidden_size) dst[c_hi + 3] = __float2bfloat16(h3 * __half2float(s_ptr[128 + d0 + 3]));
    } else {
        const int base_col = g * 128 + d0;
        if (base_col + 0 < hidden_size) dst[base_col + 0] = __float2bfloat16(a0 * __half2float(s_ptr[d0 + 0]));
        if (base_col + 1 < hidden_size) dst[base_col + 1] = __float2bfloat16(a1 * __half2float(s_ptr[d0 + 1]));
        if (base_col + 2 < hidden_size) dst[base_col + 2] = __float2bfloat16(a2 * __half2float(s_ptr[d0 + 2]));
        if (base_col + 3 < hidden_size) dst[base_col + 3] = __float2bfloat16(a3 * __half2float(s_ptr[d0 + 3]));
    }
}

// ============================================================================
// 4. Native EXL3 MoE Kernels for Inkling-2-Mini (4-bpw & 6-bpw mul1, Softcapped SwiGLU)
//    1 block (8 warps = 256 threads) = 128 output channels (exact WHT-128 block!).
//    Each warp owns 1 n_tile of 16 output cols and dots against LDS-resident WHT128(suh * x).
//    Zero VGPR/SGPR spills, zero scratch, 100% bit-exact with launch_exl3_linear!
// ============================================================================
template <int K_BITS>
__device__ __forceinline__ void exl3_warp_dot16_token(
    const uint32_t* __restrict__ tile_u32,
    const half* __restrict__ s_x_tile, // 16 halfs in LDS
    int lane,
    const Dq6LaneMeta& m6,
    float& acc0, // output for n0 = lane >> 2
    float& acc1  // output for n1 = (lane >> 2) + 8
) {
    uint32_t a0, a1, a2, a3;
    if constexpr (K_BITS == 4) {
        const uint32_t b = __ldg(tile_u32 + lane);
        dq8_mul1_4bit_reg_mma_a(b, lane, a0, a1, a2, a3);
    } else {
        dq8_mul1_6bit_vara_mma_a(tile_u32, m6, a0, a1, a2, a3);
    }
    const int k0 = (lane & 3) << 1;
#if defined(__HIP_PLATFORM_AMD__)
    const uint32_t x0 = *reinterpret_cast<const uint32_t*>(s_x_tile + k0);
    const uint32_t x1 = *reinterpret_cast<const uint32_t*>(s_x_tile + k0 + 8);
    acc0 = dot2_f16_acc(a0, x0, dot2_f16_acc(a2, x1, acc0));
    acc1 = dot2_f16_acc(a1, x0, dot2_f16_acc(a3, x1, acc1));
#else
    const float2 x0 = __half22float2(*reinterpret_cast<const half2*>(s_x_tile + k0));
    const float2 x1 = __half22float2(*reinterpret_cast<const half2*>(s_x_tile + k0 + 8));
    const float2 f00 = __half22float2(*reinterpret_cast<const half2*>(&a0));
    const float2 f10 = __half22float2(*reinterpret_cast<const half2*>(&a1));
    const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&a2));
    const float2 f11 = __half22float2(*reinterpret_cast<const half2*>(&a3));

    acc0 = fmaf(f00.x, x0.x, fmaf(f00.y, x0.y, fmaf(f01.x, x1.x, fmaf(f01.y, x1.y, acc0))));
    acc1 = fmaf(f10.x, x0.x, fmaf(f10.y, x0.y, fmaf(f11.x, x1.x, fmaf(f11.y, x1.y, acc1))));
#endif
}

// Stage 1: Gate + Up + Softcapped SwiGLU (per (token, k_slot), 128-wide inter block).
// Grid: (inter_size / 128, top_k, num_tokens), Block: 256 threads (8 warps).
template <int K_BITS>
__global__ __launch_bounds__(256)
void moe_exl3_w13_swiglu_kernel(
    const __nv_bfloat16* __restrict__ x,      // [T, H]
    const int32_t* __restrict__ top_k_idx,    // [T, top_k]
    const uint16_t* __restrict__ gate_trellis,// [E, H/16, inter/16, 16*bits]
    const half* __restrict__ gate_suh,        // [E, H]
    const half* __restrict__ gate_svh,        // [E, inter]
    const uint16_t* __restrict__ up_trellis,  // [E, H/16, inter/16, 16*bits]
    const half* __restrict__ up_suh,          // [E, H]
    const half* __restrict__ up_svh,          // [E, inter]
    __nv_bfloat16* __restrict__ inter_buf,    // [T, top_k, inter]
    int H, int inter, int top_k,
    float gate_cap, float inv_gate_cap,
    float up_cap, float inv_up_cap)
{
    constexpr int TILE_U32 = 8 * K_BITS;
    const int nb = blockIdx.x;       // 0 .. inter/128 - 1
    const int ks = blockIdx.y;       // 0 .. top_k - 1
    const int t  = blockIdx.z;       // 0 .. T - 1
    const int e  = top_k_idx[t * top_k + ks];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;       // 0..7
    const int lane = tid & 31;       // 0..31

    // Shared memory: s_xg[H] + s_xu[H] (8 KiB for H=2048) + output WHT scratch [2][128]
    extern __shared__ half s_mem[];
    half* s_xg = s_mem;
    half* s_xu = s_mem + H;
    __shared__ float s_out_g[128];
    __shared__ float s_out_u[128];

    // 1. Pre-rotate x[t] by gate_suh[e] and up_suh[e] + WHT-128 into LDS
    const __nv_bfloat16* x_row = x + static_cast<size_t>(t) * H;
    const half* g_suh = gate_suh + static_cast<size_t>(e) * H;
    const half* u_suh = up_suh   + static_cast<size_t>(e) * H;
    const int k_blks = H >> 7;
    for (int kb = warp; kb < k_blks; kb += 8) {
        const int col = (kb << 7) + (lane << 2);
        const float x0 = __bfloat162float(x_row[col + 0]);
        const float x1 = __bfloat162float(x_row[col + 1]);
        const float x2 = __bfloat162float(x_row[col + 2]);
        const float x3 = __bfloat162float(x_row[col + 3]);

        float g0 = x0 * __half2float(g_suh[col + 0]);
        float g1 = x1 * __half2float(g_suh[col + 1]);
        float g2 = x2 * __half2float(g_suh[col + 2]);
        float g3 = x3 * __half2float(g_suh[col + 3]);
        wht128_warp_f32(g0, g1, g2, g3, lane);
        s_xg[col + 0] = __float2half(g0);
        s_xg[col + 1] = __float2half(g1);
        s_xg[col + 2] = __float2half(g2);
        s_xg[col + 3] = __float2half(g3);

        float u0 = x0 * __half2float(u_suh[col + 0]);
        float u1 = x1 * __half2float(u_suh[col + 1]);
        float u2 = x2 * __half2float(u_suh[col + 2]);
        float u3 = x3 * __half2float(u_suh[col + 3]);
        wht128_warp_f32(u0, u1, u2, u3, lane);
        s_xu[col + 0] = __float2half(u0);
        s_xu[col + 1] = __float2half(u1);
        s_xu[col + 2] = __float2half(u2);
        s_xu[col + 3] = __float2half(u3);
    }
    __syncthreads();

    // 2. Warp warp_id computes 16 output cols: n_tile = nb * 8 + warp
    const int n_tiles = inter >> 4;
    const int k_tiles = H >> 4;
    const int nt = nb * 8 + warp;
    const size_t exp_u32_stride = static_cast<size_t>(k_tiles) * n_tiles * TILE_U32;
    const size_t kt_stride = static_cast<size_t>(n_tiles) * TILE_U32;
    const uint32_t* g_base = reinterpret_cast<const uint32_t*>(gate_trellis) + static_cast<size_t>(e) * exp_u32_stride + static_cast<size_t>(nt) * TILE_U32;
    const uint32_t* u_base = reinterpret_cast<const uint32_t*>(up_trellis)   + static_cast<size_t>(e) * exp_u32_stride + static_cast<size_t>(nt) * TILE_U32;

    const Dq6LaneMeta m6(lane);
    float g_a0 = 0.0f, g_a1 = 0.0f;
    float u_a0 = 0.0f, u_a1 = 0.0f;
    for (int kt = 0; kt < k_tiles; ++kt) {
        exl3_warp_dot16_token<K_BITS>(g_base + kt * kt_stride, s_xg + (kt << 4), lane, m6, g_a0, g_a1);
        exl3_warp_dot16_token<K_BITS>(u_base + kt * kt_stride, s_xu + (kt << 4), lane, m6, u_a0, u_a1);
    }

    // Reduce across the 4 lanes sharing each (n0, n1) row (lanes 4*r + 0..3)
    #pragma unroll
    for (int off = 2; off > 0; off >>= 1) {
        g_a0 += __shfl_down_sync(0xFFFFFFFFu, g_a0, off);
        g_a1 += __shfl_down_sync(0xFFFFFFFFu, g_a1, off);
        u_a0 += __shfl_down_sync(0xFFFFFFFFu, u_a0, off);
        u_a1 += __shfl_down_sync(0xFFFFFFFFu, u_a1, off);
    }
    if ((lane & 3) == 0) {
        const int r = lane >> 2; // 0..7
        s_out_g[warp * 16 + r]     = g_a0;
        s_out_g[warp * 16 + r + 8] = g_a1;
        s_out_u[warp * 16 + r]     = u_a0;
        s_out_u[warp * 16 + r + 8] = u_a1;
    }
    __syncthreads();

    // 3. WHT-128 + svh + softcapped SwiGLU (warp 0 handles all 128 outputs in 1 pass!)
    if (warp == 0) {
        const int loc = lane << 2;
        const int col = (nb << 7) + loc;
        float gv0 = s_out_g[loc + 0], gv1 = s_out_g[loc + 1], gv2 = s_out_g[loc + 2], gv3 = s_out_g[loc + 3];
        wht128_warp_f32(gv0, gv1, gv2, gv3, lane);
        float uv0 = s_out_u[loc + 0], uv1 = s_out_u[loc + 1], uv2 = s_out_u[loc + 2], uv3 = s_out_u[loc + 3];
        wht128_warp_f32(uv0, uv1, uv2, uv3, lane);

        const half* g_svh = gate_svh + static_cast<size_t>(e) * inter + col;
        const half* u_svh = up_svh   + static_cast<size_t>(e) * inter + col;
        __nv_bfloat16* dst = inter_buf + (static_cast<size_t>(t) * top_k + ks) * inter + col;

        dst[0] = exl3_swiglu_cap(gv0 * __half2float(g_svh[0]), uv0 * __half2float(u_svh[0]), gate_cap, inv_gate_cap, up_cap, inv_up_cap);
        dst[1] = exl3_swiglu_cap(gv1 * __half2float(g_svh[1]), uv1 * __half2float(u_svh[1]), gate_cap, inv_gate_cap, up_cap, inv_up_cap);
        dst[2] = exl3_swiglu_cap(gv2 * __half2float(g_svh[2]), uv2 * __half2float(u_svh[2]), gate_cap, inv_gate_cap, up_cap, inv_up_cap);
        dst[3] = exl3_swiglu_cap(gv3 * __half2float(g_svh[3]), uv3 * __half2float(u_svh[3]), gate_cap, inv_gate_cap, up_cap, inv_up_cap);
    }
}

// Stage 2: Down projection + weighted accumulate into out_f32 (or w2_partial BF16).
// Grid: (H / 128, top_k, num_tokens), Block: 256 threads (8 warps).
template <int K_BITS>
__global__ __launch_bounds__(256)
void moe_exl3_w2_kernel(
    const __nv_bfloat16* __restrict__ inter_buf, // [T, top_k, inter]
    const int32_t* __restrict__ top_k_idx,       // [T, top_k]
    const float* __restrict__ top_k_w,           // [T, top_k]
    const uint16_t* __restrict__ down_trellis,   // [E, inter/16, H/16, 16*bits]
    const half* __restrict__ down_suh,           // [E, inter]
    const half* __restrict__ down_svh,           // [E, H]
    float* __restrict__ out_f32,                 // [T, H] (atomicAdd if w2_partial == nullptr)
    __nv_bfloat16* __restrict__ w2_partial,      // [T, top_k, H] or nullptr
    int H, int inter, int top_k)
{
    constexpr int TILE_U32 = 8 * K_BITS;
    const int nb = blockIdx.x;       // 0 .. H/128 - 1
    const int ks = blockIdx.y;       // 0 .. top_k - 1
    const int t  = blockIdx.z;       // 0 .. T - 1
    const int e  = top_k_idx[t * top_k + ks];
    const float wt = top_k_w[t * top_k + ks];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    extern __shared__ half s_x[];
    __shared__ float s_out[128];

    // 1. Pre-rotate inter_buf[t, ks] by down_suh[e] + WHT-128 into LDS
    const __nv_bfloat16* in_row = inter_buf + (static_cast<size_t>(t) * top_k + ks) * inter;
    const half* d_suh = down_suh + static_cast<size_t>(e) * inter;
    const int k_blks = inter >> 7;
    for (int kb = warp; kb < k_blks; kb += 8) {
        const int col = (kb << 7) + (lane << 2);
        float v0 = __bfloat162float(in_row[col + 0]) * __half2float(d_suh[col + 0]);
        float v1 = __bfloat162float(in_row[col + 1]) * __half2float(d_suh[col + 1]);
        float v2 = __bfloat162float(in_row[col + 2]) * __half2float(d_suh[col + 2]);
        float v3 = __bfloat162float(in_row[col + 3]) * __half2float(d_suh[col + 3]);
        wht128_warp_f32(v0, v1, v2, v3, lane);
        s_x[col + 0] = __float2half(v0);
        s_x[col + 1] = __float2half(v1);
        s_x[col + 2] = __float2half(v2);
        s_x[col + 3] = __float2half(v3);
    }
    __syncthreads();

    // 2. Dot 16 output cols per warp
    const int n_tiles = H >> 4;
    const int k_tiles = inter >> 4;
    const int nt = nb * 8 + warp;
    const size_t exp_u32_stride = static_cast<size_t>(k_tiles) * n_tiles * TILE_U32;
    const size_t kt_stride = static_cast<size_t>(n_tiles) * TILE_U32;
    const uint32_t* d_base = reinterpret_cast<const uint32_t*>(down_trellis) + static_cast<size_t>(e) * exp_u32_stride + static_cast<size_t>(nt) * TILE_U32;

    const Dq6LaneMeta m6(lane);
    float a0 = 0.0f, a1 = 0.0f;
    for (int kt = 0; kt < k_tiles; ++kt) {
        exl3_warp_dot16_token<K_BITS>(d_base + kt * kt_stride, s_x + (kt << 4), lane, m6, a0, a1);
    }
    #pragma unroll
    for (int off = 2; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xFFFFFFFFu, a0, off);
        a1 += __shfl_down_sync(0xFFFFFFFFu, a1, off);
    }
    if ((lane & 3) == 0) {
        const int r = lane >> 2;
        s_out[warp * 16 + r]     = a0;
        s_out[warp * 16 + r + 8] = a1;
    }
    __syncthreads();

    // 3. WHT-128 + svh * top_k_w -> write
    if (warp == 0) {
        const int loc = lane << 2;
        const int col = (nb << 7) + loc;
        float v0 = s_out[loc + 0], v1 = s_out[loc + 1], v2 = s_out[loc + 2], v3 = s_out[loc + 3];
        wht128_warp_f32(v0, v1, v2, v3, lane);
        const half* d_svh = down_svh + static_cast<size_t>(e) * H + col;
        v0 *= __half2float(d_svh[0]) * wt;
        v1 *= __half2float(d_svh[1]) * wt;
        v2 *= __half2float(d_svh[2]) * wt;
        v3 *= __half2float(d_svh[3]) * wt;

        if (w2_partial != nullptr) {
            __nv_bfloat16* dst = w2_partial + (static_cast<size_t>(t) * top_k + ks) * H + col;
            dst[0] = __float2bfloat16(v0);
            dst[1] = __float2bfloat16(v1);
            dst[2] = __float2bfloat16(v2);
            dst[3] = __float2bfloat16(v3);
        } else {
            float* dst = out_f32 + static_cast<size_t>(t) * H + col;
            atomicAdd(&dst[0], v0);
            atomicAdd(&dst[1], v1);
            atomicAdd(&dst[2], v2);
            atomicAdd(&dst[3], v3);
        }
    }
}

__global__ __launch_bounds__(256)
void moe_exl3_reduce_partial_bf16_kernel(
    const __nv_bfloat16* __restrict__ w2_partial, // [T, top_k, H]
    __nv_bfloat16* __restrict__ out,              // [T, H]
    int T, int H, int top_k)
{
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= H || t >= T) return;
    float sum = 0.0f;
    for (int ks = 0; ks < top_k; ++ks) {
        sum += __bfloat162float(w2_partial[(static_cast<size_t>(t) * top_k + ks) * H + d]);
    }
    out[static_cast<size_t>(t) * H + d] = __float2bfloat16(sum);
}

__global__ __launch_bounds__(256)
void moe_exl3_f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

// ============================================================================
// 5. Expert-Grouped Batched WMMA EXL3 MoE Prefill (T > 8, BM=16, BK=128)
//    Dequantizes each 16x16 trellis tile ONCE per <=16 tokens routed to expert e!
//    On-the-fly WHT-128 per BK=128 chunk in 4-8 KiB LDS -> 0 spills, 16x less DRAM!
// ============================================================================
__global__ __launch_bounds__(256)
void moe_exl3_count_experts_kernel(
    const int32_t* __restrict__ top_k_idx,
    int32_t* __restrict__ expert_counts,
    int total_pairs)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_pairs) atomicAdd(&expert_counts[top_k_idx[i]], 1);
}

__global__ __launch_bounds__(256)
void moe_exl3_prefix_sum_kernel(
    int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ expert_offsets,
    int num_experts)
{
    if (threadIdx.x != 0) return;
    int sum = 0;
    for (int e = 0; e < num_experts; ++e) {
        expert_offsets[e] = sum;
        sum += expert_counts[e];
        expert_counts[e] = expert_offsets[e]; // reuse as write cursor
    }
    expert_offsets[num_experts] = sum;
}

__global__ __launch_bounds__(256)
void moe_exl3_scatter_pairs_kernel(
    const int32_t* __restrict__ top_k_idx,
    int32_t* __restrict__ write_cursors,
    int32_t* __restrict__ sorted_pairs,
    int num_tokens, int top_k)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_tokens * top_k) return;
    const int e = top_k_idx[i];
    const int pos = atomicAdd(&write_cursors[e], 1);
    const int t = i / top_k;
    const int k = i - t * top_k;
    sorted_pairs[pos] = (t << 4) | k;
}

// ============================================================================
// 5. Expert-Grouped Pre-Rotation & Small-Batch (T=2..15, v_dot2) + WMMA (T>=16, BM=64)
//    - Pre-rotates X / inter_buf ONCE per (sorted_pos, kb) -> eliminates 9x/18x WHT-128s!
//    - Small-batch (T=2..15): non-WMMA v_dot2_f32_f16 (0 mma_a_to_wmma_hv shuffles, ~44 VGPRs)
//    - Prefill (T>=16): split gate/up + down BM=64 WMMA (~105 VGPRs, 16 KiB LDS, coalesced uint4)
// ============================================================================
__global__ __launch_bounds__(256)
void moe_exl3_prerotate_x_sorted_kernel(
    const __nv_bfloat16* __restrict__ x,          // [T, H]
    const int32_t* __restrict__ top_k_idx,        // [T, top_k]
    const int32_t* __restrict__ sorted_pairs,     // [total_pairs]
    const half* __restrict__ suh,                 // [E, H]
    half* __restrict__ x_rot_sorted,              // [total_pairs, H]
    int total_pairs, int H, int top_k)
{
    const int k_blks = H >> 7;
    const int wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (wg >= total_pairs * k_blks) return;
    const int pos  = wg / k_blks;
    const int kb   = wg - pos * k_blks;
    const int lane = threadIdx.x & 31;

    const int p   = sorted_pairs[pos];
    const int tok = p >> 4;
    const int ks  = p & 15;
    const int e   = top_k_idx[tok * top_k + ks];
    const int col = (kb << 7) + (lane << 2);

    const __nv_bfloat16* xr = x + static_cast<size_t>(tok) * H + col;
    const half* sr = suh + static_cast<size_t>(e) * H + col;
    float v0 = __bfloat162float(xr[0]) * __half2float(sr[0]);
    float v1 = __bfloat162float(xr[1]) * __half2float(sr[1]);
    float v2 = __bfloat162float(xr[2]) * __half2float(sr[2]);
    float v3 = __bfloat162float(xr[3]) * __half2float(sr[3]);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    half* dst = x_rot_sorted + static_cast<size_t>(pos) * H + col;
    dst[0] = __float2half(v0); dst[1] = __float2half(v1);
    dst[2] = __float2half(v2); dst[3] = __float2half(v3);
}

// In-place BF16 -> rotated FP16 on sorted inter_buf [total_pairs, inter] (same 2 bytes/elem!).
__global__ __launch_bounds__(256)
void moe_exl3_prerotate_inter_sorted_kernel(
    __nv_bfloat16* __restrict__ inter_sorted,     // [total_pairs, inter] (in-place -> half)
    const int32_t* __restrict__ top_k_idx,        // [T, top_k]
    const int32_t* __restrict__ sorted_pairs,     // [total_pairs]
    const half* __restrict__ down_suh,            // [E, inter]
    int total_pairs, int inter, int top_k)
{
    const int k_blks = inter >> 7;
    const int wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (wg >= total_pairs * k_blks) return;
    const int pos  = wg / k_blks;
    const int kb   = wg - pos * k_blks;
    const int lane = threadIdx.x & 31;

    const int p   = sorted_pairs[pos];
    const int tok = p >> 4;
    const int ks  = p & 15;
    const int e   = top_k_idx[tok * top_k + ks];
    const int col = (kb << 7) + (lane << 2);

    __nv_bfloat16* ir = inter_sorted + static_cast<size_t>(pos) * inter + col;
    const half* sr = down_suh + static_cast<size_t>(e) * inter + col;
    float v0 = __bfloat162float(ir[0]) * __half2float(sr[0]);
    float v1 = __bfloat162float(ir[1]) * __half2float(sr[1]);
    float v2 = __bfloat162float(ir[2]) * __half2float(sr[2]);
    float v3 = __bfloat162float(ir[3]) * __half2float(sr[3]);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    half* dst = reinterpret_cast<half*>(ir);
    dst[0] = __float2half(v0); dst[1] = __float2half(v1);
    dst[2] = __float2half(v2); dst[3] = __float2half(v3);
}

// Small-batch (T=2..15) expert-grouped W13 (Gate + Up + SwiGLU) using v_dot2_f32_f16 (BM=4, 0 shuffles!).
// Grid: (inter / 128, num_experts), Block: 256 threads.
template <int K_BITS>
__global__ __launch_bounds__(256)
void moe_exl3_w13_small_batch_kernel(
    const __nv_bfloat16* __restrict__ x,        // [T, H]
    const int32_t* __restrict__ expert_offsets, // [E + 1]
    const int32_t* __restrict__ sorted_pairs,   // [T * top_k]
    const uint16_t* __restrict__ gate_trellis,
    const half* __restrict__ gate_suh,
    const half* __restrict__ gate_svh,
    const uint16_t* __restrict__ up_trellis,
    const half* __restrict__ up_suh,
    const half* __restrict__ up_svh,
    __nv_bfloat16* __restrict__ inter_buf,      // [T, top_k, inter]
    int H, int inter, int top_k,
    float gate_cap, float inv_gate_cap,
    float up_cap, float inv_up_cap)
{
    constexpr int TILE_U32 = 8 * K_BITS;
    const int nb = blockIdx.x;
    const int e  = blockIdx.y;
    const int beg = expert_offsets[e];
    const int end = expert_offsets[e + 1];
    if (beg >= end) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k0   = (lane & 3) << 1;

    __shared__ union {
        struct { half g[4][128]; half u[4][128]; } in;     // 2 KiB
        struct { float g[4][128]; float u[4][128]; } out;  // 4 KiB
    } smem;
    __shared__ int32_t s_pairs[4];

    const int n_tiles = inter >> 4;
    const int k_tiles = H >> 4;
    const int k_blks  = H >> 7;
    const int nt = nb * 8 + warp;
    const size_t exp_u32_stride = static_cast<size_t>(k_tiles) * n_tiles * TILE_U32;
    const size_t kt_stride = static_cast<size_t>(n_tiles) * TILE_U32;
    const uint32_t* g_base = reinterpret_cast<const uint32_t*>(gate_trellis) + static_cast<size_t>(e) * exp_u32_stride + static_cast<size_t>(nt) * TILE_U32;
    const uint32_t* u_base = reinterpret_cast<const uint32_t*>(up_trellis)   + static_cast<size_t>(e) * exp_u32_stride + static_cast<size_t>(nt) * TILE_U32;
    const half* g_suh = gate_suh + static_cast<size_t>(e) * H;
    const half* u_suh = up_suh   + static_cast<size_t>(e) * H;
    const half* g_svh = gate_svh + static_cast<size_t>(e) * inter + (nb << 7);
    const half* u_svh = up_svh   + static_cast<size_t>(e) * inter + (nb << 7);
    const Dq6LaneMeta m6(lane);

    for (int base_p = beg; base_p < end; base_p += 4) {
        const int m_cnt = min(4, end - base_p);
        if (tid < m_cnt) s_pairs[tid] = sorted_pairs[base_p + tid];
        __syncthreads();

        float ga0[4] = {0.f, 0.f, 0.f, 0.f}, ga1[4] = {0.f, 0.f, 0.f, 0.f};
        float ua0[4] = {0.f, 0.f, 0.f, 0.f}, ua1[4] = {0.f, 0.f, 0.f, 0.f};

        for (int kb = 0; kb < k_blks; ++kb) {
            const int col = (kb << 7) + (lane << 2);
            const int loc = lane << 2;
            if (warp < m_cnt) {
                const int tok = s_pairs[warp] >> 4;
                const __nv_bfloat16* xr = x + static_cast<size_t>(tok) * H + col;
                const float x0 = __bfloat162float(xr[0]), x1 = __bfloat162float(xr[1]);
                const float x2 = __bfloat162float(xr[2]), x3 = __bfloat162float(xr[3]);
                float g0 = x0 * __half2float(g_suh[col + 0]), g1 = x1 * __half2float(g_suh[col + 1]);
                float g2 = x2 * __half2float(g_suh[col + 2]), g3 = x3 * __half2float(g_suh[col + 3]);
                wht128_warp_f32(g0, g1, g2, g3, lane);
                smem.in.g[warp][loc + 0] = __float2half(g0); smem.in.g[warp][loc + 1] = __float2half(g1);
                smem.in.g[warp][loc + 2] = __float2half(g2); smem.in.g[warp][loc + 3] = __float2half(g3);
            } else if (warp >= 4 && (warp - 4) < m_cnt) {
                const int m = warp - 4;
                const int tok = s_pairs[m] >> 4;
                const __nv_bfloat16* xr = x + static_cast<size_t>(tok) * H + col;
                const float x0 = __bfloat162float(xr[0]), x1 = __bfloat162float(xr[1]);
                const float x2 = __bfloat162float(xr[2]), x3 = __bfloat162float(xr[3]);
                float u0 = x0 * __half2float(u_suh[col + 0]), u1 = x1 * __half2float(u_suh[col + 1]);
                float u2 = x2 * __half2float(u_suh[col + 2]), u3 = x3 * __half2float(u_suh[col + 3]);
                wht128_warp_f32(u0, u1, u2, u3, lane);
                smem.in.u[m][loc + 0] = __float2half(u0); smem.in.u[m][loc + 1] = __float2half(u1);
                smem.in.u[m][loc + 2] = __float2half(u2); smem.in.u[m][loc + 3] = __float2half(u3);
            }
            __syncthreads();

            for (int kloc = 0; kloc < 8; ++kloc) {
                const int kt = (kb << 3) + kloc;
                const int k_off = (kloc << 4) + k0;
                uint32_t a0, a1, a2, a3;
                if constexpr (K_BITS == 4) {
                    const uint32_t b = __ldg(g_base + kt * kt_stride + lane);
                    dq8_mul1_4bit_reg_mma_a(b, lane, a0, a1, a2, a3);
                } else {
                    dq8_mul1_6bit_vara_mma_a(g_base + kt * kt_stride, m6, a0, a1, a2, a3);
                }
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < m_cnt) {
#if defined(__HIP_PLATFORM_AMD__)
                        const uint32_t xv0 = *reinterpret_cast<const uint32_t*>(&smem.in.g[m][k_off]);
                        const uint32_t xv1 = *reinterpret_cast<const uint32_t*>(&smem.in.g[m][k_off + 8]);
                        ga0[m] = dot2_f16_acc(a0, xv0, dot2_f16_acc(a2, xv1, ga0[m]));
                        ga1[m] = dot2_f16_acc(a1, xv0, dot2_f16_acc(a3, xv1, ga1[m]));
#else
                        const float2 xv0 = __half22float2(*reinterpret_cast<const half2*>(&smem.in.g[m][k_off]));
                        const float2 xv1 = __half22float2(*reinterpret_cast<const half2*>(&smem.in.g[m][k_off + 8]));
                        const float2 f00 = __half22float2(*reinterpret_cast<const half2*>(&a0));
                        const float2 f10 = __half22float2(*reinterpret_cast<const half2*>(&a1));
                        const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&a2));
                        const float2 f11 = __half22float2(*reinterpret_cast<const half2*>(&a3));
                        ga0[m] = fmaf(f00.x, xv0.x, fmaf(f00.y, xv0.y, fmaf(f01.x, xv1.x, fmaf(f01.y, xv1.y, ga0[m]))));
                        ga1[m] = fmaf(f10.x, xv0.x, fmaf(f10.y, xv0.y, fmaf(f11.x, xv1.x, fmaf(f11.y, xv1.y, ga1[m]))));
#endif
                    }
                }

                if constexpr (K_BITS == 4) {
                    const uint32_t b = __ldg(u_base + kt * kt_stride + lane);
                    dq8_mul1_4bit_reg_mma_a(b, lane, a0, a1, a2, a3);
                } else {
                    dq8_mul1_6bit_vara_mma_a(u_base + kt * kt_stride, m6, a0, a1, a2, a3);
                }
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < m_cnt) {
#if defined(__HIP_PLATFORM_AMD__)
                        const uint32_t xv0 = *reinterpret_cast<const uint32_t*>(&smem.in.u[m][k_off]);
                        const uint32_t xv1 = *reinterpret_cast<const uint32_t*>(&smem.in.u[m][k_off + 8]);
                        ua0[m] = dot2_f16_acc(a0, xv0, dot2_f16_acc(a2, xv1, ua0[m]));
                        ua1[m] = dot2_f16_acc(a1, xv0, dot2_f16_acc(a3, xv1, ua1[m]));
#else
                        const float2 xv0 = __half22float2(*reinterpret_cast<const half2*>(&smem.in.u[m][k_off]));
                        const float2 xv1 = __half22float2(*reinterpret_cast<const half2*>(&smem.in.u[m][k_off + 8]));
                        const float2 f00 = __half22float2(*reinterpret_cast<const half2*>(&a0));
                        const float2 f10 = __half22float2(*reinterpret_cast<const half2*>(&a1));
                        const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&a2));
                        const float2 f11 = __half22float2(*reinterpret_cast<const half2*>(&a3));
                        ua0[m] = fmaf(f00.x, xv0.x, fmaf(f00.y, xv0.y, fmaf(f01.x, xv1.x, fmaf(f01.y, xv1.y, ua0[m]))));
                        ua1[m] = fmaf(f10.x, xv0.x, fmaf(f10.y, xv0.y, fmaf(f11.x, xv1.x, fmaf(f11.y, xv1.y, ua1[m]))));
#endif
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                #pragma unroll
                for (int off = 2; off > 0; off >>= 1) {
                    ga0[m] += __shfl_down_sync(0xFFFFFFFFu, ga0[m], off);
                    ga1[m] += __shfl_down_sync(0xFFFFFFFFu, ga1[m], off);
                    ua0[m] += __shfl_down_sync(0xFFFFFFFFu, ua0[m], off);
                    ua1[m] += __shfl_down_sync(0xFFFFFFFFu, ua1[m], off);
                }
                if ((lane & 3) == 0) {
                    const int r = lane >> 2;
                    smem.out.g[m][warp * 16 + r]     = ga0[m];
                    smem.out.g[m][warp * 16 + r + 8] = ga1[m];
                    smem.out.u[m][warp * 16 + r]     = ua0[m];
                    smem.out.u[m][warp * 16 + r + 8] = ua1[m];
                }
            }
        }
        __syncthreads();

        if (warp < m_cnt) {
            const int loc = lane << 2;
            float gv0 = smem.out.g[warp][loc + 0], gv1 = smem.out.g[warp][loc + 1], gv2 = smem.out.g[warp][loc + 2], gv3 = smem.out.g[warp][loc + 3];
            wht128_warp_f32(gv0, gv1, gv2, gv3, lane);
            float uv0 = smem.out.u[warp][loc + 0], uv1 = smem.out.u[warp][loc + 1], uv2 = smem.out.u[warp][loc + 2], uv3 = smem.out.u[warp][loc + 3];
            wht128_warp_f32(uv0, uv1, uv2, uv3, lane);

            __nv_bfloat16* dst = inter_buf + static_cast<size_t>(base_p + warp) * inter + (nb << 7) + loc;
            dst[0] = exl3_swiglu_cap(gv0 * __half2float(g_svh[loc + 0]), uv0 * __half2float(u_svh[loc + 0]), gate_cap, inv_gate_cap, up_cap, inv_up_cap);
            dst[1] = exl3_swiglu_cap(gv1 * __half2float(g_svh[loc + 1]), uv1 * __half2float(u_svh[loc + 1]), gate_cap, inv_gate_cap, up_cap, inv_up_cap);
            dst[2] = exl3_swiglu_cap(gv2 * __half2float(g_svh[loc + 2]), uv2 * __half2float(u_svh[loc + 2]), gate_cap, inv_gate_cap, up_cap, inv_up_cap);
            dst[3] = exl3_swiglu_cap(gv3 * __half2float(g_svh[loc + 3]), uv3 * __half2float(u_svh[loc + 3]), gate_cap, inv_gate_cap, up_cap, inv_up_cap);
        }
        __syncthreads();
    }
}

// Small-batch (T=2..15) expert-grouped W2 (Down) using v_dot2_f32_f16 (BM=4, 0 shuffles, pre-rotated input!).
// Grid: (H / 128, num_experts), Block: 256 threads.
template <int K_BITS>
__global__ __launch_bounds__(256)
void moe_exl3_w2_small_batch_kernel(
    const half* __restrict__ inter_rot_sorted,   // [total_pairs, inter] (pre-rotated!)
    const float* __restrict__ top_k_w,           // [T, top_k]
    const int32_t* __restrict__ expert_offsets,  // [E + 1]
    const int32_t* __restrict__ sorted_pairs,    // [T * top_k]
    const uint16_t* __restrict__ down_trellis,
    const half* __restrict__ down_svh,
    __nv_bfloat16* __restrict__ w2_partial,      // [T, top_k, H]
    int H, int inter, int top_k)
{
    constexpr int TILE_U32 = 8 * K_BITS;
    const int nb = blockIdx.x;
    const int e  = blockIdx.y;
    const int beg = expert_offsets[e];
    const int end = expert_offsets[e + 1];
    if (beg >= end) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k0   = (lane & 3) << 1;

    __shared__ union {
        half  in[4][128];  // 1 KiB
        float out[4][128]; // 2 KiB
    } smem;
    __shared__ int32_t s_pairs[4];

    const int n_tiles = H >> 4;
    const int k_tiles = inter >> 4;
    const int k_blks  = inter >> 7;
    const int nt = nb * 8 + warp;
    const size_t exp_u32_stride = static_cast<size_t>(k_tiles) * n_tiles * TILE_U32;
    const size_t kt_stride = static_cast<size_t>(n_tiles) * TILE_U32;
    const uint32_t* d_base = reinterpret_cast<const uint32_t*>(down_trellis) + static_cast<size_t>(e) * exp_u32_stride + static_cast<size_t>(nt) * TILE_U32;
    const half* d_svh = down_svh + static_cast<size_t>(e) * H + (nb << 7);
    const Dq6LaneMeta m6(lane);

    for (int base_p = beg; base_p < end; base_p += 4) {
        const int m_cnt = min(4, end - base_p);
        if (tid < m_cnt) s_pairs[tid] = sorted_pairs[base_p + tid];
        __syncthreads();

        float da0[4] = {0.f, 0.f, 0.f, 0.f}, da1[4] = {0.f, 0.f, 0.f, 0.f};

        for (int kb = 0; kb < k_blks; ++kb) {
            // Coalesced uint4 copy of [m_cnt, 128] pre-rotated halfs (64 uint4s total -> 64 threads!)
            if (tid < m_cnt * 16) {
                const int m = tid >> 4;
                const int c_u4 = tid & 15;
                const uint4 v = *reinterpret_cast<const uint4*>(
                    inter_rot_sorted + static_cast<size_t>(base_p + m) * inter + (kb << 7) + (c_u4 << 3));
                *reinterpret_cast<uint4*>(&smem.in[m][c_u4 << 3]) = v;
            }
            __syncthreads();

            for (int kloc = 0; kloc < 8; ++kloc) {
                const int kt = (kb << 3) + kloc;
                const int k_off = (kloc << 4) + k0;
                uint32_t a0, a1, a2, a3;
                if constexpr (K_BITS == 4) {
                    const uint32_t b = __ldg(d_base + kt * kt_stride + lane);
                    dq8_mul1_4bit_reg_mma_a(b, lane, a0, a1, a2, a3);
                } else {
                    dq8_mul1_6bit_vara_mma_a(d_base + kt * kt_stride, m6, a0, a1, a2, a3);
                }
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < m_cnt) {
#if defined(__HIP_PLATFORM_AMD__)
                        const uint32_t xv0 = *reinterpret_cast<const uint32_t*>(&smem.in[m][k_off]);
                        const uint32_t xv1 = *reinterpret_cast<const uint32_t*>(&smem.in[m][k_off + 8]);
                        da0[m] = dot2_f16_acc(a0, xv0, dot2_f16_acc(a2, xv1, da0[m]));
                        da1[m] = dot2_f16_acc(a1, xv0, dot2_f16_acc(a3, xv1, da1[m]));
#else
                        const float2 xv0 = __half22float2(*reinterpret_cast<const half2*>(&smem.in[m][k_off]));
                        const float2 xv1 = __half22float2(*reinterpret_cast<const half2*>(&smem.in[m][k_off + 8]));
                        const float2 f00 = __half22float2(*reinterpret_cast<const half2*>(&a0));
                        const float2 f10 = __half22float2(*reinterpret_cast<const half2*>(&a1));
                        const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&a2));
                        const float2 f11 = __half22float2(*reinterpret_cast<const half2*>(&a3));
                        da0[m] = fmaf(f00.x, xv0.x, fmaf(f00.y, xv0.y, fmaf(f01.x, xv1.x, fmaf(f01.y, xv1.y, da0[m]))));
                        da1[m] = fmaf(f10.x, xv0.x, fmaf(f10.y, xv0.y, fmaf(f11.x, xv1.x, fmaf(f11.y, xv1.y, da1[m]))));
#endif
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                #pragma unroll
                for (int off = 2; off > 0; off >>= 1) {
                    da0[m] += __shfl_down_sync(0xFFFFFFFFu, da0[m], off);
                    da1[m] += __shfl_down_sync(0xFFFFFFFFu, da1[m], off);
                }
                if ((lane & 3) == 0) {
                    const int r = lane >> 2;
                    smem.out[m][warp * 16 + r]     = da0[m];
                    smem.out[m][warp * 16 + r + 8] = da1[m];
                }
            }
        }
        __syncthreads();

        if (warp < m_cnt) {
            const int loc = lane << 2;
            float u0 = smem.out[warp][loc + 0], u1 = smem.out[warp][loc + 1], u2 = smem.out[warp][loc + 2], u3 = smem.out[warp][loc + 3];
            wht128_warp_f32(u0, u1, u2, u3, lane);
            const int p   = s_pairs[warp];
            const int tok = p >> 4;
            const int ks  = p & 15;
            const float wt = top_k_w[tok * top_k + ks];
            __nv_bfloat16* dst = w2_partial + (static_cast<size_t>(tok) * top_k + ks) * H + (nb << 7) + loc;
            dst[0] = __float2bfloat16(u0 * __half2float(d_svh[loc + 0]) * wt);
            dst[1] = __float2bfloat16(u1 * __half2float(d_svh[loc + 1]) * wt);
            dst[2] = __float2bfloat16(u2 * __half2float(d_svh[loc + 2]) * wt);
            dst[3] = __float2bfloat16(u3 * __half2float(d_svh[loc + 3]) * wt);
        }
        __syncthreads();
    }
}

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
// Split BM=64 WMMA EXL3 MoE Prefill (Gate pass -> silu(softcap(g)) in sorted inter_buf; Up pass -> * softcap(u)).
// Reads pre-rotated contiguous x_rot_sorted via coalesced uint4 loads -> ~105 VGPRs, 0 spills, 16 KiB LDS!
template <int K_BITS, bool IS_UP_MUL>
__global__ __launch_bounds__(256)
void moe_exl3_w13_split_wmma_kernel(
    const half* __restrict__ x_rot_sorted,      // [total_pairs, H]
    const int32_t* __restrict__ expert_offsets, // [E + 1]
    const uint16_t* __restrict__ trellis,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ inter_sorted,   // [total_pairs, inter]
    int H, int inter,
    float cap, float inv_cap)
{
    constexpr int TILE_U32 = 8 * K_BITS;
    const int nb = blockIdx.x;
    const int e  = blockIdx.y;
    const int beg = expert_offsets[e];
    const int end = expert_offsets[e + 1];
    if (beg >= end) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    __shared__ union {
        half  x[64][136];   // 17 KiB (+8 half pad eliminates 16-way LDS bank conflicts on uint4 loads!)
        float out[32][128]; // 16 KiB
    } smem;
    __shared__ uint32_t s_w[8][16][12]; // 6 KiB per-warp 16x16 transpose (0 ds_bpermute, 0 bank conflicts!)

    const int n_tiles = inter >> 4;
    const int k_tiles = H >> 4;
    const int k_blks  = H >> 7;
    const int nt = nb * 8 + warp;
    const size_t exp_u32_stride = static_cast<size_t>(k_tiles) * n_tiles * TILE_U32;
    const size_t kt_stride = static_cast<size_t>(n_tiles) * TILE_U32;
    const uint32_t* w_base = reinterpret_cast<const uint32_t*>(trellis) + static_cast<size_t>(e) * exp_u32_stride + static_cast<size_t>(nt) * TILE_U32;
    const half* w_svh = svh + static_cast<size_t>(e) * inter + (nb << 7);
    const Dq6LaneMeta m6(lane);
    const wmma_hv_t zero_hv = {};

    for (int base_p = beg; base_p < end; base_p += 64) {
        const int m_cnt = min(64, end - base_p);
        wmma_fv8_t w0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        wmma_fv8_t w1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        wmma_fv8_t w2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        wmma_fv8_t w3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        const bool v0 = (l16 < m_cnt);
        const bool v1 = (l16 + 16 < m_cnt);
        const bool v2 = (l16 + 32 < m_cnt);
        const bool v3 = (l16 + 48 < m_cnt);

        for (int kb = 0; kb < k_blks; ++kb) {
            // Coalesced uint4 copy of [m_cnt, 128] halfs (16 uint4s per row; 256 threads = 16 rows/iter!)
            const int r_in = tid >> 4;   // 0..15
            const int c_u4 = tid & 15;   // 0..15 -> 8 halfs = 16 bytes
            const int col_base = (kb << 7) + (c_u4 << 3);
            for (int m = r_in; m < m_cnt; m += 16) {
                const uint4 v = *reinterpret_cast<const uint4*>(
                    x_rot_sorted + static_cast<size_t>(base_p + m) * H + col_base);
                *reinterpret_cast<uint4*>(&smem.x[m][c_u4 << 3]) = v;
            }
            __syncthreads();

            #pragma unroll 1
            for (int kloc = 0; kloc < 8; ++kloc) {
                const int kt = (kb << 3) + kloc;
                uint32_t a0, a1, a2, a3;
                if constexpr (K_BITS == 4) {
                    const uint32_t b = __ldg(w_base + kt * kt_stride + lane);
                    dq8_mul1_4bit_reg_mma_a(b, lane, a0, a1, a2, a3);
                } else {
                    dq8_mul1_6bit_vara_mma_a(w_base + kt * kt_stride, m6, a0, a1, a2, a3);
                }
                // Fast per-warp LDS transpose (4 ds_write_b32 + 2 ds_read_b128) instead of 16 ds_bpermutes!
                const int wr = lane >> 2;
                const int wc = lane & 3;
                s_w[warp][wr][wc]         = a0;
                s_w[warp][wr + 8][wc]     = a1;
                s_w[warp][wr][wc + 4]     = a2;
                s_w[warp][wr + 8][wc + 4] = a3;
#if defined(NEFON_HIP_WMMA_GFX11)
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
                __syncthreads();
#endif
                const wmma_hv_t aw = ld_wmma_hv(&s_w[warp][l16][0], hi);
#if defined(NEFON_HIP_WMMA_GFX11)
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
                __syncthreads();
#endif
                const int k_off = kloc << 4;
                w0 = wmma_f16_f32_16x16x16(aw, v0 ? ld_wmma_hv(&smem.x[l16][k_off], hi) : zero_hv, w0);
                if (m_cnt > 16) w1 = wmma_f16_f32_16x16x16(aw, v1 ? ld_wmma_hv(&smem.x[l16 + 16][k_off], hi) : zero_hv, w1);
                if (m_cnt > 32) w2 = wmma_f16_f32_16x16x16(aw, v2 ? ld_wmma_hv(&smem.x[l16 + 32][k_off], hi) : zero_hv, w2);
                if (m_cnt > 48) w3 = wmma_f16_f32_16x16x16(aw, v3 ? ld_wmma_hv(&smem.x[l16 + 48][k_off], hi) : zero_hv, w3);
            }
            __syncthreads();
        }

        const int loc = lane << 2;
        const float sv0 = __half2float(w_svh[loc + 0]), sv1 = __half2float(w_svh[loc + 1]);
        const float sv2 = __half2float(w_svh[loc + 2]), sv3 = __half2float(w_svh[loc + 3]);

        for (int pass = 0; pass < 2; ++pass) {
            const int sub_off = pass * 32;
            const int sub_cnt = min(32, m_cnt - sub_off);
            if (sub_cnt <= 0) break;
            const wmma_fv8_t& wa = (pass == 0) ? w0 : w2;
            const wmma_fv8_t& wb = (pass == 0) ? w1 : w3;
            if (l16 < sub_cnt) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) smem.out[l16][warp * 16 + wmma_acc_row(j, hi)] = wa[j];
            }
            if (l16 + 16 < sub_cnt) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) smem.out[l16 + 16][warp * 16 + wmma_acc_row(j, hi)] = wb[j];
            }
            __syncthreads();

            for (int m = warp; m < sub_cnt; m += 8) {
                float u0 = smem.out[m][loc + 0], u1 = smem.out[m][loc + 1], u2 = smem.out[m][loc + 2], u3 = smem.out[m][loc + 3];
                wht128_warp_f32(u0, u1, u2, u3, lane);
                __nv_bfloat16* dst = inter_sorted + static_cast<size_t>(base_p + sub_off + m) * inter + (nb << 7) + loc;
                if constexpr (!IS_UP_MUL) {
                    dst[0] = __float2bfloat16(exl3_silu(exl3_softcap(u0 * sv0, cap, inv_cap)));
                    dst[1] = __float2bfloat16(exl3_silu(exl3_softcap(u1 * sv1, cap, inv_cap)));
                    dst[2] = __float2bfloat16(exl3_silu(exl3_softcap(u2 * sv2, cap, inv_cap)));
                    dst[3] = __float2bfloat16(exl3_silu(exl3_softcap(u3 * sv3, cap, inv_cap)));
                } else {
                    dst[0] = __float2bfloat16(__bfloat162float(dst[0]) * exl3_softcap(u0 * sv0, cap, inv_cap));
                    dst[1] = __float2bfloat16(__bfloat162float(dst[1]) * exl3_softcap(u1 * sv1, cap, inv_cap));
                    dst[2] = __float2bfloat16(__bfloat162float(dst[2]) * exl3_softcap(u2 * sv2, cap, inv_cap));
                    dst[3] = __float2bfloat16(__bfloat162float(dst[3]) * exl3_softcap(u3 * sv3, cap, inv_cap));
                }
            }
            __syncthreads();
        }
    }
}

// Batched W2 (Down + weighted write to w2_partial) reading pre-rotated contiguous inter_rot_sorted via uint4.
// Grid: (H / 128, num_experts), Block: 256 threads.
template <int K_BITS>
__global__ __launch_bounds__(256)
void moe_exl3_w2_batched_wmma_kernel(
    const half* __restrict__ inter_rot_sorted,   // [total_pairs, inter]
    const float* __restrict__ top_k_w,           // [T, top_k]
    const int32_t* __restrict__ expert_offsets,  // [E + 1]
    const int32_t* __restrict__ sorted_pairs,    // [T * top_k]
    const uint16_t* __restrict__ down_trellis,
    const half* __restrict__ down_svh,
    __nv_bfloat16* __restrict__ w2_partial,      // [T, top_k, H]
    int H, int inter, int top_k)
{
    constexpr int TILE_U32 = 8 * K_BITS;
    const int nb = blockIdx.x;
    const int e  = blockIdx.y;
    const int beg = expert_offsets[e];
    const int end = expert_offsets[e + 1];
    if (beg >= end) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    __shared__ union {
        half  x[64][136];   // 17 KiB (+8 half pad eliminates 16-way LDS bank conflicts on uint4 loads!)
        float out[32][128]; // 16 KiB
    } smem;
    __shared__ uint32_t s_w[8][16][12]; // 6 KiB per-warp 16x16 transpose (0 ds_bpermute, 0 bank conflicts!)
    __shared__ int32_t s_pairs[64];

    const int n_tiles = H >> 4;
    const int k_tiles = inter >> 4;
    const int k_blks  = inter >> 7;
    const int nt = nb * 8 + warp;
    const size_t exp_u32_stride = static_cast<size_t>(k_tiles) * n_tiles * TILE_U32;
    const size_t kt_stride = static_cast<size_t>(n_tiles) * TILE_U32;
    const uint32_t* d_base = reinterpret_cast<const uint32_t*>(down_trellis) + static_cast<size_t>(e) * exp_u32_stride + static_cast<size_t>(nt) * TILE_U32;
    const half* d_svh = down_svh + static_cast<size_t>(e) * H + (nb << 7);
    const Dq6LaneMeta m6(lane);
    const wmma_hv_t zero_hv = {};

    for (int base_p = beg; base_p < end; base_p += 64) {
        const int m_cnt = min(64, end - base_p);
        if (tid < m_cnt) s_pairs[tid] = sorted_pairs[base_p + tid];
        __syncthreads();

        wmma_fv8_t w0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        wmma_fv8_t w1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        wmma_fv8_t w2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        wmma_fv8_t w3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        const bool v0 = (l16 < m_cnt);
        const bool v1 = (l16 + 16 < m_cnt);
        const bool v2 = (l16 + 32 < m_cnt);
        const bool v3 = (l16 + 48 < m_cnt);

        for (int kb = 0; kb < k_blks; ++kb) {
            const int r_in = tid >> 4;
            const int c_u4 = tid & 15;
            const int col_base = (kb << 7) + (c_u4 << 3);
            for (int m = r_in; m < m_cnt; m += 16) {
                const uint4 v = *reinterpret_cast<const uint4*>(
                    inter_rot_sorted + static_cast<size_t>(base_p + m) * inter + col_base);
                *reinterpret_cast<uint4*>(&smem.x[m][c_u4 << 3]) = v;
            }
            __syncthreads();

            #pragma unroll 1
            for (int kloc = 0; kloc < 8; ++kloc) {
                const int kt = (kb << 3) + kloc;
                uint32_t a0, a1, a2, a3;
                if constexpr (K_BITS == 4) {
                    const uint32_t b = __ldg(d_base + kt * kt_stride + lane);
                    dq8_mul1_4bit_reg_mma_a(b, lane, a0, a1, a2, a3);
                } else {
                    dq8_mul1_6bit_vara_mma_a(d_base + kt * kt_stride, m6, a0, a1, a2, a3);
                }
                const int wr = lane >> 2;
                const int wc = lane & 3;
                s_w[warp][wr][wc]         = a0;
                s_w[warp][wr + 8][wc]     = a1;
                s_w[warp][wr][wc + 4]     = a2;
                s_w[warp][wr + 8][wc + 4] = a3;
#if defined(NEFON_HIP_WMMA_GFX11)
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
                __syncthreads();
#endif
                const wmma_hv_t ad = ld_wmma_hv(&s_w[warp][l16][0], hi);
#if defined(NEFON_HIP_WMMA_GFX11)
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
                __syncthreads();
#endif
                const int k_off = kloc << 4;
                w0 = wmma_f16_f32_16x16x16(ad, v0 ? ld_wmma_hv(&smem.x[l16][k_off], hi) : zero_hv, w0);
                if (m_cnt > 16) w1 = wmma_f16_f32_16x16x16(ad, v1 ? ld_wmma_hv(&smem.x[l16 + 16][k_off], hi) : zero_hv, w1);
                if (m_cnt > 32) w2 = wmma_f16_f32_16x16x16(ad, v2 ? ld_wmma_hv(&smem.x[l16 + 32][k_off], hi) : zero_hv, w2);
                if (m_cnt > 48) w3 = wmma_f16_f32_16x16x16(ad, v3 ? ld_wmma_hv(&smem.x[l16 + 48][k_off], hi) : zero_hv, w3);
            }
            __syncthreads();
        }

        const int loc = lane << 2;
        const float sv0 = __half2float(d_svh[loc + 0]), sv1 = __half2float(d_svh[loc + 1]);
        const float sv2 = __half2float(d_svh[loc + 2]), sv3 = __half2float(d_svh[loc + 3]);

        for (int pass = 0; pass < 2; ++pass) {
            const int sub_off = pass * 32;
            const int sub_cnt = min(32, m_cnt - sub_off);
            if (sub_cnt <= 0) break;
            const wmma_fv8_t& wa = (pass == 0) ? w0 : w2;
            const wmma_fv8_t& wb = (pass == 0) ? w1 : w3;
            if (l16 < sub_cnt) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) smem.out[l16][warp * 16 + wmma_acc_row(j, hi)] = wa[j];
            }
            if (l16 + 16 < sub_cnt) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) smem.out[l16 + 16][warp * 16 + wmma_acc_row(j, hi)] = wb[j];
            }
            __syncthreads();
            for (int m = warp; m < sub_cnt; m += 8) {
                float u0 = smem.out[m][loc + 0], u1 = smem.out[m][loc + 1], u2 = smem.out[m][loc + 2], u3 = smem.out[m][loc + 3];
                wht128_warp_f32(u0, u1, u2, u3, lane);
                const int p = s_pairs[sub_off + m];
                const int tok = p >> 4;
                const int ks  = p & 15;
                const float wt = top_k_w[tok * top_k + ks];
                __nv_bfloat16* dst = w2_partial + (static_cast<size_t>(tok) * top_k + ks) * H + (nb << 7) + loc;
                dst[0] = __float2bfloat16(u0 * sv0 * wt);
                dst[1] = __float2bfloat16(u1 * sv1 * wt);
                dst[2] = __float2bfloat16(u2 * sv2 * wt);
                dst[3] = __float2bfloat16(u3 * sv3 * wt);
            }
            __syncthreads();
        }
    }
}
#endif

} // namespace

void launch_bf16_to_f16(const __nv_bfloat16* src, half* dst, int num_elements, cudaStream_t stream) {
    if (num_elements <= 0) return;
    bf16_to_f16_kernel<<<(num_elements + 255) / 256, 256, 0, stream>>>(src, dst, num_elements);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_f16_to_bf16(const half* src, __nv_bfloat16* dst, int num_elements, cudaStream_t stream) {
    if (num_elements <= 0) return;
    f16_to_bf16_kernel<<<(num_elements + 255) / 256, 256, 0, stream>>>(src, dst, num_elements);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_quantize_bf16_to_q4(
    const __nv_bfloat16* src_bf16,
    uint8_t* dst_q4,
    __nv_bfloat16* dst_scale,
    int N,
    int K,
    cudaStream_t stream)
{
    if (N <= 0 || K <= 0 || (K & 31) != 0) return;
    const int total_warps = N * (K >> 5);
    quantize_bf16_to_q4_kernel<<<(total_warps + 7) / 8, 256, 0, stream>>>(src_bf16, dst_q4, dst_scale, N, K);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_exl3_dequant_to_bf16(
    const uint16_t* trellis,
    const half* suh,
    const half* svh,
    __nv_bfloat16* out_nk_bf16,
    int K,
    int N,
    int bits,
    cudaStream_t stream)
{
    if (K <= 0 || N <= 0 || (K & 127) != 0 || (N & 127) != 0 || bits < 1 || bits > 8) {
        throw std::runtime_error("launch_exl3_dequant_to_bf16: invalid K/N/bits");
    }
    float* tmp_f32 = nullptr;
    const size_t nbytes = static_cast<size_t>(N) * K * sizeof(float);
    HF_CUDA_CHECK(cudaMalloc(&tmp_f32, nbytes));

    exl3_unpack_tiles_f32_kernel<<<dim3(N >> 4, K >> 4), 32, 0, stream>>>(
        trellis, tmp_f32, K, N, bits);

    const int k_warps = N * (K >> 7);
    exl3_wht128_k_suh_kernel<<<(k_warps + 7) / 8, 256, 0, stream>>>(
        tmp_f32, suh, K, N);

    const int n_warps = K * (N >> 7);
    exl3_wht128_n_svh_to_bf16_kernel<<<(n_warps + 7) / 8, 256, 0, stream>>>(
        tmp_f32, svh, out_nk_bf16, K, N);

    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    HF_CUDA_CHECK(cudaFree(tmp_f32));
}

void launch_exl3_embed_dequant_bf16(
    const int16_t* trellis_rows,
    const half* signs,
    __nv_bfloat16* out_bf16,
    int vocab_size,
    int hidden_size,
    int groups,
    int group_dim,
    int K_bits,
    cudaStream_t stream)
{
    if (vocab_size <= 0 || hidden_size <= 0 || groups <= 0 ||
        (group_dim != 128 && group_dim != 256) || K_bits < 1 || K_bits > 8) {
        throw std::runtime_error("launch_exl3_embed_dequant_bf16: invalid dimensions");
    }
    const int total_warps = vocab_size * groups;
    exl3_embed_dequant_bf16_kernel<<<(total_warps + 7) / 8, 256, 0, stream>>>(
        trellis_rows, signs, out_bf16, vocab_size, hidden_size, groups, group_dim, K_bits);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_moe_exl3_bf16(
    const __nv_bfloat16* x,
    const int32_t* top_k_idx,
    const float* top_k_w,
    const Exl3ExpertsView& experts,
    __nv_bfloat16* inter_buf,
    __nv_bfloat16* out,
    int num_tokens,
    int hidden_size,
    int inter_size,
    int top_k,
    float gate_softcap,
    float up_softcap,
    cudaStream_t stream,
    const MoePrefillScratch* prefill_scratch,
    int num_experts)
{
    if (num_tokens <= 0) return;
    if ((hidden_size & 127) != 0 || (inter_size & 127) != 0) {
        throw std::runtime_error("launch_moe_exl3_bf16: H and inter must be multiples of 128");
    }

    if (num_tokens >= 2 && prefill_scratch != nullptr &&
        prefill_scratch->expert_counts != nullptr &&
        prefill_scratch->expert_offsets != nullptr &&
        prefill_scratch->sorted_pairs != nullptr &&
        prefill_scratch->w2_partial != nullptr) {
        const int total_pairs = num_tokens * top_k;
        HF_CUDA_CHECK(cudaMemsetAsync(prefill_scratch->expert_counts, 0, size_t(num_experts) * sizeof(int32_t), stream));
        moe_exl3_count_experts_kernel<<<(total_pairs + 255) / 256, 256, 0, stream>>>(
            top_k_idx, prefill_scratch->expert_counts, total_pairs);
        moe_exl3_prefix_sum_kernel<<<1, 256, 0, stream>>>(
            prefill_scratch->expert_counts, prefill_scratch->expert_offsets, num_experts);
        moe_exl3_scatter_pairs_kernel<<<(total_pairs + 255) / 256, 256, 0, stream>>>(
            top_k_idx, prefill_scratch->expert_counts, prefill_scratch->sorted_pairs, num_tokens, top_k);

        dim3 g13(inter_size >> 7, num_experts);
        dim3 g2(hidden_size >> 7, num_experts);
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
        if (num_tokens >= 16) {
            // Pre-rotate X once into w2_partial (unused during w13!), split gate/up WMMA (~105 VGPRs!),
            // then pre-rotate sorted inter_buf in-place once before w2 WMMA!
            half* x_rot_sorted = reinterpret_cast<half*>(prefill_scratch->w2_partial);
            const int x_warps = total_pairs * (hidden_size >> 7);
            const int i_warps = total_pairs * (inter_size >> 7);

            moe_exl3_prerotate_x_sorted_kernel<<<(x_warps + 7) / 8, 256, 0, stream>>>(
                x, top_k_idx, prefill_scratch->sorted_pairs, experts.gate_suh,
                x_rot_sorted, total_pairs, hidden_size, top_k);
            if (experts.bits == 6) {
                moe_exl3_w13_split_wmma_kernel<6, false><<<g13, 256, 0, stream>>>(
                    x_rot_sorted, prefill_scratch->expert_offsets,
                    experts.gate_trellis, experts.gate_svh, inter_buf,
                    hidden_size, inter_size, gate_softcap, 1.0f / gate_softcap);
            } else {
                moe_exl3_w13_split_wmma_kernel<4, false><<<g13, 256, 0, stream>>>(
                    x_rot_sorted, prefill_scratch->expert_offsets,
                    experts.gate_trellis, experts.gate_svh, inter_buf,
                    hidden_size, inter_size, gate_softcap, 1.0f / gate_softcap);
            }

            moe_exl3_prerotate_x_sorted_kernel<<<(x_warps + 7) / 8, 256, 0, stream>>>(
                x, top_k_idx, prefill_scratch->sorted_pairs, experts.up_suh,
                x_rot_sorted, total_pairs, hidden_size, top_k);
            if (experts.bits == 6) {
                moe_exl3_w13_split_wmma_kernel<6, true><<<g13, 256, 0, stream>>>(
                    x_rot_sorted, prefill_scratch->expert_offsets,
                    experts.up_trellis, experts.up_svh, inter_buf,
                    hidden_size, inter_size, up_softcap, 1.0f / up_softcap);
            } else {
                moe_exl3_w13_split_wmma_kernel<4, true><<<g13, 256, 0, stream>>>(
                    x_rot_sorted, prefill_scratch->expert_offsets,
                    experts.up_trellis, experts.up_svh, inter_buf,
                    hidden_size, inter_size, up_softcap, 1.0f / up_softcap);
            }

            moe_exl3_prerotate_inter_sorted_kernel<<<(i_warps + 7) / 8, 256, 0, stream>>>(
                inter_buf, top_k_idx, prefill_scratch->sorted_pairs, experts.down_suh,
                total_pairs, inter_size, top_k);
            if (experts.bits == 6) {
                moe_exl3_w2_batched_wmma_kernel<6><<<g2, 256, 0, stream>>>(
                    reinterpret_cast<const half*>(inter_buf), top_k_w,
                    prefill_scratch->expert_offsets, prefill_scratch->sorted_pairs,
                    experts.down_trellis, experts.down_svh,
                    prefill_scratch->w2_partial, hidden_size, inter_size, top_k);
            } else {
                moe_exl3_w2_batched_wmma_kernel<4><<<g2, 256, 0, stream>>>(
                    reinterpret_cast<const half*>(inter_buf), top_k_w,
                    prefill_scratch->expert_offsets, prefill_scratch->sorted_pairs,
                    experts.down_trellis, experts.down_svh,
                    prefill_scratch->w2_partial, hidden_size, inter_size, top_k);
            }
        } else
#endif
        {
            const int i_warps = total_pairs * (inter_size >> 7);
            if (experts.bits == 6) {
                moe_exl3_w13_small_batch_kernel<6><<<g13, 256, 0, stream>>>(
                    x, prefill_scratch->expert_offsets, prefill_scratch->sorted_pairs,
                    experts.gate_trellis, experts.gate_suh, experts.gate_svh,
                    experts.up_trellis, experts.up_suh, experts.up_svh,
                    inter_buf, hidden_size, inter_size, top_k,
                    gate_softcap, 1.0f / gate_softcap, up_softcap, 1.0f / up_softcap);
                moe_exl3_prerotate_inter_sorted_kernel<<<(i_warps + 7) / 8, 256, 0, stream>>>(
                    inter_buf, top_k_idx, prefill_scratch->sorted_pairs, experts.down_suh,
                    total_pairs, inter_size, top_k);
                moe_exl3_w2_small_batch_kernel<6><<<g2, 256, 0, stream>>>(
                    reinterpret_cast<const half*>(inter_buf), top_k_w,
                    prefill_scratch->expert_offsets, prefill_scratch->sorted_pairs,
                    experts.down_trellis, experts.down_svh,
                    prefill_scratch->w2_partial, hidden_size, inter_size, top_k);
            } else {
                moe_exl3_w13_small_batch_kernel<4><<<g13, 256, 0, stream>>>(
                    x, prefill_scratch->expert_offsets, prefill_scratch->sorted_pairs,
                    experts.gate_trellis, experts.gate_suh, experts.gate_svh,
                    experts.up_trellis, experts.up_suh, experts.up_svh,
                    inter_buf, hidden_size, inter_size, top_k,
                    gate_softcap, 1.0f / gate_softcap, up_softcap, 1.0f / up_softcap);
                moe_exl3_prerotate_inter_sorted_kernel<<<(i_warps + 7) / 8, 256, 0, stream>>>(
                    inter_buf, top_k_idx, prefill_scratch->sorted_pairs, experts.down_suh,
                    total_pairs, inter_size, top_k);
                moe_exl3_w2_small_batch_kernel<4><<<g2, 256, 0, stream>>>(
                    reinterpret_cast<const half*>(inter_buf), top_k_w,
                    prefill_scratch->expert_offsets, prefill_scratch->sorted_pairs,
                    experts.down_trellis, experts.down_svh,
                    prefill_scratch->w2_partial, hidden_size, inter_size, top_k);
            }
        }
        dim3 gr((hidden_size + 255) / 256, num_tokens);
        moe_exl3_reduce_partial_bf16_kernel<<<gr, 256, 0, stream>>>(
            prefill_scratch->w2_partial, out, num_tokens, hidden_size, top_k);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    const bool use_partial = (prefill_scratch != nullptr && prefill_scratch->w2_partial != nullptr);
    float* out_f32 = (prefill_scratch != nullptr && !use_partial) ? prefill_scratch->out_f32 : nullptr;
    bool owned_f32 = false;
    if (!use_partial && out_f32 == nullptr) {
        HF_CUDA_CHECK(cudaMalloc(&out_f32, static_cast<size_t>(num_tokens) * hidden_size * sizeof(float)));
        owned_f32 = true;
    }
    if (!use_partial) {
        HF_CUDA_CHECK(cudaMemsetAsync(out_f32, 0, static_cast<size_t>(num_tokens) * hidden_size * sizeof(float), stream));
    }

    const size_t smem_w13 = static_cast<size_t>(hidden_size) * 2 * sizeof(half);
    const size_t smem_w2  = static_cast<size_t>(inter_size) * sizeof(half);
    dim3 g13(inter_size >> 7, top_k, num_tokens);
    dim3 g2(hidden_size >> 7, top_k, num_tokens);

    if (experts.bits == 6) {
        moe_exl3_w13_swiglu_kernel<6><<<g13, 256, smem_w13, stream>>>(
            x, top_k_idx,
            experts.gate_trellis, experts.gate_suh, experts.gate_svh,
            experts.up_trellis, experts.up_suh, experts.up_svh,
            inter_buf, hidden_size, inter_size, top_k,
            gate_softcap, 1.0f / gate_softcap, up_softcap, 1.0f / up_softcap);
        moe_exl3_w2_kernel<6><<<g2, 256, smem_w2, stream>>>(
            inter_buf, top_k_idx, top_k_w,
            experts.down_trellis, experts.down_suh, experts.down_svh,
            out_f32, use_partial ? prefill_scratch->w2_partial : nullptr,
            hidden_size, inter_size, top_k);
    } else {
        moe_exl3_w13_swiglu_kernel<4><<<g13, 256, smem_w13, stream>>>(
            x, top_k_idx,
            experts.gate_trellis, experts.gate_suh, experts.gate_svh,
            experts.up_trellis, experts.up_suh, experts.up_svh,
            inter_buf, hidden_size, inter_size, top_k,
            gate_softcap, 1.0f / gate_softcap, up_softcap, 1.0f / up_softcap);
        moe_exl3_w2_kernel<4><<<g2, 256, smem_w2, stream>>>(
            inter_buf, top_k_idx, top_k_w,
            experts.down_trellis, experts.down_suh, experts.down_svh,
            out_f32, use_partial ? prefill_scratch->w2_partial : nullptr,
            hidden_size, inter_size, top_k);
    }

    if (use_partial) {
        dim3 gr((hidden_size + 255) / 256, num_tokens);
        moe_exl3_reduce_partial_bf16_kernel<<<gr, 256, 0, stream>>>(
            prefill_scratch->w2_partial, out, num_tokens, hidden_size, top_k);
    } else {
        const int total = num_tokens * hidden_size;
        moe_exl3_f32_to_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(out_f32, out, total);
        if (owned_f32) {
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            HF_CUDA_CHECK(cudaFree(out_f32));
        }
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

} // namespace inkling2
} // namespace hf
