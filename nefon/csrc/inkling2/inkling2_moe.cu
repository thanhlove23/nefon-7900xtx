#include "inkling2_moe.cuh"
#include "nvfp4_mxfp8.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace hf {
namespace inkling2 {

namespace {

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float v) {
    return __float2bfloat16(v);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float softcapped_swiglu(
    float g, float u, float gate_cap, float inv_gate_cap, float up_cap, float inv_up_cap)
{
    const float g_c = tanhf(g * inv_gate_cap) * gate_cap;
    const float g_s = 1.0f / (1.0f + expf(-g));
    const float u_c = tanhf(u * inv_up_cap) * up_cap;
    return g_c * g_s * u_c;
}

// Branchless exact FP4 E2M1 -> float (4 VALU ops, zero __constant__ waterfall loads on RDNA 3.5)
__device__ __forceinline__ float e2m1_fast_f32(uint32_t nib) {
    const uint32_t s = (nib & 8u) << 28;
    const uint32_t e = (nib >> 1) & 3u;
    const uint32_t m = nib & 1u;
    const uint32_t bits = (e == 0u) ? (m ? 0x3F000000u : 0u) : (((126u + e) << 23) | (m << 22));
    return __uint_as_float(s | bits);
}

// Dot product of 8 packed NVFP4 nibbles with 8 BF16 activations loaded in `xv` (uint4).
__device__ __forceinline__ float nvfp4_dot8_bf16(uint32_t packed, uint4 xv) {
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float w0 = e2m1_fast_f32((packed >> (i * 8 + 0)) & 0xFu);
        const float w1 = e2m1_fast_f32((packed >> (i * 8 + 4)) & 0xFu);
        acc += w0 * bf16_to_f32(xp[i].x) + w1 * bf16_to_f32(xp[i].y);
    }
    return acc;
}

// Dot product of 16 packed NVFP4 nibbles (1 full scale block, uint2) with 16 BF16 activations (2 x uint4).
__device__ __forceinline__ float nvfp4_dot16_bf16(uint2 packed16, float sc_f32, uint4 x0, uint4 x1) {
    return (nvfp4_dot8_bf16(packed16.x, x0) + nvfp4_dot8_bf16(packed16.y, x1)) * sc_f32;
}

// Dot product of 4 packed FP8 E4M3FN bytes in `packed` with 4 BF16 activations.
__device__ __forceinline__ float mxfp8_dot4_bf16(uint32_t packed, float sc_f32, uint2 xv) {
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float acc = 0.0f;
    acc += hf::fp8_e4m3fn_to_f32(uint8_t((packed >>  0) & 0xFFu)) * bf16_to_f32(xp[0].x);
    acc += hf::fp8_e4m3fn_to_f32(uint8_t((packed >>  8) & 0xFFu)) * bf16_to_f32(xp[0].y);
    acc += hf::fp8_e4m3fn_to_f32(uint8_t((packed >> 16) & 0xFFu)) * bf16_to_f32(xp[1].x);
    acc += hf::fp8_e4m3fn_to_f32(uint8_t((packed >> 24) & 0xFFu)) * bf16_to_f32(xp[1].y);
    return acc * sc_f32;
}

// ---------------------------------------------------------------------------
// NVFP4 w13 + fused Softcapped SwiGLU (vectorized uint2 = 16-nibble full scale block, 0 LDS)
// Grid: ((inter + 3)/4, top_k, T), Block: 128 (4 warps)
// ---------------------------------------------------------------------------
__global__ void moe_nvfp4_w13_swiglu_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ top_k_idx,
    const uint8_t* __restrict__ w13_weight,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    float w13_outer_denom,
    bool amax_per_expert,
    __nv_bfloat16* __restrict__ inter_buf,
    int hidden_size,
    int inter_size,
    int top_k,
    float gate_cap,
    float inv_gate_cap,
    float up_cap,
    float inv_up_cap)
{
    const int t = blockIdx.z;
    const int k_slot = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= inter_size) return;

    const int e = top_k_idx[(size_t)t * top_k + k_slot];
    const float outer_sc = (amax_per_expert ? w13_amax[e] : w13_amax[0]) / w13_outer_denom;

    const int k_bytes  = hidden_size >> 1;  // H / 2
    const int k_scales = hidden_size >> 4;  // H / 16 (number of uint2 = 16-nibble blocks)
    const size_t expert_w_off = (size_t)e * (2 * inter_size) * k_bytes;
    const size_t expert_s_off = (size_t)e * (2 * inter_size) * k_scales;

    const uint4* x8 = reinterpret_cast<const uint4*>(x + (size_t)t * hidden_size);
    const uint2* wg16 = reinterpret_cast<const uint2*>(w13_weight + expert_w_off + (size_t)row * k_bytes);
    const uint8_t* sg = w13_scale + expert_s_off + (size_t)row * k_scales;

    const uint2* wu16 = reinterpret_cast<const uint2*>(w13_weight + expert_w_off + (size_t)(inter_size + row) * k_bytes);
    const uint8_t* su = w13_scale + expert_s_off + (size_t)(inter_size + row) * k_scales;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int blk = lane; blk < k_scales; blk += 32) {
        const uint4 x0 = x8[blk * 2 + 0];
        const uint4 x1 = x8[blk * 2 + 1];
        g_acc += nvfp4_dot16_bf16(wg16[blk], hf::fp8_e4m3fn_to_f32(sg[blk]), x0, x1);
        u_acc += nvfp4_dot16_bf16(wu16[blk], hf::fp8_e4m3fn_to_f32(su[blk]), x0, x1);
    }

    g_acc = warp_sum(g_acc) * outer_sc;
    u_acc = warp_sum(u_acc) * outer_sc;

    if (lane == 0) {
        const float act = softcapped_swiglu(g_acc, u_acc, gate_cap, inv_gate_cap, up_cap, inv_up_cap);
        inter_buf[((size_t)t * top_k + k_slot) * inter_size + row] = f32_to_bf16(act);
    }
}

// ---------------------------------------------------------------------------
// NVFP4 w2 + deterministic FP32 top-K reduction (vectorized uint2, 0 LDS, 0 syncthreads)
// Grid: ((H + 3)/4, T), Block: 128 (4 warps)
// ---------------------------------------------------------------------------
__global__ void moe_nvfp4_w2_reduce_kernel(
    const __nv_bfloat16* __restrict__ inter_buf,
    const int32_t* __restrict__ top_k_idx,
    const float* __restrict__ top_k_w,
    const uint8_t* __restrict__ w2_weight,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    float w2_outer_denom,
    bool amax_per_expert,
    __nv_bfloat16* __restrict__ out,
    int hidden_size,
    int inter_size,
    int top_k)
{
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= hidden_size) return;

    const int k_bytes  = inter_size >> 1;
    const int k_scales = inter_size >> 4;

    float total_acc = 0.0f;
    for (int k_slot = 0; k_slot < top_k; ++k_slot) {
        const int e = top_k_idx[(size_t)t * top_k + k_slot];
        const float rw = top_k_w[(size_t)t * top_k + k_slot];
        const float outer_sc = (amax_per_expert ? w2_amax[e] : w2_amax[0]) / w2_outer_denom;

        const uint4* x8 = reinterpret_cast<const uint4*>(inter_buf + ((size_t)t * top_k + k_slot) * inter_size);
        const uint2* w16 = reinterpret_cast<const uint2*>(
            w2_weight + ((size_t)e * hidden_size + row) * k_bytes);
        const uint8_t* s_row = w2_scale + ((size_t)e * hidden_size + row) * k_scales;

        float dot = 0.0f;
        for (int blk = lane; blk < k_scales; blk += 32) {
            dot += nvfp4_dot16_bf16(w16[blk], hf::fp8_e4m3fn_to_f32(s_row[blk]), x8[blk * 2 + 0], x8[blk * 2 + 1]);
        }
        total_acc += rw * (warp_sum(dot) * outer_sc);
    }

    if (lane == 0) {
        out[(size_t)t * hidden_size + row] = f32_to_bf16(total_acc);
    }
}

// ---------------------------------------------------------------------------
// MXFP8 w13 + fused Softcapped SwiGLU (block_shape = [32, 32], UE8M0 scale, 0 LDS)
// ---------------------------------------------------------------------------
__global__ void moe_mxfp8_w13_swiglu_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ top_k_idx,
    const uint8_t* __restrict__ w13_weight,
    const uint8_t* __restrict__ w13_scale,
    __nv_bfloat16* __restrict__ inter_buf,
    int hidden_size,
    int inter_size,
    int top_k,
    float gate_cap,
    float inv_gate_cap,
    float up_cap,
    float inv_up_cap)
{
    const int t = blockIdx.z;
    const int k_slot = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= inter_size) return;

    const int e = top_k_idx[(size_t)t * top_k + k_slot];
    const int k_words = hidden_size >> 2;
    const int n_blocks = (2 * inter_size) >> 5;
    const int k_blocks = hidden_size >> 5;

    const size_t expert_w_off = (size_t)e * (2 * inter_size) * hidden_size;
    const size_t expert_s_off = (size_t)e * n_blocks * k_blocks;

    const uint2* x4 = reinterpret_cast<const uint2*>(x + (size_t)t * hidden_size);
    const uint32_t* wg_row = reinterpret_cast<const uint32_t*>(w13_weight + expert_w_off + (size_t)row * hidden_size);
    const uint8_t*  sg_row = w13_scale + expert_s_off + (size_t)(row >> 5) * k_blocks;

    const int u_row_idx = inter_size + row;
    const uint32_t* wu_row = reinterpret_cast<const uint32_t*>(w13_weight + expert_w_off + (size_t)u_row_idx * hidden_size);
    const uint8_t*  su_row = w13_scale + expert_s_off + (size_t)(u_row_idx >> 5) * k_blocks;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int w = lane; w < k_words; w += 32) {
        const uint2 xv = x4[w];
        const int kb = w >> 3;
        g_acc += mxfp8_dot4_bf16(wg_row[w], hf::ue8m0_to_f32(sg_row[kb]), xv);
        u_acc += mxfp8_dot4_bf16(wu_row[w], hf::ue8m0_to_f32(su_row[kb]), xv);
    }

    g_acc = warp_sum(g_acc);
    u_acc = warp_sum(u_acc);

    if (lane == 0) {
        const float act = softcapped_swiglu(g_acc, u_acc, gate_cap, inv_gate_cap, up_cap, inv_up_cap);
        inter_buf[((size_t)t * top_k + k_slot) * inter_size + row] = f32_to_bf16(act);
    }
}

// ---------------------------------------------------------------------------
// MXFP8 w2 + deterministic FP32 top-K reduction (0 LDS)
// ---------------------------------------------------------------------------
__global__ void moe_mxfp8_w2_reduce_kernel(
    const __nv_bfloat16* __restrict__ inter_buf,
    const int32_t* __restrict__ top_k_idx,
    const float* __restrict__ top_k_w,
    const uint8_t* __restrict__ w2_weight,
    const uint8_t* __restrict__ w2_scale,
    __nv_bfloat16* __restrict__ out,
    int hidden_size,
    int inter_size,
    int top_k)
{
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= hidden_size) return;

    const int k_words = inter_size >> 2;
    const int n_blocks = hidden_size >> 5;
    const int k_blocks = inter_size >> 5;

    float total_acc = 0.0f;
    for (int k_slot = 0; k_slot < top_k; ++k_slot) {
        const int e = top_k_idx[(size_t)t * top_k + k_slot];
        const float rw = top_k_w[(size_t)t * top_k + k_slot];

        const uint2* x4 = reinterpret_cast<const uint2*>(inter_buf + ((size_t)t * top_k + k_slot) * inter_size);
        const uint32_t* w_row = reinterpret_cast<const uint32_t*>(
            w2_weight + ((size_t)e * hidden_size + row) * inter_size);
        const uint8_t* s_row = w2_scale + ((size_t)e * n_blocks + (row >> 5)) * k_blocks;

        float dot = 0.0f;
        for (int w = lane; w < k_words; w += 32) {
            dot += mxfp8_dot4_bf16(w_row[w], hf::ue8m0_to_f32(s_row[w >> 3]), x4[w]);
        }
        total_acc += rw * warp_sum(dot);
    }

    if (lane == 0) {
        out[(size_t)t * hidden_size + row] = f32_to_bf16(total_acc);
    }
}

// ---------------------------------------------------------------------------
// BF16 w13 + fused Softcapped SwiGLU (vectorized uint4 = 8 BF16s/lane, 0 LDS)
// ---------------------------------------------------------------------------
__global__ void moe_bf16_w13_swiglu_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ top_k_idx,
    const __nv_bfloat16* __restrict__ w13_weight,
    __nv_bfloat16* __restrict__ inter_buf,
    int hidden_size,
    int inter_size,
    int top_k,
    float gate_cap,
    float inv_gate_cap,
    float up_cap,
    float inv_up_cap)
{
    const int t = blockIdx.z;
    const int k_slot = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= inter_size) return;

    const int e = top_k_idx[(size_t)t * top_k + k_slot];
    const size_t expert_off = (size_t)e * (2 * inter_size) * hidden_size;
    const uint4* x8  = reinterpret_cast<const uint4*>(x + (size_t)t * hidden_size);
    const uint4* wg8 = reinterpret_cast<const uint4*>(w13_weight + expert_off + (size_t)row * hidden_size);
    const uint4* wu8 = reinterpret_cast<const uint4*>(w13_weight + expert_off + (size_t)(inter_size + row) * hidden_size);
    const int k8 = hidden_size >> 3;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        const uint4 xv = x8[i];
        const uint4 gv = wg8[i];
        const uint4 uv = wu8[i];
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x0 = bf16_to_f32(xp[j].x);
            const float x1 = bf16_to_f32(xp[j].y);
            g_acc += bf16_to_f32(gp[j].x) * x0 + bf16_to_f32(gp[j].y) * x1;
            u_acc += bf16_to_f32(up[j].x) * x0 + bf16_to_f32(up[j].y) * x1;
        }
    }

    g_acc = warp_sum(g_acc);
    u_acc = warp_sum(u_acc);

    if (lane == 0) {
        const float act = softcapped_swiglu(g_acc, u_acc, gate_cap, inv_gate_cap, up_cap, inv_up_cap);
        inter_buf[((size_t)t * top_k + k_slot) * inter_size + row] = f32_to_bf16(act);
    }
}

__global__ void moe_bf16_w2_reduce_kernel(
    const __nv_bfloat16* __restrict__ inter_buf,
    const int32_t* __restrict__ top_k_idx,
    const float* __restrict__ top_k_w,
    const __nv_bfloat16* __restrict__ w2_weight,
    __nv_bfloat16* __restrict__ out,
    int hidden_size,
    int inter_size,
    int top_k)
{
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= hidden_size) return;

    const int k8 = inter_size >> 3;
    float total_acc = 0.0f;

    for (int k_slot = 0; k_slot < top_k; ++k_slot) {
        const int e = top_k_idx[(size_t)t * top_k + k_slot];
        const float rw = top_k_w[(size_t)t * top_k + k_slot];
        const uint4* x8 = reinterpret_cast<const uint4*>(inter_buf + ((size_t)t * top_k + k_slot) * inter_size);
        const uint4* w8 = reinterpret_cast<const uint4*>(
            w2_weight + ((size_t)e * hidden_size + row) * inter_size);

        float dot = 0.0f;
        for (int i = lane; i < k8; i += 32) {
            const uint4 xv = x8[i];
            const uint4 wv = w8[i];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                dot += bf16_to_f32(wp[j].x) * bf16_to_f32(xp[j].x) +
                       bf16_to_f32(wp[j].y) * bf16_to_f32(xp[j].y);
            }
        }
        total_acc += rw * warp_sum(dot);
    }

    if (lane == 0) {
        out[(size_t)t * hidden_size + row] = f32_to_bf16(total_acc);
    }
}

// ---------------------------------------------------------------------------
// Expert-grouped batched MoE prefill (T > 1): reads each expert weight ONCE per TILE_T=4 tokens!
// ---------------------------------------------------------------------------
// Parallel 256-thread GPU bucketing (replaces 1-thread serial loop over T*top_k pairs).
__global__ void __launch_bounds__(256) moe_bucket_tokens_kernel(
    const int32_t* __restrict__ top_k_idx,
    int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ sorted_pairs,
    int num_tokens,
    int top_k,
    int num_experts)
{
    __shared__ int32_t s_cnt[256];
    const int tid = threadIdx.x;
    if (tid < num_experts) s_cnt[tid] = 0;
    __syncthreads();

    const int total = num_tokens * top_k;
    for (int i = tid; i < total; i += 256) {
        const int e = top_k_idx[i];
        if (e >= 0 && e < num_experts) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int sum = 0;
        for (int e = 0; e < num_experts; ++e) {
            expert_offsets[e] = sum;
            const int c = s_cnt[e];
            s_cnt[e] = sum; // reuse as write cursor
            sum += c;
        }
        expert_offsets[num_experts] = sum;
    }
    __syncthreads();

    for (int i = tid; i < total; i += 256) {
        const int e = top_k_idx[i];
        if (e >= 0 && e < num_experts) {
            const int pos = atomicAdd(&s_cnt[e], 1);
            const int t = i / top_k;
            const int k = i - t * top_k;
            sorted_pairs[pos] = (t << 4) | k;
        }
    }
}

// Lock-free top_k reduction: out[t, c] = sum_{k=0..top_k-1} w2_partial[(t*top_k + k)*H + c]
__global__ void __launch_bounds__(256) moe_reduce_topk_bf16_kernel(
    const __nv_bfloat16* __restrict__ w2_partial,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    int hidden_size,
    int top_k)
{
    const int t = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (t >= num_tokens || c >= hidden_size) return;
    float sum = 0.0f;
    const size_t base = (size_t)t * top_k * hidden_size + c;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < top_k) sum += bf16_to_f32(w2_partial[base + (size_t)k * hidden_size]);
    }
    out[(size_t)t * hidden_size + c] = f32_to_bf16(sum);
}

__global__ void moe_f32_to_bf16_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int n)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = f32_to_bf16(src[idx]);
}

// Decode 8 packed NVFP4 nibbles into 8 floats scaled by sc_f32 (once per TILE_T tokens!)
__device__ __forceinline__ void decode_nvfp4x8(uint32_t packed, float sc_f32, float out[8]) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[i] = e2m1_fast_f32((packed >> (i * 4)) & 0xFu) * sc_f32;
    }
}

__device__ __forceinline__ float dot8_f32_bf16(const float w[8], uint4 xv) {
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    return w[0] * bf16_to_f32(xp[0].x) + w[1] * bf16_to_f32(xp[0].y) +
           w[2] * bf16_to_f32(xp[1].x) + w[3] * bf16_to_f32(xp[1].y) +
           w[4] * bf16_to_f32(xp[2].x) + w[5] * bf16_to_f32(xp[2].y) +
           w[6] * bf16_to_f32(xp[3].x) + w[7] * bf16_to_f32(xp[3].y);
}

// Batched NVFP4 w13 + SwiGLU: Grid ((inter+3)/4, num_experts), decode-once per TILE_T=8 tokens!
__global__ void moe_nvfp4_w13_batched_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const uint8_t* __restrict__ w13_weight,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    float w13_outer_denom,
    bool amax_per_expert,
    __nv_bfloat16* __restrict__ inter_buf,
    int hidden_size,
    int inter_size,
    int top_k,
    float gate_cap,
    float inv_gate_cap,
    float up_cap,
    float inv_up_cap)
{
    constexpr int TILE_T = 8;
    const int e = blockIdx.y;
    const int p_begin = expert_offsets[e];
    const int p_end   = expert_offsets[e + 1];
    if (p_begin >= p_end) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= inter_size) return;

    const float outer_sc = (amax_per_expert ? w13_amax[e] : w13_amax[0]) / w13_outer_denom;
    const int k_bytes  = hidden_size >> 1;
    const int k_scales = hidden_size >> 4;
    const size_t expert_w_off = (size_t)e * (2 * inter_size) * k_bytes;
    const size_t expert_s_off = (size_t)e * (2 * inter_size) * k_scales;

    const uint2* wg16 = reinterpret_cast<const uint2*>(w13_weight + expert_w_off + (size_t)row * k_bytes);
    const uint8_t* sg = w13_scale + expert_s_off + (size_t)row * k_scales;
    const uint2* wu16 = reinterpret_cast<const uint2*>(w13_weight + expert_w_off + (size_t)(inter_size + row) * k_bytes);
    const uint8_t* su = w13_scale + expert_s_off + (size_t)(inter_size + row) * k_scales;

    for (int p = p_begin; p < p_end; p += TILE_T) {
        const int cnt = min(TILE_T, p_end - p);
        int toks[TILE_T], kslots[TILE_T];
        const uint4* x8s[TILE_T];
#pragma unroll
        for (int j = 0; j < TILE_T; ++j) {
            const int pair = (j < cnt) ? sorted_pairs[p + j] : sorted_pairs[p];
            toks[j]   = pair >> 4;
            kslots[j] = pair & 15;
            x8s[j]    = reinterpret_cast<const uint4*>(x + (size_t)toks[j] * hidden_size);
        }

        float g_acc[TILE_T] = {};
        float u_acc[TILE_T] = {};

        for (int blk = lane; blk < k_scales; blk += 32) {
            const uint2 wg_v = wg16[blk];
            const float sg_v = hf::fp8_e4m3fn_to_f32(sg[blk]);
            const uint2 wu_v = wu16[blk];
            const float su_v = hf::fp8_e4m3fn_to_f32(su[blk]);

            float gw0[8], gw1[8], uw0[8], uw1[8];
            decode_nvfp4x8(wg_v.x, sg_v, gw0);
            decode_nvfp4x8(wg_v.y, sg_v, gw1);
            decode_nvfp4x8(wu_v.x, su_v, uw0);
            decode_nvfp4x8(wu_v.y, su_v, uw1);

#pragma unroll
            for (int j = 0; j < TILE_T; ++j) {
                if (j < cnt) {
                    const uint4 x0 = x8s[j][blk * 2 + 0];
                    const uint4 x1 = x8s[j][blk * 2 + 1];
                    g_acc[j] += dot8_f32_bf16(gw0, x0) + dot8_f32_bf16(gw1, x1);
                    u_acc[j] += dot8_f32_bf16(uw0, x0) + dot8_f32_bf16(uw1, x1);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < TILE_T; ++j) {
            if (j < cnt) {
                const float g = warp_sum(g_acc[j]) * outer_sc;
                const float u = warp_sum(u_acc[j]) * outer_sc;
                if (lane == 0) {
                    const float act = softcapped_swiglu(g, u, gate_cap, inv_gate_cap, up_cap, inv_up_cap);
                    inter_buf[((size_t)toks[j] * top_k + kslots[j]) * inter_size + row] = f32_to_bf16(act);
                }
            }
        }
    }
}

// Batched NVFP4 w2 + scatter-add to FP32 out_f32 (decode-once per TILE_T=8 tokens!)
__global__ void moe_nvfp4_w2_batched_kernel(
    const __nv_bfloat16* __restrict__ inter_buf,
    const float* __restrict__ top_k_w,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const uint8_t* __restrict__ w2_weight,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    float w2_outer_denom,
    bool amax_per_expert,
    float* __restrict__ out_f32,
    __nv_bfloat16* __restrict__ w2_partial,
    int hidden_size,
    int inter_size,
    int top_k)
{
    constexpr int TILE_T = 8;
    const int e = blockIdx.y;
    const int p_begin = expert_offsets[e];
    const int p_end   = expert_offsets[e + 1];
    if (p_begin >= p_end) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= hidden_size) return;

    const float outer_sc = (amax_per_expert ? w2_amax[e] : w2_amax[0]) / w2_outer_denom;
    const int k_bytes  = inter_size >> 1;
    const int k_scales = inter_size >> 4;
    const uint2* w16 = reinterpret_cast<const uint2*>(
        w2_weight + ((size_t)e * hidden_size + row) * k_bytes);
    const uint8_t* s_row = w2_scale + ((size_t)e * hidden_size + row) * k_scales;

    for (int p = p_begin; p < p_end; p += TILE_T) {
        const int cnt = min(TILE_T, p_end - p);
        int toks[TILE_T], kslots[TILE_T];
        const uint4* x8s[TILE_T];
#pragma unroll
        for (int j = 0; j < TILE_T; ++j) {
            const int pair = (j < cnt) ? sorted_pairs[p + j] : sorted_pairs[p];
            toks[j]   = pair >> 4;
            kslots[j] = pair & 15;
            x8s[j]    = reinterpret_cast<const uint4*>(inter_buf + ((size_t)toks[j] * top_k + kslots[j]) * inter_size);
        }

        float acc[TILE_T] = {};
        for (int blk = lane; blk < k_scales; blk += 32) {
            const uint2 wv = w16[blk];
            const float sv = hf::fp8_e4m3fn_to_f32(s_row[blk]);
            float fw0[8], fw1[8];
            decode_nvfp4x8(wv.x, sv, fw0);
            decode_nvfp4x8(wv.y, sv, fw1);
#pragma unroll
            for (int j = 0; j < TILE_T; ++j) {
                if (j < cnt) {
                    acc[j] += dot8_f32_bf16(fw0, x8s[j][blk * 2 + 0]) +
                              dot8_f32_bf16(fw1, x8s[j][blk * 2 + 1]);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < TILE_T; ++j) {
            if (j < cnt) {
                const float dot = warp_sum(acc[j]) * outer_sc;
                if (lane == 0) {
                    const float rw = top_k_w[(size_t)toks[j] * top_k + kslots[j]];
                    atomicAdd(&out_f32[(size_t)toks[j] * hidden_size + row], rw * dot);
                }
            }
        }
    }
}

// Batched BF16 w13 + SwiGLU (decode-once per TILE_T=8 tokens!)
__global__ void moe_bf16_w13_batched_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const __nv_bfloat16* __restrict__ w13_weight,
    __nv_bfloat16* __restrict__ inter_buf,
    int hidden_size,
    int inter_size,
    int top_k,
    float gate_cap,
    float inv_gate_cap,
    float up_cap,
    float inv_up_cap)
{
    constexpr int TILE_T = 8;
    const int e = blockIdx.y;
    const int p_begin = expert_offsets[e];
    const int p_end   = expert_offsets[e + 1];
    if (p_begin >= p_end) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= inter_size) return;

    const size_t expert_off = (size_t)e * (2 * inter_size) * hidden_size;
    const uint4* wg8 = reinterpret_cast<const uint4*>(w13_weight + expert_off + (size_t)row * hidden_size);
    const uint4* wu8 = reinterpret_cast<const uint4*>(w13_weight + expert_off + (size_t)(inter_size + row) * hidden_size);
    const int k8 = hidden_size >> 3;

    for (int p = p_begin; p < p_end; p += TILE_T) {
        const int cnt = min(TILE_T, p_end - p);
        int toks[TILE_T], kslots[TILE_T];
        const uint4* x8s[TILE_T];
#pragma unroll
        for (int j = 0; j < TILE_T; ++j) {
            const int pair = (j < cnt) ? sorted_pairs[p + j] : sorted_pairs[p];
            toks[j]   = pair >> 4;
            kslots[j] = pair & 15;
            x8s[j]    = reinterpret_cast<const uint4*>(x + (size_t)toks[j] * hidden_size);
        }

        float g_acc[TILE_T] = {};
        float u_acc[TILE_T] = {};
        for (int i = lane; i < k8; i += 32) {
            const uint4 gv = wg8[i];
            const uint4 uv = wu8[i];
            const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
            const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
            float gw[8], uw[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                gw[j * 2 + 0] = bf16_to_f32(gp[j].x);
                gw[j * 2 + 1] = bf16_to_f32(gp[j].y);
                uw[j * 2 + 0] = bf16_to_f32(up[j].x);
                uw[j * 2 + 1] = bf16_to_f32(up[j].y);
            }
            for (int t_i = 0; t_i < cnt; ++t_i) {
                const uint4 xv = x8s[t_i][i];
                g_acc[t_i] += dot8_f32_bf16(gw, xv);
                u_acc[t_i] += dot8_f32_bf16(uw, xv);
            }
        }
        for (int j = 0; j < cnt; ++j) {
            const float g = warp_sum(g_acc[j]);
            const float u = warp_sum(u_acc[j]);
            if (lane == 0) {
                const float act = softcapped_swiglu(g, u, gate_cap, inv_gate_cap, up_cap, inv_up_cap);
                inter_buf[((size_t)toks[j] * top_k + kslots[j]) * inter_size + row] = f32_to_bf16(act);
            }
        }
    }
}

// Batched BF16 w2 + scatter-add (decode-once per TILE_T=8 tokens!)
__global__ void moe_bf16_w2_batched_kernel(
    const __nv_bfloat16* __restrict__ inter_buf,
    const float* __restrict__ top_k_w,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const __nv_bfloat16* __restrict__ w2_weight,
    float* __restrict__ out_f32,
    __nv_bfloat16* __restrict__ w2_partial,
    int hidden_size,
    int inter_size,
    int top_k)
{
    constexpr int TILE_T = 8;
    const int e = blockIdx.y;
    const int p_begin = expert_offsets[e];
    const int p_end   = expert_offsets[e + 1];
    if (p_begin >= p_end) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= hidden_size) return;

    const uint4* w8 = reinterpret_cast<const uint4*>(
        w2_weight + ((size_t)e * hidden_size + row) * inter_size);
    const int k8 = inter_size >> 3;

    for (int p = p_begin; p < p_end; p += TILE_T) {
        const int cnt = min(TILE_T, p_end - p);
        int toks[TILE_T], kslots[TILE_T];
        const uint4* x8s[TILE_T];
#pragma unroll
        for (int j = 0; j < TILE_T; ++j) {
            const int pair = (j < cnt) ? sorted_pairs[p + j] : sorted_pairs[p];
            toks[j]   = pair >> 4;
            kslots[j] = pair & 15;
            x8s[j]    = reinterpret_cast<const uint4*>(inter_buf + ((size_t)toks[j] * top_k + kslots[j]) * inter_size);
        }

        float acc[TILE_T] = {};
        for (int i = lane; i < k8; i += 32) {
            const uint4 wv = w8[i];
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float fw[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                fw[j * 2 + 0] = bf16_to_f32(wp[j].x);
                fw[j * 2 + 1] = bf16_to_f32(wp[j].y);
            }
            for (int t_i = 0; t_i < cnt; ++t_i) {
                acc[t_i] += dot8_f32_bf16(fw, x8s[t_i][i]);
            }
        }
        for (int j = 0; j < cnt; ++j) {
            const float dot = warp_sum(acc[j]);
            if (lane == 0) {
                const float rw = top_k_w[(size_t)toks[j] * top_k + kslots[j]];
                atomicAdd(&out_f32[(size_t)toks[j] * hidden_size + row], rw * dot);
            }
        }
    }
}

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
using wmma_bf16x16_t = short __attribute__((ext_vector_type(16)));
using wmma_f32x8_t   = float __attribute__((ext_vector_type(8)));
using wmma_u32x8_t   = uint32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ wmma_bf16x16_t ld_bf16x16_wmma(const __nv_bfloat16* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *(reinterpret_cast<const uint4*>(p) + 1);
    wmma_u32x8_t v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(wmma_bf16x16_t, v);
}

__device__ __forceinline__ uint16_t f32_to_bf16_u16(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

__device__ __forceinline__ void decode_nvfp4x16_to_bf16_arr(uint2 packed16, float sc_f32, __nv_bfloat16* dst) {
    uint4 out0, out1;
    uint16_t* p0 = reinterpret_cast<uint16_t*>(&out0);
    uint16_t* p1 = reinterpret_cast<uint16_t*>(&out1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        p0[i] = f32_to_bf16_u16(e2m1_fast_f32((packed16.x >> (i * 4)) & 0xFu) * sc_f32);
        p1[i] = f32_to_bf16_u16(e2m1_fast_f32((packed16.y >> (i * 4)) & 0xFu) * sc_f32);
    }
    *reinterpret_cast<uint4*>(dst)     = out0;
    *reinterpret_cast<uint4*>(dst + 8) = out1;
}

__device__ __forceinline__ wmma_f32x8_t wmma_bf16_16x16x16(wmma_bf16x16_t a, wmma_bf16x16_t b, wmma_f32x8_t c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
    (void)a; (void)b; return c;
#endif
}

// Coalesced-LDS RDNA 3.5 BF16 WMMA NVFP4 w13 + SwiGLU (M_TILE=64, N_TILE=32, K_STEP=64):
// Grid: ((inter + 31)/32, num_experts), Block: 128 (2x2 warps: each warp computes 32x16)
// Every dequantized weight tile in s_B[32][72] is reused across 64 tokens (4x less DRAM + dequant)!
__global__ void moe_nvfp4_w13_wmma_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const uint8_t* __restrict__ w13_weight,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    float w13_outer_denom,
    bool amax_per_expert,
    __nv_bfloat16* __restrict__ inter_buf,
    int hidden_size,
    int inter_size,
    int top_k,
    float gate_cap,
    float inv_gate_cap,
    float up_cap,
    float inv_up_cap)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[128][K_STRIDE];
    __shared__ __nv_bfloat16 s_Bg[32][K_STRIDE];
    __shared__ __nv_bfloat16 s_Bu[32][K_STRIDE];

    const int e = blockIdx.y;
    const int p_begin = expert_offsets[e];
    const int p_end   = expert_offsets[e + 1];
    if (p_begin >= p_end) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = warp >> 1; // 0..3 (32 tokens per warp -> 128 tokens/CTA)
    const int wn   = warp & 1;  // 0..1 (16 output rows per warp -> 32 rows/CTA)
    const int cta_row_base = blockIdx.x * 32;
    const int row_base     = cta_row_base + wn * 16;

    const float outer_sc = (amax_per_expert ? w13_amax[e] : w13_amax[0]) / w13_outer_denom;
    const int k_bytes  = hidden_size >> 1;
    const int k_scales = hidden_size >> 4;
    const size_t expert_w_off = (size_t)e * (2 * inter_size) * k_bytes;
    const size_t expert_s_off = (size_t)e * (2 * inter_size) * k_scales;

    const int a_r0 = tid >> 3;  // 0..31 (4 passes -> 128 rows)
    const int a_k8 = tid & 7;   // 0..7
    // Warps 0..3 decode gate -> s_Bg; warps 4..7 decode up -> s_Bu (1 decode/thread/K-step)
    const bool is_up = (tid >= 128);
    const int tid128 = tid & 127;
    const int b_kb   = tid128 & 3;   // 0..3 (4 x 16 = 64 nibbles)
    const int b_r    = tid128 >> 2;  // 0..31
    const int b_r_glb = min(cta_row_base + b_r, inter_size - 1);
    const size_t b_row_idx = (is_up ? (size_t)inter_size : (size_t)0) + b_r_glb;
    const uint2* w_row = reinterpret_cast<const uint2*>(w13_weight + expert_w_off + b_row_idx * k_bytes);
    const uint8_t* s_row = w13_scale + expert_s_off + b_row_idx * k_scales;
    __nv_bfloat16* s_B_dst = is_up ? &s_Bu[b_r][b_kb * 16] : &s_Bg[b_r][b_kb * 16];

    for (int p = p_begin; p < p_end; p += 128) {
        const int cnt = min(128, p_end - p);
        const uint4* x_rows[4];
#pragma unroll
        for (int t4 = 0; t4 < 4; ++t4) {
            const int r = t4 * 32 + a_r0;
            const int pair_a = (r < cnt) ? sorted_pairs[p + r] : sorted_pairs[p];
            x_rows[t4] = reinterpret_cast<const uint4*>(x + (size_t)(pair_a >> 4) * hidden_size);
        }

        wmma_f32x8_t g_acc0 = {0,0,0,0,0,0,0,0};
        wmma_f32x8_t g_acc1 = {0,0,0,0,0,0,0,0};
        wmma_f32x8_t u_acc0 = {0,0,0,0,0,0,0,0};
        wmma_f32x8_t u_acc1 = {0,0,0,0,0,0,0,0};

        uint2 w_cur   = w_row[b_kb];
        uint8_t s_cur = s_row[b_kb];
        for (int k0 = 0; k0 < hidden_size; k0 += 64) {
            const int k8_off = (k0 >> 3) + a_k8;
#pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                *reinterpret_cast<uint4*>(&s_A[t4 * 32 + a_r0][a_k8 * 8]) = x_rows[t4][k8_off];
            }

            decode_nvfp4x16_to_bf16_arr(w_cur, hf::fp8_e4m3fn_to_f32(s_cur), s_B_dst);
            __syncthreads();

            // Software-prefetch next K-step NVFP4 weights while WMMA runs
            if (k0 + 64 < hidden_size) {
                const int next_blk = (k0 + 64) >> 4;
                w_cur = w_row[next_blk + b_kb];
                s_cur = s_row[next_blk + b_kb];
            }

            if (row_base < inter_size && wm * 32 < cnt) {
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t a0 = ld_bf16x16_wmma(&s_A[wm * 32 +  0 + l16][ks * 16]);
                    const wmma_bf16x16_t a1 = ld_bf16x16_wmma(&s_A[wm * 32 + 16 + l16][ks * 16]);
                    const wmma_bf16x16_t bg = ld_bf16x16_wmma(&s_Bg[wn * 16 + l16][ks * 16]);
                    const wmma_bf16x16_t bu = ld_bf16x16_wmma(&s_Bu[wn * 16 + l16][ks * 16]);
                    g_acc0 = wmma_bf16_16x16x16(a0, bg, g_acc0);
                    g_acc1 = wmma_bf16_16x16x16(a1, bg, g_acc1);
                    u_acc0 = wmma_bf16_16x16x16(a0, bu, u_acc0);
                    u_acc1 = wmma_bf16_16x16x16(a1, bu, u_acc1);
                }
            }
            __syncthreads();
        }

        const int out_row = row_base + l16;
        if (out_row < inter_size) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ti0 = wm * 32 + 2 * i + hi;
                if (ti0 < cnt) {
                    const float act = softcapped_swiglu(
                        g_acc0[i] * outer_sc, u_acc0[i] * outer_sc,
                        gate_cap, inv_gate_cap, up_cap, inv_up_cap);
                    inter_buf[(size_t)(p + ti0) * inter_size + out_row] = f32_to_bf16(act);
                }
                const int ti1 = wm * 32 + 16 + 2 * i + hi;
                if (ti1 < cnt) {
                    const float act = softcapped_swiglu(
                        g_acc1[i] * outer_sc, u_acc1[i] * outer_sc,
                        gate_cap, inv_gate_cap, up_cap, inv_up_cap);
                    inter_buf[(size_t)(p + ti1) * inter_size + out_row] = f32_to_bf16(act);
                }
            }
        }
    }
}

// Coalesced-LDS RDNA 3.5 BF16 WMMA NVFP4 w2 + scatter-add (M_TILE=64, N_TILE=64, K_STEP=64):
// Grid: ((hidden + 63)/64, num_experts), Block: 128 (2x2 warps: each warp computes 32x32)
__global__ void moe_nvfp4_w2_wmma_kernel(
    const __nv_bfloat16* __restrict__ inter_buf,
    const float* __restrict__ top_k_w,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const uint8_t* __restrict__ w2_weight,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    float w2_outer_denom,
    bool amax_per_expert,
    float* __restrict__ out_f32,
    __nv_bfloat16* __restrict__ w2_partial,
    int hidden_size,
    int inter_size,
    int top_k)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[128][K_STRIDE];
    __shared__ __nv_bfloat16 s_B[64][K_STRIDE];

    const int e = blockIdx.y;
    const int p_begin = expert_offsets[e];
    const int p_end   = expert_offsets[e + 1];
    if (p_begin >= p_end) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = warp >> 1; // 0..3 (32 tokens -> 128 tokens/CTA)
    const int wn   = warp & 1;  // 0..1 (32 output rows -> 64 rows/CTA)
    const int cta_row_base = blockIdx.x * 64;
    const int row_base     = cta_row_base + wn * 32;

    const float outer_sc = (amax_per_expert ? w2_amax[e] : w2_amax[0]) / w2_outer_denom;
    const int k_bytes  = inter_size >> 1;
    const int k_scales = inter_size >> 4;

    const int a_r0 = tid >> 3;  // 0..31 (4 passes -> 128 rows)
    const int a_k8 = tid & 7;   // 0..7
    const int b_kb = tid & 3;   // 0..3
    const int b_r  = tid >> 2;  // 0..63 (1 pass -> all 64 rows!)
    const int b_r_glb = min(cta_row_base + b_r, hidden_size - 1);
    const uint2* w_row = reinterpret_cast<const uint2*>(w2_weight + ((size_t)e * hidden_size + b_r_glb) * k_bytes);
    const uint8_t* s_row = w2_scale + ((size_t)e * hidden_size + b_r_glb) * k_scales;

    for (int p = p_begin; p < p_end; p += 128) {
        const int cnt = min(128, p_end - p);
        const uint4* x_rows[4];
#pragma unroll
        for (int t4 = 0; t4 < 4; ++t4) {
            const int r = t4 * 32 + a_r0;
            const int idx_a = (r < cnt) ? (p + r) : p;
            x_rows[t4] = reinterpret_cast<const uint4*>(inter_buf + (size_t)idx_a * inter_size);
        }

        wmma_f32x8_t acc00 = {0,0,0,0,0,0,0,0};
        wmma_f32x8_t acc01 = {0,0,0,0,0,0,0,0};
        wmma_f32x8_t acc10 = {0,0,0,0,0,0,0,0};
        wmma_f32x8_t acc11 = {0,0,0,0,0,0,0,0};

        uint2 w_cur   = w_row[b_kb];
        uint8_t s_cur = s_row[b_kb];
        for (int k0 = 0; k0 < inter_size; k0 += 64) {
            const int k8_off = (k0 >> 3) + a_k8;
#pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                *reinterpret_cast<uint4*>(&s_A[t4 * 32 + a_r0][a_k8 * 8]) = x_rows[t4][k8_off];
            }
            decode_nvfp4x16_to_bf16_arr(w_cur, hf::fp8_e4m3fn_to_f32(s_cur), &s_B[b_r][b_kb * 16]);
            __syncthreads();

            // Software-prefetch next K-step NVFP4 weights while WMMA runs
            if (k0 + 64 < inter_size) {
                const int next_blk = (k0 + 64) >> 4;
                w_cur = w_row[next_blk + b_kb];
                s_cur = s_row[next_blk + b_kb];
            }

            if (row_base < hidden_size && wm * 32 < cnt) {
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t a0 = ld_bf16x16_wmma(&s_A[wm * 32 +  0 + l16][ks * 16]);
                    const wmma_bf16x16_t a1 = ld_bf16x16_wmma(&s_A[wm * 32 + 16 + l16][ks * 16]);
                    const wmma_bf16x16_t b0 = ld_bf16x16_wmma(&s_B[wn * 32 +  0 + l16][ks * 16]);
                    const wmma_bf16x16_t b1 = ld_bf16x16_wmma(&s_B[wn * 32 + 16 + l16][ks * 16]);
                    acc00 = wmma_bf16_16x16x16(a0, b0, acc00);
                    acc01 = wmma_bf16_16x16x16(a0, b1, acc01);
                    acc10 = wmma_bf16_16x16x16(a1, b0, acc10);
                    acc11 = wmma_bf16_16x16x16(a1, b1, acc11);
                }
            }
            __syncthreads();
        }

        const int out_row0 = row_base + l16;
        const int out_row1 = row_base + 16 + l16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int ti0 = wm * 32 + 2 * i + hi;
            if (ti0 < cnt) {
                const int pair = sorted_pairs[p + ti0];
                const int tok  = pair >> 4;
                const int ksl  = pair & 15;
                const float rw = top_k_w[(size_t)tok * top_k + ksl] * outer_sc;
                if (w2_partial) {
                    const size_t base = ((size_t)tok * top_k + ksl) * hidden_size;
                    if (out_row0 < hidden_size) w2_partial[base + out_row0] = f32_to_bf16(rw * acc00[i]);
                    if (out_row1 < hidden_size) w2_partial[base + out_row1] = f32_to_bf16(rw * acc01[i]);
                } else {
                    if (out_row0 < hidden_size) atomicAdd(&out_f32[(size_t)tok * hidden_size + out_row0], rw * acc00[i]);
                    if (out_row1 < hidden_size) atomicAdd(&out_f32[(size_t)tok * hidden_size + out_row1], rw * acc01[i]);
                }
            }
            const int ti1 = wm * 32 + 16 + 2 * i + hi;
            if (ti1 < cnt) {
                const int pair = sorted_pairs[p + ti1];
                const int tok  = pair >> 4;
                const int ksl  = pair & 15;
                const float rw = top_k_w[(size_t)tok * top_k + ksl] * outer_sc;
                if (w2_partial) {
                    const size_t base = ((size_t)tok * top_k + ksl) * hidden_size;
                    if (out_row0 < hidden_size) w2_partial[base + out_row0] = f32_to_bf16(rw * acc10[i]);
                    if (out_row1 < hidden_size) w2_partial[base + out_row1] = f32_to_bf16(rw * acc11[i]);
                } else {
                    if (out_row0 < hidden_size) atomicAdd(&out_f32[(size_t)tok * hidden_size + out_row0], rw * acc10[i]);
                    if (out_row1 < hidden_size) atomicAdd(&out_f32[(size_t)tok * hidden_size + out_row1], rw * acc11[i]);
                }
            }
        }
    }
}

// Coalesced-LDS RDNA 3.5 BF16 WMMA BF16 w13 + SwiGLU (M_TILE=64, N_TILE=32, K_STEP=64):
__global__ void moe_bf16_w13_wmma_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const __nv_bfloat16* __restrict__ w13_weight,
    __nv_bfloat16* __restrict__ inter_buf,
    int hidden_size,
    int inter_size,
    int top_k,
    float gate_cap,
    float inv_gate_cap,
    float up_cap,
    float inv_up_cap)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[128][K_STRIDE];
    __shared__ __nv_bfloat16 s_Bg[32][K_STRIDE];
    __shared__ __nv_bfloat16 s_Bu[32][K_STRIDE];

    const int e = blockIdx.y;
    const int p_begin = expert_offsets[e];
    const int p_end   = expert_offsets[e + 1];
    if (p_begin >= p_end) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = warp >> 1;
    const int wn   = warp & 1;
    const int cta_row_base = blockIdx.x * 32;
    const int row_base     = cta_row_base + wn * 16;

    const size_t expert_off = (size_t)e * (2 * inter_size) * hidden_size;
    const int a_r0 = tid >> 3; // 0..31 (4 passes -> 128 rows)
    const int a_k8 = tid & 7;  // 0..7
    const int br_glb = min(cta_row_base + a_r0, inter_size - 1);
    const uint4* wg_row = reinterpret_cast<const uint4*>(w13_weight + expert_off + (size_t)br_glb * hidden_size);
    const uint4* wu_row = reinterpret_cast<const uint4*>(w13_weight + expert_off + (size_t)(inter_size + br_glb) * hidden_size);

    for (int p = p_begin; p < p_end; p += 128) {
        const int cnt = min(128, p_end - p);
        const uint4* x_rows[4];
#pragma unroll
        for (int t4 = 0; t4 < 4; ++t4) {
            const int r = t4 * 32 + a_r0;
            const int pair_a = (r < cnt) ? sorted_pairs[p + r] : sorted_pairs[p];
            x_rows[t4] = reinterpret_cast<const uint4*>(x + (size_t)(pair_a >> 4) * hidden_size);
        }

        wmma_f32x8_t g_acc0 = {0,0,0,0,0,0,0,0};
        wmma_f32x8_t g_acc1 = {0,0,0,0,0,0,0,0};
        wmma_f32x8_t u_acc0 = {0,0,0,0,0,0,0,0};
        wmma_f32x8_t u_acc1 = {0,0,0,0,0,0,0,0};

        for (int k0 = 0; k0 < hidden_size; k0 += 64) {
            const int k8_off = (k0 >> 3) + a_k8;
#pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                *reinterpret_cast<uint4*>(&s_A[t4 * 32 + a_r0][a_k8 * 8]) = x_rows[t4][k8_off];
            }
            *reinterpret_cast<uint4*>(&s_Bg[a_r0][a_k8 * 8]) = wg_row[k8_off];
            *reinterpret_cast<uint4*>(&s_Bu[a_r0][a_k8 * 8]) = wu_row[k8_off];
            __syncthreads();

            if (row_base < inter_size && wm * 32 < cnt) {
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t a0 = ld_bf16x16_wmma(&s_A[wm * 32 +  0 + l16][ks * 16]);
                    const wmma_bf16x16_t a1 = ld_bf16x16_wmma(&s_A[wm * 32 + 16 + l16][ks * 16]);
                    const wmma_bf16x16_t bg = ld_bf16x16_wmma(&s_Bg[wn * 16 + l16][ks * 16]);
                    const wmma_bf16x16_t bu = ld_bf16x16_wmma(&s_Bu[wn * 16 + l16][ks * 16]);
                    g_acc0 = wmma_bf16_16x16x16(a0, bg, g_acc0);
                    g_acc1 = wmma_bf16_16x16x16(a1, bg, g_acc1);
                    u_acc0 = wmma_bf16_16x16x16(a0, bu, u_acc0);
                    u_acc1 = wmma_bf16_16x16x16(a1, bu, u_acc1);
                }
            }
            __syncthreads();
        }

        const int out_row = row_base + l16;
        if (out_row < inter_size) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ti0 = wm * 32 + 2 * i + hi;
                if (ti0 < cnt) {
                    const float act = softcapped_swiglu(g_acc0[i], u_acc0[i], gate_cap, inv_gate_cap, up_cap, inv_up_cap);
                    inter_buf[(size_t)(p + ti0) * inter_size + out_row] = f32_to_bf16(act);
                }
                const int ti1 = wm * 32 + 16 + 2 * i + hi;
                if (ti1 < cnt) {
                    const float act = softcapped_swiglu(g_acc1[i], u_acc1[i], gate_cap, inv_gate_cap, up_cap, inv_up_cap);
                    inter_buf[(size_t)(p + ti1) * inter_size + out_row] = f32_to_bf16(act);
                }
            }
        }
    }
}

// Coalesced-LDS RDNA 3.5 BF16 WMMA BF16 w2 + scatter-add (M_TILE=64, N_TILE=64, K_STEP=64):
__global__ void moe_bf16_w2_wmma_kernel(
    const __nv_bfloat16* __restrict__ inter_buf,
    const float* __restrict__ top_k_w,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const __nv_bfloat16* __restrict__ w2_weight,
    float* __restrict__ out_f32,
    __nv_bfloat16* __restrict__ w2_partial,
    int hidden_size,
    int inter_size,
    int top_k)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[128][K_STRIDE];
    __shared__ __nv_bfloat16 s_B[64][K_STRIDE];

    const int e = blockIdx.y;
    const int p_begin = expert_offsets[e];
    const int p_end   = expert_offsets[e + 1];
    if (p_begin >= p_end) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = warp >> 1;
    const int wn   = warp & 1;
    const int cta_row_base = blockIdx.x * 64;
    const int row_base     = cta_row_base + wn * 32;

    const int a_r0 = tid >> 3; // 0..31
    const int a_k8 = tid & 7;  // 0..7
    const int br0 = min(cta_row_base + a_r0, hidden_size - 1);
    const int br1 = min(cta_row_base + 32 + a_r0, hidden_size - 1);
    const uint4* w_row0 = reinterpret_cast<const uint4*>(w2_weight + ((size_t)e * hidden_size + br0) * inter_size);
    const uint4* w_row1 = reinterpret_cast<const uint4*>(w2_weight + ((size_t)e * hidden_size + br1) * inter_size);

    for (int p = p_begin; p < p_end; p += 128) {
        const int cnt = min(128, p_end - p);
        const uint4* x_rows[4];
#pragma unroll
        for (int t4 = 0; t4 < 4; ++t4) {
            const int r = t4 * 32 + a_r0;
            const int idx_a = (r < cnt) ? (p + r) : p;
            x_rows[t4] = reinterpret_cast<const uint4*>(inter_buf + (size_t)idx_a * inter_size);
        }

        wmma_f32x8_t acc00 = {0,0,0,0,0,0,0,0};
        wmma_f32x8_t acc01 = {0,0,0,0,0,0,0,0};
        wmma_f32x8_t acc10 = {0,0,0,0,0,0,0,0};
        wmma_f32x8_t acc11 = {0,0,0,0,0,0,0,0};

        for (int k0 = 0; k0 < inter_size; k0 += 64) {
            const int k8_off = (k0 >> 3) + a_k8;
#pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                *reinterpret_cast<uint4*>(&s_A[t4 * 32 + a_r0][a_k8 * 8]) = x_rows[t4][k8_off];
            }
            *reinterpret_cast<uint4*>(&s_B[a_r0][a_k8 * 8])      = w_row0[k8_off];
            *reinterpret_cast<uint4*>(&s_B[32 + a_r0][a_k8 * 8]) = w_row1[k8_off];
            __syncthreads();

            if (row_base < hidden_size && wm * 32 < cnt) {
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t a0 = ld_bf16x16_wmma(&s_A[wm * 32 +  0 + l16][ks * 16]);
                    const wmma_bf16x16_t a1 = ld_bf16x16_wmma(&s_A[wm * 32 + 16 + l16][ks * 16]);
                    const wmma_bf16x16_t b0 = ld_bf16x16_wmma(&s_B[wn * 32 +  0 + l16][ks * 16]);
                    const wmma_bf16x16_t b1 = ld_bf16x16_wmma(&s_B[wn * 32 + 16 + l16][ks * 16]);
                    acc00 = wmma_bf16_16x16x16(a0, b0, acc00);
                    acc01 = wmma_bf16_16x16x16(a0, b1, acc01);
                    acc10 = wmma_bf16_16x16x16(a1, b0, acc10);
                    acc11 = wmma_bf16_16x16x16(a1, b1, acc11);
                }
            }
            __syncthreads();
        }

        const int out_row0 = row_base + l16;
        const int out_row1 = row_base + 16 + l16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int ti0 = wm * 32 + 2 * i + hi;
            if (ti0 < cnt) {
                const int pair = sorted_pairs[p + ti0];
                const int tok  = pair >> 4;
                const int ksl  = pair & 15;
                const float rw = top_k_w[(size_t)tok * top_k + ksl];
                if (w2_partial) {
                    const size_t base = ((size_t)tok * top_k + ksl) * hidden_size;
                    if (out_row0 < hidden_size) w2_partial[base + out_row0] = f32_to_bf16(rw * acc00[i]);
                    if (out_row1 < hidden_size) w2_partial[base + out_row1] = f32_to_bf16(rw * acc01[i]);
                } else {
                    if (out_row0 < hidden_size) atomicAdd(&out_f32[(size_t)tok * hidden_size + out_row0], rw * acc00[i]);
                    if (out_row1 < hidden_size) atomicAdd(&out_f32[(size_t)tok * hidden_size + out_row1], rw * acc01[i]);
                }
            }
            const int ti1 = wm * 32 + 16 + 2 * i + hi;
            if (ti1 < cnt) {
                const int pair = sorted_pairs[p + ti1];
                const int tok  = pair >> 4;
                const int ksl  = pair & 15;
                const float rw = top_k_w[(size_t)tok * top_k + ksl];
                if (w2_partial) {
                    const size_t base = ((size_t)tok * top_k + ksl) * hidden_size;
                    if (out_row0 < hidden_size) w2_partial[base + out_row0] = f32_to_bf16(rw * acc10[i]);
                    if (out_row1 < hidden_size) w2_partial[base + out_row1] = f32_to_bf16(rw * acc11[i]);
                } else {
                    if (out_row0 < hidden_size) atomicAdd(&out_f32[(size_t)tok * hidden_size + out_row0], rw * acc10[i]);
                    if (out_row1 < hidden_size) atomicAdd(&out_f32[(size_t)tok * hidden_size + out_row1], rw * acc11[i]);
                }
            }
        }
    }
}
#endif // __HIP_PLATFORM_AMD__ && NEFON_HIP_WMMA_GFX11

} // namespace

void launch_moe_nvfp4_bf16(
    const __nv_bfloat16* x,
    const int32_t* top_k_idx,
    const float* top_k_w,
    const Nvfp4ExpertsView& experts,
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
    if (num_tokens > 1 && prefill_scratch != nullptr) {
        moe_bucket_tokens_kernel<<<1, 256, 0, stream>>>(
            top_k_idx, prefill_scratch->expert_counts, prefill_scratch->expert_offsets,
            prefill_scratch->sorted_pairs, num_tokens, top_k, num_experts);

        const int out_elems = num_tokens * hidden_size;
        const bool use_partial = (num_tokens >= 16 && prefill_scratch->w2_partial != nullptr);
        if (!use_partial) {
            (void)cudaMemsetAsync(prefill_scratch->out_f32, 0, (size_t)out_elems * sizeof(float), stream);
        }

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
        if (num_tokens >= 16) {
            static const bool kMoeProf = (std::getenv("NEFON_INK2_MOE_PROF") != nullptr);
            static int s_moe_prof_cnt = 0;
            const bool do_prof = kMoeProf && num_tokens >= 256 && ((s_moe_prof_cnt++ % 48) == 10);
            cudaEvent_t ev0, ev1, ev2, ev3;
            if (do_prof) {
                (void)cudaEventCreate(&ev0); (void)cudaEventCreate(&ev1);
                (void)cudaEventCreate(&ev2); (void)cudaEventCreate(&ev3);
                (void)cudaEventRecord(ev0, stream);
            }

            dim3 g13((inter_size + 31) / 32, num_experts);
            moe_nvfp4_w13_wmma_kernel<<<g13, 256, 0, stream>>>(
                x, prefill_scratch->expert_offsets, prefill_scratch->sorted_pairs,
                experts.w13_weight, experts.w13_scale, experts.w13_amax,
                experts.w13_outer_denom, experts.w13_amax_per_expert,
                inter_buf, hidden_size, inter_size, top_k,
                gate_softcap, 1.0f / gate_softcap, up_softcap, 1.0f / up_softcap);
            if (do_prof) (void)cudaEventRecord(ev1, stream);

            dim3 g2((hidden_size + 63) / 64, num_experts);
            moe_nvfp4_w2_wmma_kernel<<<g2, 256, 0, stream>>>(
                inter_buf, top_k_w, prefill_scratch->expert_offsets, prefill_scratch->sorted_pairs,
                experts.w2_weight, experts.w2_scale, experts.w2_amax,
                experts.w2_outer_denom, experts.w2_amax_per_expert,
                prefill_scratch->out_f32, prefill_scratch->w2_partial, hidden_size, inter_size, top_k);
            if (do_prof) (void)cudaEventRecord(ev2, stream);

            if (use_partial) {
                dim3 gr((hidden_size + 255) / 256, num_tokens);
                moe_reduce_topk_bf16_kernel<<<gr, 256, 0, stream>>>(
                    prefill_scratch->w2_partial, out, num_tokens, hidden_size, top_k);
            } else {
                moe_f32_to_bf16_kernel<<<(out_elems + 255) / 256, 256, 0, stream>>>(
                    prefill_scratch->out_f32, out, out_elems);
            }
            if (do_prof) {
                (void)cudaEventRecord(ev3, stream);
                (void)cudaEventSynchronize(ev3);
                float t13 = 0, t2 = 0, tred = 0;
                (void)cudaEventElapsedTime(&t13, ev0, ev1);
                (void)cudaEventElapsedTime(&t2, ev1, ev2);
                (void)cudaEventElapsedTime(&tred, ev2, ev3);
                std::printf("[INK2 MOE_PROF T=%d] w13=%.2fms w2=%.2fms reduce=%.2fms sum=%.2fms\n",
                            num_tokens, t13, t2, tred, t13 + t2 + tred);
                std::fflush(stdout);
                (void)cudaEventDestroy(ev0); (void)cudaEventDestroy(ev1);
                (void)cudaEventDestroy(ev2); (void)cudaEventDestroy(ev3);
            }
            return;
        } else {
            dim3 g13((inter_size + 3) / 4, num_experts);
            moe_nvfp4_w13_batched_kernel<<<g13, 128, 0, stream>>>(
                x, prefill_scratch->expert_offsets, prefill_scratch->sorted_pairs,
                experts.w13_weight, experts.w13_scale, experts.w13_amax,
                experts.w13_outer_denom, experts.w13_amax_per_expert,
                inter_buf, hidden_size, inter_size, top_k,
                gate_softcap, 1.0f / gate_softcap, up_softcap, 1.0f / up_softcap);

            dim3 g2((hidden_size + 3) / 4, num_experts);
            moe_nvfp4_w2_batched_kernel<<<g2, 128, 0, stream>>>(
                inter_buf, top_k_w, prefill_scratch->expert_offsets, prefill_scratch->sorted_pairs,
                experts.w2_weight, experts.w2_scale, experts.w2_amax,
                experts.w2_outer_denom, experts.w2_amax_per_expert,
                prefill_scratch->out_f32, nullptr, hidden_size, inter_size, top_k);
        }
#else
        dim3 g13((inter_size + 3) / 4, num_experts);
        moe_nvfp4_w13_batched_kernel<<<g13, 128, 0, stream>>>(
            x, prefill_scratch->expert_offsets, prefill_scratch->sorted_pairs,
            experts.w13_weight, experts.w13_scale, experts.w13_amax,
            experts.w13_outer_denom, experts.w13_amax_per_expert,
            inter_buf, hidden_size, inter_size, top_k,
            gate_softcap, 1.0f / gate_softcap, up_softcap, 1.0f / up_softcap);

        dim3 g2((hidden_size + 3) / 4, num_experts);
        moe_nvfp4_w2_batched_kernel<<<g2, 128, 0, stream>>>(
            inter_buf, top_k_w, prefill_scratch->expert_offsets, prefill_scratch->sorted_pairs,
            experts.w2_weight, experts.w2_scale, experts.w2_amax,
            experts.w2_outer_denom, experts.w2_amax_per_expert,
            prefill_scratch->out_f32, nullptr, hidden_size, inter_size, top_k);
#endif

        if (use_partial) {
            dim3 gr((hidden_size + 255) / 256, num_tokens);
            moe_reduce_topk_bf16_kernel<<<gr, 256, 0, stream>>>(
                prefill_scratch->w2_partial, out, num_tokens, hidden_size, top_k);
        } else {
            moe_f32_to_bf16_kernel<<<(out_elems + 255) / 256, 256, 0, stream>>>(
                prefill_scratch->out_f32, out, out_elems);
        }
        return;
    }

    dim3 g13((inter_size + 3) / 4, top_k, num_tokens);
    moe_nvfp4_w13_swiglu_kernel<<<g13, 128, 0, stream>>>(
        x, top_k_idx,
        experts.w13_weight, experts.w13_scale, experts.w13_amax,
        experts.w13_outer_denom, experts.w13_amax_per_expert,
        inter_buf, hidden_size, inter_size, top_k,
        gate_softcap, 1.0f / gate_softcap, up_softcap, 1.0f / up_softcap);

    dim3 g2((hidden_size + 3) / 4, num_tokens);
    moe_nvfp4_w2_reduce_kernel<<<g2, 128, 0, stream>>>(
        inter_buf, top_k_idx, top_k_w,
        experts.w2_weight, experts.w2_scale, experts.w2_amax,
        experts.w2_outer_denom, experts.w2_amax_per_expert,
        out, hidden_size, inter_size, top_k);
}

void launch_moe_mxfp8_bf16(
    const __nv_bfloat16* x,
    const int32_t* top_k_idx,
    const float* top_k_w,
    const Mxfp8ExpertsView& experts,
    __nv_bfloat16* inter_buf,
    __nv_bfloat16* out,
    int num_tokens,
    int hidden_size,
    int inter_size,
    int top_k,
    float gate_softcap,
    float up_softcap,
    cudaStream_t stream)
{
    if (num_tokens <= 0) return;
    dim3 g13((inter_size + 3) / 4, top_k, num_tokens);
    moe_mxfp8_w13_swiglu_kernel<<<g13, 128, 0, stream>>>(
        x, top_k_idx, experts.w13_weight, experts.w13_scale,
        inter_buf, hidden_size, inter_size, top_k,
        gate_softcap, 1.0f / gate_softcap, up_softcap, 1.0f / up_softcap);

    dim3 g2((hidden_size + 3) / 4, num_tokens);
    moe_mxfp8_w2_reduce_kernel<<<g2, 128, 0, stream>>>(
        inter_buf, top_k_idx, top_k_w, experts.w2_weight, experts.w2_scale,
        out, hidden_size, inter_size, top_k);
}

void launch_moe_bf16(
    const __nv_bfloat16* x,
    const int32_t* top_k_idx,
    const float* top_k_w,
    const Bf16ExpertsView& experts,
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
    if (num_tokens > 1 && prefill_scratch != nullptr) {
        moe_bucket_tokens_kernel<<<1, 256, 0, stream>>>(
            top_k_idx, prefill_scratch->expert_counts, prefill_scratch->expert_offsets,
            prefill_scratch->sorted_pairs, num_tokens, top_k, num_experts);

        const int out_elems = num_tokens * hidden_size;
        const bool use_partial = (num_tokens >= 16 && prefill_scratch->w2_partial != nullptr);
        if (!use_partial) {
            (void)cudaMemsetAsync(prefill_scratch->out_f32, 0, (size_t)out_elems * sizeof(float), stream);
        }

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
        if (num_tokens >= 16) {
            dim3 g13((inter_size + 31) / 32, num_experts);
            moe_bf16_w13_wmma_kernel<<<g13, 256, 0, stream>>>(
                x, prefill_scratch->expert_offsets, prefill_scratch->sorted_pairs,
                experts.w13_weight, inter_buf, hidden_size, inter_size, top_k,
                gate_softcap, 1.0f / gate_softcap, up_softcap, 1.0f / up_softcap);

            dim3 g2((hidden_size + 63) / 64, num_experts);
            moe_bf16_w2_wmma_kernel<<<g2, 256, 0, stream>>>(
                inter_buf, top_k_w, prefill_scratch->expert_offsets, prefill_scratch->sorted_pairs,
                experts.w2_weight, prefill_scratch->out_f32, prefill_scratch->w2_partial, hidden_size, inter_size, top_k);
        } else {
            dim3 g13((inter_size + 3) / 4, num_experts);
            moe_bf16_w13_batched_kernel<<<g13, 128, 0, stream>>>(
                x, prefill_scratch->expert_offsets, prefill_scratch->sorted_pairs,
                experts.w13_weight, inter_buf, hidden_size, inter_size, top_k,
                gate_softcap, 1.0f / gate_softcap, up_softcap, 1.0f / up_softcap);

            dim3 g2((hidden_size + 3) / 4, num_experts);
            moe_bf16_w2_batched_kernel<<<g2, 128, 0, stream>>>(
                inter_buf, top_k_w, prefill_scratch->expert_offsets, prefill_scratch->sorted_pairs,
                experts.w2_weight, prefill_scratch->out_f32, nullptr, hidden_size, inter_size, top_k);
        }
#else
        dim3 g13((inter_size + 3) / 4, num_experts);
        moe_bf16_w13_batched_kernel<<<g13, 128, 0, stream>>>(
            x, prefill_scratch->expert_offsets, prefill_scratch->sorted_pairs,
            experts.w13_weight, inter_buf, hidden_size, inter_size, top_k,
            gate_softcap, 1.0f / gate_softcap, up_softcap, 1.0f / up_softcap);

        dim3 g2((hidden_size + 3) / 4, num_experts);
        moe_bf16_w2_batched_kernel<<<g2, 128, 0, stream>>>(
            inter_buf, top_k_w, prefill_scratch->expert_offsets, prefill_scratch->sorted_pairs,
            experts.w2_weight, prefill_scratch->out_f32, nullptr, hidden_size, inter_size, top_k);
#endif

        if (use_partial) {
            dim3 gr((hidden_size + 255) / 256, num_tokens);
            moe_reduce_topk_bf16_kernel<<<gr, 256, 0, stream>>>(
                prefill_scratch->w2_partial, out, num_tokens, hidden_size, top_k);
        } else {
            moe_f32_to_bf16_kernel<<<(out_elems + 255) / 256, 256, 0, stream>>>(
                prefill_scratch->out_f32, out, out_elems);
        }
        return;
    }

    dim3 g13((inter_size + 3) / 4, top_k, num_tokens);
    moe_bf16_w13_swiglu_kernel<<<g13, 128, 0, stream>>>(
        x, top_k_idx, experts.w13_weight, inter_buf,
        hidden_size, inter_size, top_k,
        gate_softcap, 1.0f / gate_softcap, up_softcap, 1.0f / up_softcap);

    dim3 g2((hidden_size + 3) / 4, num_tokens);
    moe_bf16_w2_reduce_kernel<<<g2, 128, 0, stream>>>(
        inter_buf, top_k_idx, top_k_w, experts.w2_weight,
        out, hidden_size, inter_size, top_k);
}

// ---------------------------------------------------------------------------
// Per-row INT8 MoE kernels (2x less DRAM than BF16 for epilogue layers 20..23)
// ---------------------------------------------------------------------------
namespace {

__global__ void __launch_bounds__(128) moe_int8_w13_swiglu_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ top_k_idx,
    const int8_t* __restrict__ w13_weight,
    const float* __restrict__ w13_scale,
    __nv_bfloat16* __restrict__ inter_buf,
    int hidden_size,
    int inter_size,
    int top_k,
    float gate_cap,
    float inv_gate_cap,
    float up_cap,
    float inv_up_cap)
{
    const int t = blockIdx.z;
    const int k_slot = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= inter_size) return;

    const int e = top_k_idx[(size_t)t * top_k + k_slot];
    const size_t exp_w_off = (size_t)e * (2 * inter_size) * hidden_size;
    const size_t exp_s_off = (size_t)e * (2 * inter_size);
    const int K16 = hidden_size >> 4;

    const uint4* x8   = reinterpret_cast<const uint4*>(x + (size_t)t * hidden_size);
    const uint4* wg16 = reinterpret_cast<const uint4*>(w13_weight + exp_w_off + (size_t)row * hidden_size);
    const uint4* wu16 = reinterpret_cast<const uint4*>(w13_weight + exp_w_off + (size_t)(inter_size + row) * hidden_size);

    float g_acc = 0.0f, u_acc = 0.0f;
    for (int i = lane; i < K16; i += 32) {
        const uint4 x0 = x8[i * 2 + 0];
        const uint4 x1 = x8[i * 2 + 1];
        const __nv_bfloat16* xb0 = reinterpret_cast<const __nv_bfloat16*>(&x0);
        const __nv_bfloat16* xb1 = reinterpret_cast<const __nv_bfloat16*>(&x1);
        const uint4 gv = wg16[i];
        const uint4 uv = wu16[i];
        const int8_t* gb = reinterpret_cast<const int8_t*>(&gv);
        const int8_t* ub = reinterpret_cast<const int8_t*>(&uv);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float xv0 = bf16_to_f32(xb0[j]);
            const float xv1 = bf16_to_f32(xb1[j]);
            g_acc += float(gb[j]) * xv0 + float(gb[j + 8]) * xv1;
            u_acc += float(ub[j]) * xv0 + float(ub[j + 8]) * xv1;
        }
    }
    const float g = warp_sum(g_acc) * w13_scale[exp_s_off + row];
    const float u = warp_sum(u_acc) * w13_scale[exp_s_off + inter_size + row];
    if (lane == 0) {
        inter_buf[((size_t)t * top_k + k_slot) * inter_size + row] =
            f32_to_bf16(softcapped_swiglu(g, u, gate_cap, inv_gate_cap, up_cap, inv_up_cap));
    }
}

__global__ void __launch_bounds__(128) moe_int8_w2_reduce_kernel(
    const __nv_bfloat16* __restrict__ inter_buf,
    const int32_t* __restrict__ top_k_idx,
    const float* __restrict__ top_k_w,
    const int8_t* __restrict__ w2_weight,
    const float* __restrict__ w2_scale,
    __nv_bfloat16* __restrict__ out,
    int hidden_size,
    int inter_size,
    int top_k)
{
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= hidden_size) return;

    const int K16 = inter_size >> 4;
    float total = 0.0f;
    for (int k_slot = 0; k_slot < top_k; ++k_slot) {
        const int e = top_k_idx[(size_t)t * top_k + k_slot];
        const float rw = top_k_w[(size_t)t * top_k + k_slot];
        const uint4* x8  = reinterpret_cast<const uint4*>(inter_buf + ((size_t)t * top_k + k_slot) * inter_size);
        const uint4* w16 = reinterpret_cast<const uint4*>(w2_weight + ((size_t)e * hidden_size + row) * inter_size);
        float acc = 0.0f;
        for (int i = lane; i < K16; i += 32) {
            const uint4 x0 = x8[i * 2 + 0];
            const uint4 x1 = x8[i * 2 + 1];
            const __nv_bfloat16* xb0 = reinterpret_cast<const __nv_bfloat16*>(&x0);
            const __nv_bfloat16* xb1 = reinterpret_cast<const __nv_bfloat16*>(&x1);
            const uint4 wv = w16[i];
            const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc += float(wb[j]) * bf16_to_f32(xb0[j]) + float(wb[j + 8]) * bf16_to_f32(xb1[j]);
            }
        }
        total += rw * warp_sum(acc) * w2_scale[(size_t)e * hidden_size + row];
    }
    if (lane == 0) {
        out[(size_t)t * hidden_size + row] = f32_to_bf16(total);
    }
}

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
__device__ __forceinline__ void decode_int8x16_to_bf16_arr(
    uint4 wv, float sc, __nv_bfloat16* dst)
{
    const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
#pragma unroll
    for (int j = 0; j < 16; ++j) dst[j] = f32_to_bf16(float(wb[j]) * sc);
}

__global__ void moe_int8_w13_wmma_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const int8_t* __restrict__ w13_weight,
    const float* __restrict__ w13_scale,
    __nv_bfloat16* __restrict__ inter_buf,
    int hidden_size,
    int inter_size,
    int top_k,
    float gate_cap,
    float inv_gate_cap,
    float up_cap,
    float inv_up_cap)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[128][K_STRIDE];
    __shared__ __nv_bfloat16 s_Bg[32][K_STRIDE];
    __shared__ __nv_bfloat16 s_Bu[32][K_STRIDE];

    const int e = blockIdx.y;
    const int p_begin = expert_offsets[e];
    const int p_end   = expert_offsets[e + 1];
    if (p_begin >= p_end) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = warp >> 1;
    const int wn   = warp & 1;
    const int cta_row_base = blockIdx.x * 32;
    const int row_base     = cta_row_base + wn * 16;

    const size_t exp_w_off = (size_t)e * (2 * inter_size) * hidden_size;
    const size_t exp_s_off = (size_t)e * (2 * inter_size);
    const int a_r0 = tid >> 3;
    const int a_k8 = tid & 7;
    const bool is_up = (tid >= 128);
    const int tid128 = tid & 127;
    const int b_k16  = tid128 & 3;  // 0..3 (4 x 16 = 64 int8s)
    const int b_r    = tid128 >> 2; // 0..31
    const int br_glb = min(cta_row_base + b_r, inter_size - 1);
    const size_t b_row_idx = (is_up ? (size_t)inter_size : (size_t)0) + br_glb;
    const uint4* w_row = reinterpret_cast<const uint4*>(w13_weight + exp_w_off + b_row_idx * hidden_size);
    const float sc = w13_scale[exp_s_off + b_row_idx];
    __nv_bfloat16* s_B_dst = is_up ? &s_Bu[b_r][b_k16 * 16] : &s_Bg[b_r][b_k16 * 16];

    for (int p = p_begin; p < p_end; p += 128) {
        const int cnt = min(128, p_end - p);
        const uint4* x_rows[4];
#pragma unroll
        for (int t4 = 0; t4 < 4; ++t4) {
            const int r = t4 * 32 + a_r0;
            const int pair_a = (r < cnt) ? sorted_pairs[p + r] : sorted_pairs[p];
            x_rows[t4] = reinterpret_cast<const uint4*>(x + (size_t)(pair_a >> 4) * hidden_size);
        }

        wmma_f32x8_t g_acc0 = {0,0,0,0,0,0,0,0};
        wmma_f32x8_t g_acc1 = {0,0,0,0,0,0,0,0};
        wmma_f32x8_t u_acc0 = {0,0,0,0,0,0,0,0};
        wmma_f32x8_t u_acc1 = {0,0,0,0,0,0,0,0};

        for (int k0 = 0; k0 < hidden_size; k0 += 64) {
            const int k8_off  = (k0 >> 3) + a_k8;
            const int k16_off = (k0 >> 4) + b_k16;
#pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                *reinterpret_cast<uint4*>(&s_A[t4 * 32 + a_r0][a_k8 * 8]) = x_rows[t4][k8_off];
            }
            decode_int8x16_to_bf16_arr(w_row[k16_off], sc, s_B_dst);
            __syncthreads();

            if (row_base < inter_size && wm * 32 < cnt) {
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t a0 = ld_bf16x16_wmma(&s_A[wm * 32 +  0 + l16][ks * 16]);
                    const wmma_bf16x16_t a1 = ld_bf16x16_wmma(&s_A[wm * 32 + 16 + l16][ks * 16]);
                    const wmma_bf16x16_t bg = ld_bf16x16_wmma(&s_Bg[wn * 16 + l16][ks * 16]);
                    const wmma_bf16x16_t bu = ld_bf16x16_wmma(&s_Bu[wn * 16 + l16][ks * 16]);
                    g_acc0 = wmma_bf16_16x16x16(a0, bg, g_acc0);
                    g_acc1 = wmma_bf16_16x16x16(a1, bg, g_acc1);
                    u_acc0 = wmma_bf16_16x16x16(a0, bu, u_acc0);
                    u_acc1 = wmma_bf16_16x16x16(a1, bu, u_acc1);
                }
            }
            __syncthreads();
        }

        const int out_row = row_base + l16;
        if (out_row < inter_size) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ti0 = wm * 32 + 2 * i + hi;
                if (ti0 < cnt) {
                    const float act = softcapped_swiglu(g_acc0[i], u_acc0[i], gate_cap, inv_gate_cap, up_cap, inv_up_cap);
                    inter_buf[(size_t)(p + ti0) * inter_size + out_row] = f32_to_bf16(act);
                }
                const int ti1 = wm * 32 + 16 + 2 * i + hi;
                if (ti1 < cnt) {
                    const float act = softcapped_swiglu(g_acc1[i], u_acc1[i], gate_cap, inv_gate_cap, up_cap, inv_up_cap);
                    inter_buf[(size_t)(p + ti1) * inter_size + out_row] = f32_to_bf16(act);
                }
            }
        }
    }
}

__global__ void moe_int8_w2_wmma_kernel(
    const __nv_bfloat16* __restrict__ inter_buf,
    const float* __restrict__ top_k_w,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const int8_t* __restrict__ w2_weight,
    const float* __restrict__ w2_scale,
    float* __restrict__ out_f32,
    __nv_bfloat16* __restrict__ w2_partial,
    int hidden_size,
    int inter_size,
    int top_k)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[128][K_STRIDE];
    __shared__ __nv_bfloat16 s_B[64][K_STRIDE];

    const int e = blockIdx.y;
    const int p_begin = expert_offsets[e];
    const int p_end   = expert_offsets[e + 1];
    if (p_begin >= p_end) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = warp >> 1;
    const int wn   = warp & 1;
    const int cta_row_base = blockIdx.x * 64;
    const int row_base     = cta_row_base + wn * 32;

    const int a_r0  = tid >> 3;
    const int a_k8  = tid & 7;
    const int b_k16 = tid & 3;
    const int b_r   = tid >> 2; // 0..63
    const int br_glb = min(cta_row_base + b_r, hidden_size - 1);
    const uint4* w_row = reinterpret_cast<const uint4*>(w2_weight + ((size_t)e * hidden_size + br_glb) * inter_size);
    const float sc = w2_scale[(size_t)e * hidden_size + br_glb];

    for (int p = p_begin; p < p_end; p += 128) {
        const int cnt = min(128, p_end - p);
        const uint4* x_rows[4];
#pragma unroll
        for (int t4 = 0; t4 < 4; ++t4) {
            const int r = t4 * 32 + a_r0;
            const int idx_a = (r < cnt) ? (p + r) : p;
            x_rows[t4] = reinterpret_cast<const uint4*>(inter_buf + (size_t)idx_a * inter_size);
        }

        wmma_f32x8_t acc00 = {0,0,0,0,0,0,0,0};
        wmma_f32x8_t acc01 = {0,0,0,0,0,0,0,0};
        wmma_f32x8_t acc10 = {0,0,0,0,0,0,0,0};
        wmma_f32x8_t acc11 = {0,0,0,0,0,0,0,0};

        for (int k0 = 0; k0 < inter_size; k0 += 64) {
            const int k8_off  = (k0 >> 3) + a_k8;
            const int k16_off = (k0 >> 4) + b_k16;
#pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                *reinterpret_cast<uint4*>(&s_A[t4 * 32 + a_r0][a_k8 * 8]) = x_rows[t4][k8_off];
            }
            decode_int8x16_to_bf16_arr(w_row[k16_off], sc, &s_B[b_r][b_k16 * 16]);
            __syncthreads();

            if (row_base < hidden_size && wm * 32 < cnt) {
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t a0 = ld_bf16x16_wmma(&s_A[wm * 32 +  0 + l16][ks * 16]);
                    const wmma_bf16x16_t a1 = ld_bf16x16_wmma(&s_A[wm * 32 + 16 + l16][ks * 16]);
                    const wmma_bf16x16_t b0 = ld_bf16x16_wmma(&s_B[wn * 32 +  0 + l16][ks * 16]);
                    const wmma_bf16x16_t b1 = ld_bf16x16_wmma(&s_B[wn * 32 + 16 + l16][ks * 16]);
                    acc00 = wmma_bf16_16x16x16(a0, b0, acc00);
                    acc01 = wmma_bf16_16x16x16(a0, b1, acc01);
                    acc10 = wmma_bf16_16x16x16(a1, b0, acc10);
                    acc11 = wmma_bf16_16x16x16(a1, b1, acc11);
                }
            }
            __syncthreads();
        }

        const int out_row0 = row_base + l16;
        const int out_row1 = row_base + 16 + l16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int ti0 = wm * 32 + 2 * i + hi;
            if (ti0 < cnt) {
                const int pair = sorted_pairs[p + ti0];
                const int tok  = pair >> 4;
                const int ksl  = pair & 15;
                const float rw = top_k_w[(size_t)tok * top_k + ksl];
                if (w2_partial) {
                    const size_t base = ((size_t)tok * top_k + ksl) * hidden_size;
                    if (out_row0 < hidden_size) w2_partial[base + out_row0] = f32_to_bf16(rw * acc00[i]);
                    if (out_row1 < hidden_size) w2_partial[base + out_row1] = f32_to_bf16(rw * acc01[i]);
                } else {
                    if (out_row0 < hidden_size) atomicAdd(&out_f32[(size_t)tok * hidden_size + out_row0], rw * acc00[i]);
                    if (out_row1 < hidden_size) atomicAdd(&out_f32[(size_t)tok * hidden_size + out_row1], rw * acc01[i]);
                }
            }
            const int ti1 = wm * 32 + 16 + 2 * i + hi;
            if (ti1 < cnt) {
                const int pair = sorted_pairs[p + ti1];
                const int tok  = pair >> 4;
                const int ksl  = pair & 15;
                const float rw = top_k_w[(size_t)tok * top_k + ksl];
                if (w2_partial) {
                    const size_t base = ((size_t)tok * top_k + ksl) * hidden_size;
                    if (out_row0 < hidden_size) w2_partial[base + out_row0] = f32_to_bf16(rw * acc10[i]);
                    if (out_row1 < hidden_size) w2_partial[base + out_row1] = f32_to_bf16(rw * acc11[i]);
                } else {
                    if (out_row0 < hidden_size) atomicAdd(&out_f32[(size_t)tok * hidden_size + out_row0], rw * acc10[i]);
                    if (out_row1 < hidden_size) atomicAdd(&out_f32[(size_t)tok * hidden_size + out_row1], rw * acc11[i]);
                }
            }
        }
    }
}
#endif

// Batched INT8 w13 + SwiGLU (decode-once per TILE_T=8 tokens, 0 spills)
__global__ void moe_int8_w13_batched_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const int8_t* __restrict__ w13_weight,
    const float* __restrict__ w13_scale,
    __nv_bfloat16* __restrict__ inter_buf,
    int hidden_size,
    int inter_size,
    int top_k,
    float gate_cap,
    float inv_gate_cap,
    float up_cap,
    float inv_up_cap)
{
    constexpr int TILE_T = 8;
    const int e = blockIdx.y;
    const int p_begin = expert_offsets[e];
    const int p_end   = expert_offsets[e + 1];
    if (p_begin >= p_end) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= inter_size) return;

    const size_t exp_w_off = (size_t)e * (2 * inter_size) * hidden_size;
    const size_t exp_s_off = (size_t)e * (2 * inter_size);
    const uint4* wg16 = reinterpret_cast<const uint4*>(w13_weight + exp_w_off + (size_t)row * hidden_size);
    const uint4* wu16 = reinterpret_cast<const uint4*>(w13_weight + exp_w_off + (size_t)(inter_size + row) * hidden_size);
    const float sg = w13_scale[exp_s_off + row];
    const float su = w13_scale[exp_s_off + inter_size + row];
    const int k16 = hidden_size >> 4;

    for (int p = p_begin; p < p_end; p += TILE_T) {
        const int cnt = min(TILE_T, p_end - p);
        int toks[TILE_T], kslots[TILE_T];
        const uint4* x8s[TILE_T];
#pragma unroll
        for (int j = 0; j < TILE_T; ++j) {
            const int pair = (j < cnt) ? sorted_pairs[p + j] : sorted_pairs[p];
            toks[j]   = pair >> 4;
            kslots[j] = pair & 15;
            x8s[j]    = reinterpret_cast<const uint4*>(x + (size_t)toks[j] * hidden_size);
        }

        float g_acc[TILE_T] = {};
        float u_acc[TILE_T] = {};
        for (int blk = lane; blk < k16; blk += 32) {
            const uint4 wg = wg16[blk];
            const uint4 wu = wu16[blk];
            const int8_t* gp = reinterpret_cast<const int8_t*>(&wg);
            const int8_t* up = reinterpret_cast<const int8_t*>(&wu);
            float gw0[8], gw1[8], uw0[8], uw1[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                gw0[i] = float(gp[i]);
                gw1[i] = float(gp[8 + i]);
                uw0[i] = float(up[i]);
                uw1[i] = float(up[8 + i]);
            }
#pragma unroll
            for (int j = 0; j < TILE_T; ++j) {
                if (j < cnt) {
                    const uint4 x0 = x8s[j][blk * 2 + 0];
                    const uint4 x1 = x8s[j][blk * 2 + 1];
                    g_acc[j] += dot8_f32_bf16(gw0, x0) + dot8_f32_bf16(gw1, x1);
                    u_acc[j] += dot8_f32_bf16(uw0, x0) + dot8_f32_bf16(uw1, x1);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < TILE_T; ++j) {
            if (j < cnt) {
                const float g = warp_sum(g_acc[j]) * sg;
                const float u = warp_sum(u_acc[j]) * su;
                if (lane == 0) {
                    const float act = softcapped_swiglu(g, u, gate_cap, inv_gate_cap, up_cap, inv_up_cap);
                    inter_buf[((size_t)toks[j] * top_k + kslots[j]) * inter_size + row] = f32_to_bf16(act);
                }
            }
        }
    }
}

__global__ void moe_int8_w2_batched_kernel(
    const __nv_bfloat16* __restrict__ inter_buf,
    const float* __restrict__ top_k_w,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const int8_t* __restrict__ w2_weight,
    const float* __restrict__ w2_scale,
    float* __restrict__ out_f32,
    int hidden_size,
    int inter_size,
    int top_k)
{
    constexpr int TILE_T = 8;
    const int e = blockIdx.y;
    const int p_begin = expert_offsets[e];
    const int p_end   = expert_offsets[e + 1];
    if (p_begin >= p_end) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= hidden_size) return;

    const uint4* w16 = reinterpret_cast<const uint4*>(
        w2_weight + ((size_t)e * hidden_size + row) * inter_size);
    const float sc = w2_scale[(size_t)e * hidden_size + row];
    const int k16 = inter_size >> 4;

    for (int p = p_begin; p < p_end; p += TILE_T) {
        const int cnt = min(TILE_T, p_end - p);
        int toks[TILE_T], kslots[TILE_T];
        const uint4* x8s[TILE_T];
#pragma unroll
        for (int j = 0; j < TILE_T; ++j) {
            const int pair = (j < cnt) ? sorted_pairs[p + j] : sorted_pairs[p];
            toks[j]   = pair >> 4;
            kslots[j] = pair & 15;
            x8s[j]    = reinterpret_cast<const uint4*>(inter_buf + ((size_t)toks[j] * top_k + kslots[j]) * inter_size);
        }

        float acc[TILE_T] = {};
        for (int blk = lane; blk < k16; blk += 32) {
            const uint4 wv = w16[blk];
            const int8_t* wp = reinterpret_cast<const int8_t*>(&wv);
            float fw0[8], fw1[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                fw0[i] = float(wp[i]);
                fw1[i] = float(wp[8 + i]);
            }
#pragma unroll
            for (int j = 0; j < TILE_T; ++j) {
                if (j < cnt) {
                    acc[j] += dot8_f32_bf16(fw0, x8s[j][blk * 2 + 0]) +
                              dot8_f32_bf16(fw1, x8s[j][blk * 2 + 1]);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < TILE_T; ++j) {
            if (j < cnt) {
                const float dot = warp_sum(acc[j]) * sc;
                if (lane == 0) {
                    const float rw = top_k_w[(size_t)toks[j] * top_k + kslots[j]];
                    atomicAdd(&out_f32[(size_t)toks[j] * hidden_size + row], rw * dot);
                }
            }
        }
    }
}

__device__ __forceinline__ float q4_dot32_bf16(
    uint4 wv, float sc, uint4 x0, uint4 x1, uint4 x2, uint4 x3)
{
    const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
    const uint4 xs[4] = {x0, x1, x2, x3};
    float acc = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t w = words[p];
        const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xs[p]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t byte = (w >> (j * 8)) & 0xFFu;
            const float w_lo = float(int(byte & 0x0Fu) - 8);
            const float w_hi = float(int(byte >> 4) - 8);
            acc += w_lo * bf16_to_f32(xb[j * 2 + 0]) + w_hi * bf16_to_f32(xb[j * 2 + 1]);
        }
    }
    return acc * sc;
}

__device__ __forceinline__ void decode_q4x16_to_bf16_arr(
    uint2 wv, float sc, __nv_bfloat16* dst)
{
    const uint32_t words[2] = {wv.x, wv.y};
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const uint32_t w = words[p];
        __nv_bfloat16 out8[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t byte = (w >> (j * 8)) & 0xFFu;
            out8[j * 2 + 0] = f32_to_bf16(float(int(byte & 0x0Fu) - 8) * sc);
            out8[j * 2 + 1] = f32_to_bf16(float(int(byte >> 4) - 8) * sc);
        }
        *reinterpret_cast<uint4*>(dst + p * 8) = *reinterpret_cast<const uint4*>(out8);
    }
}

// Group-32 Q4_0 MoE M=1 decode w13 + softcapped SwiGLU
__global__ void __launch_bounds__(128) moe_q4_w13_swiglu_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ top_k_idx,
    const uint8_t* __restrict__ w13_weight,
    const __nv_bfloat16* __restrict__ w13_scale,
    __nv_bfloat16* __restrict__ inter_buf,
    int hidden_size,
    int inter_size,
    int top_k,
    float gate_cap,
    float inv_gate_cap,
    float up_cap,
    float inv_up_cap)
{
    const int t = blockIdx.z;
    const int k_slot = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= inter_size) return;

    const int e = top_k_idx[(size_t)t * top_k + k_slot];
    const size_t e_base = (size_t)e * (2 * inter_size);
    const int k32 = hidden_size >> 5;
    const int k_bytes = hidden_size >> 1;

    const uint4* x8 = reinterpret_cast<const uint4*>(x + (size_t)t * hidden_size);
    const uint4* wg32 = reinterpret_cast<const uint4*>(w13_weight + (e_base + row) * k_bytes);
    const uint4* wu32 = reinterpret_cast<const uint4*>(w13_weight + (e_base + inter_size + row) * k_bytes);
    const __nv_bfloat16* sg = w13_scale + (e_base + row) * k32;
    const __nv_bfloat16* su = w13_scale + (e_base + inter_size + row) * k32;

    float g_acc = 0.0f, u_acc = 0.0f;
    for (int blk = lane; blk < k32; blk += 32) {
        const uint4 x0 = x8[blk * 4 + 0];
        const uint4 x1 = x8[blk * 4 + 1];
        const uint4 x2 = x8[blk * 4 + 2];
        const uint4 x3 = x8[blk * 4 + 3];
        g_acc += q4_dot32_bf16(wg32[blk], bf16_to_f32(sg[blk]), x0, x1, x2, x3);
        u_acc += q4_dot32_bf16(wu32[blk], bf16_to_f32(su[blk]), x0, x1, x2, x3);
    }
    const float g = warp_sum(g_acc);
    const float u = warp_sum(u_acc);
    if (lane == 0) {
        const float act = softcapped_swiglu(g, u, gate_cap, inv_gate_cap, up_cap, inv_up_cap);
        inter_buf[((size_t)t * top_k + k_slot) * inter_size + row] = f32_to_bf16(act);
    }
}

// Group-32 Q4_0 MoE M=1 decode w2 + weighted top-k reduction
__global__ void __launch_bounds__(128) moe_q4_w2_reduce_kernel(
    const __nv_bfloat16* __restrict__ inter_buf,
    const int32_t* __restrict__ top_k_idx,
    const float* __restrict__ top_k_w,
    const uint8_t* __restrict__ w2_weight,
    const __nv_bfloat16* __restrict__ w2_scale,
    __nv_bfloat16* __restrict__ out,
    int hidden_size,
    int inter_size,
    int top_k)
{
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= hidden_size) return;

    const int k32 = inter_size >> 5;
    const int k_bytes = inter_size >> 1;

    float total = 0.0f;
    for (int k_slot = 0; k_slot < top_k; ++k_slot) {
        const int e = top_k_idx[(size_t)t * top_k + k_slot];
        const float rw = top_k_w[(size_t)t * top_k + k_slot];
        const uint4* x8 = reinterpret_cast<const uint4*>(
            inter_buf + ((size_t)t * top_k + k_slot) * inter_size);
        const size_t w_row = (size_t)e * hidden_size + row;
        const uint4* w32 = reinterpret_cast<const uint4*>(w2_weight + w_row * k_bytes);
        const __nv_bfloat16* sc_row = w2_scale + w_row * k32;

        float acc = 0.0f;
        for (int blk = lane; blk < k32; blk += 32) {
            acc += q4_dot32_bf16(
                w32[blk], bf16_to_f32(sc_row[blk]),
                x8[blk * 4 + 0], x8[blk * 4 + 1], x8[blk * 4 + 2], x8[blk * 4 + 3]);
        }
        total += rw * warp_sum(acc);
    }
    if (lane == 0) {
        out[(size_t)t * hidden_size + row] = f32_to_bf16(total);
    }
}

// Group-32 Q4_0 MoE batched M=2..15 w13 + SwiGLU (0 spills)
__global__ void __launch_bounds__(128) moe_q4_w13_batched_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const uint8_t* __restrict__ w13_weight,
    const __nv_bfloat16* __restrict__ w13_scale,
    __nv_bfloat16* __restrict__ inter_buf,
    int hidden_size,
    int inter_size,
    int top_k,
    float gate_cap,
    float inv_gate_cap,
    float up_cap,
    float inv_up_cap)
{
    constexpr int TILE_T = 8;
    const int e = blockIdx.y;
    const int p_begin = expert_offsets[e];
    const int p_end   = expert_offsets[e + 1];
    if (p_begin >= p_end) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= inter_size) return;

    const size_t e_base = (size_t)e * (2 * inter_size);
    const int k32 = hidden_size >> 5;
    const int k_bytes = hidden_size >> 1;
    const uint4* wg32 = reinterpret_cast<const uint4*>(w13_weight + (e_base + row) * k_bytes);
    const uint4* wu32 = reinterpret_cast<const uint4*>(w13_weight + (e_base + inter_size + row) * k_bytes);
    const __nv_bfloat16* sg = w13_scale + (e_base + row) * k32;
    const __nv_bfloat16* su = w13_scale + (e_base + inter_size + row) * k32;

    for (int p = p_begin; p < p_end; p += TILE_T) {
        const int cnt = min(TILE_T, p_end - p);
        int toks[TILE_T], kslots[TILE_T];
        const uint4* x8s[TILE_T];
#pragma unroll
        for (int j = 0; j < TILE_T; ++j) {
            const int pair = (j < cnt) ? sorted_pairs[p + j] : sorted_pairs[p];
            toks[j]   = pair >> 4;
            kslots[j] = pair & 15;
            x8s[j]    = reinterpret_cast<const uint4*>(x + (size_t)toks[j] * hidden_size);
        }

        float g_acc[TILE_T] = {};
        float u_acc[TILE_T] = {};
        for (int blk = lane; blk < k32; blk += 32) {
            const uint4 wg = wg32[blk];
            const uint4 wu = wu32[blk];
            const float fg = bf16_to_f32(sg[blk]);
            const float fu = bf16_to_f32(su[blk]);
#pragma unroll
            for (int j = 0; j < TILE_T; ++j) {
                if (j < cnt) {
                    const uint4 x0 = x8s[j][blk * 4 + 0];
                    const uint4 x1 = x8s[j][blk * 4 + 1];
                    const uint4 x2 = x8s[j][blk * 4 + 2];
                    const uint4 x3 = x8s[j][blk * 4 + 3];
                    g_acc[j] += q4_dot32_bf16(wg, fg, x0, x1, x2, x3);
                    u_acc[j] += q4_dot32_bf16(wu, fu, x0, x1, x2, x3);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < TILE_T; ++j) {
            if (j < cnt) {
                const float g = warp_sum(g_acc[j]);
                const float u = warp_sum(u_acc[j]);
                if (lane == 0) {
                    const float act = softcapped_swiglu(g, u, gate_cap, inv_gate_cap, up_cap, inv_up_cap);
                    inter_buf[((size_t)toks[j] * top_k + kslots[j]) * inter_size + row] = f32_to_bf16(act);
                }
            }
        }
    }
}

// Group-32 Q4_0 MoE batched M=2..15 w2 + scatter-add (0 spills)
__global__ void __launch_bounds__(128) moe_q4_w2_batched_kernel(
    const __nv_bfloat16* __restrict__ inter_buf,
    const float* __restrict__ top_k_w,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const uint8_t* __restrict__ w2_weight,
    const __nv_bfloat16* __restrict__ w2_scale,
    float* __restrict__ out_f32,
    int hidden_size,
    int inter_size,
    int top_k)
{
    constexpr int TILE_T = 8;
    const int e = blockIdx.y;
    const int p_begin = expert_offsets[e];
    const int p_end   = expert_offsets[e + 1];
    if (p_begin >= p_end) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= hidden_size) return;

    const int k32 = inter_size >> 5;
    const int k_bytes = inter_size >> 1;
    const size_t w_row = (size_t)e * hidden_size + row;
    const uint4* w32 = reinterpret_cast<const uint4*>(w2_weight + w_row * k_bytes);
    const __nv_bfloat16* sc_row = w2_scale + w_row * k32;

    for (int p = p_begin; p < p_end; p += TILE_T) {
        const int cnt = min(TILE_T, p_end - p);
        int toks[TILE_T], kslots[TILE_T];
        const uint4* x8s[TILE_T];
#pragma unroll
        for (int j = 0; j < TILE_T; ++j) {
            const int pair = (j < cnt) ? sorted_pairs[p + j] : sorted_pairs[p];
            toks[j]   = pair >> 4;
            kslots[j] = pair & 15;
            x8s[j]    = reinterpret_cast<const uint4*>(inter_buf + ((size_t)toks[j] * top_k + kslots[j]) * inter_size);
        }

        float acc[TILE_T] = {};
        for (int blk = lane; blk < k32; blk += 32) {
            const uint4 wv = w32[blk];
            const float sc = bf16_to_f32(sc_row[blk]);
#pragma unroll
            for (int j = 0; j < TILE_T; ++j) {
                if (j < cnt) {
                    acc[j] += q4_dot32_bf16(
                        wv, sc,
                        x8s[j][blk * 4 + 0], x8s[j][blk * 4 + 1],
                        x8s[j][blk * 4 + 2], x8s[j][blk * 4 + 3]);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < TILE_T; ++j) {
            if (j < cnt) {
                const float dot = warp_sum(acc[j]);
                if (lane == 0) {
                    const float rw = top_k_w[(size_t)toks[j] * top_k + kslots[j]];
                    atomicAdd(&out_f32[(size_t)toks[j] * hidden_size + row], rw * dot);
                }
            }
        }
    }
}

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
// RDNA 3.5 BF16 WMMA Q4_0 MoE w13 + SwiGLU (M_TILE=128, N_TILE=32, K_STEP=64, 0 spills)
__global__ void __launch_bounds__(256) moe_q4_w13_wmma_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const uint8_t* __restrict__ w13_weight,
    const __nv_bfloat16* __restrict__ w13_scale,
    __nv_bfloat16* __restrict__ inter_buf,
    int hidden_size,
    int inter_size,
    int top_k,
    float gate_cap,
    float inv_gate_cap,
    float up_cap,
    float inv_up_cap)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[128][K_STRIDE];
    __shared__ __nv_bfloat16 s_Bg[32][K_STRIDE];
    __shared__ __nv_bfloat16 s_Bu[32][K_STRIDE];

    const int e = blockIdx.y;
    const int p_begin = expert_offsets[e];
    const int p_end   = expert_offsets[e + 1];
    if (p_begin >= p_end) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = warp >> 1;
    const int wn   = warp & 1;
    const int cta_row_base = blockIdx.x * 32;
    const int row_base     = cta_row_base + wn * 16;

    const int k_bytes  = hidden_size >> 1;
    const int k_scales = hidden_size >> 5;
    const size_t e_base = (size_t)e * (2 * inter_size);

    const int a_r0 = tid >> 3;
    const int a_k8 = tid & 7;
    const int b_kb = tid & 3;
    const int b_r  = (tid >> 2) & 31;
    const int b_is_u = tid >> 7;
    const int b_r_glb = min(cta_row_base + b_r, inter_size - 1);
    const size_t b_row_idx = e_base + (b_is_u ? inter_size : 0) + b_r_glb;
    const uint2* w_row = reinterpret_cast<const uint2*>(w13_weight + b_row_idx * k_bytes);
    const __nv_bfloat16* s_row = w13_scale + b_row_idx * k_scales;

    for (int p = p_begin; p < p_end; p += 128) {
        const int cnt = min(128, p_end - p);
        const uint4* x_rows[4];
#pragma unroll
        for (int t4 = 0; t4 < 4; ++t4) {
            const int r = t4 * 32 + a_r0;
            const int pair = (r < cnt) ? sorted_pairs[p + r] : sorted_pairs[p];
            x_rows[t4] = reinterpret_cast<const uint4*>(x + (size_t)(pair >> 4) * hidden_size);
        }

        wmma_f32x8_t g_acc0 = {0,0,0,0,0,0,0,0};
        wmma_f32x8_t g_acc1 = {0,0,0,0,0,0,0,0};
        wmma_f32x8_t u_acc0 = {0,0,0,0,0,0,0,0};
        wmma_f32x8_t u_acc1 = {0,0,0,0,0,0,0,0};

        uint2 w_cur = w_row[b_kb];
        float s_cur = bf16_to_f32(s_row[b_kb >> 1]);
        for (int k0 = 0; k0 < hidden_size; k0 += 64) {
            const int k8_off = (k0 >> 3) + a_k8;
#pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                *reinterpret_cast<uint4*>(&s_A[t4 * 32 + a_r0][a_k8 * 8]) = x_rows[t4][k8_off];
            }
            __nv_bfloat16* b_dst = b_is_u ? &s_Bu[b_r][b_kb * 16] : &s_Bg[b_r][b_kb * 16];
            decode_q4x16_to_bf16_arr(w_cur, s_cur, b_dst);
            __syncthreads();

            if (k0 + 64 < hidden_size) {
                const int next_blk16 = (k0 + 64) >> 4;
                w_cur = w_row[next_blk16 + b_kb];
                s_cur = bf16_to_f32(s_row[(next_blk16 + b_kb) >> 1]);
            }

            if (row_base < inter_size && wm * 32 < cnt) {
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t a0 = ld_bf16x16_wmma(&s_A[wm * 32 +  0 + l16][ks * 16]);
                    const wmma_bf16x16_t a1 = ld_bf16x16_wmma(&s_A[wm * 32 + 16 + l16][ks * 16]);
                    const wmma_bf16x16_t bg = ld_bf16x16_wmma(&s_Bg[wn * 16 + l16][ks * 16]);
                    const wmma_bf16x16_t bu = ld_bf16x16_wmma(&s_Bu[wn * 16 + l16][ks * 16]);
                    g_acc0 = wmma_bf16_16x16x16(a0, bg, g_acc0);
                    g_acc1 = wmma_bf16_16x16x16(a1, bg, g_acc1);
                    u_acc0 = wmma_bf16_16x16x16(a0, bu, u_acc0);
                    u_acc1 = wmma_bf16_16x16x16(a1, bu, u_acc1);
                }
            }
            __syncthreads();
        }

        const int out_row = row_base + l16;
        if (out_row < inter_size) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ti0 = wm * 32 + 2 * i + hi;
                if (ti0 < cnt) {
                    const float act = softcapped_swiglu(
                        g_acc0[i], u_acc0[i], gate_cap, inv_gate_cap, up_cap, inv_up_cap);
                    inter_buf[(size_t)(p + ti0) * inter_size + out_row] = f32_to_bf16(act);
                }
                const int ti1 = wm * 32 + 16 + 2 * i + hi;
                if (ti1 < cnt) {
                    const float act = softcapped_swiglu(
                        g_acc1[i], u_acc1[i], gate_cap, inv_gate_cap, up_cap, inv_up_cap);
                    inter_buf[(size_t)(p + ti1) * inter_size + out_row] = f32_to_bf16(act);
                }
            }
        }
    }
}

// RDNA 3.5 BF16 WMMA Q4_0 MoE w2 + scatter (M_TILE=128, N_TILE=64, K_STEP=64, 0 spills)
__global__ void __launch_bounds__(256) moe_q4_w2_wmma_kernel(
    const __nv_bfloat16* __restrict__ inter_buf,
    const float* __restrict__ top_k_w,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const uint8_t* __restrict__ w2_weight,
    const __nv_bfloat16* __restrict__ w2_scale,
    float* __restrict__ out_f32,
    __nv_bfloat16* __restrict__ w2_partial,
    int hidden_size,
    int inter_size,
    int top_k)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[128][K_STRIDE];
    __shared__ __nv_bfloat16 s_B[64][K_STRIDE];

    const int e = blockIdx.y;
    const int p_begin = expert_offsets[e];
    const int p_end   = expert_offsets[e + 1];
    if (p_begin >= p_end) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = warp >> 1;
    const int wn   = warp & 1;
    const int cta_row_base = blockIdx.x * 64;
    const int row_base     = cta_row_base + wn * 32;

    const int k_bytes  = inter_size >> 1;
    const int k_scales = inter_size >> 5;
    const int a_r0 = tid >> 3;
    const int a_k8 = tid & 7;
    const int b_kb = tid & 3;
    const int b_r  = tid >> 2;
    const int b_r_glb = min(cta_row_base + b_r, hidden_size - 1);
    const size_t w_row_idx = (size_t)e * hidden_size + b_r_glb;
    const uint2* w_row = reinterpret_cast<const uint2*>(w2_weight + w_row_idx * k_bytes);
    const __nv_bfloat16* s_row = w2_scale + w_row_idx * k_scales;

    for (int p = p_begin; p < p_end; p += 128) {
        const int cnt = min(128, p_end - p);
        const uint4* x_rows[4];
#pragma unroll
        for (int t4 = 0; t4 < 4; ++t4) {
            const int r = t4 * 32 + a_r0;
            const int idx_a = (r < cnt) ? (p + r) : p;
            x_rows[t4] = reinterpret_cast<const uint4*>(inter_buf + (size_t)idx_a * inter_size);
        }

        wmma_f32x8_t acc00 = {0,0,0,0,0,0,0,0};
        wmma_f32x8_t acc01 = {0,0,0,0,0,0,0,0};
        wmma_f32x8_t acc10 = {0,0,0,0,0,0,0,0};
        wmma_f32x8_t acc11 = {0,0,0,0,0,0,0,0};

        uint2 w_cur = w_row[b_kb];
        float s_cur = bf16_to_f32(s_row[b_kb >> 1]);
        for (int k0 = 0; k0 < inter_size; k0 += 64) {
            const int k8_off = (k0 >> 3) + a_k8;
#pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                *reinterpret_cast<uint4*>(&s_A[t4 * 32 + a_r0][a_k8 * 8]) = x_rows[t4][k8_off];
            }
            decode_q4x16_to_bf16_arr(w_cur, s_cur, &s_B[b_r][b_kb * 16]);
            __syncthreads();

            if (k0 + 64 < inter_size) {
                const int next_blk16 = (k0 + 64) >> 4;
                w_cur = w_row[next_blk16 + b_kb];
                s_cur = bf16_to_f32(s_row[(next_blk16 + b_kb) >> 1]);
            }

            if (row_base < hidden_size && wm * 32 < cnt) {
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t a0 = ld_bf16x16_wmma(&s_A[wm * 32 +  0 + l16][ks * 16]);
                    const wmma_bf16x16_t a1 = ld_bf16x16_wmma(&s_A[wm * 32 + 16 + l16][ks * 16]);
                    const wmma_bf16x16_t b0 = ld_bf16x16_wmma(&s_B[wn * 32 +  0 + l16][ks * 16]);
                    const wmma_bf16x16_t b1 = ld_bf16x16_wmma(&s_B[wn * 32 + 16 + l16][ks * 16]);
                    acc00 = wmma_bf16_16x16x16(a0, b0, acc00);
                    acc01 = wmma_bf16_16x16x16(a0, b1, acc01);
                    acc10 = wmma_bf16_16x16x16(a1, b0, acc10);
                    acc11 = wmma_bf16_16x16x16(a1, b1, acc11);
                }
            }
            __syncthreads();
        }

        const int out_row0 = row_base + l16;
        const int out_row1 = row_base + 16 + l16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int ti0 = wm * 32 + 2 * i + hi;
            if (ti0 < cnt) {
                const int pair = sorted_pairs[p + ti0];
                const int tok = pair >> 4;
                const int k_slot = pair & 15;
                const float rw = top_k_w[(size_t)tok * top_k + k_slot];
                if (w2_partial != nullptr) {
                    const size_t base = ((size_t)tok * top_k + k_slot) * hidden_size;
                    if (out_row0 < hidden_size) w2_partial[base + out_row0] = f32_to_bf16(rw * acc00[i]);
                    if (out_row1 < hidden_size) w2_partial[base + out_row1] = f32_to_bf16(rw * acc01[i]);
                } else {
                    if (out_row0 < hidden_size) atomicAdd(&out_f32[(size_t)tok * hidden_size + out_row0], rw * acc00[i]);
                    if (out_row1 < hidden_size) atomicAdd(&out_f32[(size_t)tok * hidden_size + out_row1], rw * acc01[i]);
                }
            }
            const int ti1 = wm * 32 + 16 + 2 * i + hi;
            if (ti1 < cnt) {
                const int pair = sorted_pairs[p + ti1];
                const int tok = pair >> 4;
                const int k_slot = pair & 15;
                const float rw = top_k_w[(size_t)tok * top_k + k_slot];
                if (w2_partial != nullptr) {
                    const size_t base = ((size_t)tok * top_k + k_slot) * hidden_size;
                    if (out_row0 < hidden_size) w2_partial[base + out_row0] = f32_to_bf16(rw * acc10[i]);
                    if (out_row1 < hidden_size) w2_partial[base + out_row1] = f32_to_bf16(rw * acc11[i]);
                } else {
                    if (out_row0 < hidden_size) atomicAdd(&out_f32[(size_t)tok * hidden_size + out_row0], rw * acc10[i]);
                    if (out_row1 < hidden_size) atomicAdd(&out_f32[(size_t)tok * hidden_size + out_row1], rw * acc11[i]);
                }
            }
        }
    }
}
#endif

} // namespace

void launch_moe_int8_bf16(
    const __nv_bfloat16* x,
    const int32_t* top_k_idx,
    const float* top_k_w,
    const Int8ExpertsView& experts,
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
    if (num_tokens > 1 && prefill_scratch != nullptr) {
        moe_bucket_tokens_kernel<<<1, 256, 0, stream>>>(
            top_k_idx, prefill_scratch->expert_counts, prefill_scratch->expert_offsets,
            prefill_scratch->sorted_pairs, num_tokens, top_k, num_experts);
        const int out_elems = num_tokens * hidden_size;
        const bool use_partial = (num_tokens >= 16 && prefill_scratch->w2_partial != nullptr);
        if (!use_partial) {
            (void)cudaMemsetAsync(prefill_scratch->out_f32, 0, (size_t)out_elems * sizeof(float), stream);
        }

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
        if (num_tokens >= 16) {
            dim3 g13((inter_size + 31) / 32, num_experts);
            moe_int8_w13_wmma_kernel<<<g13, 256, 0, stream>>>(
                x, prefill_scratch->expert_offsets, prefill_scratch->sorted_pairs,
                experts.w13_weight, experts.w13_scale, inter_buf, hidden_size, inter_size, top_k,
                gate_softcap, 1.0f / gate_softcap, up_softcap, 1.0f / up_softcap);

            dim3 g2((hidden_size + 63) / 64, num_experts);
            moe_int8_w2_wmma_kernel<<<g2, 256, 0, stream>>>(
                inter_buf, top_k_w, prefill_scratch->expert_offsets, prefill_scratch->sorted_pairs,
                experts.w2_weight, experts.w2_scale, prefill_scratch->out_f32, prefill_scratch->w2_partial, hidden_size, inter_size, top_k);
        } else {
            dim3 g13((inter_size + 3) / 4, num_experts);
            moe_int8_w13_batched_kernel<<<g13, 128, 0, stream>>>(
                x, prefill_scratch->expert_offsets, prefill_scratch->sorted_pairs,
                experts.w13_weight, experts.w13_scale, inter_buf, hidden_size, inter_size, top_k,
                gate_softcap, 1.0f / gate_softcap, up_softcap, 1.0f / up_softcap);

            dim3 g2((hidden_size + 3) / 4, num_experts);
            moe_int8_w2_batched_kernel<<<g2, 128, 0, stream>>>(
                inter_buf, top_k_w, prefill_scratch->expert_offsets, prefill_scratch->sorted_pairs,
                experts.w2_weight, experts.w2_scale, prefill_scratch->out_f32, hidden_size, inter_size, top_k);
        }
#else
        dim3 g13((inter_size + 3) / 4, num_experts);
        moe_int8_w13_batched_kernel<<<g13, 128, 0, stream>>>(
            x, prefill_scratch->expert_offsets, prefill_scratch->sorted_pairs,
            experts.w13_weight, experts.w13_scale, inter_buf, hidden_size, inter_size, top_k,
            gate_softcap, 1.0f / gate_softcap, up_softcap, 1.0f / up_softcap);

        dim3 g2((hidden_size + 3) / 4, num_experts);
        moe_int8_w2_batched_kernel<<<g2, 128, 0, stream>>>(
            inter_buf, top_k_w, prefill_scratch->expert_offsets, prefill_scratch->sorted_pairs,
            experts.w2_weight, experts.w2_scale, prefill_scratch->out_f32, hidden_size, inter_size, top_k);
#endif

        if (use_partial) {
            dim3 gr((hidden_size + 255) / 256, num_tokens);
            moe_reduce_topk_bf16_kernel<<<gr, 256, 0, stream>>>(
                prefill_scratch->w2_partial, out, num_tokens, hidden_size, top_k);
        } else {
            moe_f32_to_bf16_kernel<<<(out_elems + 255) / 256, 256, 0, stream>>>(
                prefill_scratch->out_f32, out, out_elems);
        }
        return;
    }
    dim3 g13((inter_size + 3) / 4, top_k, num_tokens);
    moe_int8_w13_swiglu_kernel<<<g13, 128, 0, stream>>>(
        x, top_k_idx, experts.w13_weight, experts.w13_scale,
        inter_buf, hidden_size, inter_size, top_k,
        gate_softcap, 1.0f / gate_softcap, up_softcap, 1.0f / up_softcap);

    dim3 g2((hidden_size + 3) / 4, num_tokens);
    moe_int8_w2_reduce_kernel<<<g2, 128, 0, stream>>>(
        inter_buf, top_k_idx, top_k_w, experts.w2_weight, experts.w2_scale,
        out, hidden_size, inter_size, top_k);
}

void launch_moe_q4_bf16(
    const __nv_bfloat16* x,
    const int32_t* top_k_idx,
    const float* top_k_w,
    const Q4ExpertsView& experts,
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
    if (num_tokens > 1 && prefill_scratch != nullptr) {
        moe_bucket_tokens_kernel<<<1, 256, 0, stream>>>(
            top_k_idx, prefill_scratch->expert_counts, prefill_scratch->expert_offsets,
            prefill_scratch->sorted_pairs, num_tokens, top_k, num_experts);
        const int out_elems = num_tokens * hidden_size;
        const bool use_partial = (num_tokens >= 16 && prefill_scratch->w2_partial != nullptr);
        if (!use_partial) {
            (void)cudaMemsetAsync(prefill_scratch->out_f32, 0, (size_t)out_elems * sizeof(float), stream);
        }

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
        if (num_tokens >= 16) {
            dim3 g13((inter_size + 31) / 32, num_experts);
            moe_q4_w13_wmma_kernel<<<g13, 256, 0, stream>>>(
                x, prefill_scratch->expert_offsets, prefill_scratch->sorted_pairs,
                experts.w13_weight, experts.w13_scale, inter_buf, hidden_size, inter_size, top_k,
                gate_softcap, 1.0f / gate_softcap, up_softcap, 1.0f / up_softcap);

            dim3 g2((hidden_size + 63) / 64, num_experts);
            moe_q4_w2_wmma_kernel<<<g2, 256, 0, stream>>>(
                inter_buf, top_k_w, prefill_scratch->expert_offsets, prefill_scratch->sorted_pairs,
                experts.w2_weight, experts.w2_scale, prefill_scratch->out_f32, prefill_scratch->w2_partial, hidden_size, inter_size, top_k);
        } else {
            dim3 g13((inter_size + 3) / 4, num_experts);
            moe_q4_w13_batched_kernel<<<g13, 128, 0, stream>>>(
                x, prefill_scratch->expert_offsets, prefill_scratch->sorted_pairs,
                experts.w13_weight, experts.w13_scale, inter_buf, hidden_size, inter_size, top_k,
                gate_softcap, 1.0f / gate_softcap, up_softcap, 1.0f / up_softcap);

            dim3 g2((hidden_size + 3) / 4, num_experts);
            moe_q4_w2_batched_kernel<<<g2, 128, 0, stream>>>(
                inter_buf, top_k_w, prefill_scratch->expert_offsets, prefill_scratch->sorted_pairs,
                experts.w2_weight, experts.w2_scale, prefill_scratch->out_f32, hidden_size, inter_size, top_k);
        }
#else
        dim3 g13((inter_size + 3) / 4, num_experts);
        moe_q4_w13_batched_kernel<<<g13, 128, 0, stream>>>(
            x, prefill_scratch->expert_offsets, prefill_scratch->sorted_pairs,
            experts.w13_weight, experts.w13_scale, inter_buf, hidden_size, inter_size, top_k,
            gate_softcap, 1.0f / gate_softcap, up_softcap, 1.0f / up_softcap);

        dim3 g2((hidden_size + 3) / 4, num_experts);
        moe_q4_w2_batched_kernel<<<g2, 128, 0, stream>>>(
            inter_buf, top_k_w, prefill_scratch->expert_offsets, prefill_scratch->sorted_pairs,
            experts.w2_weight, experts.w2_scale, prefill_scratch->out_f32, hidden_size, inter_size, top_k);
#endif

        if (use_partial) {
            dim3 gr((hidden_size + 255) / 256, num_tokens);
            moe_reduce_topk_bf16_kernel<<<gr, 256, 0, stream>>>(
                prefill_scratch->w2_partial, out, num_tokens, hidden_size, top_k);
        } else {
            moe_f32_to_bf16_kernel<<<(out_elems + 255) / 256, 256, 0, stream>>>(
                prefill_scratch->out_f32, out, out_elems);
        }
        return;
    }
    dim3 g13((inter_size + 3) / 4, top_k, num_tokens);
    moe_q4_w13_swiglu_kernel<<<g13, 128, 0, stream>>>(
        x, top_k_idx, experts.w13_weight, experts.w13_scale,
        inter_buf, hidden_size, inter_size, top_k,
        gate_softcap, 1.0f / gate_softcap, up_softcap, 1.0f / up_softcap);

    dim3 g2((hidden_size + 3) / 4, num_tokens);
    moe_q4_w2_reduce_kernel<<<g2, 128, 0, stream>>>(
        inter_buf, top_k_idx, top_k_w, experts.w2_weight, experts.w2_scale,
        out, hidden_size, inter_size, top_k);
}

} // namespace inkling2
} // namespace hf
