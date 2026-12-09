#include "kernel_contract.cuh"
#include "arena_allocator.cuh"
#include "host_hugepage_dma.cuh"
#include "sampler_248k.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace hf {

namespace {

// RMSNorm [4, 2048] FP32 stack per stream with pre_fc_norm_hidden (+1.0) -> [4, 2048] FP16
__global__ __launch_bounds__(256)
void mtp_norm_hidden_4streams_kernel(
    const float* __restrict__ streams_f32, // [4, 2048]
    const float* __restrict__ norm_w_p1,   // [4, 2048]
    half* __restrict__ out_f16             // [4, 2048]
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE;
    const int s = blockIdx.x; // 0..3
    const int tid = threadIdx.x; // 0..255 -> 8 elems/thread
    const int d0 = tid * 8;
    const float* src = streams_f32 + static_cast<size_t>(s) * D + d0;
    const float* w   = norm_w_p1   + static_cast<size_t>(s) * D + d0;

    float4 v0 = *reinterpret_cast<const float4*>(src);
    float4 v1 = *reinterpret_cast<const float4*>(src + 4);
    float sq = v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w
             + v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[8];
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3]
                  + s_red[4] + s_red[5] + s_red[6] + s_red[7];
        s_red[0] = rsqrtf(tot / float(D) + ModelConfig::RMS_NORM_EPS);
    }
    __syncthreads();
    const float inv = s_red[0];

    float4 w0 = *reinterpret_cast<const float4*>(w);
    float4 w1 = *reinterpret_cast<const float4*>(w + 4);
    half2 h0 = __floats2half2_rn(v0.x * inv * w0.x, v0.y * inv * w0.y);
    half2 h1 = __floats2half2_rn(v0.z * inv * w0.z, v0.w * inv * w0.w);
    half2 h2 = __floats2half2_rn(v1.x * inv * w1.x, v1.y * inv * w1.y);
    half2 h3 = __floats2half2_rn(v1.z * inv * w1.z, v1.w * inv * w1.w);
    uint4 ov;
    ov.x = *reinterpret_cast<const uint32_t*>(&h0);
    ov.y = *reinterpret_cast<const uint32_t*>(&h1);
    ov.z = *reinterpret_cast<const uint32_t*>(&h2);
    ov.w = *reinterpret_cast<const uint32_t*>(&h3);
    *reinterpret_cast<uint4*>(out_f16 + static_cast<size_t>(s) * D + d0) = ov;
}

// RMSNorm [1, 2048] BF16 embedding with pre_fc_norm_embed (+1.0) -> [1, 2048] FP16
__global__ __launch_bounds__(256)
void mtp_norm_embed_kernel(
    const __nv_bfloat16* __restrict__ emb_bf16, // [2048]
    const float* __restrict__ norm_w_p1,        // [2048]
    half* __restrict__ out_f16                  // [2048]
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE;
    const int tid = threadIdx.x;
    const int d0 = tid * 8;
    float v[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = __bfloat162float(emb_bf16[d0 + i]);
        sq += v[i] * v[i];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[8];
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3]
                  + s_red[4] + s_red[5] + s_red[6] + s_red[7];
        s_red[0] = rsqrtf(tot / float(D) + ModelConfig::RMS_NORM_EPS);
    }
    __syncthreads();
    const float inv = s_red[0];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out_f16[d0 + i] = __float2half(v[i] * inv * norm_w_p1[d0 + i]);
    }
}

// Zero-copy GPU-token RMSNorm directly from mapped BF16 embed_tokens (no H2D copy, no CPU sync!)
__global__ __launch_bounds__(256)
void mtp_norm_embed_from_table_kernel(
    const __nv_bfloat16* __restrict__ d_embed_table, // [VOCAB_SIZE, 2048] mapped
    const int64_t* __restrict__ d_token_id_ptr,      // [1] GPU token ID
    const float* __restrict__ norm_w_p1,             // [2048]
    half* __restrict__ out_f16                       // [2048]
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE;
    int64_t tid_tok = *d_token_id_ptr;
    if (tid_tok < 0) tid_tok = 0;
    else if (tid_tok >= ModelConfig::VOCAB_SIZE) tid_tok = ModelConfig::VOCAB_SIZE - 1;
    const __nv_bfloat16* emb_bf16 = d_embed_table + static_cast<size_t>(tid_tok) * D;

    const int tid = threadIdx.x;
    const int d0 = tid * 8;
    float v[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = __bfloat162float(emb_bf16[d0 + i]);
        sq += v[i] * v[i];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[8];
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3]
                  + s_red[4] + s_red[5] + s_red[6] + s_red[7];
        s_red[0] = rsqrtf(tot / float(D) + ModelConfig::RMS_NORM_EPS);
    }
    __syncthreads();
    const float inv = s_red[0];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out_f16[d0 + i] = __float2half(v[i] * inv * norm_w_p1[d0 + i]);
    }
}

// Combine streams_i = fc_hidden_out[s, d] + fc_embed_out[d] -> [4, 2048] FP32
__global__ __launch_bounds__(256)
void mtp_combine_streams_kernel(
    const float* __restrict__ h_f32, // [4, 2048]
    const float* __restrict__ e_f32, // [2048]
    float* __restrict__ streams_out  // [4, 2048]
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 4 * D) return;
    const int d = idx & (D - 1);
    streams_out[idx] = h_f32[idx] + e_f32[d];
}

#if defined(__HIP_PLATFORM_AMD__)
using mtp_half2_t = _Float16 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ float mtp_fdot2_u32(uint32_t a_u32, uint32_t b_u32, float acc) {
    mtp_half2_t a = *reinterpret_cast<const mtp_half2_t*>(&a_u32);
    mtp_half2_t b = *reinterpret_cast<const mtp_half2_t*>(&b_u32);
    return __builtin_amdgcn_fdot2(a, b, acc, false);
}
#else
__device__ __forceinline__ float mtp_fdot2_u32(uint32_t a_u32, uint32_t b_u32, float acc) {
    half2 a = *reinterpret_cast<const half2*>(&a_u32);
    half2 b = *reinterpret_cast<const half2*>(&b_u32);
    float2 af = __half22float2(a);
    float2 bf = __half22float2(b);
    return fmaf(af.x, bf.x, fmaf(af.y, bf.y, acc));
}
#endif

// Fused custom FP16 GEMV + stream combine for MTP FC (eliminates 2 hipBLAS calls + combine kernel!):
//   streams_out[s, d] = dot(norm_h[s, :], fc_hidden_f16[d, :]) + dot(norm_e[:], fc_embedding_f16[d, :])
// 128 threads/CTA (4 warps), 1 warp per output row d, grid = D / 4 = 512 CTAs.
__global__ __launch_bounds__(128)
void mtp_fc_combine_f16_fdot2_kernel(
    const half* __restrict__ norm_h,         // [4, 2048] FP16
    const half* __restrict__ norm_e,         // [2048] FP16
    const half* __restrict__ fc_hidden_f16,  // [2048, 2048] row-major FP16
    const half* __restrict__ fc_embed_f16,   // [2048, 2048] row-major FP16
    float* __restrict__ streams_out          // [4, 2048] FP32
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE; // 2048
    constexpr int D_U4 = D / 8;                 // 256 uint4s per row
    __shared__ uint4 s_h[4][D_U4];              // 16 KB
    __shared__ uint4 s_e[D_U4];                 // 4 KB

    const int tid = threadIdx.x;                // 0..127
    const uint4* g_h = reinterpret_cast<const uint4*>(norm_h);
    const uint4* g_e = reinterpret_cast<const uint4*>(norm_e);

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        s_h[s][tid]       = g_h[s * D_U4 + tid];
        s_h[s][tid + 128] = g_h[s * D_U4 + tid + 128];
    }
    s_e[tid]       = g_e[tid];
    s_e[tid + 128] = g_e[tid + 128];
    __syncthreads();

    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31
    const int d = blockIdx.x * 4 + warp;
    if (d >= D) return;

    const uint4* wh_row = reinterpret_cast<const uint4*>(fc_hidden_f16 + static_cast<size_t>(d) * D);
    const uint4* we_row = reinterpret_cast<const uint4*>(fc_embed_f16  + static_cast<size_t>(d) * D);

    float ah0 = 0.0f, ah1 = 0.0f, ah2 = 0.0f, ah3 = 0.0f, ae = 0.0f;
    #pragma unroll
    for (int i = lane; i < D_U4; i += 32) {
        const uint4 wh = wh_row[i];
        const uint4 we = we_row[i];

        const uint4 x0 = s_h[0][i];
        ah0 = mtp_fdot2_u32(wh.x, x0.x, ah0);
        ah0 = mtp_fdot2_u32(wh.y, x0.y, ah0);
        ah0 = mtp_fdot2_u32(wh.z, x0.z, ah0);
        ah0 = mtp_fdot2_u32(wh.w, x0.w, ah0);

        const uint4 x1 = s_h[1][i];
        ah1 = mtp_fdot2_u32(wh.x, x1.x, ah1);
        ah1 = mtp_fdot2_u32(wh.y, x1.y, ah1);
        ah1 = mtp_fdot2_u32(wh.z, x1.z, ah1);
        ah1 = mtp_fdot2_u32(wh.w, x1.w, ah1);

        const uint4 x2 = s_h[2][i];
        ah2 = mtp_fdot2_u32(wh.x, x2.x, ah2);
        ah2 = mtp_fdot2_u32(wh.y, x2.y, ah2);
        ah2 = mtp_fdot2_u32(wh.z, x2.z, ah2);
        ah2 = mtp_fdot2_u32(wh.w, x2.w, ah2);

        const uint4 x3 = s_h[3][i];
        ah3 = mtp_fdot2_u32(wh.x, x3.x, ah3);
        ah3 = mtp_fdot2_u32(wh.y, x3.y, ah3);
        ah3 = mtp_fdot2_u32(wh.z, x3.z, ah3);
        ah3 = mtp_fdot2_u32(wh.w, x3.w, ah3);

        const uint4 xe = s_e[i];
        ae = mtp_fdot2_u32(we.x, xe.x, ae);
        ae = mtp_fdot2_u32(we.y, xe.y, ae);
        ae = mtp_fdot2_u32(we.z, xe.z, ae);
        ae = mtp_fdot2_u32(we.w, xe.w, ae);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ah0 += __shfl_down_sync(0xFFFFFFFFu, ah0, off);
        ah1 += __shfl_down_sync(0xFFFFFFFFu, ah1, off);
        ah2 += __shfl_down_sync(0xFFFFFFFFu, ah2, off);
        ah3 += __shfl_down_sync(0xFFFFFFFFu, ah3, off);
        ae  += __shfl_down_sync(0xFFFFFFFFu, ae,  off);
    }

    if (lane == 0) {
        streams_out[0 * D + d] = ah0 + ae;
        streams_out[1 * D + d] = ah1 + ae;
        streams_out[2 * D + d] = ah2 + ae;
        streams_out[3 * D + d] = ah3 + ae;
    }
}

} // namespace

// Allocate a compact 1-layer QSA KV cache for the temporary M2 MTP drafter (16,384 tokens = ~18 MiB)
void init_mtp_kv_cache(QsaPagedKvCache& mtp_kv, StaticGpuArena& arena, int max_tokens) {
    const int pages = (max_tokens + QsaPagedKvCache::PAGE_SIZE - 1) / QsaPagedKvCache::PAGE_SIZE;
    mtp_kv.num_pages = pages;
    mtp_kv.max_tokens = pages * QsaPagedKvCache::PAGE_SIZE;
    mtp_kv.seq_len = 0;

    // 1 single QSA layer (qsa_ord = 0)
    const size_t kv_elem  = static_cast<size_t>(mtp_kv.max_tokens) * 2 * 256;
    const size_t sc_elem  = static_cast<size_t>(mtp_kv.max_tokens) * 2 * 8;
    const size_t idx_elem = static_cast<size_t>(pages) * QsaPagedKvCache::BLOCKS_PAGE * 128;

    mtp_kv.k_int8         = arena.alloc_typed<int8_t>(kv_elem, "mtp_kv_k");
    mtp_kv.v_int8         = arena.alloc_typed<int8_t>(kv_elem, "mtp_kv_v");
    mtp_kv.k_scale        = arena.alloc_typed<half>(sc_elem, "mtp_kv_ks");
    mtp_kv.v_scale        = arena.alloc_typed<half>(sc_elem, "mtp_kv_vs");
    mtp_kv.idx_pool       = arena.alloc_typed<half>(idx_elem, "mtp_kv_idx");
    mtp_kv.idx_raw        = arena.alloc_typed<half>(4 * 128, "mtp_kv_raw");
    mtp_kv.idx_raw_saved  = arena.alloc_typed<half>(4 * 128, "mtp_kv_raw_sav");
    mtp_kv.idx_raw_replay = arena.alloc_typed<half>(8 * 128, "mtp_kv_raw_rep");
}

// Run 1 autoregressive MTP draft step:
//   Input: `d_in_streams` [4, 2048] FP32 + `token_id` (embedded via HugePage host table)
//   Output: `d_out_streams` [4, 2048] FP32 (for chaining next draft step) + `d_out_logits` [248320] FP32
void launch_mtp_single_step(
    const float* d_in_streams,
    int64_t token_id,
    int mtp_pos,
    const Qwen4ModelWeights& weights,
    const HostHugePageDma& host_dma,
    QsaPagedKvCache& mtp_kv,
    float* d_out_streams,
    float* d_out_logits,
    void* scratch,
    cublasHandle_t cublas,
    cudaStream_t stream
) {
    if (!weights.mtp.loaded) return;
    if (mtp_pos >= mtp_kv.max_tokens) return;

    ScratchBumpAllocator sb(scratch, 64ULL << 20);
    auto* d_emb_bf16  = sb.alloc_typed<__nv_bfloat16>(ModelConfig::HIDDEN_SIZE);
    auto* d_norm_h    = sb.alloc_typed<half>(ModelConfig::HC_FLAT_DIM);
    auto* d_norm_e    = sb.alloc_typed<half>(ModelConfig::HIDDEN_SIZE);
    auto* d_fc_h      = sb.alloc_typed<float>(ModelConfig::HC_FLAT_DIM);
    auto* d_fc_e      = sb.alloc_typed<float>(ModelConfig::HIDDEN_SIZE);
    auto* d_mixed     = sb.alloc_typed<half>(ModelConfig::HIDDEN_SIZE);
    auto* d_sub_y     = sb.alloc_typed<float>(ModelConfig::HIDDEN_SIZE);
    auto* d_post_a    = sb.alloc_typed<float>(ModelConfig::HC_MULT);
    auto* d_post_b    = sb.alloc_typed<float>(ModelConfig::HC_MULT);
    void* work        = sb.alloc(32ULL << 20);

    // 1. Copy 4 KB BF16 token embedding from 2MB HugePages host DRAM -> GPU
    const int64_t tid_clamped = std::max<int64_t>(0, std::min<int64_t>(token_id, ModelConfig::VOCAB_SIZE - 1));
    const __nv_bfloat16* h_emb = host_dma.embed_table_ptr() + static_cast<size_t>(tid_clamped) * ModelConfig::HIDDEN_SIZE;
    HF_CUDA_CHECK(cudaMemcpyAsync(d_emb_bf16, h_emb, ModelConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16),
                                  cudaMemcpyHostToDevice, stream));

    // 2. Qwen4ExpMTPInputLayer: fc_hidden(norm(streams)) + fc_embedding(norm(embed))
    mtp_norm_hidden_4streams_kernel<<<4, 256, 0, stream>>>(
        d_in_streams, weights.mtp.pre_fc_norm_hidden_p1, d_norm_h);
    mtp_norm_embed_kernel<<<1, 256, 0, stream>>>(
        d_emb_bf16, weights.mtp.pre_fc_norm_embed_p1, d_norm_e);

    if (weights.mtp.fc_hidden_f16 != nullptr) {
        mtp_fc_combine_f16_fdot2_kernel<<<ModelConfig::HIDDEN_SIZE / 4, 128, 0, stream>>>(
            d_norm_h, d_norm_e, weights.mtp.fc_hidden_f16, weights.mtp.fc_embedding_f16, d_out_streams);
    } else {
        launch_exl3_linear(d_norm_h, work, weights.mtp.fc_hidden,    d_fc_h, nullptr, 4, stream);
        launch_exl3_linear(d_norm_e, work, weights.mtp.fc_embedding, d_fc_e, nullptr, 1, stream);
        mtp_combine_streams_kernel<<<(ModelConfig::HC_FLAT_DIM + 255) / 256, 256, 0, stream>>>(
            d_fc_h, d_fc_e, d_out_streams);
    }

    // 3. Single Qwen4 QSA + MoE decoder block (`mtp.layers.0`)
    const auto& l0 = weights.mtp.layer0;
    launch_gated_residual_mix(
        d_out_streams, l0.attn_hc, nullptr, nullptr, d_mixed, d_post_a, work, cublas, 1, stream);
    launch_qsa_forward(
        d_mixed, l0.qsa, /*qsa_ord=*/0, mtp_kv, mtp_pos, d_sub_y, work, 1, stream);
    launch_gated_residual_mix(
        d_out_streams, l0.mlp_hc, d_sub_y, d_post_a, d_mixed, d_post_b, work, cublas, 1, stream);
    launch_moe_forward(d_mixed, l0.moe, d_sub_y, work, 1, stream);
    launch_gated_residual_apply(d_out_streams, d_sub_y, d_post_b, 1, stream);

    // 4. Collapse streams via mtp.final_mixer -> shared 6/8-bpw lm_head (248,320 vocab)
    launch_gated_residual_mix(
        d_out_streams, weights.mtp.final_mixer, nullptr, nullptr, d_mixed, nullptr, work, cublas, 1, stream);
    launch_exl3_linear(d_mixed, work, weights.lm_head, d_out_logits, nullptr, 1, stream);
    if (weights.lm_head_lora.loaded) {
        launch_lm_head_lora_add(d_mixed, weights.lm_head_lora, d_out_logits, work, 1, stream);
    }

    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_mtp_single_step_gpu_tok(
    const float* d_in_streams,
    const __nv_bfloat16* d_embed_mapped,
    const int64_t* d_token_id_ptr,
    int mtp_pos,
    const Qwen4ModelWeights& weights,
    QsaPagedKvCache& mtp_kv,
    float* d_out_streams,
    float* d_out_logits,
    void* scratch,
    cublasHandle_t cublas,
    cudaStream_t stream,
    const int32_t* d_mtp_pos_ptr,
    bool force_sparse_graph
) {
    if (!weights.mtp.loaded) return;
    if (d_mtp_pos_ptr == nullptr && mtp_pos >= mtp_kv.max_tokens) return;

    ScratchBumpAllocator sb(scratch, 64ULL << 20);
    auto* d_norm_h    = sb.alloc_typed<half>(ModelConfig::HC_FLAT_DIM);
    auto* d_norm_e    = sb.alloc_typed<half>(ModelConfig::HIDDEN_SIZE);
    auto* d_fc_h      = sb.alloc_typed<float>(ModelConfig::HC_FLAT_DIM);
    auto* d_fc_e      = sb.alloc_typed<float>(ModelConfig::HIDDEN_SIZE);
    auto* d_mixed     = sb.alloc_typed<half>(ModelConfig::HIDDEN_SIZE);
    auto* d_sub_y     = sb.alloc_typed<float>(ModelConfig::HIDDEN_SIZE);
    auto* d_post_a    = sb.alloc_typed<float>(ModelConfig::HC_MULT);
    auto* d_post_b    = sb.alloc_typed<float>(ModelConfig::HC_MULT);
    void* work        = sb.alloc(32ULL << 20);

    // 1. Qwen4ExpMTPInputLayer: zero-copy GPU embed lookup + norm + fused fdot2 FC combine
    mtp_norm_hidden_4streams_kernel<<<4, 256, 0, stream>>>(
        d_in_streams, weights.mtp.pre_fc_norm_hidden_p1, d_norm_h);
    mtp_norm_embed_from_table_kernel<<<1, 256, 0, stream>>>(
        d_embed_mapped, d_token_id_ptr, weights.mtp.pre_fc_norm_embed_p1, d_norm_e);

    if (weights.mtp.fc_hidden_f16 != nullptr) {
        mtp_fc_combine_f16_fdot2_kernel<<<ModelConfig::HIDDEN_SIZE / 4, 128, 0, stream>>>(
            d_norm_h, d_norm_e, weights.mtp.fc_hidden_f16, weights.mtp.fc_embedding_f16, d_out_streams);
    } else {
        launch_exl3_linear(d_norm_h, work, weights.mtp.fc_hidden,    d_fc_h, nullptr, 4, stream);
        launch_exl3_linear(d_norm_e, work, weights.mtp.fc_embedding, d_fc_e, nullptr, 1, stream);
        mtp_combine_streams_kernel<<<(ModelConfig::HC_FLAT_DIM + 255) / 256, 256, 0, stream>>>(
            d_fc_h, d_fc_e, d_out_streams);
    }

    // 2. Single Qwen4 QSA + MoE decoder block (`mtp.layers.0`)
    const auto& l0 = weights.mtp.layer0;
    launch_gated_residual_mix(
        d_out_streams, l0.attn_hc, nullptr, nullptr, d_mixed, d_post_a, work, cublas, 1, stream);
    launch_qsa_forward(
        d_mixed, l0.qsa, /*qsa_ord=*/0, mtp_kv, mtp_pos, d_sub_y, work, 1, stream,
        d_mtp_pos_ptr, force_sparse_graph);
    launch_gated_residual_mix(
        d_out_streams, l0.mlp_hc, d_sub_y, d_post_a, d_mixed, d_post_b, work, cublas, 1, stream);
    launch_moe_forward(d_mixed, l0.moe, d_sub_y, work, 1, stream);
    launch_gated_residual_apply(d_out_streams, d_sub_y, d_post_b, 1, stream);

    // 3. Collapse streams via mtp.final_mixer -> shared lm_head (248,320 vocab)
    launch_gated_residual_mix(
        d_out_streams, weights.mtp.final_mixer, nullptr, nullptr, d_mixed, nullptr, work, cublas, 1, stream);
    launch_exl3_linear(d_mixed, work, weights.lm_head, d_out_logits, nullptr, 1, stream);
    if (weights.lm_head_lora.loaded) {
        launch_lm_head_lora_add(d_mixed, weights.lm_head_lora, d_out_logits, work, 1, stream);
    }

    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================================
// Optional lm_head LoRA delta: logits_f32[m, v] += scale * (x_f16[m] @ A^T) @ B^T
//   lora_a_f16   : [rank, 2048] FP16
//   lora_b_t_f16 : [rank, 248320] FP16 (transposed at load time for 100% coalesced reads)
// ============================================================================
__global__ __launch_bounds__(256)
void lm_head_lora_a_kernel(
    const half* __restrict__ x_f16,      // [M, 2048]
    const half* __restrict__ lora_a_f16, // [rank, 2048]
    float* __restrict__ h_f32,           // [M, rank]
    int rank,
    float scale
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE; // 2048
    const int r = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x; // 0..255 (8 halves = 1 uint4 per thread)

    const uint4 xv = reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(m) * D)[tid];
    const uint4 av = reinterpret_cast<const uint4*>(lora_a_f16 + static_cast<size_t>(r) * D)[tid];
    float acc = 0.0f;
    acc = mtp_fdot2_u32(xv.x, av.x, acc);
    acc = mtp_fdot2_u32(xv.y, av.y, acc);
    acc = mtp_fdot2_u32(xv.z, av.z, acc);
    acc = mtp_fdot2_u32(xv.w, av.w, acc);

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    __shared__ float s_red[8];
    if ((tid & 31) == 0) s_red[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3]
                  + s_red[4] + s_red[5] + s_red[6] + s_red[7];
        h_f32[m * rank + r] = tot * scale;
    }
}

__global__ __launch_bounds__(256)
void lm_head_lora_b_add_kernel(
    const float* __restrict__ h_f32,       // [M, rank]
    const half* __restrict__ lora_b_t_f16, // [rank, 248320]
    float* __restrict__ logits_f32,        // [M, 248320]
    int M,
    int rank
) {
    constexpr int V = ModelConfig::VOCAB_SIZE;
    __shared__ float s_h[8 * 128];
    const int total_h = M * rank;
    for (int i = threadIdx.x; i < total_h; i += 256) {
        s_h[i] = h_f32[i];
    }
    __syncthreads();

    const int v = blockIdx.x * 256 + threadIdx.x;
    if (v >= V) return;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int r = 0; r < rank; ++r) {
        const float w = __half2float(lora_b_t_f16[static_cast<size_t>(r) * V + v]);
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < M) acc[m] = fmaf(w, s_h[m * rank + r], acc[m]);
        }
    }
    for (int m = 0; m < M; ++m) {
        logits_f32[static_cast<size_t>(m) * V + v] += acc[m];
    }
}

void launch_lm_head_lora_add(
    const half* x_f16,
    const LmHeadLoRA& lora,
    float* logits_f32,
    void* scratch,
    int M,
    cudaStream_t stream
) {
    if (!lora.loaded || M <= 0) return;
    auto* h_f32 = reinterpret_cast<float*>(scratch);
    for (int off = 0; off < M; off += 8) {
        const int mb = std::min(8, M - off);
        lm_head_lora_a_kernel<<<dim3(lora.rank, mb), 256, 0, stream>>>(
            x_f16 + static_cast<size_t>(off) * ModelConfig::HIDDEN_SIZE,
            lora.lora_a_f16, h_f32, lora.rank, lora.scale);
        lm_head_lora_b_add_kernel<<<(ModelConfig::VOCAB_SIZE + 255) / 256, 256, 0, stream>>>(
            h_f32, lora.lora_b_t_f16,
            logits_f32 + static_cast<size_t>(off) * ModelConfig::VOCAB_SIZE,
            mb, lora.rank);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

} // namespace hf
