#include "kernel_contract.cuh"
#include "arena_allocator.cuh"
#include "host_hugepage_dma.cuh"
#include "sampler_248k.cuh"
#include "w4_feature_receipt.hpp"
#include "exl3_sm86/mcg_codebook.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>

namespace hf {

namespace {


inline bool mtp_can_prerotate(const MTPWeights& mtp, int tokens) {
    // The fork's original linear dispatch switches to prefill WMMA at 32 rows,
    // while its prerotated launcher is decode-only. Never change that algorithm here.
    if (tokens <= 0 || tokens >= 32 / ModelConfig::HC_MULT) return false;
    const auto valid = [](const Exl3Linear& w) {
        return w.trellis && w.suh && w.svh &&
               w.in_features == ModelConfig::HIDDEN_SIZE &&
               w.out_features == ModelConfig::HIDDEN_SIZE &&
               (w.bits == 3 || w.bits == 4 || w.bits == 5 || w.bits == 6 || w.bits == 8);
    };
    return mtp.loaded && !mtp.fc_hidden_f16 && !mtp.fc_embedding_f16 &&
           valid(mtp.fc_hidden) && valid(mtp.fc_embedding);
}

inline bool mtp_fused_norm_wht_enabled(const MTPWeights& mtp, int tokens) {
#if defined(NEFON_HIP_WMMA_GFX1100)
    static const bool enabled = [] {
        const char* s = std::getenv("NEFON_HIP_MTP_FUSED_NORM_WHT");
        return s && std::atoi(s) != 0;
    }();
    return enabled && mtp_can_prerotate(mtp, tokens);
#else
    (void)mtp;
    (void)tokens;
    return false;
#endif
}

// Flat RMSNorm over all HC_FLAT_DIM = 8192 elements per token with pre_fc_norm_hidden (+1.0) -> [M, 8192] FP16.
// Qwen4ExpMTPInputLayer normalizes the flattened 4-stream stack with a single 8192-element RMS (not per-stream 2048).
template <bool FUSED_WHT>
__global__ __launch_bounds__(256)
void mtp_norm_hidden_flat_kernel(
    const float* __restrict__ streams_f32, // [M, 8192]
    const float* __restrict__ norm_w_p1,   // [8192]
    half* __restrict__ out_f16,            // [M, 8192]
    const half* __restrict__ out_suh       // [2048] FP16 or nullptr (fused suh*WHT128)
) {
    constexpr int HD = ModelConfig::HC_FLAT_DIM; // 8192
    constexpr int D  = ModelConfig::HIDDEN_SIZE; // 2048
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0..255 -> 32 elems/thread (4 float4s x 2)
    const float* row_in = streams_f32 + static_cast<size_t>(m) * HD;
    half* row_out       = out_f16     + static_cast<size_t>(m) * HD;

    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int d0 = (k * 256 + tid) * 8;
        float4 v0 = *reinterpret_cast<const float4*>(row_in + d0);
        float4 v1 = *reinterpret_cast<const float4*>(row_in + d0 + 4);
        sq += v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w
            + v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[8];
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3]
                  + s_red[4] + s_red[5] + s_red[6] + s_red[7];
        s_red[0] = rsqrtf(tot / float(HD) + ModelConfig::RMS_NORM_EPS);
    }
    __syncthreads();
    const float inv = s_red[0];

    if constexpr (!FUSED_WHT) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int d0 = (k * 256 + tid) * 8;
            float4 v0 = *reinterpret_cast<const float4*>(row_in + d0);
            float4 v1 = *reinterpret_cast<const float4*>(row_in + d0 + 4);
            float4 w0 = *reinterpret_cast<const float4*>(norm_w_p1 + d0);
            float4 w1 = *reinterpret_cast<const float4*>(norm_w_p1 + d0 + 4);
            half2 h0 = __floats2half2_rn(v0.x * inv * w0.x, v0.y * inv * w0.y);
            half2 h1 = __floats2half2_rn(v0.z * inv * w0.z, v0.w * inv * w0.w);
            half2 h2 = __floats2half2_rn(v1.x * inv * w1.x, v1.y * inv * w1.y);
            half2 h3 = __floats2half2_rn(v1.z * inv * w1.z, v1.w * inv * w1.w);
            uint4 ov;
            ov.x = *reinterpret_cast<const uint32_t*>(&h0);
            ov.y = *reinterpret_cast<const uint32_t*>(&h1);
            ov.z = *reinterpret_cast<const uint32_t*>(&h2);
            ov.w = *reinterpret_cast<const uint32_t*>(&h3);
            *reinterpret_cast<uint4*>(row_out + d0) = ov;
        }
        return;
    }

    // Fused suh * WHT-128: same bit-exact path as norm half -> __hmul2(suh) -> wht128_warp_f32.
    const int warp = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll
    for (int pass = 0; pass < 8; ++pass) {
        const int b   = warp + pass * 8; // 0..63 = 4 rows x 16 blocks of 128
        const int k   = b >> 4;          // 0..3
        const int kb  = b & 15;          // 0..15
        const int col = (kb << 7) + (lane << 2);
        const int d0  = k * D + col;
        float4 a = *reinterpret_cast<const float4*>(row_in + d0);
        float4 w = *reinterpret_cast<const float4*>(norm_w_p1 + d0);
        half2 y01 = __floats2half2_rn(a.x * inv * w.x, a.y * inv * w.y);
        half2 y23 = __floats2half2_rn(a.z * inv * w.z, a.w * inv * w.w);
        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(out_suh + col));
        const half2 p01 = __hmul2(y01, *reinterpret_cast<const half2*>(&sv.x));
        const half2 p23 = __hmul2(y23, *reinterpret_cast<const half2*>(&sv.y));
        float v0 = __low2float(p01), v1 = __high2float(p01);
        float v2 = __low2float(p23), v3 = __high2float(p23);
        wht128_warp_f32(v0, v1, v2, v3, lane);
        uint2 ov;
        half2 o0 = __floats2half2_rn(v0, v1);
        half2 o1 = __floats2half2_rn(v2, v3);
        ov.x = *reinterpret_cast<const uint32_t*>(&o0);
        ov.y = *reinterpret_cast<const uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(row_out + d0) = ov;
    }
}

// RMSNorm [M, 2048] BF16 embedding with pre_fc_norm_embed (+1.0) -> [M, 2048] FP16
template <bool FUSED_WHT>
__global__ __launch_bounds__(256)
void mtp_norm_embed_kernel(
    const __nv_bfloat16* __restrict__ emb_bf16, // [M, 2048]
    const float* __restrict__ norm_w_p1,        // [2048]
    half* __restrict__ out_f16,                 // [M, 2048]
    const half* __restrict__ out_suh            // [2048] FP16 or nullptr (fused suh*WHT128)
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE;
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = tid * 8;
    const __nv_bfloat16* row_in = emb_bf16 + static_cast<size_t>(m) * D;
    half* row_out               = out_f16  + static_cast<size_t>(m) * D;
    float v[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = __bfloat162float(row_in[d0 + i]);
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
    if constexpr (!FUSED_WHT) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            row_out[d0 + i] = __float2half(v[i] * inv * norm_w_p1[d0 + i]);
        }
        return;
    }
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int kb = warp + pass * 8; // 0..15
        const int col = (kb << 7) + (lane << 2);
        const __nv_bfloat16* p = row_in + col;
        float4 a = make_float4(__bfloat162float(p[0]), __bfloat162float(p[1]),
                               __bfloat162float(p[2]), __bfloat162float(p[3]));
        float4 w = *reinterpret_cast<const float4*>(norm_w_p1 + col);
        half2 y01 = __floats2half2_rn(a.x * inv * w.x, a.y * inv * w.y);
        half2 y23 = __floats2half2_rn(a.z * inv * w.z, a.w * inv * w.w);
        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(out_suh + col));
        const half2 p01 = __hmul2(y01, *reinterpret_cast<const half2*>(&sv.x));
        const half2 p23 = __hmul2(y23, *reinterpret_cast<const half2*>(&sv.y));
        float v0 = __low2float(p01), v1 = __high2float(p01);
        float v2 = __low2float(p23), v3 = __high2float(p23);
        wht128_warp_f32(v0, v1, v2, v3, lane);
        uint2 ov;
        half2 o0 = __floats2half2_rn(v0, v1);
        half2 o1 = __floats2half2_rn(v2, v3);
        ov.x = *reinterpret_cast<const uint32_t*>(&o0);
        ov.y = *reinterpret_cast<const uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(row_out + col) = ov;
    }
}

void launch_mtp_input_norms(
    const float* streams, const __nv_bfloat16* embeddings, const MTPWeights& mtp,
    half* hidden, half* embed, int tokens, bool prerotated, cudaStream_t stream) {
    if (prerotated) {
        mtp_norm_hidden_flat_kernel<true><<<tokens, 256, 0, stream>>>(
            streams, mtp.pre_fc_norm_hidden_p1, hidden, mtp.fc_hidden.suh);
        mtp_norm_embed_kernel<true><<<tokens, 256, 0, stream>>>(
            embeddings, mtp.pre_fc_norm_embed_p1, embed, mtp.fc_embedding.suh);
    } else {
        mtp_norm_hidden_flat_kernel<false><<<tokens, 256, 0, stream>>>(
            streams, mtp.pre_fc_norm_hidden_p1, hidden, nullptr);
        mtp_norm_embed_kernel<false><<<tokens, 256, 0, stream>>>(
            embeddings, mtp.pre_fc_norm_embed_p1, embed, nullptr);
    }
}

// Combine streams[m, s, d] = fc_hidden_out[m, s, d] + fc_embed_out[m, d] -> [M, 4, 2048] FP32
__global__ __launch_bounds__(256)
void mtp_combine_streams_kernel(
    const float* __restrict__ h_f32, // [M, 4, 2048]
    const float* __restrict__ e_f32, // [M, 2048]
    float* __restrict__ streams_out, // [M, 4, 2048]
    int M
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE;
    constexpr int HD = ModelConfig::HC_FLAT_DIM;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(M) * HD) return;
    const size_t m = idx / HD;
    const size_t d = idx & (D - 1);
    streams_out[idx] = h_f32[idx] + e_f32[m * D + d];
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
    #pragma unroll 2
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


void launch_mtp_input_projections(const MTPWeights& mtp, const half* hidden, const half* embedding,
                                  float* out_hidden, float* out_embedding, void* scratch,
                                  int tokens, bool prerotated, cublasHandle_t cublas, cudaStream_t stream) {
    if (mtp.fc_hidden_f16) {
        constexpr int D = ModelConfig::HIDDEN_SIZE;
        const float alpha = 1.0f, beta = 0.0f;
        if (cublasSetStream(cublas, stream) != CUBLAS_STATUS_SUCCESS ||
            cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, D, tokens * ModelConfig::HC_MULT, D,
                         &alpha, mtp.fc_hidden_f16, CUDA_R_16F, D, hidden, CUDA_R_16F, D,
                         &beta, out_hidden, CUDA_R_32F, D, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS ||
            cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, D, tokens, D,
                         &alpha, mtp.fc_embedding_f16, CUDA_R_16F, D, embedding, CUDA_R_16F, D,
                         &beta, out_embedding, CUDA_R_32F, D, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("MTP native input projection failed");
    } else if (prerotated) {
        launch_exl3_linear_prerotated(hidden, scratch, mtp.fc_hidden, out_hidden, nullptr,
                                     tokens * ModelConfig::HC_MULT, stream);
        launch_exl3_linear_prerotated(embedding, scratch, mtp.fc_embedding, out_embedding,
                                     nullptr, tokens, stream);
    } else {
        launch_exl3_linear(hidden, scratch, mtp.fc_hidden, out_hidden, nullptr, tokens * ModelConfig::HC_MULT, stream);
        launch_exl3_linear(embedding, scratch, mtp.fc_embedding, out_embedding, nullptr, tokens, stream);
    }
}

} // namespace

// Allocate a compact 1-layer QSA KV cache for the temporary M2 MTP drafter (16,384 tokens = ~18 MiB)
void init_mtp_kv_cache(QsaPagedKvCache& mtp_kv, StaticGpuArena& arena, int max_tokens) {
    mtp_kv.is_mtp_layer = true;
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
    mtp_kv.idx_raw_replay = arena.alloc_typed<half>(DualSlotRecurrentState::MAX_VERIFY_TOK * 128, "mtp_kv_raw_rep");
}

void bind_mtp_kv_pool(QsaPagedKvCache& kv,void* base,size_t bytes,size_t pages,
                      int logical,kvarn::KVarNMode mode,mtp_link::Layout layout,float* shared_rotor) {
    const auto fmt=kv_link_format(mode);
    if(!base || !pages || logical<1 || static_cast<size_t>(logical)>pages*mtp_link::page_tokens ||
       bytes!=mtp_link::mtp_bytes(fmt,pages,layout) ||
       (layout.mtp_private_rotor ? shared_rotor!=nullptr : !shared_rotor || !mtp_link::packed(fmt)))
        throw std::runtime_error("invalid bound one-layer MTP KV pool");
    kv=QsaPagedKvCache{};
    kv.is_mtp_layer=true;
    kv.kvarn_mode=mode;
    kv.logical_tokens=logical;
    kv.num_pages=static_cast<int>(pages);
    kv.max_tokens=kv.num_pages*QsaPagedKvCache::PAGE_SIZE;
    auto* p=static_cast<uint8_t*>(base);
    auto slice=[&](size_t n) {auto* x=p;p+=n;return x;};
    if (mtp_link::packed(fmt)) {
        kv.kvarn_num_tiles=kv.num_pages*2;
        kv.kvarn_tile_bytes=static_cast<int>(mtp_link::tile_bytes(fmt));
        kv.kvarn_tiles=slice(static_cast<size_t>(kv.kvarn_num_tiles)*2*kv.kvarn_tile_bytes);
        kv.k_kvarn_sink=reinterpret_cast<half*>(slice(mtp_link::rotated_sink/2));
        kv.v_kvarn_sink=reinterpret_cast<half*>(slice(mtp_link::rotated_sink/2));
        kv.k_kvarn_tail=reinterpret_cast<half*>(slice(mtp_link::rotated_tail/2));
        kv.v_kvarn_tail=reinterpret_cast<half*>(slice(mtp_link::rotated_tail/2));
        kv.kvarn_rot_scratch=layout.mtp_private_rotor ? reinterpret_cast<float*>(slice(mtp_link::rotor)) : shared_rotor;
    } else {
        const size_t rows=static_cast<size_t>(kv.max_tokens);
        kv.k_int8=reinterpret_cast<int8_t*>(slice(rows*512));
        kv.v_int8=reinterpret_cast<int8_t*>(slice(rows*512));
        kv.k_scale=reinterpret_cast<half*>(slice(rows*16*sizeof(half)));
        kv.v_scale=reinterpret_cast<half*>(slice(rows*16*sizeof(half)));
    }
    kv.idx_pool=reinterpret_cast<half*>(slice(pages*64*mtp_link::idx_row_bytes));
    kv.idx_raw=reinterpret_cast<half*>(slice(4*mtp_link::idx_row_bytes));
    kv.idx_raw_saved=reinterpret_cast<half*>(slice(4*mtp_link::idx_row_bytes));
    kv.idx_raw_replay=reinterpret_cast<half*>(slice(DualSlotRecurrentState::MAX_VERIFY_TOK*mtp_link::idx_row_bytes));
    if(p!=static_cast<uint8_t*>(base)+bytes) throw std::runtime_error("MTP KV pool layout size mismatch");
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
    cudaStream_t stream,
    const int32_t* active_blocks,
    const int32_t* num_active_blocks,
    int grid_blocks
) {
    if (!weights.mtp.loaded) return;
    if (mtp_pos >= mtp_kv.token_limit()) return;

    const bool checked=ScopedScratchRange::checked();
    ScratchBumpAllocator sb(scratch,checked?w5_trim::mtp_diag_single_parent:(64ULL<<20));
    auto* d_emb_bf16  = sb.alloc_typed<__nv_bfloat16>(ModelConfig::HIDDEN_SIZE);
    auto* d_norm_h    = sb.alloc_typed<half>(ModelConfig::HC_FLAT_DIM);
    auto* d_norm_e    = sb.alloc_typed<half>(ModelConfig::HIDDEN_SIZE);
    auto* d_fc_h      = sb.alloc_typed<float>(ModelConfig::HC_FLAT_DIM);
    auto* d_fc_e      = sb.alloc_typed<float>(ModelConfig::HIDDEN_SIZE);
    auto* d_mixed     = sb.alloc_typed<half>(ModelConfig::HIDDEN_SIZE);
    auto* d_sub_y     = sb.alloc_typed<float>(ModelConfig::HIDDEN_SIZE);
    auto* d_post_a    = sb.alloc_typed<float>(ModelConfig::HC_MULT);
    auto* d_post_b    = sb.alloc_typed<float>(ModelConfig::HC_MULT);
    // Work is terminal. Packed QSA holds a 64 MiB linear slice plus live projections/index.
    const size_t work_bytes=checked?w5_trim::mtp_diag_single_work:(32ULL<<20);
    void* work=sb.alloc(work_bytes);
    auto child_bounds=ScopedScratchRange::covered_child(work,work_bytes);

    // 1. Copy 4 KB BF16 token embedding from 2MB HugePages host DRAM -> GPU
    const int64_t tid_clamped = std::max<int64_t>(0, std::min<int64_t>(token_id, ModelConfig::VOCAB_SIZE - 1));
    const __nv_bfloat16* h_emb = host_dma.embed_table_ptr() + static_cast<size_t>(tid_clamped) * ModelConfig::HIDDEN_SIZE;
    HF_CUDA_CHECK(cudaMemcpyAsync(d_emb_bf16, h_emb, ModelConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16),
                                  cudaMemcpyHostToDevice, stream));

    // 2. Qwen4ExpMTPInputLayer: fc_hidden(rmsnorm_flat(streams)) + fc_embedding(rmsnorm(embed))
    const bool fused_nw = mtp_fused_norm_wht_enabled(weights.mtp, 1);
    launch_mtp_input_norms(d_in_streams, d_emb_bf16, weights.mtp,
                           d_norm_h, d_norm_e, 1, fused_nw, stream);

    if (weights.mtp.fc_hidden_f16) {
        mtp_fc_combine_f16_fdot2_kernel<<<ModelConfig::HIDDEN_SIZE / 4, 128, 0, stream>>>(
            d_norm_h, d_norm_e, weights.mtp.fc_hidden_f16, weights.mtp.fc_embedding_f16, d_out_streams);
    } else {
        launch_mtp_input_projections(weights.mtp, d_norm_h, d_norm_e, d_fc_h, d_fc_e, work, 1, fused_nw, cublas, stream);
        mtp_combine_streams_kernel<<<(ModelConfig::HC_FLAT_DIM + 255) / 256, 256, 0, stream>>>(
            d_fc_h, d_fc_e, d_out_streams, 1);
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

    // 4. Collapse streams via mtp.final_mixer -> shared 6/8-bpw lm_head (248,320 vocab or EXL3-blocks128 shortlist)
    launch_gated_residual_mix(
        d_out_streams, weights.mtp.final_mixer, nullptr, nullptr, d_mixed, nullptr, work, cublas, 1, stream);
    if (active_blocks != nullptr && grid_blocks > 0) {
        launch_exl3_linear_blocks128(
            d_mixed, work, weights.lm_head, d_out_logits, 1,
            active_blocks, num_active_blocks, grid_blocks, stream);
    } else {
        launch_exl3_linear(d_mixed, work, weights.lm_head, d_out_logits, nullptr, 1, stream);
    }

    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ __launch_bounds__(256)
void mtp_gather_embed_gpu_tok_kernel(
    const __nv_bfloat16* __restrict__ d_embed_mapped,
    const int64_t* __restrict__ d_token_id_ptr,
    __nv_bfloat16* __restrict__ d_emb_out
) {
    int64_t tid = *d_token_id_ptr;
    if (tid < 0 || tid >= ModelConfig::VOCAB_SIZE) tid = 0;
    const __nv_bfloat16* src = d_embed_mapped + static_cast<size_t>(tid) * ModelConfig::HIDDEN_SIZE;
    const int i = threadIdx.x;
    for (int c = i; c < ModelConfig::HIDDEN_SIZE / 4; c += 256) {
        reinterpret_cast<uint2*>(d_emb_out)[c] = reinterpret_cast<const uint2*>(src)[c];
    }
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
    bool force_sparse_graph,
    const int32_t* active_blocks,
    const int32_t* num_active_blocks,
    int grid_blocks
) {
    if (!weights.mtp.loaded) return;
    if (d_mtp_pos_ptr == nullptr && mtp_pos >= mtp_kv.token_limit()) return;

    const bool checked=ScopedScratchRange::checked();
    ScratchBumpAllocator sb(scratch,checked?w5_trim::mtp_diag_single_parent:(64ULL<<20));
    auto* d_emb_bf16  = sb.alloc_typed<__nv_bfloat16>(ModelConfig::HIDDEN_SIZE);
    auto* d_norm_h    = sb.alloc_typed<half>(ModelConfig::HC_FLAT_DIM);
    auto* d_norm_e    = sb.alloc_typed<half>(ModelConfig::HIDDEN_SIZE);
    auto* d_fc_h      = sb.alloc_typed<float>(ModelConfig::HC_FLAT_DIM);
    auto* d_fc_e      = sb.alloc_typed<float>(ModelConfig::HIDDEN_SIZE);
    auto* d_mixed     = sb.alloc_typed<half>(ModelConfig::HIDDEN_SIZE);
    auto* d_sub_y     = sb.alloc_typed<float>(ModelConfig::HIDDEN_SIZE);
    auto* d_post_a    = sb.alloc_typed<float>(ModelConfig::HC_MULT);
    auto* d_post_b    = sb.alloc_typed<float>(ModelConfig::HC_MULT);
    // Work is terminal. Packed QSA holds a 64 MiB linear slice plus live projections/index.
    const size_t work_bytes=checked?w5_trim::mtp_diag_single_work:(32ULL<<20);
    void* work=sb.alloc(work_bytes);
    auto child_bounds=ScopedScratchRange::covered_child(work,work_bytes);

    mtp_gather_embed_gpu_tok_kernel<<<1, 256, 0, stream>>>(d_embed_mapped, d_token_id_ptr, d_emb_bf16);
    const bool fused_nw = mtp_fused_norm_wht_enabled(weights.mtp, 1);
    launch_mtp_input_norms(d_in_streams, d_emb_bf16, weights.mtp,
                           d_norm_h, d_norm_e, 1, fused_nw, stream);

    if (weights.mtp.fc_hidden_f16) {
        mtp_fc_combine_f16_fdot2_kernel<<<ModelConfig::HIDDEN_SIZE / 4, 128, 0, stream>>>(
            d_norm_h, d_norm_e, weights.mtp.fc_hidden_f16, weights.mtp.fc_embedding_f16, d_out_streams);
    } else {
        launch_mtp_input_projections(weights.mtp, d_norm_h, d_norm_e, d_fc_h, d_fc_e, work, 1, fused_nw, cublas, stream);
        mtp_combine_streams_kernel<<<(ModelConfig::HC_FLAT_DIM + 255) / 256, 256, 0, stream>>>(
            d_fc_h, d_fc_e, d_out_streams, 1);
    }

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

    launch_gated_residual_mix(
        d_out_streams, weights.mtp.final_mixer, nullptr, nullptr, d_mixed, nullptr, work, cublas, 1, stream);
    if (active_blocks != nullptr && grid_blocks > 0) {
        launch_exl3_linear_blocks128(
            d_mixed, work, weights.lm_head, d_out_logits, 1,
            active_blocks, num_active_blocks, grid_blocks, stream);
    } else {
        launch_exl3_linear(d_mixed, work, weights.lm_head, d_out_logits, nullptr, 1, stream);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ __launch_bounds__(256)
void mtp_argmax_blocks128_margin_kernel(
    const float* __restrict__ logits,
    const int32_t* __restrict__ active_blocks,
    int num_blocks_arg,
    const int32_t* __restrict__ d_num_blocks,
    int64_t* __restrict__ argmax_out,
    float* __restrict__ margin_out
) {
    const int tid = threadIdx.x;
    const int num_blocks = d_num_blocks ? *d_num_blocks : num_blocks_arg;
    float best1 = -1e30f, best2 = -1e30f;
    int32_t idx1 = 0;
    const int total = num_blocks * 128;
    for (int i = tid; i < total; i += 256) {
        const int blk = active_blocks[i >> 7];
        const int tok = (blk << 7) + (i & 127);
        if (tok < ModelConfig::VOCAB_SIZE) {
            const float v = logits[tok];
            if (v > best1) {
                best2 = best1;
                best1 = v;
                idx1 = tok;
            } else if (v > best2) {
                best2 = v;
            }
        }
    }
    __shared__ float s_b1[256], s_b2[256];
    __shared__ int32_t s_i1[256];
    s_b1[tid] = best1;
    s_b2[tid] = best2;
    s_i1[tid] = idx1;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            float a1 = s_b1[tid], a2 = s_b2[tid];
            int32_t ai = s_i1[tid];
            float b1 = s_b1[tid + off], b2 = s_b2[tid + off];
            int32_t bi = s_i1[tid + off];
            if (b1 > a1) {
                s_b2[tid] = fmaxf(a1, b2);
                s_b1[tid] = b1;
                s_i1[tid] = bi;
            } else {
                s_b2[tid] = fmaxf(a2, b1);
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        *argmax_out = static_cast<int64_t>(s_i1[0]);
        if (margin_out) *margin_out = s_b1[0] - s_b2[0];
    }
}

void launch_mtp_argmax_blocks128_margin(
    const float* d_logits,
    const int32_t* active_blocks,
    int num_blocks,
    int64_t* d_argmax_out,
    float* d_margin_out,
    cudaStream_t stream,
    const int32_t* d_num_blocks
) {
    mtp_argmax_blocks128_margin_kernel<<<1, 256, 0, stream>>>(
        d_logits, active_blocks, num_blocks, d_num_blocks, d_argmax_out, d_margin_out);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Prefill / refresh MTP QSA KV cache for M positions [mtp_pos .. mtp_pos + M - 1]
// using exact backbone streams `d_in_streams[M, 8192]` and next-token IDs `tokens_next[M]`.
// Only runs up through mtp.layers.0.self_attn (skips MoE + final_mixer + lm_head).
void launch_mtp_prefill_chunk(
    const float* d_in_streams,
    const int64_t* tokens_next,
    int M,
    int mtp_pos,
    const Qwen4ModelWeights& weights,
    const HostHugePageDma& host_dma,
    QsaPagedKvCache& mtp_kv,
    void* scratch,
    cublasHandle_t cublas,
    cudaStream_t stream,
    MtpCacheWork cache_work
) {
    if (!weights.mtp.loaded || M <= 0) return;
    if (mtp_pos >= mtp_kv.token_limit()) return;
    M = std::min(M, mtp_kv.token_limit() - mtp_pos);

    constexpr int MAX_SUB = 128;
    std::vector<__nv_bfloat16> h_emb_buf(static_cast<size_t>(std::min(M, MAX_SUB)) * ModelConfig::HIDDEN_SIZE);

    int off = 0;
    while (off < M) {
        const int sub = std::min(M - off, MAX_SUB);
        ScratchBumpAllocator sb(scratch, 256ULL << 20);
        auto* d_emb_bf16 = sb.alloc_typed<__nv_bfloat16>(static_cast<size_t>(sub) * ModelConfig::HIDDEN_SIZE);
        auto* d_norm_h   = sb.alloc_typed<half>(static_cast<size_t>(sub) * ModelConfig::HC_FLAT_DIM);
        auto* d_norm_e   = sb.alloc_typed<half>(static_cast<size_t>(sub) * ModelConfig::HIDDEN_SIZE);
        auto* d_fc_h     = sb.alloc_typed<float>(static_cast<size_t>(sub) * ModelConfig::HC_FLAT_DIM);
        auto* d_fc_e     = sb.alloc_typed<float>(static_cast<size_t>(sub) * ModelConfig::HIDDEN_SIZE);
        auto* d_streams  = sb.alloc_typed<float>(static_cast<size_t>(sub) * ModelConfig::HC_FLAT_DIM);
        auto* d_mixed    = sb.alloc_typed<half>(static_cast<size_t>(sub) * ModelConfig::HIDDEN_SIZE);
        auto* d_sub_y    = sb.alloc_typed<float>(static_cast<size_t>(sub) * ModelConfig::HIDDEN_SIZE);
        auto* d_post_a   = sb.alloc_typed<float>(static_cast<size_t>(sub) * ModelConfig::HC_MULT);
        constexpr size_t work_bytes=160ULL<<20;
        void* work=sb.alloc(work_bytes);
        auto child_bounds=ScopedScratchRange::covered_child(work,work_bytes);

        const __nv_bfloat16* emb_table = host_dma.embed_table_ptr();
        for (int i = 0; i < sub; ++i) {
            const int64_t tid = std::max<int64_t>(0, std::min<int64_t>(tokens_next[off + i], ModelConfig::VOCAB_SIZE - 1));
            std::memcpy(h_emb_buf.data() + static_cast<size_t>(i) * ModelConfig::HIDDEN_SIZE,
                        emb_table + static_cast<size_t>(tid) * ModelConfig::HIDDEN_SIZE,
                        ModelConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16));
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(d_emb_bf16, h_emb_buf.data(),
                                      static_cast<size_t>(sub) * ModelConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16),
                                      cudaMemcpyHostToDevice, stream));

        const float* cur_in = d_in_streams + static_cast<size_t>(off) * ModelConfig::HC_FLAT_DIM;
        const bool fused_nw = mtp_fused_norm_wht_enabled(weights.mtp, sub);
        launch_mtp_input_norms(cur_in, d_emb_bf16, weights.mtp,
                               d_norm_h, d_norm_e, sub, fused_nw, stream);

        launch_mtp_input_projections(weights.mtp, d_norm_h, d_norm_e, d_fc_h, d_fc_e, work, sub, fused_nw, cublas, stream);
        const size_t total_hd = static_cast<size_t>(sub) * ModelConfig::HC_FLAT_DIM;
        mtp_combine_streams_kernel<<<(total_hd + 255) / 256, 256, 0, stream>>>(
            d_fc_h, d_fc_e, d_streams, sub);

        const auto& l0 = weights.mtp.layer0;
        launch_gated_residual_mix(
            d_streams, l0.attn_hc, nullptr, nullptr, d_mixed, d_post_a, work, cublas, sub, stream);
        const bool seed_only = w4_mtp::omit_attention(cache_work, sub);
        launch_qsa_forward(
            d_mixed, l0.qsa, /*qsa_ord=*/0, mtp_kv, mtp_pos + off, seed_only ? nullptr : d_sub_y, work, sub, stream,
            /*d_past_len=*/nullptr, /*force_sparse_graph=*/false, cublas);
        if (seed_only && cache_work == MtpCacheWork::PromptSeed) {
            w4_feature_receipt::add(w4_feature_receipt::PromptSeedRows,sub);
            [[maybe_unused]] static const int announced = std::fprintf(stderr, "[W4 MTP opt] prompt-seed K/V/index-only\n");
        } else if (seed_only) {
            w4_feature_receipt::add(w4_feature_receipt::AcceptedRefreshRows,sub);
            [[maybe_unused]] static const int announced = std::fprintf(stderr, "[W4 MTP opt] accepted-refresh K/V/index-only\n");
        }

        // Sync before reusing h_emb_buf on next sub-chunk
        if (off + sub < M) {
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        off += sub;
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Test-only wrappers for the MTP input path and metadata selection.
bool test_mtp_can_prerotate(const MTPWeights& mtp, int tokens) {
    return mtp_can_prerotate(mtp, tokens);
}

void test_launch_mtp_norm_hidden_flat(
    const float* streams_f32,
    const float* norm_w_p1,
    const half* out_suh,
    half* out_f16,
    int M,
    cudaStream_t stream
) {
    if (out_suh) {
        mtp_norm_hidden_flat_kernel<true><<<M, 256, 0, stream>>>(streams_f32, norm_w_p1, out_f16, out_suh);
    } else {
        mtp_norm_hidden_flat_kernel<false><<<M, 256, 0, stream>>>(streams_f32, norm_w_p1, out_f16, nullptr);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void test_launch_mtp_norm_embed(
    const __nv_bfloat16* emb_bf16,
    const float* norm_w_p1,
    const half* out_suh,
    half* out_f16,
    int M,
    cudaStream_t stream
) {
    if (out_suh) {
        mtp_norm_embed_kernel<true><<<M, 256, 0, stream>>>(emb_bf16, norm_w_p1, out_f16, out_suh);
    } else {
        mtp_norm_embed_kernel<false><<<M, 256, 0, stream>>>(emb_bf16, norm_w_p1, out_f16, nullptr);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

} // namespace hf
