#include "engine.hpp"

#include <algorithm>
#include <cmath>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace hf {

namespace {

// Ultra-fast 2-stage parallel GPU argmax over VOCAB_SIZE = 248,320 FP32 logits (~4 us vs 34 us!)
__global__ __launch_bounds__(256)
void argmax_vocab_stage1_kernel(
    const float* __restrict__ logits,
    float* __restrict__ blk_vals,
    int32_t* __restrict__ blk_ids,
    int V
) {
    const int tid = threadIdx.x;
    const int stride = gridDim.x * 256;
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = blockIdx.x * 256 + tid; i < V; i += stride) {
        float v = logits[i];
        if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        int   oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float s_v[8];
    __shared__ int   s_i[8];
    if ((tid & 31) == 0) { s_v[tid >> 5] = best_v; s_i[tid >> 5] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float gv = s_v[0]; int gi = s_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_v[w] > gv || (s_v[w] == gv && s_i[w] < gi)) { gv = s_v[w]; gi = s_i[w]; }
        }
        blk_vals[blockIdx.x] = gv;
        blk_ids[blockIdx.x]  = gi;
    }
}

__global__ __launch_bounds__(128)
void argmax_vocab_stage2_kernel(
    const float* __restrict__ blk_vals,
    const int32_t* __restrict__ blk_ids,
    int64_t* __restrict__ out_id,
    int num_blks
) {
    const int tid = threadIdx.x;
    float bv = (tid < num_blks) ? blk_vals[tid] : -1e30f;
    int   bi = (tid < num_blks) ? blk_ids[tid]  : 0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        int   oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float s_v[4];
    __shared__ int   s_i[4];
    if ((tid & 31) == 0) { s_v[tid >> 5] = bv; s_i[tid >> 5] = bi; }
    __syncthreads();
    if (tid == 0) {
        float gv = s_v[0]; int gi = s_i[0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (s_v[w] > gv || (s_v[w] == gv && s_i[w] < gi)) { gv = s_v[w]; gi = s_i[w]; }
        }
        *out_id = static_cast<int64_t>(gi);
    }
}

static void launch_fast_argmax_vocab(
    const float* logits, void* scratch, int64_t* out_id, int V, cudaStream_t stream
) {
    constexpr int NB = 128;
    float*   bvals = static_cast<float*>(scratch);
    int32_t* bids  = reinterpret_cast<int32_t*>(bvals + NB);
    argmax_vocab_stage1_kernel<<<NB, 256, 0, stream>>>(logits, bvals, bids, V);
    argmax_vocab_stage2_kernel<<<1, 128, 0, stream>>>(bvals, bids, out_id, NB);
}

// Offline PHOTON v3 trace helpers (mean collapse H^(2) -> h_bar, Stream-RMS-Preserving C=8 pool, pack 1152, f32->f16)
__global__ __launch_bounds__(256)
void trace_collapse_and_meanpool_c8_kernel(
    const float* __restrict__ streams_in, // [N, 4, 2048]
    half* __restrict__ h_bar_out,         // [N, 2048]
    float* __restrict__ coarse_out,       // [N/8, 4, 2048]
    int N
) {
    constexpr int D = 2048;
    const int m   = blockIdx.x; // 0..N/8-1
    const int tid = threadIdx.x;
    const int d0  = tid * 8;
    for (int r = 0; r < 8; ++r) {
        int t = m * 8 + r;
        const float* base = streams_in + static_cast<size_t>(t) * 4 * D + d0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float avg = 0.25f * (base[0*D + i] + base[1*D + i] + base[2*D + i] + base[3*D + i]);
            h_bar_out[static_cast<size_t>(t) * D + d0 + i] = __float2half(avg);
        }
    }
    __shared__ float s_tsq[8], s_msq[8];
    for (int s = 0; s < 4; ++s) {
        float acc[8] = {0,0,0,0,0,0,0,0};
        float tsq = 0.0f;
        for (int r = 0; r < 8; ++r) {
            const float* src = streams_in + (static_cast<size_t>(m * 8 + r) * 4 + s) * D + d0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = src[i];
                acc[i] += 0.125f * v;
                tsq += 0.125f * v * v;
            }
        }
        float msq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) msq += acc[i] * acc[i];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tsq += __shfl_down_sync(0xFFFFFFFFu, tsq, off);
            msq += __shfl_down_sync(0xFFFFFFFFu, msq, off);
        }
        if ((tid & 31) == 0) { s_tsq[tid >> 5] = tsq; s_msq[tid >> 5] = msq; }
        __syncthreads();
        if (tid == 0) {
            float tt = 0.0f, mt = 0.0f;
            for (int w = 0; w < 8; ++w) { tt += s_tsq[w]; mt += s_msq[w]; }
            float g = sqrtf(fmaxf(tt, 1e-12f) / fmaxf(mt, 1e-12f));
            s_tsq[0] = fminf(fmaxf(g, 1.0f), 2.2f);
        }
        __syncthreads();
        const float gain = s_tsq[0];
        float* dst = coarse_out + (static_cast<size_t>(m) * 4 + s) * D + d0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dst[i] = acc[i] * gain;
        __syncthreads();
    }
}

__global__ __launch_bounds__(256)
void trace_pack_qsa_1152_kernel(
    const half* __restrict__ k_in,   // [M, 512]
    const half* __restrict__ v_in,   // [M, 512]
    const half* __restrict__ idx_in, // [M, 128]
    half* __restrict__ dst_1152,     // [M, 1152]
    int M
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    for (int d = tid; d < 512; d += 256) {
        dst_1152[static_cast<size_t>(m) * 1152 + d]       = k_in[static_cast<size_t>(m) * 512 + d];
        dst_1152[static_cast<size_t>(m) * 1152 + 512 + d] = v_in[static_cast<size_t>(m) * 512 + d];
    }
    if (tid < 128) {
        dst_1152[static_cast<size_t>(m) * 1152 + 1024 + tid] = idx_in[static_cast<size_t>(m) * 128 + tid];
    }
}

__global__ __launch_bounds__(256)
void trace_f32_to_f16_kernel(const float* __restrict__ src, half* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

// Pool each 48-token refreshable tile of Post-L2 h_bar^(2) [win_tiles * 48, 2048] FP16 into an
// L2-normalized 512-dim structural signature [win_tiles, 512] FP16 + intra-tile variance score!
// Used by Stage 3b k-NN Structural Novelty / Anomaly Detection (0.04 ms!).
__global__ __launch_bounds__(256)
void photon_pool_tile48_signatures_kernel(
    const half* __restrict__ h_bar_win, // [num_win_tiles * 48, 2048] FP16
    half* __restrict__ tile_sigs_out,   // [max_tiles, 512] FP16 (written starting at tile_base)
    int tile_base,
    int num_win_tiles
) {
    const int lt = blockIdx.x;
    if (lt >= num_win_tiles) return;
    const int tid = threadIdx.x; // 0..255 -> 2 output dims per thread = 512 dims!

    float acc0 = 0.0f, acc1 = 0.0f;
    const int d0 = tid * 8; // 8 input dims -> pooled into 2 x 4-dim groups!
    const half* base = h_bar_win + static_cast<size_t>(lt) * 48 * 2048;

    for (int t = 0; t < 48; ++t) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(base + static_cast<size_t>(t) * 2048 + d0));
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&raw.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&raw.w));
        acc0 += (f0.x + f0.y + f1.x + f1.y);
        acc1 += (f2.x + f2.y + f3.x + f3.y);
    }
    acc0 *= (1.0f / (48.0f * 4.0f));
    acc1 *= (1.0f / (48.0f * 4.0f));

    float sq = acc0 * acc0 + acc1 * acc1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[8];
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0]+s_red[1]+s_red[2]+s_red[3]+s_red[4]+s_red[5]+s_red[6]+s_red[7];
        s_red[0] = rsqrtf(fmaxf(tot, 1e-12f));
    }
    __syncthreads();
    const float inv = s_red[0];

    half* dst = tile_sigs_out + static_cast<size_t>(tile_base + lt) * 512;
    dst[tid * 2 + 0] = __float2half(acc0 * inv);
    dst[tid * 2 + 1] = __float2half(acc1 * inv);
}

// Compute k-NN Structural Novelty / Anomaly score for each tile t in [t_off .. t_off + t_cnt):
//   novelty[t] = 1.0f - mean(top_8 { sim[t, u] : |u - t| >= 2 })
// Repetitive boilerplate tiles have 8+ near-identical twins (sim ~ 0.998 -> novelty ~ 0.002);
// unique / anomalous modules, diff hunks, and headers stand out 20-50x higher!
__global__ __launch_bounds__(256)
void photon_knn8_novelty_score_kernel(
    const float* __restrict__ sim_mat, // [t_cnt, n_tiles] row-major
    float* __restrict__ novelty_out,   // [n_tiles]
    int t_off,
    int t_cnt,
    int n_tiles
) {
    const int r = blockIdx.x;
    if (r >= t_cnt) return;
    const int t = t_off + r;
    const int tid = threadIdx.x;
    const float* row = sim_mat + static_cast<size_t>(r) * n_tiles;

    // Each thread tracks its local top-8 similarities among non-adjacent tiles |u - t| >= 2
    float loc[8] = {-2.0f, -2.0f, -2.0f, -2.0f, -2.0f, -2.0f, -2.0f, -2.0f};
    for (int u = tid; u < n_tiles; u += 256) {
        if (u >= t - 1 && u <= t + 1) continue;
        float v = row[u];
        if (v > loc[7]) {
            loc[7] = v;
            #pragma unroll
            for (int k = 6; k >= 0; --k) {
                if (loc[k + 1] > loc[k]) { float tmp = loc[k]; loc[k] = loc[k + 1]; loc[k + 1] = tmp; }
            }
        }
    }

    // Merge top-8 across 256 threads via 8 parallel max-extractions in Smem
    __shared__ float s_cand[256];
    __shared__ int   s_best_tid;
    __shared__ float s_best_val;
    int ptr = 0;
    float top_sum = 0.0f;
    const int k_use = min(8, max(0, n_tiles - 3));
    if (k_use == 0) {
        if (tid == 0) novelty_out[t] = 0.0f;
        return;
    }

    for (int k = 0; k < k_use; ++k) {
        s_cand[tid] = (ptr < 8) ? loc[ptr] : -2.0f;
        __syncthreads();
        if (tid < 32) {
            float bv = -2.0f;
            int   bi = tid;
            for (int i = tid; i < 256; i += 32) {
                if (s_cand[i] > bv) { bv = s_cand[i]; bi = i; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
                int   oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv) { bv = ov; bi = oi; }
            }
            if (tid == 0) { s_best_val = bv; s_best_tid = bi; }
        }
        __syncthreads();
        if (tid == s_best_tid) ++ptr;
        if (tid == 0) top_sum += s_best_val;
        __syncthreads();
    }
    if (tid == 0) {
        novelty_out[t] = fmaxf(0.0f, 1.0f - (top_sum / float(k_use)));
    }
}

// Convert sorted unique 48-token tile indices inside [eff_start .. eff_start + N_pre)
// into merged contiguous 64-token span islands (with 16-token causal halo on each island head,
// zero written-KV overlap, zero overshoot past eff_start + N_pre, and <= max_spans_per_batch chunks/island!).
struct PhotonDsaSegment {
    int t_lo;
    int t_hi;
};

static constexpr int64_t kQwen4ImStart = 248045;
static constexpr int64_t kQwen4ImEnd = 248046;
static constexpr int64_t kQwen4ToolResponseBegin = 248066;
static constexpr int64_t kQwen4ToolResponseEnd = 248067;
static constexpr int64_t kQwen4RoleUser = 846;
static constexpr int64_t kQwen4RoleAssistant = 74455;
static constexpr int64_t kQwen4RoleSystem = 8678;
static constexpr int64_t kQwen4RoleTool = 13766;
static constexpr int64_t kQwen4Newline = 198;
static constexpr int64_t kQwen4DoubleNewline = 271;
static constexpr int64_t kQwen4TripleNewline = 1358;
static constexpr int64_t kQwen4SpaceDoubleNewline = 4558;
static constexpr int64_t kQwen4NewlineSpaceNewline = 25952;

static bool photon_dsa_is_paragraph_space(int64_t token) {
    return token == kQwen4Newline || token == kQwen4DoubleNewline ||
           token == kQwen4TripleNewline || token == kQwen4SpaceDoubleNewline ||
           token == kQwen4NewlineSpaceNewline;
}

static int64_t photon_dsa_message_role(const int64_t* tokens, int token_count, int i);

static int photon_dsa_trim_generation_suffix(const int64_t* tokens, int token_count) {
    int end = token_count;
    bool changed = true;
    while (changed && end > 0) {
        changed = false;
        if (tokens[end - 1] == kQwen4ImEnd || tokens[end - 1] == kQwen4ToolResponseEnd) {
            --end;
            changed = true;
            continue;
        }
        const int first = std::max(0, end - 16);
        for (int i = end - 2; i >= first; --i) {
            if (tokens[i] != kQwen4ImStart ||
                photon_dsa_message_role(tokens, end, i) != kQwen4RoleAssistant) continue;
            int body = i + 2;
            while (body < end && body - i <= 16 && tokens[body] != kQwen4Newline &&
                   tokens[body] != kQwen4ImEnd) ++body;
            if (body == end || (body == end - 1 && tokens[body] == kQwen4Newline)) {
                end = i;
                changed = true;
            }
            break;
        }
    }
    return end;
}

static int64_t photon_dsa_message_role(const int64_t* tokens, int token_count, int i) {
    if (tokens == nullptr || i < 0 || i + 1 >= token_count || tokens[i] != kQwen4ImStart) return -1;
    const int64_t role = tokens[i + 1];
    return (role == kQwen4RoleUser || role == kQwen4RoleAssistant ||
            role == kQwen4RoleSystem || role == kQwen4RoleTool) ? role : -1;
}

static bool photon_dsa_is_wrapped_submessage(const int64_t* tokens, int token_count, int i) {
    int body = i + 2;
    while (body < token_count && body - i <= 16 &&
           tokens[body] != kQwen4Newline && tokens[body] != kQwen4ImEnd) {
        ++body;
    }
    if (body >= token_count || tokens[body] != kQwen4Newline) return false;
    ++body;
    if (body >= token_count ||
        (tokens[body] != kQwen4ToolResponseBegin && tokens[body] != kQwen4ToolResponseEnd)) {
        return false;
    }
    if (tokens[body] == kQwen4ToolResponseEnd) return true;
    for (int p = body + 1; p < token_count; ++p) {
        if (tokens[p] == kQwen4ImEnd) return false;
        if (tokens[p] == kQwen4ToolResponseEnd) return true;
        if (tokens[p] == kQwen4ImStart) break;
    }
    return true; // A prompt may end inside an open tool response wrapper.
}

static std::vector<PhotonDsaSegment> photon_dsa_build_segments(
    const int64_t* full_tokens,
    int comp_start,
    int N_pre,
    int64_t* out_delim = nullptr,
    int64_t* out_role = nullptr
) {
    std::vector<PhotonDsaSegment> segs;
    const int n_tiles = N_pre / 48;
    if (full_tokens == nullptr || n_tiles <= 0) return segs;

    std::unordered_map<int64_t, int> role_cnt;
    std::unordered_map<int64_t, int> role_first;
    int delim_count = 0;
    for (int i = 0; i + 1 < N_pre; ++i) {
        const int64_t role = photon_dsa_message_role(full_tokens + comp_start, N_pre, i);
        if (role < 0 || photon_dsa_is_wrapped_submessage(full_tokens + comp_start, N_pre, i)) continue;
        ++delim_count;
        ++role_cnt[role];
        if (role_first.find(role) == role_first.end()) role_first[role] = i;
    }

    const bool has_delim = delim_count >= 6 && delim_count <= N_pre / 32 && role_cnt.size() >= 2;
    int64_t init_role = -1;
    if (has_delim) {
        const auto user = role_cnt.find(kQwen4RoleUser);
        if (user != role_cnt.end() && user->second >= 3) {
            init_role = kQwen4RoleUser;
        } else {
            int best_count = INT_MAX;
            int best_first = INT_MAX;
            for (const auto& kv : role_cnt) {
                if (kv.second >= 4) {
                    const int first = role_first[kv.first];
                    if (kv.second < best_count || (kv.second == best_count && first < best_first)) {
                        best_count = kv.second;
                        best_first = first;
                        init_role = kv.first;
                    }
                }
            }
        }
    }

    if (out_delim) *out_delim = has_delim ? kQwen4ImStart : -1;
    if (out_role) *out_role = init_role;

    std::vector<int> raw_cuts;
    if (has_delim) {
        for (int i = 0; i + 1 < N_pre; ++i) {
            const int64_t role = photon_dsa_message_role(full_tokens + comp_start, N_pre, i);
            if (role < 0 || photon_dsa_is_wrapped_submessage(full_tokens + comp_start, N_pre, i)) continue;
            if (init_role < 0 || role == init_role) raw_cuts.push_back(i);
        }
    }

    std::vector<int> tile_cuts{0};
    if (raw_cuts.size() >= 3) {
        for (int c : raw_cuts) {
            const int tc = std::max(0, std::min(n_tiles, c / 48));
            if (tc > tile_cuts.back()) tile_cuts.push_back(tc);
        }
    } else {
        constexpr int kFallbackSegmentTiles = 24;
        for (int tc = kFallbackSegmentTiles; tc < n_tiles; tc += kFallbackSegmentTiles) {
            tile_cuts.push_back(tc);
        }
    }
    if (tile_cuts.back() < n_tiles) tile_cuts.push_back(n_tiles);

    constexpr int kMaxSegmentTiles = 42;
    for (size_t i = 0; i + 1 < tile_cuts.size(); ++i) {
        int a = tile_cuts[i];
        const int b = tile_cuts[i + 1];
        if (b <= a) continue;
        if (b - a < 4 && !segs.empty() && b - segs.back().t_lo <= kMaxSegmentTiles) {
            segs.back().t_hi = b;
            continue;
        }
        while (b - a > kMaxSegmentTiles) {
            const int mid = a + kMaxSegmentTiles;
            segs.push_back({a, mid});
            a = mid;
        }
        if (b > a) {
            if (b - a < 4 && !segs.empty() && b - segs.back().t_lo <= kMaxSegmentTiles) {
                segs.back().t_hi = b;
            } else {
                segs.push_back({a, b});
            }
        }
    }
    return segs;
}

static std::vector<int> photon_dsa_select_segments(
    const int64_t* full_tokens,
    int comp_start,
    int N_pre,
    const int64_t* query_tokens,
    int query_len,
    const std::vector<uint8_t>& already_exact_tile,
    int budget_tiles,
    bool is_warm_turn,
    bool dbg = false
) {
    std::vector<int> out;
    const int n_tiles = N_pre / 48;
    if (full_tokens == nullptr || query_tokens == nullptr || n_tiles <= 0 || query_len <= 0 || budget_tiles <= 0) return out;

    static const int max_coh_warm = []() {
        const char* s = std::getenv("HF_PHOTON_DSA_MAX_COH");
        return s ? std::max(1, std::atoi(s)) : 3;
    }();
    constexpr float kGammaDecay = 0.30f;
    constexpr float kStopRemainingWarm = 0.22f;
    constexpr float kMinGainWarm = 0.012f;
    constexpr float kIntentBoost = 6.0f;

    int64_t d_tok = -1, r_tok = -1;
    const std::vector<PhotonDsaSegment> segs = photon_dsa_build_segments(
        full_tokens, comp_start, N_pre, &d_tok, &r_tok);
    const int S = static_cast<int>(segs.size());
    if (S <= 0) return out;

    const int q_end = photon_dsa_trim_generation_suffix(query_tokens, query_len);
    int q_start = std::max(0, q_end - 1536);
    const int min_turn_toks = is_warm_turn ? 8 : 64;
    auto find_turn_start = [&](int64_t wanted_role) {
        for (int i = q_end - 2; i >= q_start; --i) {
            const int64_t role = photon_dsa_message_role(query_tokens, q_end, i);
            if (role == wanted_role && !photon_dsa_is_wrapped_submessage(query_tokens, q_end, i) &&
                q_end - i >= min_turn_toks) {
                q_start = i;
                return true;
            }
        }
        return false;
    };
    bool found_turn = find_turn_start(kQwen4RoleUser);
    if (!found_turn && r_tok >= 0 && r_tok != kQwen4RoleUser) found_turn = find_turn_start(r_tok);
    if (!found_turn && is_warm_turn && d_tok < 0) {
        for (int i = q_end - 2; i >= q_start; --i) {
            if (photon_dsa_message_role(query_tokens, q_end, i) >= 0 &&
                !photon_dsa_is_wrapped_submessage(query_tokens, q_end, i) &&
                q_end - i >= min_turn_toks) {
                q_start = i;
                break;
            }
        }
    }
    bool paragraph_cropped = false;
    if (!found_turn) {
        const int scan_start = std::max(0, q_end - 256);
        for (int i = q_end - 1; i >= scan_start; --i) {
            int sep_end = i;
            if (query_tokens[i] == kQwen4Newline && i + 1 < q_end &&
                query_tokens[i + 1] == kQwen4Newline) {
                sep_end = i + 2;
            } else if (photon_dsa_is_paragraph_space(query_tokens[i])) {
                sep_end = i + 1;
            } else {
                continue;
            }
            int content = sep_end;
            while (content < q_end && photon_dsa_is_paragraph_space(query_tokens[content])) ++content;
            int ordinary = 0;
            for (int p = content; p < q_end; ++p) {
                const int64_t t = query_tokens[p];
                if (!photon_dsa_is_paragraph_space(t) && t != kQwen4ImStart &&
                    t != kQwen4ImEnd && t != kQwen4ToolResponseBegin &&
                    t != kQwen4ToolResponseEnd) ++ordinary;
            }
            if (ordinary >= 8) {
                q_start = content;
                paragraph_cropped = true;
                break;
            }
        }
    }
    const int q_win = q_end - q_start;
    const int64_t* q_ptr = query_tokens + q_start;
    const int tail_sal_start = std::max(0, q_win - 128);
    auto pack_bi = [](int64_t a, int64_t b) -> uint64_t {
        return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(b));
    };

    std::unordered_map<int64_t, int> u_idx;
    std::unordered_map<uint64_t, int> b_idx;
    u_idx.reserve(static_cast<size_t>(q_win) * 2);
    b_idx.reserve(static_cast<size_t>(q_win) * 2);
    std::vector<uint8_t> u_in_intent;
    std::vector<uint8_t> b_in_intent;
    for (int i = 0; i < q_win; ++i) {
        const uint8_t in_intent = i >= tail_sal_start ? 1u : 0u;
        auto iu = u_idx.find(q_ptr[i]);
        if (iu == u_idx.end()) {
            const int id = static_cast<int>(u_idx.size());
            u_idx[q_ptr[i]] = id;
            u_in_intent.push_back(in_intent);
        } else if (in_intent) {
            u_in_intent[iu->second] = 1u;
        }
        if (i + 1 < q_win) {
            const uint64_t key = pack_bi(q_ptr[i], q_ptr[i + 1]);
            auto ib = b_idx.find(key);
            if (ib == b_idx.end()) {
                const int id = static_cast<int>(b_idx.size());
                b_idx[key] = id;
                b_in_intent.push_back(in_intent);
            } else if (in_intent) {
                b_in_intent[ib->second] = 1u;
            }
        }
    }
    const int QU = static_cast<int>(u_idx.size());
    const int QB = static_cast<int>(b_idx.size());
    if (QU == 0) return out;

    std::vector<int> df_u(static_cast<size_t>(QU), 0), seen_u(static_cast<size_t>(QU), -1);
    std::vector<int> df_b(static_cast<size_t>(QB), 0), seen_b(static_cast<size_t>(QB), -1);
    std::vector<std::vector<int>> seg_u(static_cast<size_t>(S)), seg_b(static_cast<size_t>(S));
    for (int s = 0; s < S; ++s) {
        const int p0 = comp_start + segs[s].t_lo * 48;
        const int p1 = comp_start + segs[s].t_hi * 48;
        auto& su = seg_u[s];
        auto& sb = seg_b[s];
        for (int p = p0; p < p1; ++p) {
            const auto iu = u_idx.find(full_tokens[p]);
            if (iu != u_idx.end()) {
                const int qi = iu->second;
                if (seen_u[qi] != s) { seen_u[qi] = s; ++df_u[qi]; su.push_back(qi); }
            }
            if (p + 1 < p1) {
                const auto ib = b_idx.find(pack_bi(full_tokens[p], full_tokens[p + 1]));
                if (ib != b_idx.end()) {
                    const int qi = ib->second;
                    if (seen_b[qi] != s) { seen_b[qi] = s; ++df_b[qi]; sb.push_back(qi); }
                }
            }
        }
    }

    const int max_df_keep = std::max(1, static_cast<int>(0.90f * static_cast<float>(S)));
    const float s1 = static_cast<float>(S) + 1.0f;
    std::vector<float> w_u(static_cast<size_t>(QU), 0.0f), w_b(static_cast<size_t>(QB), 0.0f);
    double total_q_w = 0.0;
    for (int i = 0; i < QU; ++i) {
        if (df_u[i] > 0 && df_u[i] <= max_df_keep) {
            const float v = std::log(s1 / (static_cast<float>(df_u[i]) + 0.5f));
            const float intent = u_in_intent[i] ? kIntentBoost : 1.0f;
            const float needle = (u_in_intent[i] && df_u[i] <= 2) ? 4.0f : 1.0f;
            w_u[i] = v * v * intent * needle;
            total_q_w += w_u[i];
        }
    }
    for (int i = 0; i < QB; ++i) {
        if (df_b[i] > 0 && df_b[i] <= max_df_keep) {
            const float v = std::log(s1 / (static_cast<float>(df_b[i]) + 0.5f));
            const float intent = b_in_intent[i] ? kIntentBoost : 1.0f;
            const float needle = (b_in_intent[i] && df_b[i] <= 2) ? 4.0f : 1.0f;
            w_b[i] = 2.5f * v * v * intent * needle;
            total_q_w += w_b[i];
        }
    }
    if (total_q_w <= 1e-6) return out;

    std::vector<float> coh(static_cast<size_t>(S), 0.0f);
    float max_coh = 0.0f;
    for (int s = 0; s < S; ++s) {
        for (int qi : seg_b[s]) coh[s] += w_b[qi];
        max_coh = std::max(max_coh, coh[s]);
    }
    std::vector<float> ncoh(static_cast<size_t>(S), 0.0f);
    for (int s = 0; s < S; ++s) ncoh[s] = max_coh > 1e-6f ? coh[s] / max_coh : 0.0f;

    std::vector<float> rem_u = w_u, rem_b = w_b;
    std::vector<uint8_t> seg_done(static_cast<size_t>(S), 0u);
    int n_already_coherent = 0;
    for (int s = 0; s < S; ++s) {
        int exact_count = 0;
        const int seg_len = segs[s].t_hi - segs[s].t_lo;
        for (int t = segs[s].t_lo; t < segs[s].t_hi; ++t) {
            if (t < static_cast<int>(already_exact_tile.size()) && already_exact_tile[t]) ++exact_count;
        }
        if (exact_count * 5 >= seg_len * 4) {
            seg_done[s] = 1u;
            if (ncoh[s] >= 0.45f) {
                ++n_already_coherent;
                for (int qi : seg_u[s]) rem_u[qi] *= kGammaDecay;
                for (int qi : seg_b[s]) rem_b[qi] *= kGammaDecay;
            }
        }
    }
    auto sum_rem = [&]() {
        double remaining = 0.0;
        for (float v : rem_u) remaining += v;
        for (float v : rem_b) remaining += v;
        return remaining;
    };
    const double init_rem_frac = sum_rem() / total_q_w;
    if (is_warm_turn && (init_rem_frac < kStopRemainingWarm || n_already_coherent >= max_coh_warm)) {
        if (dbg) std::fprintf(stderr, "[PHOTON-DSA] warm SKIP: segments=%d coherent=%d rem=%.3f\n",
                              S, n_already_coherent, init_rem_frac);
        return out;
    }

    std::vector<uint8_t> picked_tile(static_cast<size_t>(n_tiles), 0u);
    for (int t = 0; t < n_tiles && t < static_cast<int>(already_exact_tile.size()); ++t) {
        if (already_exact_tile[t]) picked_tile[t] = 1u;
    }
    const float min_gain = is_warm_turn ? kMinGainWarm : 0.008f;
    std::vector<int> chosen_segs;
    int cur_coh_cnt = n_already_coherent;
    int low_coh_eligible = 0;
    for (int s = 0; s < S; ++s) {
        if (seg_done[s] || ncoh[s] >= 0.35f) continue;
        double gain = 0.0;
        for (int qi : seg_u[s]) gain += rem_u[qi];
        for (int qi : seg_b[s]) gain += rem_b[qi];
        if (gain > 1e-6) ++low_coh_eligible;
    }
    int low_coh_picked = 0;
    while (static_cast<int>(out.size()) < budget_tiles) {
        if (is_warm_turn && cur_coh_cnt >= max_coh_warm) break;
        int best_s = -1;
        double best_score = -1.0;
        double best_raw_gain = 0.0;
        for (int s = 0; s < S; ++s) {
            if (seg_done[s]) continue;
            int new_count = 0;
            for (int t = segs[s].t_lo; t < segs[s].t_hi; ++t) if (!picked_tile[t]) ++new_count;
            if (new_count <= 0) { seg_done[s] = 1u; continue; }
            if (!chosen_segs.empty() && static_cast<int>(out.size()) + new_count > budget_tiles + 8) continue;

            double marginal_gain = 0.0;
            for (int qi : seg_u[s]) marginal_gain += rem_u[qi];
            for (int qi : seg_b[s]) marginal_gain += rem_b[qi];
            const double coherence = ncoh[s];
            const double coherence_mult = 0.15 + 2.85 * coherence * coherence;
            const double recency = 1.0 + 0.15 * static_cast<double>(s) / std::max(1, S - 1);
            const double score = marginal_gain * coherence_mult * recency / std::max(8, new_count);
            if (score > best_score) {
                best_score = score;
                best_s = s;
                best_raw_gain = marginal_gain;
            }
        }
        if (best_s < 0 || (!chosen_segs.empty() && best_raw_gain / total_q_w < min_gain) ||
            (is_warm_turn && chosen_segs.empty() && best_raw_gain / total_q_w < min_gain)) {
            break;
        }

        seg_done[best_s] = 1u;
        chosen_segs.push_back(best_s);
        if (ncoh[best_s] < 0.35f) ++low_coh_picked;
        if (ncoh[best_s] >= 0.45f) ++cur_coh_cnt;
        for (int t = segs[best_s].t_lo; t < segs[best_s].t_hi && static_cast<int>(out.size()) < budget_tiles + 8; ++t) {
            if (!picked_tile[t]) {
                picked_tile[t] = 1u;
                out.push_back(t);
            }
        }
        for (int qi : seg_u[best_s]) rem_u[qi] *= kGammaDecay;
        for (int qi : seg_b[best_s]) rem_b[qi] *= kGammaDecay;
        if (is_warm_turn && sum_rem() / total_q_w < kStopRemainingWarm) break;
    }

    if (dbg) {
        std::fprintf(stderr, "[PHOTON-DSA] %s segments=%d query=%d paragraph_crop=%d delim=%lld role=%lld coherent=%d low_coh=%d/%d picked=%zu/%d remain=%.3f->%.3f\n",
                     is_warm_turn ? "warm" : "cold", S, q_win,
                     paragraph_cropped ? 1 : 0,
                     static_cast<long long>(d_tok), static_cast<long long>(r_tok),
                     n_already_coherent, low_coh_picked, low_coh_eligible,
                     out.size(), n_tiles, init_rem_frac, sum_rem() / total_q_w);
    }
    std::sort(out.begin(), out.end());
    return out;
}

static void build_seeded_islands_from_tiles(
    const std::vector<int>& sorted_unique_tids,
    int eff_start,
    int N_pre,
    int max_spans_per_batch,
    std::vector<int32_t>& out_starts,
    std::vector<uint32_t>& out_is_head,
    std::vector<uint8_t>* io_exact_blk_mask
) {
    out_starts.clear();
    out_is_head.clear();
    if (sorted_unique_tids.empty()) return;

    const int comp_end       = eff_start + N_pre;
    const int max_batch_toks = std::max(1, max_spans_per_batch) * 64;
    // 9 tiles = 432 tokens + 16 halo = 448 = 7 * 64 (ZERO remainder extra == 0, <= half of 16-chunk batch!)
    const int max_tiles_run  = (max_spans_per_batch >= 14) ? 9 : std::max(1, (max_batch_toks - 16) / 48);
    const int max_sub_toks   = ((max_tiles_run * 48 + 16 + 63) / 64) * 64;

    struct SpanIsland {
        int w_lo;
        int w_hi;
        int p0;
        int p_end;
    };
    auto make_span = [&](int w_lo, int w_hi) -> SpanIsland {
        const int need = (w_hi - w_lo) + 16;
        int slen = ((need + 63) / 64) * 64;
        if (slen > comp_end) slen = (comp_end / 64) * 64;
        int p0 = w_lo - 16;
        if (p0 + slen > comp_end) p0 = (comp_end - slen) & ~3;
        if (p0 < 0) p0 = 0;
        return {w_lo, w_hi, p0, p0 + slen};
    };

    std::vector<SpanIsland> islands;
    size_t idx = 0;
    while (idx < sorted_unique_tids.size()) {
        const int t_lo = sorted_unique_tids[idx];
        int t_hi = t_lo;
        int cnt  = 1;
        ++idx;
        while (idx < sorted_unique_tids.size() &&
               sorted_unique_tids[idx] == t_hi + 1 &&
               cnt < max_tiles_run) {
            t_hi = sorted_unique_tids[idx];
            ++cnt;
            ++idx;
        }
        SpanIsland cur = make_span(eff_start + t_lo * 48, eff_start + (t_hi + 1) * 48);

        // Merge with previous island if written ranges overlap (cur.p0 + 16 < prev.p_end),
        // or opportunistically merge when halos touch (cur.p0 <= prev.p_end) within max_sub_toks!
        while (!islands.empty()) {
            const SpanIsland& prev = islands.back();
            const bool must_merge = (cur.p0 + 16 < prev.p_end);
            const bool opt_merge  = (cur.p0 <= prev.p_end);
            if (!must_merge && !opt_merge) break;
            SpanIsland merged = make_span(prev.w_lo, cur.w_hi);
            const int limit = must_merge ? max_batch_toks : max_sub_toks;
            if ((merged.p_end - merged.p0) <= limit) {
                islands.pop_back();
                cur = merged;
            } else if (must_merge && (merged.p_end - merged.p0) >= 704 && merged.p0 >= 48) {
                // Disjoint exact split of >max_batch_toks tail island: [p0-48, p0+592) (10x64) + [p0+576, p_end) ((N-9)x64)
                islands.pop_back();
                SpanIsland head_piece{merged.w_lo, merged.p0 + 592, merged.p0 - 48, merged.p0 + 592};
                SpanIsland tail_piece{merged.p0 + 592, merged.w_hi, merged.p0 + 576, merged.p_end};
                islands.push_back(head_piece);
                cur = tail_piece;
                break;
            } else {
                break;
            }
        }
        islands.push_back(cur);
    }

    for (const auto& isl : islands) {
        const int n_ch = (isl.p_end - isl.p0) / 64;
        for (int c = 0; c < n_ch; ++c) {
            out_starts.push_back(static_cast<int32_t>(isl.p0 + c * 64));
            out_is_head.push_back(c == 0 ? 1u : 0u);
        }
        if (io_exact_blk_mask != nullptr && !io_exact_blk_mask->empty()) {
            const int b_lo = std::max(0, (isl.p0 + 16) / 4);
            const int b_hi = std::min(static_cast<int>(io_exact_blk_mask->size()), isl.p_end / 4);
            for (int b = b_lo; b < b_hi; ++b) {
                (*io_exact_blk_mask)[b] = 1u;
            }
        }
    }
}

bool is_photon_rolling_hybrid(const EngineRuntimeConfig& cfg) {
    return cfg.photon_rolling_kv && cfg.photon_mode_b && cfg.load_photon && !cfg.photon_path.empty();
}

} // namespace

HyperFoldEngine::~HyperFoldEngine() {
    release();
}

void HyperFoldEngine::init(const std::string& model_dir, const EngineRuntimeConfig& cfg) {
    release();
    cfg_ = cfg;
    const bool photon_rolling_hybrid = is_photon_rolling_hybrid(cfg_);
    if (cfg_.photon_rolling_kv && cfg_.alloc_tier2_cold_kv) {
        throw std::invalid_argument("--photon-rolling-kv keeps all KV in VRAM and cannot use Tier-2 host KV");
    }
    if (cfg_.photon_rolling_kv && (cfg_.load_photon || cfg_.photon_mode_b) && !photon_rolling_hybrid) {
        throw std::invalid_argument(
            "--photon-rolling-kv with --photon requires --photon-mode-b and a nonempty --photon <path.hfp>; Mode A is unsupported");
    }
    if (cfg_.photon_rolling_kv && cfg_.load_dfly2) {
        throw std::invalid_argument("--photon-rolling-kv is not compatible with the DFly2 drafter");
    }
    if (cfg_.photon_rolling_kv && cfg_.rolling_kv_tail_tokens <= 0) {
        throw std::invalid_argument("--rolling-kv-tail must be > 0");
    }
    if (cfg_.photon_rolling_kv && cfg_.rolling_kv_tail_tokens < cfg_.max_prefill_chunk) {
        throw std::invalid_argument("--rolling-kv-tail must be >= max_prefill_chunk in rolling mode");
    }
    const char* dsa_env = std::getenv("HF_PHOTON_DSA");
    if (photon_rolling_hybrid && dsa_env != nullptr && std::atoi(dsa_env) != 0) {
        throw std::invalid_argument("PHOTON-DSA is incompatible with the rolling Mode B adapter path");
    }
    if (photon_rolling_hybrid && (cfg_.max_prefill_chunk < 32 || (cfg_.max_prefill_chunk & 7) != 0)) {
        throw std::invalid_argument("rolling Mode B prefill requires max_prefill_chunk >= 32 and divisible by 8");
    }
    HF_CUDA_CHECK(cudaSetDevice(cfg_.device_id));

    HF_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_compute_, cudaStreamNonBlocking));
    HF_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_aux_,     cudaStreamNonBlocking));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_ple_done_, cudaEventDisableTiming));
    ple_dma_in_flight_ = false;
    if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cublasCreate failed");
    }
    cublasSetStream(cublas_, stream_compute_);

    // 1. Static Contiguous GPU Arena (zero runtime cudaMalloc after init!)
    arena_.init(cfg_.device_id, cfg_.vram_arena_mib << 20);
    arena_.enable_l2_persistence((45ULL << 20) / 10); // 4.5 MiB (auto-clamped to device max ~4.12 MiB)

    // 2. Host 2 MB HugePages DMA Subsystem (10.07 GiB Engram + 0.95 GiB Embed + optional Prefix Ring/Tier2)
    const bool allocate_prefix_ring = cfg_.alloc_prefix_ring && !photon_rolling_hybrid;
    host_dma_.init(cfg_.device_id, cfg_.max_prefill_chunk, cfg_.strict_hugepages,
                   allocate_prefix_ring, cfg_.alloc_tier2_cold_kv);
    if (allocate_prefix_ring && host_dma_.prefix_ring_ptr() != nullptr) {
        prefix_ring_.init(host_dma_.prefix_ring_ptr(), host_dma_.prefix_ring_bytes());
    }
    HF_CUDA_CHECK(cudaHostGetDevicePointer(
        reinterpret_cast<void**>(const_cast<__nv_bfloat16**>(&d_embed_mapped_)),
        host_dma_.embed_table_ptr(), 0));

    // 3. Load frozen EXL3 weights directly into Arena Partition 1 (zero repacking)
    weights_.load(model_dir, arena_, host_dma_, cfg_.load_mtp, stream_compute_);
    if (!cfg_.lm_head_lora_path.empty()) {
        weights_.load_lm_head_lora(cfg_.lm_head_lora_path, arena_, stream_compute_);
    }

    // 3b. Load Milestone 3 DFly2 Cross-QSA Drafter (~130.5 MiB <= 148 MiB, 0 B separate KV!)
    if (cfg_.load_dfly2 && !cfg_.dfly2_path.empty()) {
        dfly2_.load(cfg_.dfly2_path, arena_, stream_compute_);
    }

    // 3c. Load Milestone 4 Post-L2 PHOTON Adapter (~112.5 MiB <= 248 MiB!) + 30 MiB GDN Front-Anchor Seed
    if (cfg_.load_photon && !cfg_.photon_path.empty()) {
        photon_.load(cfg_.photon_path, arena_, stream_compute_);
    }
    if (photon_.loaded && !photon_rolling_hybrid) {
        const size_t anchor_elems = static_cast<size_t>(ModelConfig::NUM_GDN_LAYERS) *
                                    DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS;
        d_photon_gdn_anchor_f16_ = arena_.alloc_typed<half>(anchor_elems, "photon_gdn_anchor_f16");
    } else {
        d_photon_gdn_anchor_f16_ = nullptr;
    }
    has_photon_gdn_anchor_ = false;

    // 4. Allocate Dual-Slot Recurrent States (Arena Partition 4: ~124 MiB) + optional M2 MTP KV (18 MiB)
    state_.alloc(arena_);
    if (weights_.mtp.loaded) {
        init_mtp_kv_cache(mtp_kv_, arena_, 16384);
    }

    // 5. Allocate Static Compute Scratch & Graph Pool (Arena Partition 5: 480 MiB -> room for 32 MiB PHOTON + 340 MiB QSA!)
    const int MC = cfg_.max_prefill_chunk;
    scratch_bytes_ = 480ULL << 20;
    scratch_base_ = arena_.alloc(scratch_bytes_, "compute_scratch_pool", 256);
    ScratchBumpAllocator sb(scratch_base_, scratch_bytes_);

    d_embed_stage_   = sb.alloc_typed<__nv_bfloat16>(static_cast<size_t>(MC) * ModelConfig::HIDDEN_SIZE);
    d_ngram_rows_    = sb.alloc_typed<int16_t>(static_cast<size_t>(MC) * ModelConfig::PLE_NUM_HEADS * ModelConfig::PLE_MAX_ROW_WORDS);
    d_ngram_inv_     = sb.alloc_typed<int32_t>(static_cast<size_t>(MC) * ModelConfig::PLE_NUM_HEADS);
    d_ngram_heads_   = sb.alloc_typed<int32_t>(static_cast<size_t>(MC) * ModelConfig::PLE_NUM_HEADS);
    d_streams_       = sb.alloc_typed<float>(static_cast<size_t>(MC) * ModelConfig::HC_FLAT_DIM);
    d_mixed_         = sb.alloc_typed<half>(static_cast<size_t>(MC) * ModelConfig::HIDDEN_SIZE);
    d_sublayer_y_    = sb.alloc_typed<float>(static_cast<size_t>(MC) * ModelConfig::HIDDEN_SIZE);
    d_post_a_        = sb.alloc_typed<float>(static_cast<size_t>(MC) * ModelConfig::HC_MULT);
    d_post_b_        = sb.alloc_typed<float>(static_cast<size_t>(MC) * ModelConfig::HC_MULT);
    d_logits_        = sb.alloc_typed<float>(8ULL * ModelConfig::VOCAB_SIZE);
    d_argmax_out_    = sb.alloc_typed<int64_t>(1);
    d_prev_streams_  = sb.alloc_typed<float>(ModelConfig::HC_FLAT_DIM);
    d_verify_streams_= sb.alloc_typed<float>(8ULL * ModelConfig::HC_FLAT_DIM);
    d_last_mixed_    = sb.alloc_typed<half>(ModelConfig::HIDDEN_SIZE);
    d_mtp_streams_a_ = sb.alloc_typed<float>(ModelConfig::HC_FLAT_DIM);
    d_mtp_streams_b_ = sb.alloc_typed<float>(ModelConfig::HC_FLAT_DIM);
    d_mtp_logits_    = sb.alloc_typed<float>(ModelConfig::VOCAB_SIZE);
    d_spec_draft_    = sb.alloc_typed<int64_t>(8);
    d_spec_emitted_  = sb.alloc_typed<int64_t>(8);
    d_spec_acc_      = sb.alloc_typed<int32_t>(1);
    d_dfly_probs_sub_= sb.alloc_typed<float>(6ULL * 65536ULL);
    d_dfly_pkt_      = sb.alloc_typed<DFly2RuntimePacket>(1);
    d_mtp_pkt_       = sb.alloc_typed<MtpDraftPacket>(1);
    d_m1_packet_     = sb.alloc_typed<M1InputPacket>(1);
    d_m1_seq16_      = sb.alloc_typed<int32_t>(ModelConfig::PLE_NUM_HEADS);
    d_ver_pkt_       = sb.alloc_typed<VerifyInputPacket>(1);
    d_ver_inv_       = sb.alloc_typed<int32_t>(8 * ModelConfig::PLE_NUM_HEADS);
    d_ver_heads_     = sb.alloc_typed<int32_t>(8 * ModelConfig::PLE_NUM_HEADS);
    void* d_cublas_ws = sb.alloc(32ULL << 20);
    cublasSetWorkspace(cublas_, d_cublas_ws, 32ULL << 20);
    work_scratch_bytes_ = sb.capacity() - sb.used() - 4096;
    d_work_scratch_  = sb.alloc(work_scratch_bytes_);

    // Allocate 16-slot pinned host packet ring + DFly2 & Verify runtime packets
    HF_CUDA_CHECK(cudaHostAlloc(&h_dfly_pkt_, sizeof(DFly2RuntimePacket), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_mtp_pkt_, sizeof(MtpDraftPacket), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_ver_pkt_, sizeof(VerifyInputPacket), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_m1_packet_, M1_PKT_RING * sizeof(M1InputPacket), cudaHostAllocDefault));
    for (int i = 0; i < M1_PKT_RING; ++i) {
        HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_m1_dma_[i], cudaEventDisableTiming));
    }
    m1_pkt_cursor_ = 0;
    int32_t h_seq16[ModelConfig::PLE_NUM_HEADS];
    for (int i = 0; i < ModelConfig::PLE_NUM_HEADS; ++i) h_seq16[i] = i;
    HF_CUDA_CHECK(cudaMemcpyAsync(d_m1_seq16_, h_seq16, sizeof(h_seq16), cudaMemcpyHostToDevice, stream_compute_));
    int32_t h_ver_inv[8 * ModelConfig::PLE_NUM_HEADS], h_ver_heads[8 * ModelConfig::PLE_NUM_HEADS];
    for (int i = 0; i < 8 * ModelConfig::PLE_NUM_HEADS; ++i) {
        h_ver_inv[i] = i;
        h_ver_heads[i] = i % ModelConfig::PLE_NUM_HEADS;
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(d_ver_inv_,   h_ver_inv,   sizeof(h_ver_inv),   cudaMemcpyHostToDevice, stream_compute_));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_ver_heads_, h_ver_heads, sizeof(h_ver_heads), cudaMemcpyHostToDevice, stream_compute_));

    // Pin hot decode activation buffer in sm_86 L2 Persistence Window
    arena_.pin_l2_buffer(stream_compute_, d_mixed_, 8ULL * ModelConfig::HIDDEN_SIZE * sizeof(half));

    // 6. Claim 100% of remaining GPU VRAM for Dedicated QSA Paged KV Cache Pool (Arena Partition 6)
    kv_.init_from_remaining_arena(arena_);
    if (cfg_.vram_kv_cap_override > 0 && cfg_.vram_kv_cap_override < kv_.max_tokens) {
        const int capped_pages = std::max(1, cfg_.vram_kv_cap_override / QsaPagedKvCache::PAGE_SIZE);
        kv_.num_pages  = capped_pages;
        kv_.max_tokens = capped_pages * QsaPagedKvCache::PAGE_SIZE;
    }
    if (cfg_.photon_rolling_kv) {
        const std::int64_t minimum_tokens = static_cast<std::int64_t>(cfg_.rolling_kv_tail_tokens) +
                                            QsaPagedKvCache::ROLLING_COMPACT_BATCH - 1 + cfg_.max_prefill_chunk +
                                            QsaPagedKvCache::ROLLING_COMPACT_BATCH / 8;
        if (static_cast<std::int64_t>(kv_.max_tokens) < minimum_tokens) {
            throw std::runtime_error("--photon-rolling-kv requires at least " +
                                     std::to_string(minimum_tokens) + " physical KV slots");
        }
        kv_.rolling_photon_kv = true;
        if (photon_rolling_hybrid) {
            std::fprintf(stderr,
                         "[PHOTON rolling hybrid] active: learned Mode B prefix + exact tail %d, compaction batch %d, VRAM-only; legacy exact Prefix Ring disabled\n",
                         cfg_.rolling_kv_tail_tokens, QsaPagedKvCache::ROLLING_COMPACT_BATCH);
        } else {
            std::fprintf(stderr,
                         "[Rolling PHOTON KV] active: exact tail %d, mean-pool Mode B batch %d, VRAM-only; exact prefix ring %s through %d tokens\n",
                         cfg_.rolling_kv_tail_tokens, QsaPagedKvCache::ROLLING_COMPACT_BATCH,
                         prefix_ring_.enabled() ? "enabled" : "disabled", cfg_.rolling_kv_tail_tokens);
        }
    }
    if (cfg_.alloc_tier2_cold_kv && host_dma_.tier2_kv_ptr() != nullptr) {
        tier2_kv_.init_from_mapped_region(host_dma_.tier2_kv_ptr(), host_dma_.tier2_kv_bytes(), kv_.max_tokens);
    }
    arena_.freeze(); // ZERO runtime cudaMalloc guaranteed from here on!

    reset_state();
    initialized_ = true;
}

void HyperFoldEngine::destroy_m1_graphs() {
    for (int s = 0; s < 2; ++s) {
        for (int sp = 0; sp < 2; ++sp) {
            if (graph_m1_exec_[s][sp]) {
                cudaGraphExecDestroy(graph_m1_exec_[s][sp]);
                graph_m1_exec_[s][sp] = nullptr;
            }
        }
    }
    for (int k = 0; k < 6; ++k) {
        if (graph_dfly2_exec_[k]) {
            cudaGraphExecDestroy(graph_dfly2_exec_[k]);
            graph_dfly2_exec_[k] = nullptr;
        }
        for (int sp = 0; sp < 2; ++sp) {
            if (graph_mtp_exec_[k][sp]) {
                cudaGraphExecDestroy(graph_mtp_exec_[k][sp]);
                graph_mtp_exec_[k][sp] = nullptr;
            }
        }
    }
    for (int s = 0; s < 2; ++s) {
        for (int m = 0; m < 9; ++m) {
            for (int sp = 0; sp < 2; ++sp) {
                if (graph_ver_exec_[s][m][sp]) {
                    cudaGraphExecDestroy(graph_ver_exec_[s][m][sp]);
                    graph_ver_exec_[s][m][sp] = nullptr;
                }
            }
        }
    }
}

void HyperFoldEngine::capture_verify_graph(int slot, int M, int is_sparse) {
    if (graph_ver_exec_[slot][M][is_sparse] != nullptr) return;
    const int saved_committed = state_.committed;
    const int saved_working   = state_.working;
    state_.committed = slot;
    state_.working   = 1 - slot;

    cudaGraph_t graph = nullptr;
    HF_CUDA_CHECK(cudaStreamBeginCapture(stream_compute_, cudaStreamCaptureModeRelaxed));

    launch_expand_streams_bf16_to_f32(d_ver_pkt_->embed, d_streams_, M, stream_compute_);

    const float* pend_y = nullptr;
    const float* pend_post = nullptr;
    float* cur_post = d_post_a_;
    float* alt_post = d_post_b_;

    for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
        if (l == ModelConfig::PLE_LAYER_IDX) {
            if (pend_y != nullptr) {
                launch_gated_residual_apply(d_streams_, pend_y, pend_post, M, stream_compute_);
                pend_y = nullptr;
                pend_post = nullptr;
            }
            launch_ple_engram_forward(
                d_streams_, weights_.ple,
                d_ver_pkt_->ngram_rows, d_ver_heads_, d_ver_inv_, M * ModelConfig::PLE_NUM_HEADS,
                state_, /*speculative_verify=*/true,
                d_work_scratch_, cublas_, M, stream_compute_);
        }

        const auto& lw = weights_.layers[l];
        launch_gated_residual_mix(
            d_streams_, lw.attn_hc, pend_y, pend_post,
            d_mixed_, cur_post, d_work_scratch_, cublas_, M, stream_compute_);

        if (lw.is_qsa) {
            launch_qsa_forward(
                d_mixed_, lw.qsa, ModelConfig::qsa_layer_ordinal(l),
                kv_, /*past_len=*/0, d_sublayer_y_, d_work_scratch_, M, stream_compute_,
                &d_ver_pkt_->past_len, /*force_sparse_graph=*/(is_sparse != 0),
                nullptr, /*speculative_verify=*/true, nullptr, tier2_kv_.enabled ? &tier2_kv_ : nullptr);
        } else {
            launch_gdn_forward(
                d_mixed_, lw.gdn, ModelConfig::gdn_layer_ordinal(l),
                state_, /*speculative_verify=*/true,
                d_sublayer_y_, d_work_scratch_, cublas_, M, stream_compute_,
                stream_aux_, ev_fork_, ev_join_);
        }
        pend_y = d_sublayer_y_;
        pend_post = cur_post;
        std::swap(cur_post, alt_post);

        launch_gated_residual_mix(
            d_streams_, lw.mlp_hc, pend_y, pend_post,
            d_mixed_, cur_post, d_work_scratch_, cublas_, M, stream_compute_);
        launch_moe_forward(d_mixed_, lw.moe, d_sublayer_y_, d_work_scratch_, M, stream_compute_,
                           stream_aux_, ev_fork_, ev_join_);
        pend_y = d_sublayer_y_;
        pend_post = cur_post;
        std::swap(cur_post, alt_post);
    }

    launch_gated_residual_mix(
        d_streams_, weights_.final_mixer, pend_y, pend_post,
        d_mixed_, nullptr, d_work_scratch_, cublas_, M, stream_compute_);
    HF_CUDA_CHECK(cudaMemcpyAsync(d_verify_streams_, d_streams_,
                                  static_cast<size_t>(M) * ModelConfig::HC_FLAT_DIM * sizeof(float),
                                  cudaMemcpyDeviceToDevice, stream_compute_));
    launch_exl3_linear(d_mixed_, d_work_scratch_, weights_.lm_head, d_logits_, nullptr, M, stream_compute_);
    if (weights_.lm_head_lora.loaded) {
        launch_lm_head_lora_add(d_mixed_, weights_.lm_head_lora, d_logits_, d_work_scratch_, M, stream_compute_);
    }

    HF_CUDA_CHECK(cudaStreamEndCapture(stream_compute_, &graph));
    HF_CUDA_CHECK(cudaGraphInstantiate(&graph_ver_exec_[slot][M][is_sparse], graph, nullptr, nullptr, 0));
    HF_CUDA_CHECK(cudaGraphDestroy(graph));

    state_.committed = saved_committed;
    state_.working   = saved_working;
}

void HyperFoldEngine::capture_m1_graph(int slot, int is_sparse) {
    if (graph_m1_exec_[slot][is_sparse] != nullptr) return;
    const int saved_committed = state_.committed;
    state_.committed = slot;

    cudaGraph_t graph = nullptr;
    HF_CUDA_CHECK(cudaStreamBeginCapture(stream_compute_, cudaStreamCaptureModeRelaxed));

    // Full 40-layer M=1 decode graph reading d_m1_packet_ (embed, ngram_rows, past_len)!
    launch_expand_streams_bf16_to_f32(d_m1_packet_->embed, d_streams_, 1, stream_compute_);

    const float* pend_y = nullptr;
    const float* pend_post = nullptr;
    float* cur_post = d_post_a_;
    float* alt_post = d_post_b_;

    for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
        if (l == ModelConfig::PLE_LAYER_IDX) {
            if (pend_y != nullptr) {
                launch_gated_residual_apply(d_streams_, pend_y, pend_post, 1, stream_compute_);
                pend_y = nullptr;
                pend_post = nullptr;
            }
            launch_ple_engram_forward(
                d_streams_, weights_.ple,
                d_m1_packet_->ngram_rows, d_m1_seq16_, d_m1_seq16_, ModelConfig::PLE_NUM_HEADS,
                state_, /*speculative_verify=*/false,
                d_work_scratch_, cublas_, 1, stream_compute_);
        }

        const auto& lw = weights_.layers[l];
        launch_gated_residual_mix(
            d_streams_, lw.attn_hc, pend_y, pend_post,
            d_mixed_, cur_post, d_work_scratch_, cublas_, 1, stream_compute_);

        if (lw.is_qsa) {
            launch_qsa_forward(
                d_mixed_, lw.qsa, ModelConfig::qsa_layer_ordinal(l),
                kv_, /*past_len=*/0, d_sublayer_y_, d_work_scratch_, 1, stream_compute_,
                &d_m1_packet_->past_len, /*force_sparse_graph=*/(is_sparse != 0),
                nullptr, false, nullptr, tier2_kv_.enabled ? &tier2_kv_ : nullptr);
        } else {
            launch_gdn_forward(
                d_mixed_, lw.gdn, ModelConfig::gdn_layer_ordinal(l),
                state_, /*speculative_verify=*/false,
                d_sublayer_y_, d_work_scratch_, cublas_, 1, stream_compute_,
                stream_aux_, ev_fork_, ev_join_);
        }
        pend_y = d_sublayer_y_;
        pend_post = cur_post;
        std::swap(cur_post, alt_post);

        launch_gated_residual_mix(
            d_streams_, lw.mlp_hc, pend_y, pend_post,
            d_mixed_, cur_post, d_work_scratch_, cublas_, 1, stream_compute_);

        launch_moe_forward(d_mixed_, lw.moe, d_sublayer_y_, d_work_scratch_, 1, stream_compute_,
                           stream_aux_, ev_fork_, ev_join_);
        pend_y = d_sublayer_y_;
        pend_post = cur_post;
        std::swap(cur_post, alt_post);
    }

    launch_gated_residual_mix(
        d_streams_, weights_.final_mixer, pend_y, pend_post,
        d_mixed_, nullptr, d_work_scratch_, cublas_, 1, stream_compute_);
    HF_CUDA_CHECK(cudaMemcpyAsync(d_last_mixed_, d_mixed_,
                                  ModelConfig::HIDDEN_SIZE * sizeof(half),
                                  cudaMemcpyDeviceToDevice, stream_compute_));
    launch_exl3_linear(d_mixed_, d_work_scratch_, weights_.lm_head, d_logits_, nullptr, 1, stream_compute_);
    if (weights_.lm_head_lora.loaded) {
        launch_lm_head_lora_add(d_mixed_, weights_.lm_head_lora, d_logits_, d_work_scratch_, 1, stream_compute_);
    }
    launch_fast_argmax_vocab(d_logits_, d_work_scratch_, d_argmax_out_, ModelConfig::VOCAB_SIZE, stream_compute_);

    HF_CUDA_CHECK(cudaStreamEndCapture(stream_compute_, &graph));
    HF_CUDA_CHECK(cudaGraphInstantiate(&graph_m1_exec_[slot][is_sparse], graph, nullptr, nullptr, 0));
    HF_CUDA_CHECK(cudaGraphDestroy(graph));

    state_.committed = saved_committed;
}

void HyperFoldEngine::release() {
    clear_mrope_positions();
    if (d_mrope_table_) { cudaFree(d_mrope_table_); d_mrope_table_ = nullptr; mrope_cap_ = 0; }
    rolling_checkpoint_.clear();
    destroy_m1_graphs();
    for (int i = 0; i < M1_PKT_RING; ++i) {
        if (ev_m1_dma_[i]) { cudaEventDestroy(ev_m1_dma_[i]); ev_m1_dma_[i] = nullptr; }
    }
    if (h_dfly_pkt_) { cudaFreeHost(h_dfly_pkt_); h_dfly_pkt_ = nullptr; }
    if (h_mtp_pkt_) { cudaFreeHost(h_mtp_pkt_); h_mtp_pkt_ = nullptr; }
    if (h_ver_pkt_) { cudaFreeHost(h_ver_pkt_); h_ver_pkt_ = nullptr; }
    if (h_m1_packet_) { cudaFreeHost(h_m1_packet_); h_m1_packet_ = nullptr; }
    if (cublas_) { cublasDestroy(cublas_); cublas_ = nullptr; }
    if (ev_fork_) { cudaEventDestroy(ev_fork_); ev_fork_ = nullptr; }
    if (ev_join_) { cudaEventDestroy(ev_join_); ev_join_ = nullptr; }
    if (ev_ple_done_) { cudaEventDestroy(ev_ple_done_); ev_ple_done_ = nullptr; }
    ple_dma_in_flight_ = false;
    if (stream_aux_) { cudaStreamDestroy(stream_aux_); stream_aux_ = nullptr; }
    if (stream_compute_) { cudaStreamDestroy(stream_compute_); stream_compute_ = nullptr; }
    tier2_kv_.destroy();
    host_dma_.release();
    arena_.release();
    d_photon_gdn_anchor_f16_ = nullptr;
    has_photon_gdn_anchor_   = false;
    initialized_ = false;
}

void HyperFoldEngine::disarm_lazy_photon() {
    lazy_active_        = false;
    lazy_comp_start_    = 0;
    lazy_comp_end_      = 0;
    lazy_decode_steps_  = 0;
    lazy_triggers_used_ = 0;
    if (kv_.d_lazy_max_blk != nullptr && stream_compute_ != nullptr) {
        HF_CUDA_CHECK(cudaMemsetAsync(kv_.d_lazy_max_blk, 0, sizeof(int32_t), stream_compute_));
    }
}

void HyperFoldEngine::arm_lazy_photon_from_leaf(
    const int64_t* tokens,
    int total_M,
    const PrefixRingCache::LeafInfo& leaf
) {
    if (kv_.d_exact_blk_mask == nullptr || kv_.d_unexact_blk_hits == nullptr || kv_.d_lazy_max_blk == nullptr) return;
    const int comp_start = leaf.comp_start;
    const int comp_end = leaf.comp_end;
    if (comp_end <= comp_start || (comp_start % 4) != 0 || (comp_end % 4) != 0) return;
    const int blk_lo = comp_start / 4;
    const int blk_hi = comp_end / 4;
    const int total_blks = (total_M + 3) / 4;
    if (blk_hi > total_blks || blk_hi > kv_.max_blocks) return;

    lazy_prompt_tokens_.assign(tokens, tokens + total_M);
    lazy_comp_start_ = comp_start;
    lazy_comp_end_ = comp_end;
    lazy_decode_steps_ = 0;
    lazy_triggers_used_ = 0;
    lazy_active_ = true;

    const int mask_len = std::min(kv_.max_blocks, total_blks);
    lazy_exact_blk_mask_.assign(static_cast<size_t>(mask_len), 1u);
    for (int b = blk_lo; b < blk_hi; ++b) lazy_exact_blk_mask_[b] = 0u;

    const int n_tiles = (comp_end - comp_start) / 48;
    lazy_exact_tiles_.clear();
    for (int i = 0; i < std::min(leaf.n_tiles, PrefixRingCache::MAX_LEAF_TILES); ++i) {
        if (leaf.tiles[i] >= 0 && leaf.tiles[i] < n_tiles) lazy_exact_tiles_.push_back(leaf.tiles[i]);
    }
    std::sort(lazy_exact_tiles_.begin(), lazy_exact_tiles_.end());
    lazy_exact_tiles_.erase(std::unique(lazy_exact_tiles_.begin(), lazy_exact_tiles_.end()), lazy_exact_tiles_.end());

    std::vector<int32_t> replay_starts;
    std::vector<uint32_t> replay_is_head;
    if (!lazy_exact_tiles_.empty()) {
        const int max_spans_batch = std::min(32, std::max(1, cfg_.max_prefill_chunk / 64));
        build_seeded_islands_from_tiles(
            lazy_exact_tiles_, comp_start, comp_end - comp_start, max_spans_batch,
            replay_starts, replay_is_head, &lazy_exact_blk_mask_);
    }

    HF_CUDA_CHECK(cudaMemcpyAsync(
        kv_.d_exact_blk_mask, lazy_exact_blk_mask_.data(),
        static_cast<size_t>(mask_len) * sizeof(uint8_t), cudaMemcpyHostToDevice, stream_compute_));
    HF_CUDA_CHECK(cudaMemsetAsync(
        kv_.d_unexact_blk_hits + blk_lo, 0,
        static_cast<size_t>(blk_hi - blk_lo) * sizeof(uint32_t), stream_compute_));
    const int32_t max_b = blk_hi;
    HF_CUDA_CHECK(cudaMemcpyAsync(
        kv_.d_lazy_max_blk, &max_b, sizeof(int32_t), cudaMemcpyHostToDevice, stream_compute_));

    if (!replay_starts.empty()) {
        const size_t gdn_st_bytes = ModelConfig::NUM_GDN_LAYERS * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS * sizeof(float);
        const size_t gdn_cv_bytes = ModelConfig::NUM_GDN_LAYERS * DualSlotRecurrentState::GDN_LAYER_CONV_HALFS * sizeof(half);
        const size_t ple_cv_bytes = DualSlotRecurrentState::PLE_CONV_HALFS * sizeof(half);
        const size_t idx_raw_bytes = ModelConfig::NUM_QSA_LAYERS * 4ULL * ModelConfig::QSA_IDX_HEAD_DIM * sizeof(half);
        const int c_slot = state_.committed;
        const int w_slot = state_.working;
        HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_state[w_slot], state_.gdn_state[c_slot], gdn_st_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
        HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_conv[w_slot], state_.gdn_conv[c_slot], gdn_cv_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
        HF_CUDA_CHECK(cudaMemcpyAsync(state_.ple_conv[w_slot], state_.ple_conv[c_slot], ple_cv_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
        HF_CUDA_CHECK(cudaMemcpyAsync(kv_.idx_raw_saved, kv_.idx_raw, idx_raw_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
        const int64_t saved_ple_ids[2] = {state_.ple_last_ids[0], state_.ple_last_ids[1]};
        const int saved_kv_len = kv_.seq_len;

        refresh_compressed_spans_exact(
            lazy_prompt_tokens_.data(), replay_starts.data(), replay_is_head.data(),
            static_cast<int>(replay_starts.size()), 16);

        HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_state[c_slot], state_.gdn_state[w_slot], gdn_st_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
        HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_conv[c_slot], state_.gdn_conv[w_slot], gdn_cv_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
        HF_CUDA_CHECK(cudaMemcpyAsync(state_.ple_conv[c_slot], state_.ple_conv[w_slot], ple_cv_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
        HF_CUDA_CHECK(cudaMemcpyAsync(kv_.idx_raw, kv_.idx_raw_saved, idx_raw_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
        state_.ple_last_ids[0] = saved_ple_ids[0];
        state_.ple_last_ids[1] = saved_ple_ids[1];
        kv_.seq_len = saved_kv_len;
    }
}

void HyperFoldEngine::resolve_photon_anchor(const int64_t* tokens, int comp_start) {
    has_photon_gdn_anchor_ = false;
    if (d_photon_gdn_anchor_f16_ == nullptr || comp_start <= 0) return;
    const size_t anchor_elems = static_cast<size_t>(ModelConfig::NUM_GDN_LAYERS) *
                                DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS;
    auto convert = [&](const float* src) {
        trace_f32_to_f16_kernel<<<static_cast<unsigned int>((anchor_elems + 255) / 256), 256, 0, stream_compute_>>>(
            src, d_photon_gdn_anchor_f16_, anchor_elems);
    };

    bool resolved = false;
    if ((comp_start % PrefixRingCache::BLOCK_TOKENS) == 0 &&
        prefix_ring_.copy_gdn_state(
            PrefixRingCache::chain_hash(tokens, comp_start / PrefixRingCache::BLOCK_TOKENS),
            state_.gdn_state[state_.working], stream_compute_)) {
        convert(state_.gdn_state[state_.working]);
        resolved = true;
    } else if (comp_start <= kMaxFrontRebuild) {
        forward_tokens(tokens, comp_start, /*compute_logits=*/false, nullptr);
        convert(state_.gdn_state[state_.committed]);
        resolved = true;
    }

    if (resolved) {
        // Resolve before restore_prefix overwrites state and shares the compute scratch.
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
        has_photon_gdn_anchor_ = true;
    }
}

void HyperFoldEngine::reset_state() {
    disarm_lazy_photon();
    has_photon_gdn_anchor_ = false;
    state_.reset(stream_compute_);
    kv_.reset();
    mtp_kv_.reset();
    mtp_rolling_saturated_ = false;
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
    ple_dma_in_flight_ = false;
}

void HyperFoldEngine::set_visual_embedding_override(int64_t image_pad_id,
                                                    int64_t video_pad_id,
                                                    std::vector<float> rows) {
    host_dma_.set_visual_embedding_override(image_pad_id, video_pad_id, std::move(rows));
}

void HyperFoldEngine::clear_visual_embedding_override() {
    host_dma_.clear_visual_embedding_override();
}

void HyperFoldEngine::set_mrope_positions(const std::vector<int32_t>& pos3) {
    if (pos3.empty() || pos3.size() % 3 != 0)
        throw std::runtime_error("set_mrope_positions: expected [M][3] positions");
    const size_t n = pos3.size();
    if (n > mrope_cap_) {
        if (d_mrope_table_) HF_CUDA_CHECK(cudaFree(d_mrope_table_));
        d_mrope_table_ = nullptr;
        mrope_cap_ = 0;
        void* p = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&p, n * sizeof(int32_t)));
        d_mrope_table_ = static_cast<int32_t*>(p);
        mrope_cap_ = n;
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(d_mrope_table_, pos3.data(), n * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream_compute_));
    int32_t max_pos = 0;
    for (int32_t v : pos3) {
        if (v > max_pos) max_pos = v;
    }
    const int32_t count = static_cast<int32_t>(n / 3);
    const int32_t delta = max_pos + 1 - count;
    qsa_set_rope_override(d_mrope_table_, count, delta);
}

void HyperFoldEngine::clear_mrope_positions() {
    if (d_mrope_table_ == nullptr) return;
    qsa_set_rope_override(nullptr, 0, 0);
}

void HyperFoldEngine::check_cancel() {
    if (!cancel_ || !cancel_()) return;
    // Drain queued HIP work before unwinding request-owned host buffers and DMA inputs.
    if (stream_compute_ != nullptr) {
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
    }
    ple_dma_in_flight_ = false;
    throw RequestCancelled();
}

const float* HyperFoldEngine::forward_tokens(
    const int64_t* tokens,
    int M,
    bool compute_logits,
    const ForwardDebugHooks* hooks,
    const QsaPhotonCoarseHooks* qsa_probe_hooks
) {
    if (!initialized_ || M <= 0) return nullptr;
    const int current_len = cfg_.photon_rolling_kv ? kv_.logical_seq_len : kv_.seq_len;
    if (current_len + M > total_context_capacity()) {
        throw std::runtime_error("QSA KV cache capacity exceeded (" +
                                 std::to_string(current_len + M) + " > " +
                                 std::to_string(total_context_capacity()) + ")");
    }
    check_cancel();
    last_fwd_computed_argmax_ = false;

    // ULTRA-FAST M=1 STATIC CUDA GRAPH PATH (1 x 5KB H2D DMA + 1 x cudaGraphLaunch = ZERO launch gaps!)
    // Note: when Tier-2 Cold KV is active past VRAM cap, fall back to eager M=1 so score_stride adapts cleanly!
    if (M == 1 && compute_logits && hooks == nullptr && use_m1_cuda_graph_ &&
        !cfg_.photon_rolling_kv && host_dma_.has_disjoint_heads() && kv_.seq_len + 1 <= kv_.max_tokens) {
        const int pkt_idx = m1_pkt_cursor_;
        m1_pkt_cursor_ = (m1_pkt_cursor_ + 1) & (M1_PKT_RING - 1);
        HF_CUDA_CHECK(cudaEventSynchronize(ev_m1_dma_[pkt_idx]));
        M1InputPacket* h_pkt = &h_m1_packet_[pkt_idx];

        int64_t hist3[3] = { state_.ple_last_ids[0], state_.ple_last_ids[1], tokens[0] };
        host_dma_.pack_m1_token_host(hist3, h_pkt->embed, h_pkt->ngram_rows);
        h_pkt->past_len = kv_.seq_len;

        const int slot = state_.committed;
        const int is_sparse = (kv_.seq_len >= ModelConfig::QSA_SPARSE_THRESHOLD) ? 1 : 0;
        if (graph_m1_exec_[slot][is_sparse] == nullptr) {
            capture_m1_graph(slot, is_sparse);
        }

        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_m1_packet_, h_pkt, sizeof(M1InputPacket), cudaMemcpyHostToDevice, stream_compute_));
        HF_CUDA_CHECK(cudaEventRecord(ev_m1_dma_[pkt_idx], stream_compute_));
        HF_CUDA_CHECK(cudaGraphLaunch(graph_m1_exec_[slot][is_sparse], stream_compute_));

        kv_.seq_len += 1;
        state_.ple_last_ids[0] = hist3[1];
        state_.ple_last_ids[1] = hist3[2];
        last_fwd_computed_argmax_ = true;
        if (lazy_active_) maybe_lazy_refresh_decode();
        return d_logits_;
    }

    // Process in chunks up to cfg_.max_prefill_chunk (512)
    int offset = 0;
    const float* last_logits_ptr = nullptr;

    while (offset < M) {
        check_cancel();
        const int chunk = std::min(M - offset, cfg_.max_prefill_chunk);
        prepare_rolling_kv_for_append(chunk);
        const bool is_last_chunk = (offset + chunk == M);
        const int past_len = kv_.seq_len;

        // Build 2-token PLE history prefix + current chunk tokens
        std::vector<int64_t> hist(static_cast<size_t>(2 + chunk));
        hist[0] = state_.ple_last_ids[0];
        hist[1] = state_.ple_last_ids[1];
        for (int i = 0; i < chunk; ++i) hist[2 + i] = tokens[offset + i];

        // Wait until previous chunk's L1.ple has finished consuming d_embed_stage_ & d_ngram_rows_
        // before overwriting pinned host/device staging buffers (prevents async DMA race!).
        if (ple_dma_in_flight_) {
            HF_CUDA_CHECK(cudaEventSynchronize(ev_ple_done_));
            ple_dma_in_flight_ = false;
        }
        // 1. Kick off async PCIe Gen4 DMA on high-priority side-stream (Embed + 1,056 B/tok EXL3 Engram)
        const int num_unique = host_dma_.prefetch_tokens_async(
            hist.data(), /*ctx_len=*/2, chunk,
            d_embed_stage_, d_ngram_rows_, d_ngram_inv_, d_ngram_heads_, /*fetch_embed=*/true);

        // Wait for embed_tokens (tiny 4 KB/tok, already first in stream_dma; full sync before PLE happens after L0)
        // Note: For M=1, embed + ngram together is 5.1 KB (~0.3 us PCIe!).
        host_dma_.wait_dma_on_stream(stream_compute_);

        if (hooks && hooks->on_snap) {
            HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
            // Convert bf16 embed to float for debug hook if needed
            hooks->on_snap("embed_tokens", d_embed_stage_, static_cast<size_t>(chunk) * ModelConfig::HIDDEN_SIZE, true);
        }

        // 2. Expand BF16 embeddings -> 4 FP32 residual streams [chunk, 4, 2048]
        launch_expand_streams_bf16_to_f32(d_embed_stage_, d_streams_, chunk, stream_compute_);
        if (hooks && hooks->on_snap) {
            HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
            hooks->on_snap("hc_expand", d_streams_, static_cast<size_t>(chunk) * ModelConfig::HC_FLAT_DIM, false);
        }

        // Track deferred residual update (y_prev, post_prev) folded into next GatedResidual mix!
        const float* pend_y = nullptr;
        const float* pend_post = nullptr;
        float* cur_post = d_post_a_;
        float* alt_post = d_post_b_;

        // 3. Run all 40 backbone layers!
        for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
            // PLE executes BEFORE 0-indexed Layer 1 (flush any deferred L0 residual update first!)
            if (l == ModelConfig::PLE_LAYER_IDX) {
                if (pend_y != nullptr) {
                    launch_gated_residual_apply(d_streams_, pend_y, pend_post, chunk, stream_compute_);
                    pend_y = nullptr;
                    pend_post = nullptr;
                }
                launch_ple_engram_forward(
                    d_streams_, weights_.ple,
                    d_ngram_rows_, d_ngram_heads_, d_ngram_inv_, num_unique,
                    state_, /*speculative_verify=*/false,
                    d_work_scratch_, cublas_, chunk, stream_compute_);
                HF_CUDA_CHECK(cudaEventRecord(ev_ple_done_, stream_compute_));
                ple_dma_in_flight_ = true;

                if (hooks && hooks->on_snap) {
                    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
                    hooks->on_snap("layers.1.ple", d_streams_, static_cast<size_t>(chunk) * ModelConfig::HC_FLAT_DIM, false);
                }
            }

            const auto& lw = weights_.layers[l];

            // --- Sublayer A: Attn / GDN ---
            launch_gated_residual_mix(
                d_streams_, lw.attn_hc, pend_y, pend_post,
                d_mixed_, cur_post, d_work_scratch_, cublas_, chunk, stream_compute_);

            if (lw.is_qsa) {
                QsaPhotonCoarseHooks chunk_probe{};
                const QsaPhotonCoarseHooks* qh_ptr = nullptr;
                if (qsa_probe_hooks && qsa_probe_hooks->probe_blk_excess != nullptr &&
                    (offset + chunk) > qsa_probe_hooks->probe_m_start) {
                    chunk_probe.probe_blk_excess    = qsa_probe_hooks->probe_blk_excess;
                    chunk_probe.probe_blk_start     = qsa_probe_hooks->probe_blk_start;
                    chunk_probe.probe_prefix_blocks = qsa_probe_hooks->probe_prefix_blocks;
                    chunk_probe.probe_m_start       = std::max(0, qsa_probe_hooks->probe_m_start - offset);
                    qh_ptr = &chunk_probe;
                }
                launch_qsa_forward(
                    d_mixed_, lw.qsa, ModelConfig::qsa_layer_ordinal(l),
                    kv_, past_len, d_sublayer_y_, d_work_scratch_, chunk, stream_compute_,
                    nullptr, false, cublas_, false, qh_ptr, tier2_kv_.enabled ? &tier2_kv_ : nullptr);
            } else {
                launch_gdn_forward(
                    d_mixed_, lw.gdn, ModelConfig::gdn_layer_ordinal(l),
                    state_, /*speculative_verify=*/false,
                    d_sublayer_y_, d_work_scratch_, cublas_, chunk, stream_compute_);
            }
            pend_y = d_sublayer_y_;
            pend_post = cur_post;
            std::swap(cur_post, alt_post);

            // --- Sublayer B: 256-Expert MoE + Shared Expert ---
            launch_gated_residual_mix(
                d_streams_, lw.mlp_hc, pend_y, pend_post,
                d_mixed_, cur_post, d_work_scratch_, cublas_, chunk, stream_compute_);

            launch_moe_forward(d_mixed_, lw.moe, d_sublayer_y_, d_work_scratch_, chunk, stream_compute_);
            pend_y = d_sublayer_y_;
            pend_post = cur_post;
            std::swap(cur_post, alt_post);

            if (hooks && hooks->on_snap && (l == 0 || l == 1 || l == 2 || l == 3 || l == 39)) {
                launch_gated_residual_apply(d_streams_, pend_y, pend_post, chunk, stream_compute_);
                pend_y = nullptr;
                pend_post = nullptr;
                HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
                char nm[32];
                std::snprintf(nm, sizeof(nm), "layers.%d", l);
                hooks->on_snap(nm, d_streams_, static_cast<size_t>(chunk) * ModelConfig::HC_FLAT_DIM, false);
            }
        }

        // Flush final residual apply before final combine-less hyper_connection_mixer
        if (is_last_chunk && compute_logits) {
            launch_gated_residual_mix(
                d_streams_, weights_.final_mixer, pend_y, pend_post,
                d_mixed_, nullptr, d_work_scratch_, cublas_, chunk, stream_compute_);

            if (hooks && hooks->on_snap) {
                HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
                hooks->on_snap("hyper_connection_mixer", d_mixed_, static_cast<size_t>(chunk) * ModelConfig::HIDDEN_SIZE, true);
            }

            // Project ONLY the last token through 6-bpw lm_head (2048 -> 248,320)
            // Save pre-collapse 4-stream stack & post-mixer hidden for drafters (MTP / DFly2)!
            const float* last_streams = d_streams_ + static_cast<size_t>(chunk - 1) * ModelConfig::HC_FLAT_DIM;
            const half*  last_hidden  = d_mixed_   + static_cast<size_t>(chunk - 1) * ModelConfig::HIDDEN_SIZE;
            HF_CUDA_CHECK(cudaMemcpyAsync(d_prev_streams_, last_streams,
                                          ModelConfig::HC_FLAT_DIM * sizeof(float),
                                          cudaMemcpyDeviceToDevice, stream_compute_));
            HF_CUDA_CHECK(cudaMemcpyAsync(d_last_mixed_, last_hidden,
                                          ModelConfig::HIDDEN_SIZE * sizeof(half),
                                          cudaMemcpyDeviceToDevice, stream_compute_));
            launch_exl3_linear(last_hidden, d_work_scratch_, weights_.lm_head, d_logits_, nullptr, 1, stream_compute_);
            if (weights_.lm_head_lora.loaded) {
                launch_lm_head_lora_add(last_hidden, weights_.lm_head_lora, d_logits_, d_work_scratch_, 1, stream_compute_);
            }
            last_logits_ptr = d_logits_;
        } else if (pend_y != nullptr) {
            launch_gated_residual_apply(d_streams_, pend_y, pend_post, chunk, stream_compute_);
        }

        // Advance committed state & PLE 2-token history
        kv_.seq_len += chunk;
        if (cfg_.photon_rolling_kv) kv_.logical_seq_len += chunk;
        state_.ple_last_ids[0] = hist[chunk];
        state_.ple_last_ids[1] = hist[chunk + 1];
        offset += chunk;
    }

    return last_logits_ptr;
}

void HyperFoldEngine::forward_chunk_all_hidden(const int64_t* tokens, int M) {
    if (!initialized_ || M <= 0 || M > cfg_.max_prefill_chunk) {
        throw std::runtime_error("forward_chunk_all_hidden: invalid M");
    }
    if (cfg_.photon_rolling_kv && kv_.logical_seq_len + M > total_context_capacity()) {
        throw std::runtime_error("forward_chunk_all_hidden: rolling KV context capacity exceeded");
    }
    prepare_rolling_kv_for_append(M);
    const int past_len = kv_.seq_len;
    std::vector<int64_t> hist(static_cast<size_t>(2 + M));
    hist[0] = state_.ple_last_ids[0];
    hist[1] = state_.ple_last_ids[1];
    for (int i = 0; i < M; ++i) hist[2 + i] = tokens[i];

    if (ple_dma_in_flight_) {
        HF_CUDA_CHECK(cudaEventSynchronize(ev_ple_done_));
        ple_dma_in_flight_ = false;
    }
    const int num_unique = host_dma_.prefetch_tokens_async(
        hist.data(), 2, M, d_embed_stage_, d_ngram_rows_, d_ngram_inv_, d_ngram_heads_, true);
    host_dma_.wait_dma_on_stream(stream_compute_);

    launch_expand_streams_bf16_to_f32(d_embed_stage_, d_streams_, M, stream_compute_);
    const float* pend_y = nullptr;
    const float* pend_post = nullptr;
    float* cur_post = d_post_a_;
    float* alt_post = d_post_b_;

    for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
        if (l == ModelConfig::PLE_LAYER_IDX) {
            if (pend_y != nullptr) {
                launch_gated_residual_apply(d_streams_, pend_y, pend_post, M, stream_compute_);
                pend_y = nullptr;
                pend_post = nullptr;
            }
            launch_ple_engram_forward(
                d_streams_, weights_.ple,
                d_ngram_rows_, d_ngram_heads_, d_ngram_inv_, num_unique,
                state_, false, d_work_scratch_, cublas_, M, stream_compute_);
            HF_CUDA_CHECK(cudaEventRecord(ev_ple_done_, stream_compute_));
            ple_dma_in_flight_ = true;
        }
        const auto& lw = weights_.layers[l];
        launch_gated_residual_mix(
            d_streams_, lw.attn_hc, pend_y, pend_post,
            d_mixed_, cur_post, d_work_scratch_, cublas_, M, stream_compute_);
        if (lw.is_qsa) {
            launch_qsa_forward(
                d_mixed_, lw.qsa, ModelConfig::qsa_layer_ordinal(l),
                kv_, past_len, d_sublayer_y_, d_work_scratch_, M, stream_compute_,
                nullptr, false, cublas_, false);
        } else {
            launch_gdn_forward(
                d_mixed_, lw.gdn, ModelConfig::gdn_layer_ordinal(l),
                state_, false, d_sublayer_y_, d_work_scratch_, cublas_, M, stream_compute_);
        }
        pend_y = d_sublayer_y_;
        pend_post = cur_post;
        std::swap(cur_post, alt_post);

        launch_gated_residual_mix(
            d_streams_, lw.mlp_hc, pend_y, pend_post,
            d_mixed_, cur_post, d_work_scratch_, cublas_, M, stream_compute_);
        launch_moe_forward(d_mixed_, lw.moe, d_sublayer_y_, d_work_scratch_, M, stream_compute_);
        pend_y = d_sublayer_y_;
        pend_post = cur_post;
        std::swap(cur_post, alt_post);
    }

    launch_gated_residual_mix(
        d_streams_, weights_.final_mixer, pend_y, pend_post,
        d_mixed_, nullptr, d_work_scratch_, cublas_, M, stream_compute_);
    kv_.seq_len += M;
    if (cfg_.photon_rolling_kv) kv_.logical_seq_len += M;
    state_.ple_last_ids[0] = hist[M];
    state_.ple_last_ids[1] = hist[M + 1];
}

const float* HyperFoldEngine::prefill_rolling_hybrid_exact_fallback(
    const int64_t* tokens,
    int num_tokens,
    bool compute_logits,
    bool save_imprints
) {
    if (tokens == nullptr || num_tokens <= 0) return nullptr;
    const bool checkpoint_enabled = cfg_.alloc_prefix_ring && save_imprints;
    const bool checkpoint_useful = checkpoint_enabled && num_tokens - 1 >= PrefixRingCache::BLOCK_TOKENS;
    bool saved = false;
    const float* logits = nullptr;
    if (checkpoint_useful) {
        forward_tokens(tokens, num_tokens - 1, /*compute_logits=*/false, nullptr);
        saved = rolling_checkpoint_.capture(
            tokens, num_tokens - 1, num_tokens, /*learned_prefix_tokens=*/0,
            kv_.seq_len, kv_.compressed_prefix_len, state_, kv_, stream_compute_);
        logits = forward_tokens(tokens + num_tokens - 1, 1, compute_logits, nullptr);
    } else {
        logits = forward_tokens(tokens, num_tokens, compute_logits, nullptr);
    }

    const char* checkpoint = !checkpoint_enabled ? "disabled"
        : !checkpoint_useful ? "kept"
        : saved ? "saved" : "unavailable";
    std::fprintf(stderr,
                 "[PHOTON rolling hybrid] cold exact fallback: learned=0 exact-tail=%d checkpoint=%s\n",
                 kv_.seq_len - kv_.compressed_prefix_len, checkpoint);
    return logits;
}

int HyperFoldEngine::prefill_with_prefix_cache(
    const int64_t* tokens,
    int M,
    bool compute_logits,
    bool save_imprints,
    bool use_prefix_cache
) {
    if (!initialized_ || M <= 0) return 0;
    check_cancel();
    reset_state();

    if (!use_prefix_cache) save_imprints = false;

    int restored = 0;
    const bool photon_rolling_hybrid = use_prefix_cache && is_photon_rolling_hybrid(cfg_) && photon_.loaded;
    if (photon_rolling_hybrid && cfg_.alloc_prefix_ring) {
        RollingHybridCheckpoint::SnapshotInfo snapshot{};
        if (rolling_checkpoint_.restore_if_prefix_matches(
                tokens, M, state_, kv_, stream_compute_, snapshot)) {
            kv_.seq_len = snapshot.physical_len;
            kv_.logical_seq_len = snapshot.logical_len;
            kv_.compressed_prefix_len = snapshot.compressed_prefix_len;
            restored = snapshot.logical_len;

            const int before_final = M - 1 - restored;
            bool saved = false;
            if (save_imprints && before_final > 0) {
                forward_tokens(tokens + restored, before_final, /*compute_logits=*/false, nullptr);
                saved = rolling_checkpoint_.capture(
                    tokens, M - 1, M, snapshot.learned_prefix_tokens,
                    kv_.seq_len, kv_.compressed_prefix_len, state_, kv_, stream_compute_);
                forward_tokens(tokens + M - 1, 1, compute_logits, nullptr);
            } else {
                forward_tokens(tokens + restored, M - restored, compute_logits, nullptr);
            }
            const int exact_tail = kv_.seq_len - kv_.compressed_prefix_len;
            const int rolled_logical = 8 * kv_.compressed_prefix_len - snapshot.learned_prefix_tokens;
            std::fprintf(stderr,
                         "[PHOTON rolling hybrid] checkpoint hit: learned=%d rolling-compressed=%d exact-tail=%d restored=%d appended=%d checkpoint=%s\n",
                         snapshot.learned_prefix_tokens, rolled_logical, exact_tail, restored, M - restored,
                         saved ? "updated" : "kept");
            return restored;
        }
    }

    if (photon_rolling_hybrid) {
        if (M >= cfg_.photon_threshold) {
            prefill_photon_post_l2_range(tokens, M, 0, compute_logits, save_imprints);
        } else {
            prefill_rolling_hybrid_exact_fallback(tokens, M, compute_logits, save_imprints);
        }
        return 0;
    }

    Hash128 cur_hash{};
    PrefixRingCache::LeafInfo leaf{};
    if (use_prefix_cache && prefix_ring_.enabled() && M > PrefixRingCache::BLOCK_TOKENS) {
        Hash128 hit_hash{};
        const int lookup_len = cfg_.photon_rolling_kv
            ? static_cast<int>(std::min<std::int64_t>(
                  M, static_cast<std::int64_t>(cfg_.rolling_kv_tail_tokens) + 1))
            : M;
        int hit_len = prefix_ring_.lookup_longest_prefix(tokens, lookup_len, hit_hash);
        if (hit_len > 0) {
            if (photon_.loaded && !cfg_.photon_mode_b && prefix_ring_.leaf_info(hit_hash, leaf) &&
                leaf.comp_end > leaf.comp_start) {
                resolve_photon_anchor(tokens, leaf.comp_start);
                check_cancel();
            }
            restored = prefix_ring_.restore_prefix(
                hit_hash, state_, kv_, d_work_scratch_, host_dma_.dma_stream(), stream_compute_, &leaf);
            check_cancel();
            if (restored > 0) cur_hash = hit_hash;
        }
    }

    const bool leaf_has_compressed_middle =
        restored > 0 && photon_.loaded && !cfg_.photon_mode_b && leaf.comp_end > leaf.comp_start;
    if (leaf_has_compressed_middle) arm_lazy_photon_from_leaf(tokens, M, leaf);

    const char* dsa_env = std::getenv("HF_PHOTON_DSA");
    const bool dsa_enabled = !cfg_.photon_mode_b && dsa_env != nullptr && std::atoi(dsa_env) != 0;
    const bool dsa_warm_turn = dsa_enabled && leaf_has_compressed_middle && compute_logits;
    if (dsa_warm_turn && lazy_active_ && M - restored > 4) {
        static const int turn_budget = []() {
            const char* s = std::getenv("HF_PHOTON_DSA_TURN_BUDGET");
            return s ? std::max(0, std::atoi(s)) : 108;
        }();
        static const bool dsa_debug = std::getenv("HF_PHOTON_DSA_DEBUG") != nullptr;
        const int comp_len = lazy_comp_end_ - lazy_comp_start_;
        const int n_tiles = comp_len / 48;
        if (n_tiles > 0 && static_cast<int>(lazy_prompt_tokens_.size()) >= lazy_comp_end_) {
            std::vector<uint8_t> already(static_cast<size_t>(n_tiles), 0u);
            for (int t : lazy_exact_tiles_) if (t >= 0 && t < n_tiles) already[t] = 1u;
            const std::vector<int> new_tiles = photon_dsa_select_segments(
                lazy_prompt_tokens_.data(), lazy_comp_start_, comp_len,
                tokens + restored, M - restored,
                already, turn_budget, /*is_warm_turn=*/true, dsa_debug);
            if (!new_tiles.empty()) {
                check_cancel();
                std::vector<int32_t> starts;
                std::vector<uint32_t> is_head;
                const int max_spans_batch = std::min(32, std::max(1, cfg_.max_prefill_chunk / 64));
                build_seeded_islands_from_tiles(
                    new_tiles, lazy_comp_start_, comp_len, max_spans_batch,
                    starts, is_head, &lazy_exact_blk_mask_);
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    kv_.d_exact_blk_mask, lazy_exact_blk_mask_.data(),
                    lazy_exact_blk_mask_.size() * sizeof(uint8_t), cudaMemcpyHostToDevice, stream_compute_));

                const size_t gdn_st_bytes = ModelConfig::NUM_GDN_LAYERS * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS * sizeof(float);
                const size_t gdn_cv_bytes = ModelConfig::NUM_GDN_LAYERS * DualSlotRecurrentState::GDN_LAYER_CONV_HALFS * sizeof(half);
                const size_t ple_cv_bytes = DualSlotRecurrentState::PLE_CONV_HALFS * sizeof(half);
                const size_t idx_raw_bytes = ModelConfig::NUM_QSA_LAYERS * 4ULL * ModelConfig::QSA_IDX_HEAD_DIM * sizeof(half);
                const int c_slot = state_.committed;
                const int w_slot = state_.working;
                HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_state[w_slot], state_.gdn_state[c_slot], gdn_st_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
                HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_conv[w_slot], state_.gdn_conv[c_slot], gdn_cv_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
                HF_CUDA_CHECK(cudaMemcpyAsync(state_.ple_conv[w_slot], state_.ple_conv[c_slot], ple_cv_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
                HF_CUDA_CHECK(cudaMemcpyAsync(kv_.idx_raw_saved, kv_.idx_raw, idx_raw_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
                const int64_t saved_ple_ids[2] = {state_.ple_last_ids[0], state_.ple_last_ids[1]};
                const int saved_kv_len = kv_.seq_len;

                refresh_compressed_spans_exact(
                    lazy_prompt_tokens_.data(), starts.data(), is_head.data(),
                    static_cast<int>(starts.size()), 16);

                HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_state[c_slot], state_.gdn_state[w_slot], gdn_st_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
                HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_conv[c_slot], state_.gdn_conv[w_slot], gdn_cv_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
                HF_CUDA_CHECK(cudaMemcpyAsync(state_.ple_conv[c_slot], state_.ple_conv[w_slot], ple_cv_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
                HF_CUDA_CHECK(cudaMemcpyAsync(kv_.idx_raw, kv_.idx_raw_saved, idx_raw_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
                state_.ple_last_ids[0] = saved_ple_ids[0];
                state_.ple_last_ids[1] = saved_ple_ids[1];
                kv_.seq_len = saved_kv_len;

                lazy_exact_tiles_.insert(lazy_exact_tiles_.end(), new_tiles.begin(), new_tiles.end());
                std::sort(lazy_exact_tiles_.begin(), lazy_exact_tiles_.end());
                lazy_exact_tiles_.erase(std::unique(lazy_exact_tiles_.begin(), lazy_exact_tiles_.end()), lazy_exact_tiles_.end());
                HF_CUDA_CHECK(cudaMemsetAsync(
                    kv_.d_unexact_blk_hits + lazy_comp_start_ / 4, 0,
                    static_cast<size_t>(lazy_comp_end_ / 4 - lazy_comp_start_ / 4) * sizeof(uint32_t), stream_compute_));
                lazy_decode_steps_ = 0;
                if (dsa_debug) {
                    std::fprintf(stderr, "[PHOTON-DSA] warm tiles=%zu total=%zu/%d query=%d\n",
                                 new_tiles.size(), lazy_exact_tiles_.size(), n_tiles, M - restored);
                }
            }
        }
    }

    // If remaining uncached suffix meets Post-L2 PHOTON threshold and adapter is loaded,
    // use Post-L2 PHOTON; its exact tail captures a restorable 2,048-token leaf.
    if (use_prefix_cache && photon_.loaded && (M - restored) >= cfg_.photon_threshold && !leaf_has_compressed_middle) {
        prefill_photon_post_l2_range(tokens, M, restored, compute_logits, save_imprints);
        return restored;
    }

    constexpr int kLazyFirstBurstTail = 128;

    int pos = restored;
    while (pos < M) {
        // Align chunk end to 2,048-token prefix ring boundary when saving imprints!
        int next_boundary = ((pos / PrefixRingCache::BLOCK_TOKENS) + 1) * PrefixRingCache::BLOCK_TOKENS;
        int end_pos = (save_imprints && prefix_ring_.enabled() && next_boundary < M &&
                       (!cfg_.photon_rolling_kv || next_boundary <= cfg_.rolling_kv_tail_tokens))
            ? next_boundary : M;
        const bool is_final = (end_pos == M);

        if (is_final && compute_logits && dsa_warm_turn) {
            forward_tokens(tokens + pos, end_pos - pos, true, nullptr);
            if (lazy_active_ && kv_.d_unexact_blk_hits != nullptr) {
                const int blk_lo = lazy_comp_start_ / 4;
                const int blk_hi = std::min(kv_.max_blocks, lazy_comp_end_ / 4);
                if (blk_hi > blk_lo) {
                    HF_CUDA_CHECK(cudaMemsetAsync(kv_.d_unexact_blk_hits + blk_lo, 0,
                                                  static_cast<size_t>(blk_hi - blk_lo) * sizeof(uint32_t), stream_compute_));
                }
                lazy_decode_steps_ = 0;
            }
        } else if (is_final && compute_logits && lazy_active_ && (end_pos - pos) > kLazyFirstBurstTail) {
            const int head_n = (end_pos - pos) - kLazyFirstBurstTail;
            forward_tokens(tokens + pos, head_n, /*compute_logits=*/false, nullptr);
            check_cancel();
            lazy_decode_steps_ = 1;
            maybe_lazy_refresh_decode();
            if (lazy_triggers_used_ == 0) lazy_decode_steps_ = 0;
            forward_tokens(tokens + end_pos - kLazyFirstBurstTail, kLazyFirstBurstTail, true, nullptr);
        } else {
            forward_tokens(tokens + pos, end_pos - pos, is_final && compute_logits, nullptr);
        }

        if (save_imprints && prefix_ring_.enabled() && end_pos == next_boundary &&
            (end_pos < M || cfg_.photon_rolling_kv) &&
            (!cfg_.photon_rolling_kv || end_pos <= cfg_.rolling_kv_tail_tokens)) {
            check_cancel();
            Hash128 parent_h = cur_hash;
            cur_hash = blake3_128_chain(parent_h, tokens + (end_pos - PrefixRingCache::BLOCK_TOKENS),
                                        PrefixRingCache::BLOCK_TOKENS);
            prefix_ring_.capture_boundary(
                parent_h, cur_hash, end_pos, state_, kv_, d_work_scratch_, stream_compute_,
                leaf_has_compressed_middle ? leaf.comp_start : 0,
                leaf_has_compressed_middle ? leaf.comp_end : 0);
            if (leaf_has_compressed_middle && !lazy_exact_tiles_.empty()) {
                prefix_ring_.attach_tiles(cur_hash, lazy_exact_tiles_);
            }
        }
        pos = end_pos;
    }
    return restored;
}

const float* HyperFoldEngine::prefill_photon_post_l2(
    const int64_t* tokens,
    int M,
    bool compute_logits
) {
    return prefill_photon_post_l2_range(tokens, M, 0, compute_logits);
}

void HyperFoldEngine::refresh_compressed_spans_exact(
    const int64_t* full_tokens,
    const int32_t* span_starts_64,
    const uint32_t* span_is_island_head,
    int num_spans,
    int halo_tokens
) {
    if (num_spans <= 0 || full_tokens == nullptr || span_starts_64 == nullptr) return;
    constexpr int SPAN_LEN = 64;
    const Tier2ColdKvPool* t2 = tier2_kv_.enabled ? &tier2_kv_ : nullptr;
    uint8_t* ws = static_cast<uint8_t*>(d_work_scratch_);
    int32_t* d_span_starts = reinterpret_cast<int32_t*>(ws + (352ULL << 20)); // disjoint from [0..340 MiB) scratch!
    const int max_spans_per_batch = std::min(32, std::max(1, cfg_.max_prefill_chunk / SPAN_LEN));

    int s_off = 0;
    while (s_off < num_spans) {
        check_cancel();
        int batch_n = std::min(max_spans_per_batch, num_spans - s_off);
        // Never split a contiguous multi-chunk island across a batch boundary when avoidable!
        if (span_is_island_head != nullptr && (s_off + batch_n) < num_spans &&
            span_is_island_head[s_off + batch_n] == 0u) {
            int cut = batch_n;
            while (cut > 1 && span_is_island_head[s_off + cut] == 0u) {
                --cut;
            }
            if (span_is_island_head[s_off + cut] != 0u) {
                batch_n = cut;
            }
        }
        uint32_t batch_rmask = 0xFFFFFFFFu;
        if (span_is_island_head != nullptr) {
            batch_rmask = 1u; // chunk 0 of each batch always starts from stationary anchor seed!
            for (int i = 1; i < batch_n; ++i) {
                if (span_is_island_head[s_off + i] != 0u) {
                    batch_rmask |= (1u << i);
                }
            }
        }

        const int M_batch = batch_n * SPAN_LEN;
        const int32_t* batch_starts = span_starts_64 + s_off;

        if (ple_dma_in_flight_) {
            HF_CUDA_CHECK(cudaEventSynchronize(ev_ple_done_));
            ple_dma_in_flight_ = false;
        }
        const int num_unique = host_dma_.prefetch_spans_async(
            full_tokens, batch_starts, batch_n, SPAN_LEN,
            d_embed_stage_, d_ngram_rows_, d_ngram_inv_, d_ngram_heads_);
        host_dma_.wait_dma_on_stream(stream_compute_);
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_span_starts, batch_starts, static_cast<size_t>(batch_n) * sizeof(int32_t),
            cudaMemcpyHostToDevice, stream_compute_));

        launch_expand_streams_bf16_to_f32(d_embed_stage_, d_streams_, M_batch, stream_compute_);

        const float* pend_y = nullptr;
        const float* pend_post = nullptr;
        float* cur_post = d_post_a_;
        float* alt_post = d_post_b_;

        int max_end = 0;
        for (int i = 0; i < batch_n; ++i) max_end = std::max(max_end, batch_starts[i] + SPAN_LEN);

        QsaPhotonCoarseHooks span_hooks{};
        span_hooks.span_starts_64   = d_span_starts;
        span_hooks.num_spans_64     = batch_n;
        span_hooks.max_span_end_pos = max_end;
        span_hooks.span_halo_tokens = halo_tokens;
        span_hooks.span_reset_mask  = batch_rmask;

        for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
            if (l == ModelConfig::PLE_LAYER_IDX) {
                if (pend_y != nullptr) {
                    launch_gated_residual_apply(d_streams_, pend_y, pend_post, M_batch, stream_compute_);
                    pend_y = nullptr;
                    pend_post = nullptr;
                }
                launch_ple_engram_forward(
                    d_streams_, weights_.ple,
                    d_ngram_rows_, d_ngram_heads_, d_ngram_inv_, num_unique,
                    state_, /*speculative_verify=*/false,
                    d_work_scratch_, cublas_, M_batch, stream_compute_,
                    /*reset_per_64=*/true, batch_rmask);
                HF_CUDA_CHECK(cudaEventRecord(ev_ple_done_, stream_compute_));
                ple_dma_in_flight_ = true;
            }

            const auto& lw = weights_.layers[l];
            launch_gated_residual_mix(
                d_streams_, lw.attn_hc, pend_y, pend_post,
                d_mixed_, cur_post, d_work_scratch_, cublas_, M_batch, stream_compute_);

            if (lw.is_qsa) {
                launch_qsa_forward(
                    d_mixed_, lw.qsa, ModelConfig::qsa_layer_ordinal(l),
                    kv_, /*past_len=*/0, d_sublayer_y_, d_work_scratch_, M_batch, stream_compute_,
                    nullptr, false, cublas_, false, &span_hooks, t2);
            } else {
                const int gdn_ord = ModelConfig::gdn_layer_ordinal(l);
                const half* s_anchor_l = (has_photon_gdn_anchor_ && d_photon_gdn_anchor_f16_ != nullptr)
                    ? (d_photon_gdn_anchor_f16_ + static_cast<size_t>(gdn_ord) * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS)
                    : nullptr;
                launch_gdn_forward(
                    d_mixed_, lw.gdn, gdn_ord,
                    state_, /*speculative_verify=*/false,
                    d_sublayer_y_, d_work_scratch_, cublas_, M_batch, stream_compute_,
                    nullptr, nullptr, nullptr, nullptr,
                    /*reset_per_64=*/true, batch_rmask, s_anchor_l);
            }
            pend_y = d_sublayer_y_;
            pend_post = cur_post;
            std::swap(cur_post, alt_post);

            if (l + 1 < ModelConfig::NUM_LAYERS) {
                launch_gated_residual_mix(
                    d_streams_, lw.mlp_hc, pend_y, pend_post,
                    d_mixed_, cur_post, d_work_scratch_, cublas_, M_batch, stream_compute_);
                launch_moe_forward(d_mixed_, lw.moe, d_sublayer_y_, d_work_scratch_, M_batch, stream_compute_);
                pend_y = d_sublayer_y_;
                pend_post = cur_post;
                std::swap(cur_post, alt_post);
            }
        }
        s_off += batch_n;
    }
}

void HyperFoldEngine::maybe_lazy_refresh_decode() {
    if (!lazy_active_ || kv_.d_unexact_blk_hits == nullptr || kv_.d_exact_blk_mask == nullptr) return;
    ++lazy_decode_steps_;

    // Check right after early CoT onset (step 2), then every 10 decode steps (up to 4 bounded bursts!)
    constexpr int MAX_LAZY_TRIGGERS   = 4;
    constexpr int MAX_TILES_PER_BURST = 6;   // 6 x 64 = 384 tokens -> single ultra-fast micro-batch!
    constexpr uint32_t HIT_THRESHOLD  = 18u; // meaningful multi-layer/step attention onto un-refreshed tile
    if (lazy_triggers_used_ >= MAX_LAZY_TRIGGERS) {
        disarm_lazy_photon();
        return;
    }
    if (lazy_decode_steps_ != 2 && ((lazy_decode_steps_ - 2) % 10) != 0) return;

    const int blk_lo = lazy_comp_start_ / 4;
    const int blk_hi = std::min(kv_.max_blocks, lazy_comp_end_ / 4);
    const int n_blks = blk_hi - blk_lo;
    const int n_tiles = n_blks / 12; // 12 blocks = 48 tokens per refreshable tile!
    if (n_tiles <= 0) {
        disarm_lazy_photon();
        return;
    }

    std::vector<uint32_t> h_hits(static_cast<size_t>(n_blks), 0u);
    HF_CUDA_CHECK(cudaMemcpyAsync(
        h_hits.data(), kv_.d_unexact_blk_hits + blk_lo,
        static_cast<size_t>(n_blks) * sizeof(uint32_t),
        cudaMemcpyDeviceToHost, stream_compute_));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));

    struct CandTile { uint32_t score; int tid; };
    std::vector<CandTile> cands;
    int remaining_unexact = 0;
    for (int t = 0; t < n_tiles; ++t) {
        const int b0 = blk_lo + t * 12;
        if (lazy_exact_blk_mask_[b0] != 0) continue;
        ++remaining_unexact;
        uint32_t sc = 0;
        for (int j = 0; j < 12; ++j) sc += h_hits[t * 12 + j];
        if (sc >= HIT_THRESHOLD) cands.push_back({sc, t});
    }
    if (remaining_unexact == 0) {
        disarm_lazy_photon();
        return;
    }
    if (cands.empty()) return;

    std::sort(cands.begin(), cands.end(), [](const CandTile& a, const CandTile& b) { return a.score > b.score; });
    const int pick_n = std::min(MAX_TILES_PER_BURST, static_cast<int>(cands.size()));
    std::vector<int> sel_tids;
    sel_tids.reserve(pick_n);
    for (int i = 0; i < pick_n; ++i) {
        sel_tids.push_back(cands[i].tid);
    }
    std::sort(sel_tids.begin(), sel_tids.end());
    sel_tids.erase(std::unique(sel_tids.begin(), sel_tids.end()), sel_tids.end());

    const int max_spans_batch = std::min(32, std::max(1, cfg_.max_prefill_chunk / 64));
    std::vector<int32_t>  starts;
    std::vector<uint32_t> is_head;
    build_seeded_islands_from_tiles(
        sel_tids, lazy_comp_start_, lazy_comp_end_ - lazy_comp_start_,
        max_spans_batch, starts, is_head, &lazy_exact_blk_mask_);
    lazy_exact_tiles_.insert(lazy_exact_tiles_.end(), sel_tids.begin(), sel_tids.end());
    std::sort(lazy_exact_tiles_.begin(), lazy_exact_tiles_.end());
    lazy_exact_tiles_.erase(std::unique(lazy_exact_tiles_.begin(), lazy_exact_tiles_.end()), lazy_exact_tiles_.end());

    // Materialize 100% Exact 1x KV for newly-attended spans (leaves state_, idx_raw, d_last_mixed_, d_logits_ untouched!)
    refresh_compressed_spans_exact(
        lazy_prompt_tokens_.data(), starts.data(), is_head.data(),
        static_cast<int>(starts.size()), /*halo_tokens=*/16);

    // Sync updated exactness mask & clear hit counters for next window
    HF_CUDA_CHECK(cudaMemcpyAsync(
        kv_.d_exact_blk_mask + blk_lo, lazy_exact_blk_mask_.data() + blk_lo,
        static_cast<size_t>(n_blks) * sizeof(uint8_t),
        cudaMemcpyHostToDevice, stream_compute_));
    HF_CUDA_CHECK(cudaMemsetAsync(
        kv_.d_unexact_blk_hits + blk_lo, 0,
        static_cast<size_t>(n_blks) * sizeof(uint32_t), stream_compute_));

    ++lazy_triggers_used_;
    if (remaining_unexact <= pick_n) {
        disarm_lazy_photon();
    } else if (lazy_triggers_used_ >= MAX_LAZY_TRIGGERS) {
        const char* dsa_env = std::getenv("HF_PHOTON_DSA");
        const bool dsa_enabled = !cfg_.photon_mode_b && dsa_env != nullptr && std::atoi(dsa_env) != 0;
        if (dsa_enabled) {
            // Stop refresh work at the burst cap, but keep the DSA exactness mask and
            // compressed-block bound alive for QSA's remaining compressed-bias path.
            lazy_active_ = false;
            lazy_decode_steps_ = 0;
        } else {
            disarm_lazy_photon();
        }
    }
}

const float* HyperFoldEngine::prefill_photon_post_l2_range(
    const int64_t* full_tokens,
    int total_M,
    int start_offset,
    bool compute_logits,
    bool save_imprints
) {
    if (!initialized_ || full_tokens == nullptr || total_M <= start_offset) return nullptr;
    const int current_pos = cfg_.photon_rolling_kv ? kv_.logical_seq_len : kv_.seq_len;
    if (start_offset < 0 || current_pos != start_offset) {
        throw std::runtime_error("prefill_photon_post_l2_range: start_offset mismatch with current sequence position (" +
                                 std::to_string(start_offset) + " vs " + std::to_string(current_pos) + ")");
    }
    const bool photon_rolling_hybrid = is_photon_rolling_hybrid(cfg_) && photon_.loaded;
    if (cfg_.photon_rolling_kv && !photon_rolling_hybrid) {
        return forward_tokens(full_tokens + start_offset, total_M - start_offset, compute_logits, nullptr);
    }
    if (photon_rolling_hybrid && start_offset != 0) {
        return forward_tokens(full_tokens + start_offset, total_M - start_offset, compute_logits, nullptr);
    }
    if (total_M > total_context_capacity()) {
        throw std::runtime_error("QSA KV cache capacity exceeded (" +
                                 std::to_string(total_M) + " > " +
                                 std::to_string(total_context_capacity()) + ")");
    }
    check_cancel();
    disarm_lazy_photon();
    const char* dsa_env = std::getenv("HF_PHOTON_DSA");
    const bool dsa_enabled = !cfg_.photon_mode_b && dsa_env != nullptr && std::atoi(dsa_env) != 0;
    int dsa_min_tail = 0;
    if (dsa_enabled) {
        const char* tail_env = std::getenv("HF_PHOTON_DSA_MIN_TAIL");
        dsa_min_tail = tail_env ? std::max(0, std::atoi(tail_env)) : 12288;
    }
    if (!photon_.loaded || (total_M - start_offset) < cfg_.photon_threshold) {
        if (photon_rolling_hybrid) {
            return prefill_rolling_hybrid_exact_fallback(
                full_tokens + start_offset, total_M - start_offset, compute_logits, save_imprints);
        }
        const float* logits = forward_tokens(full_tokens + start_offset, total_M - start_offset, compute_logits, nullptr);
        return logits;
    }

    // ------------------------------------------------------------------
    // STAGE 0 (PHOTON v3): Protected Exact Front Anchor (Attention Sinks + System/Schema Header!)
    //   Runs [0 .. sink_target) at 100% Exact 1x across all 40 layers (skipped for free if PrefixRing
    //   already restored >= sink_target tokens!). Captures 2,048-token PrefixRing boundary when cold!
    // ------------------------------------------------------------------
    int eff_start = start_offset;
    if (!cfg_.photon_mode_b) {
        // Right-sized 512-token (128-block = 25% of QSA Top-512 budget) Exact Front Anchor:
        // protects BOS + Attention Sinks + System/Tool Header without crowding out middle context!
        const int sink_target = 512;
        if (eff_start < sink_target && (total_M - sink_target) >= 2048) {
            const int sink_run = sink_target - eff_start;
            forward_tokens(full_tokens + eff_start, sink_run, /*compute_logits=*/false, nullptr);
            eff_start = sink_target;
        }
    }

    const int M = total_M - eff_start;
    const int64_t* suffix_tokens = full_tokens + eff_start;
    if (M < 2048) {
        if (photon_rolling_hybrid) {
            return prefill_rolling_hybrid_exact_fallback(suffix_tokens, M, compute_logits, save_imprints);
        }
        return forward_tokens(suffix_tokens, M, compute_logits, nullptr);
    }

    // L0 -> L1.ple -> L1 -> L2 run at exact 1x resolution. Mode A aligns 48 for DSA tiles,
    // standalone Mode B aligns 8, and rolling hybrid aligns 256 for 32-slot physical compaction.
    const bool capture_hybrid_checkpoint = photon_rolling_hybrid && cfg_.alloc_prefix_ring && save_imprints;
    const int learned_M = M - (capture_hybrid_checkpoint ? 1 : 0);
    const int min_tail = photon_rolling_hybrid
        ? (capture_hybrid_checkpoint ? cfg_.rolling_kv_tail_tokens - 1
                                     : cfg_.rolling_kv_tail_tokens)
        : std::max((save_imprints && prefix_ring_.enabled() && !cfg_.photon_mode_b) ? 2304 : 1024,
                   dsa_min_tail);
    if (learned_M <= min_tail) {
        if (photon_rolling_hybrid) {
            return prefill_rolling_hybrid_exact_fallback(suffix_tokens, M, compute_logits, save_imprints);
        }
        const float* logits = forward_tokens(suffix_tokens, M, compute_logits, nullptr);
        return logits;
    }
    const int align_unit = photon_rolling_hybrid ? 256 : ((!cfg_.photon_mode_b && eff_start >= 16) ? 48 : 8);
    const int N_pre  = align_unit * ((learned_M - min_tail) / align_unit);
    const int N_tail = learned_M - N_pre;
    if (N_pre <= 0) {
        if (photon_rolling_hybrid) {
            return prefill_rolling_hybrid_exact_fallback(suffix_tokens, M, compute_logits, save_imprints);
        }
        const float* logits = forward_tokens(suffix_tokens, M, compute_logits, nullptr);
        return logits;
    }

    // Snapshot stationary 30-layer GDN state right after Exact Front Anchor [0 .. eff_start) (30 MiB FP16, < 0.1 ms!)
    // so Stage 3b & LazyPHOTON span islands inherit full system/prompt stationary recurrent memory instead of S=0!
    if (!cfg_.photon_mode_b && d_photon_gdn_anchor_f16_ != nullptr && eff_start > 0) {
        const size_t anchor_elems = static_cast<size_t>(ModelConfig::NUM_GDN_LAYERS) *
                                    DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS;
        trace_f32_to_f16_kernel<<<static_cast<unsigned int>((anchor_elems + 255) / 256), 256, 0, stream_compute_>>>(
            state_.gdn_state[state_.committed], d_photon_gdn_anchor_f16_, anchor_elems);
        has_photon_gdn_anchor_ = true;
    } else {
        has_photon_gdn_anchor_ = false;
    }
    const int MAX_WIN = photon_rolling_hybrid
        ? (std::min(8192, cfg_.max_prefill_chunk * 8) / 256) * 256
        : ((align_unit == 48) ? 8160 : std::min(8192, cfg_.max_prefill_chunk * 8)); // Hybrid windows keep every coarse prefix block 32-slot aligned.
    const Tier2ColdKvPool* t2 = tier2_kv_.enabled ? &tier2_kv_ : nullptr;

    // Partition static d_work_scratch_ cleanly (ZERO runtime cudaMalloc!):
    //   [0 .. 32 MiB)    : d_photon_hbar   [MAX_WIN, 2048] FP16
    //   [32 .. 64 MiB)   : d_photon_coarse [MAX_WIN/8, 4, 2048] FP32 (used during L0..L2, then copied to d_streams_)
    //   [64 .. 342 MiB)  : scratch_l02     (278 MiB for L0..L2 & chunker)
    //   [32 .. 342 MiB)  : scratch_l339    (310+ MiB for L3..L39)
    //   [342 .. 352 MiB) : d_tile_sigs     [<= 10,240 tiles, 512] FP16 (covers up to 491K compressed tokens!)
    uint8_t* ws = static_cast<uint8_t*>(d_work_scratch_);
    half*  d_photon_hbar   = reinterpret_cast<half*>(ws);
    float* d_photon_coarse = reinterpret_cast<float*>(ws + (32ULL << 20));
    void*  scratch_l02     = ws + (64ULL << 20);
    void*  scratch_l339    = ws + (32ULL << 20);
    static constexpr int MAX_SIG_TILES = 10240;
    const bool collect_tile_sigs = (align_unit == 48) && (work_scratch_bytes_ >= (368ULL << 20)) &&
                                   ((N_pre / 48) <= MAX_SIG_TILES);
    half* d_tile_sigs = collect_tile_sigs ? reinterpret_cast<half*>(ws + (342ULL << 20)) : nullptr;

    int pos = 0;
    while (pos < N_pre) {
        check_cancel();
        const int win = std::min(MAX_WIN, N_pre - pos); // guaranteed multiple of 8!
        const int M_c = win / 8;
        const int kv_win_start = kv_.seq_len;

        // ------------------------------------------------------------------
        // STAGE 1: Exact 1x Front Layers L0 -> L1.ple -> L1 -> L2 on `win` tokens
        // ------------------------------------------------------------------
        int sub_off = 0;
        while (sub_off < win) {
            check_cancel();
            const int sub = std::min(cfg_.max_prefill_chunk, win - sub_off);
            const int sub_mc = sub / 8;

            std::vector<int64_t> hist(static_cast<size_t>(2 + sub));
            hist[0] = state_.ple_last_ids[0];
            hist[1] = state_.ple_last_ids[1];
            for (int i = 0; i < sub; ++i) hist[2 + i] = suffix_tokens[pos + sub_off + i];

            if (ple_dma_in_flight_) {
                HF_CUDA_CHECK(cudaEventSynchronize(ev_ple_done_));
                ple_dma_in_flight_ = false;
            }
            const int num_unique = host_dma_.prefetch_tokens_async(
                hist.data(), /*ctx_len=*/2, sub,
                d_embed_stage_, d_ngram_rows_, d_ngram_inv_, d_ngram_heads_, true);
            host_dma_.wait_dma_on_stream(stream_compute_);
            launch_expand_streams_bf16_to_f32(d_embed_stage_, d_streams_, sub, stream_compute_);

            const float* pend_y = nullptr;
            const float* pend_post = nullptr;
            float* cur_post = d_post_a_;
            float* alt_post = d_post_b_;

            for (int l = 0; l <= 2; ++l) {
                if (l == ModelConfig::PLE_LAYER_IDX) {
                    if (pend_y != nullptr) {
                        launch_gated_residual_apply(d_streams_, pend_y, pend_post, sub, stream_compute_);
                        pend_y = nullptr;
                        pend_post = nullptr;
                    }
                    launch_ple_engram_forward(
                        d_streams_, weights_.ple,
                        d_ngram_rows_, d_ngram_heads_, d_ngram_inv_, num_unique,
                        state_, /*speculative_verify=*/false,
                        scratch_l02, cublas_, sub, stream_compute_);
                    HF_CUDA_CHECK(cudaEventRecord(ev_ple_done_, stream_compute_));
                    ple_dma_in_flight_ = true;
                }
                const auto& lw = weights_.layers[l];
                launch_gated_residual_mix(
                    d_streams_, lw.attn_hc, pend_y, pend_post,
                    d_mixed_, cur_post, scratch_l02, cublas_, sub, stream_compute_);
                launch_gdn_forward(
                    d_mixed_, lw.gdn, ModelConfig::gdn_layer_ordinal(l),
                    state_, false, d_sublayer_y_, scratch_l02, cublas_, sub, stream_compute_);
                pend_y = d_sublayer_y_;
                pend_post = cur_post;
                std::swap(cur_post, alt_post);

                launch_gated_residual_mix(
                    d_streams_, lw.mlp_hc, pend_y, pend_post,
                    d_mixed_, cur_post, scratch_l02, cublas_, sub, stream_compute_);
                launch_moe_forward(d_mixed_, lw.moe, d_sublayer_y_, scratch_l02, sub, stream_compute_);
                pend_y = d_sublayer_y_;
                pend_post = cur_post;
                std::swap(cur_post, alt_post);
            }
            // Flush Layer 2 MLP residual so d_streams_ holds exact Post-L2 H^(2) [sub, 4, 2048]!
            launch_gated_residual_apply(d_streams_, pend_y, pend_post, sub, stream_compute_);

            // Compress Post-L2 H^(2) -> exact h_bar^(2) [sub, 2048] + C=8 H_coarse [sub/8, 4, 2048]
            launch_photon_chunk_post_l2(
                d_streams_, photon_,
                d_photon_hbar + static_cast<size_t>(sub_off) * ModelConfig::HIDDEN_SIZE,
                d_photon_coarse + static_cast<size_t>(sub_off / 8) * ModelConfig::HC_FLAT_DIM,
                scratch_l02, cublas_, sub, stream_compute_);

            state_.ple_last_ids[0] = hist[sub];
            state_.ple_last_ids[1] = hist[sub + 1];
            sub_off += sub;
            (void)sub_mc;
        }

        // Capture 512-dim L2-normalized structural signatures per 48-token tile before next window overwrites d_photon_hbar!
        if (collect_tile_sigs && (win % 48) == 0) {
            photon_pool_tile48_signatures_kernel<<<win / 48, 256, 0, stream_compute_>>>(
                d_photon_hbar, d_tile_sigs, pos / 48, win / 48);
        }

        // ------------------------------------------------------------------
        // STAGE 2: Coarse 1/8-Rate Sweep through L3 .. L39 on M_c chunks (<= 1,024)!
        // ------------------------------------------------------------------
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_streams_, d_photon_coarse,
            static_cast<size_t>(M_c) * ModelConfig::HC_FLAT_DIM * sizeof(float),
            cudaMemcpyDeviceToDevice, stream_compute_));

        const float* pend_y = nullptr;
        const float* pend_post = nullptr;
        float* cur_post = d_post_a_;
        float* alt_post = d_post_b_;

        for (int l = 3; l < ModelConfig::NUM_LAYERS; ++l) {
            check_cancel();
            const auto& lw = weights_.layers[l];
            launch_gated_residual_mix(
                d_streams_, lw.attn_hc, pend_y, pend_post,
                d_mixed_, cur_post, scratch_l339, cublas_, M_c, stream_compute_);

            if (lw.is_qsa) {
                const int qsa_ord = ModelConfig::qsa_layer_ordinal(l);
                QsaPhotonCoarseHooks ph_qsa{};
                ph_qsa.skip_layer      = cfg_.photon_mode_b ? nullptr : &photon_.qsa_skip[qsa_ord];
                ph_qsa.h_bar_2         = d_photon_hbar;
                ph_qsa.coarse_base_pos = photon_rolling_hybrid ? kv_.logical_seq_len : kv_win_start;
                ph_qsa.mode_b_recgen   = cfg_.photon_mode_b;
                ph_qsa.rolling_hybrid  = photon_rolling_hybrid;
                launch_qsa_forward(
                    d_mixed_, lw.qsa, qsa_ord, kv_, kv_win_start,
                    d_sublayer_y_, scratch_l339, M_c, stream_compute_,
                    nullptr, false, cublas_, false, &ph_qsa, t2);
            } else {
                const int gdn_ord = ModelConfig::gdn_layer_ordinal(l);
                launch_gdn_forward(
                    d_mixed_, lw.gdn, gdn_ord, state_, false,
                    d_sublayer_y_, scratch_l339, cublas_, M_c, stream_compute_,
                    nullptr, nullptr, nullptr, &photon_.gdn_gates[gdn_ord]);
            }
            pend_y = d_sublayer_y_;
            pend_post = cur_post;
            std::swap(cur_post, alt_post);

            launch_gated_residual_mix(
                d_streams_, lw.mlp_hc, pend_y, pend_post,
                d_mixed_, cur_post, scratch_l339, cublas_, M_c, stream_compute_);
            launch_moe_forward(d_mixed_, lw.moe, d_sublayer_y_, scratch_l339, M_c, stream_compute_);
            pend_y = d_sublayer_y_;
            pend_post = cur_post;
            std::swap(cur_post, alt_post);
        }
        if (pend_y != nullptr) {
            launch_gated_residual_apply(d_streams_, pend_y, pend_post, M_c, stream_compute_);
        }

        kv_.seq_len += (cfg_.photon_mode_b ? M_c : win);
        if (photon_rolling_hybrid) {
            kv_.logical_seq_len += win;
            kv_.compressed_prefix_len += M_c;
            if (kv_.logical_seq_len != kv_.seq_len + 7 * kv_.compressed_prefix_len) {
                throw std::runtime_error("rolling PHOTON learned prefix counters are inconsistent");
            }
        }
        pos += win;
    }

    // ------------------------------------------------------------------
    // STAGE 3a/3b (PHOTON v3): Exact 1x Tail + 16-Token Halo-Warmed Sparse Exact KV Refinement
    //   + LazyPHOTON On-Demand Decode-Time Exact Materialization Arming!
    // ------------------------------------------------------------------
    const int kv_blk_start = eff_start / 4;
    const int kv_blk_end   = (eff_start + N_pre) / 4;
    const size_t probe_bytes = static_cast<size_t>(kv_blk_end) * sizeof(float);
    const bool probe_fits = (work_scratch_bytes_ > (352ULL << 20)) &&
                            (probe_bytes <= work_scratch_bytes_ - (352ULL << 20));
    if (cfg_.photon_mode_b || N_tail < 256 || N_pre < 64 || !probe_fits) {
        if (photon_rolling_hybrid && capture_hybrid_checkpoint) {
            if (N_tail > 0) {
                forward_tokens(suffix_tokens + N_pre, N_tail, /*compute_logits=*/false, nullptr);
            }
            const bool saved = rolling_checkpoint_.capture(
                full_tokens, total_M - 1, total_M, N_pre,
                kv_.seq_len, kv_.compressed_prefix_len, state_, kv_, stream_compute_);
            const float* logits = forward_tokens(full_tokens + total_M - 1, 1, compute_logits, nullptr);
            std::fprintf(stderr,
                         "[PHOTON rolling hybrid] cold learned=%d exact-tail=%d checkpoint=%s\n",
                         N_pre, kv_.seq_len - kv_.compressed_prefix_len, saved ? "saved" : "unavailable");
            return logits;
        }
        const float* logits = forward_tokens(suffix_tokens + N_pre, N_tail, compute_logits, nullptr);
        if (photon_rolling_hybrid) {
            std::fprintf(stderr,
                         "[PHOTON rolling hybrid] cold learned=%d exact-tail=%d checkpoint=disabled\n",
                         N_pre, kv_.seq_len - kv_.compressed_prefix_len);
        }
        return logits;
    }

    const int dsa_halo_toks = (eff_start >= 16 && (N_pre % 48) == 0) ? 16 : 0;
    if (dsa_enabled && dsa_halo_toks == 16 && kv_blk_end <= kv_.max_blocks &&
        kv_.d_exact_blk_mask != nullptr && kv_.d_lazy_max_blk != nullptr) {
        static const int dsa_budget = []() {
            const char* s = std::getenv("HF_PHOTON_DSA_BUDGET");
            return s ? std::max(0, std::atoi(s)) : 108;
        }();
        static const bool dsa_debug = std::getenv("HF_PHOTON_DSA_DEBUG") != nullptr;
        const int n_tiles = N_pre / 48;
        const int budget = std::min(dsa_budget, std::max(32, n_tiles / 2));
        std::vector<uint8_t> no_exact_tiles(static_cast<size_t>(n_tiles), 0u);
        std::vector<int> exact_tiles = photon_dsa_select_segments(
            full_tokens, eff_start, N_pre,
            suffix_tokens + N_pre, N_tail,
            no_exact_tiles, budget, /*is_warm_turn=*/false, dsa_debug);

        const int total_blks = (total_M + 3) / 4;
        const int mask_len = std::min(kv_.max_blocks, total_blks);
        lazy_exact_blk_mask_.assign(static_cast<size_t>(mask_len), 1u);
        for (int b = kv_blk_start; b < kv_blk_end; ++b) lazy_exact_blk_mask_[b] = 0u;

        std::vector<int32_t> span_starts;
        std::vector<uint32_t> span_is_head;
        if (!exact_tiles.empty()) {
            const int max_spans_batch = std::min(32, std::max(1, cfg_.max_prefill_chunk / 64));
            build_seeded_islands_from_tiles(
                exact_tiles, eff_start, N_pre, max_spans_batch,
                span_starts, span_is_head, &lazy_exact_blk_mask_);
        }

        HF_CUDA_CHECK(cudaMemcpyAsync(
            kv_.d_exact_blk_mask, lazy_exact_blk_mask_.data(),
            static_cast<size_t>(mask_len) * sizeof(uint8_t), cudaMemcpyHostToDevice, stream_compute_));
        const int32_t max_blk = kv_blk_end;
        HF_CUDA_CHECK(cudaMemcpyAsync(kv_.d_lazy_max_blk, &max_blk, sizeof(int32_t),
                                      cudaMemcpyHostToDevice, stream_compute_));

        if (!span_starts.empty()) {
            const size_t gdn_st_bytes = ModelConfig::NUM_GDN_LAYERS * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS * sizeof(float);
            const size_t gdn_cv_bytes = ModelConfig::NUM_GDN_LAYERS * DualSlotRecurrentState::GDN_LAYER_CONV_HALFS * sizeof(half);
            const size_t ple_cv_bytes = DualSlotRecurrentState::PLE_CONV_HALFS * sizeof(half);
            const size_t idx_raw_bytes = ModelConfig::NUM_QSA_LAYERS * 4ULL * ModelConfig::QSA_IDX_HEAD_DIM * sizeof(half);
            const int c_slot = state_.committed;
            const int w_slot = state_.working;
            HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_state[w_slot], state_.gdn_state[c_slot], gdn_st_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
            HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_conv[w_slot], state_.gdn_conv[c_slot], gdn_cv_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
            HF_CUDA_CHECK(cudaMemcpyAsync(state_.ple_conv[w_slot], state_.ple_conv[c_slot], ple_cv_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
            HF_CUDA_CHECK(cudaMemcpyAsync(kv_.idx_raw_saved, kv_.idx_raw, idx_raw_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
            const int64_t saved_ple_ids[2] = {state_.ple_last_ids[0], state_.ple_last_ids[1]};
            const int saved_kv_len = kv_.seq_len;

            refresh_compressed_spans_exact(
                full_tokens, span_starts.data(), span_is_head.data(),
                static_cast<int>(span_starts.size()), dsa_halo_toks);

            HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_state[c_slot], state_.gdn_state[w_slot], gdn_st_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
            HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_conv[c_slot], state_.gdn_conv[w_slot], gdn_cv_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
            HF_CUDA_CHECK(cudaMemcpyAsync(state_.ple_conv[c_slot], state_.ple_conv[w_slot], ple_cv_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
            HF_CUDA_CHECK(cudaMemcpyAsync(kv_.idx_raw, kv_.idx_raw_saved, idx_raw_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
            state_.ple_last_ids[0] = saved_ple_ids[0];
            state_.ple_last_ids[1] = saved_ple_ids[1];
            kv_.seq_len = saved_kv_len;
        }

        const int tail_start = eff_start + N_pre;
        int last_boundary = (total_M / PrefixRingCache::BLOCK_TOKENS) * PrefixRingCache::BLOCK_TOKENS;
        if (last_boundary <= tail_start || last_boundary >= total_M) last_boundary = 0;
        Hash128 leaf_hash{};
        bool leaf_captured = false;
        const float* out_logits = nullptr;
        if (save_imprints && prefix_ring_.enabled() && last_boundary > 0 && last_boundary <= kv_.max_tokens) {
            if (last_boundary > tail_start) {
                forward_tokens(full_tokens + tail_start, last_boundary - tail_start, /*compute_logits=*/false, nullptr);
            }
            Hash128 chain{};
            for (int b = PrefixRingCache::BLOCK_TOKENS; b <= last_boundary; b += PrefixRingCache::BLOCK_TOKENS) {
                const Hash128 parent = chain;
                chain = blake3_128_chain(parent, full_tokens + (b - PrefixRingCache::BLOCK_TOKENS),
                                         PrefixRingCache::BLOCK_TOKENS);
                if (b < last_boundary) {
                    prefix_ring_.capture_kv_only_boundary(parent, chain, b, kv_, d_work_scratch_, stream_compute_);
                } else {
                    prefix_ring_.capture_boundary(parent, chain, b, state_, kv_, d_work_scratch_, stream_compute_,
                                                  eff_start, eff_start + N_pre);
                    leaf_hash = chain;
                    leaf_captured = true;
                }
            }
            out_logits = forward_tokens(full_tokens + last_boundary, total_M - last_boundary, compute_logits, nullptr);
        } else {
            out_logits = forward_tokens(full_tokens + tail_start, total_M - tail_start, compute_logits, nullptr);
        }

        lazy_exact_tiles_ = exact_tiles;
        if (leaf_captured && !lazy_exact_tiles_.empty()) prefix_ring_.attach_tiles(leaf_hash, lazy_exact_tiles_);
        if (static_cast<int>(lazy_exact_tiles_.size()) < n_tiles &&
            kv_.d_unexact_blk_hits != nullptr && kv_.d_lazy_max_blk != nullptr) {
            lazy_prompt_tokens_.assign(full_tokens, full_tokens + total_M);
            lazy_comp_start_ = eff_start;
            lazy_comp_end_ = eff_start + N_pre;
            lazy_decode_steps_ = 0;
            lazy_triggers_used_ = 0;
            lazy_active_ = true;
            HF_CUDA_CHECK(cudaMemsetAsync(kv_.d_unexact_blk_hits + kv_blk_start, 0,
                                          static_cast<size_t>(kv_blk_end - kv_blk_start) * sizeof(uint32_t), stream_compute_));
        }
        if (dsa_debug) {
            std::fprintf(stderr, "[PHOTON-DSA] cold tiles=%zu/%d exact_tail=%d ring_leaf=%d\n",
                         exact_tiles.size(), n_tiles, total_M - tail_start, leaf_captured ? 1 : 0);
        }
        return out_logits;
    }

    const int N_probe    = 256;
    const int N_tail_pre = N_tail - N_probe;
    Hash128 leaf_hash{};
    bool leaf_captured = false;
    if (N_tail_pre > 0) {
        const int tail_start = eff_start + N_pre;
        const int tail_end = tail_start + N_tail_pre;
        int last_b = (tail_end / PrefixRingCache::BLOCK_TOKENS) * PrefixRingCache::BLOCK_TOKENS;
        if (last_b < tail_start || last_b >= total_M) last_b = 0;

        if (save_imprints && prefix_ring_.enabled() && !cfg_.photon_mode_b &&
            last_b > 0 && last_b <= kv_.max_tokens) {
            if (last_b > tail_start) {
                check_cancel();
                forward_tokens(full_tokens + tail_start, last_b - tail_start, /*compute_logits=*/false, nullptr);
            }

            Hash128 ch{};
            for (int b = PrefixRingCache::BLOCK_TOKENS; b <= last_b; b += PrefixRingCache::BLOCK_TOKENS) {
                check_cancel();
                const Hash128 parent_h = ch;
                ch = blake3_128_chain(parent_h, full_tokens + (b - PrefixRingCache::BLOCK_TOKENS),
                                      PrefixRingCache::BLOCK_TOKENS);
                if (b < last_b) {
                    prefix_ring_.capture_kv_only_boundary(parent_h, ch, b, kv_, d_work_scratch_, stream_compute_);
                } else {
                    prefix_ring_.capture_boundary(parent_h, ch, b, state_, kv_, d_work_scratch_, stream_compute_,
                                                  eff_start, eff_start + N_pre);
                    leaf_hash = ch;
                    leaf_captured = true;
                }
            }

            if (tail_end > last_b) {
                check_cancel();
                forward_tokens(full_tokens + last_b, tail_end - last_b, /*compute_logits=*/false, nullptr);
            }
        } else {
            forward_tokens(suffix_tokens + N_pre, N_tail_pre, /*compute_logits=*/false, nullptr);
        }
    }

    // Snapshot recurrent state + QSA idx_raw at pos = total_M - N_probe into working/saved slots (ZERO extra VRAM!)
    const size_t gdn_st_bytes = ModelConfig::NUM_GDN_LAYERS * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS * sizeof(float);
    const size_t gdn_cv_bytes = ModelConfig::NUM_GDN_LAYERS * DualSlotRecurrentState::GDN_LAYER_CONV_HALFS * sizeof(half);
    const size_t ple_cv_bytes = DualSlotRecurrentState::PLE_CONV_HALFS * sizeof(half);
    const size_t idx_rw_bytes = ModelConfig::NUM_QSA_LAYERS * 4ULL * ModelConfig::QSA_IDX_HEAD_DIM * sizeof(half);
    const int c_slot = state_.committed;
    const int w_slot = state_.working;
    HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_state[w_slot], state_.gdn_state[c_slot], gdn_st_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
    HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_conv[w_slot],  state_.gdn_conv[c_slot],  gdn_cv_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
    HF_CUDA_CHECK(cudaMemcpyAsync(state_.ple_conv[w_slot],  state_.ple_conv[c_slot],  ple_cv_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
    HF_CUDA_CHECK(cudaMemcpyAsync(kv_.idx_raw_saved,        kv_.idx_raw,              idx_rw_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
    const int64_t saved_ple_ids[2] = { state_.ple_last_ids[0], state_.ple_last_ids[1] };
    const int saved_kv_len = kv_.seq_len; // == eff_start + N_pre + N_tail_pre == total_M - N_probe!

    // Stage 3a: Probe final 256 tokens (measuring QSA indexer spikes for last 128 query positions!)
    float* d_blk_excess = reinterpret_cast<float*>(ws + (352ULL << 20)); // disjoint from [0..340 MiB) forward scratch!
    HF_CUDA_CHECK(cudaMemsetAsync(d_blk_excess, 0, probe_bytes, stream_compute_));

    QsaPhotonCoarseHooks probe_hooks{};
    probe_hooks.probe_blk_excess    = d_blk_excess;
    probe_hooks.probe_blk_start     = kv_blk_start;
    probe_hooks.probe_prefix_blocks = kv_blk_end;
    probe_hooks.probe_m_start       = N_probe - 128;
    forward_tokens(full_tokens + saved_kv_len, N_probe, /*compute_logits=*/false, nullptr, &probe_hooks);

    std::vector<float> h_excess(static_cast<size_t>(kv_blk_end), 0.0f);
    HF_CUDA_CHECK(cudaMemcpyAsync(h_excess.data(), d_blk_excess, probe_bytes,
                                  cudaMemcpyDeviceToHost, stream_compute_));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));

    std::vector<int32_t>  refresh_starts;
    std::vector<uint32_t> refresh_is_head;
    std::vector<int>      sel_tids;
    int picked_tiles_cnt = 0;
    const int halo_toks = (eff_start >= 16 && (N_pre % 48) == 0) ? 16 : 0;
    const int k_spans_budget = std::min(36, std::max(28, N_pre / 640));

    if (halo_toks == 16) {
        // Dual-Criterion Stage 3b Tile Selection:
        //   (A) Top-Down Query-Guided QSA Indexer Relevance (explicit passkeys, named entities/configs!)
        //   (B) Bottom-Up Post-L2 k-NN Structural Novelty / Anomaly Salience (unnamed PR bugs, diff hunks, unique headers!)
        const int n_tiles = N_pre / 48;
        struct ScoredTile { float score; int tid; };
        std::vector<ScoredTile> q_tiles;
        q_tiles.reserve(n_tiles);
        for (int t = 0; t < n_tiles; ++t) {
            float sc = 0.0f, mx = 0.0f;
            const int b0 = kv_blk_start + t * 12;
            for (int j = 0; j < 12; ++j) {
                const float v = h_excess[b0 + j];
                sc += v;
                if (v > mx) mx = v;
            }
            const float combined = sc + 2.0f * mx;
            if (combined > 1e-6f) q_tiles.push_back({combined, t});
        }
        std::sort(q_tiles.begin(), q_tiles.end(), [](const ScoredTile& a, const ScoredTile& b) { return a.score > b.score; });

        std::vector<ScoredTile> nov_tiles;
        if (collect_tile_sigs && n_tiles >= 8) {
            // Tiled cuBLAS FP16 Tensor-Core k-NN cosine similarity [T_ROW, n_tiles] (0.04 ms!)
            constexpr int T_ROW = 256;
            float* d_sim_mat = reinterpret_cast<float*>(ws + (352ULL << 20)); // up to 256 * 10240 * 4B = 10 MiB
            float* d_nov_out = d_sim_mat + static_cast<size_t>(T_ROW) * n_tiles;
            cublasSetStream(cublas_, stream_compute_);
            const float one = 1.0f, zero = 0.0f;
            for (int t_off = 0; t_off < n_tiles; t_off += T_ROW) {
                const int t_cnt = std::min(T_ROW, n_tiles - t_off);
                // Row-major [t_cnt, n_tiles] == col-major [n_tiles, t_cnt] = sigs_all^T [n_tiles, 512] @ sigs_sub [512, t_cnt]!
                cublasGemmEx(
                    cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                    n_tiles, t_cnt, 512,
                    &one,
                    d_tile_sigs, CUDA_R_16F, 512,
                    d_tile_sigs + static_cast<size_t>(t_off) * 512, CUDA_R_16F, 512,
                    &zero,
                    d_sim_mat, CUDA_R_32F, n_tiles,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                photon_knn8_novelty_score_kernel<<<t_cnt, 256, 0, stream_compute_>>>(
                    d_sim_mat, d_nov_out, t_off, t_cnt, n_tiles);
            }
            std::vector<float> h_nov(static_cast<size_t>(n_tiles), 0.0f);
            HF_CUDA_CHECK(cudaMemcpyAsync(h_nov.data(), d_nov_out, static_cast<size_t>(n_tiles) * sizeof(float),
                                          cudaMemcpyDeviceToHost, stream_compute_));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
            nov_tiles.reserve(n_tiles);
            for (int t = 0; t < n_tiles; ++t) {
                if (h_nov[t] > 1e-5f) nov_tiles.push_back({h_nov[t], t});
            }
            std::sort(nov_tiles.begin(), nov_tiles.end(), [](const ScoredTile& a, const ScoredTile& b) { return a.score > b.score; });
        }

        // Prepare LazyPHOTON exactness mask (1 = exact front/tail/refreshed, 0 = still compressed!)
        if (kv_blk_end <= kv_.max_blocks) {
            const int total_blks = (total_M + 3) / 4;
            const int mask_len   = std::min(kv_.max_blocks, total_blks);
            lazy_exact_blk_mask_.assign(static_cast<size_t>(mask_len), 1u);
            for (int b = kv_blk_start; b < std::min(kv_blk_end, mask_len); ++b) {
                lazy_exact_blk_mask_[b] = 0u;
            }
        }

        std::vector<uint8_t> picked_tile(static_cast<size_t>(n_tiles), 0u);
        sel_tids.reserve(k_spans_budget);
        auto add_tile = [&](int tid) {
            if (picked_tile[tid]) return false;
            picked_tile[tid] = 1u;
            sel_tids.push_back(tid);
            return true;
        };

        // Allocate 50% of refresh budget to Top-Down Query-Guided peaks and 50% to Bottom-Up k-NN Novelty peaks,
        // using 1D Non-Maximum Suppression (NMS, radius=3 tiles) + asymmetric causal header expansion
        // [tid - 3 .. tid + 1] (5 tiles = 240 toks + 16 halo = 256 = 4x64 chunks with ZERO remainder!)
        // so enclosing file/function/manifest headers above defective lines are 100% exact!
        const int q_quota   = nov_tiles.empty() ? k_spans_budget : (k_spans_budget / 2);
        const int nov_quota = k_spans_budget - q_quota;

        std::vector<int> q_nms_centers;
        int q_added = 0;
        for (size_t qi = 0; qi < q_tiles.size() && q_added < q_quota; ++qi) {
            const int tid = q_tiles[qi].tid;
            bool near_prev = false;
            for (int c : q_nms_centers) {
                if (std::abs(tid - c) <= 3) { near_prev = true; break; }
            }
            if (near_prev) continue;
            q_nms_centers.push_back(tid);
            if (add_tile(tid)) ++q_added;
            if (q_nms_centers.size() <= 4) {
                // Expand [tid - 2, tid - 1, tid + 1] around top-4 distinct query peaks
                for (int dt : {-1, -2, +1}) {
                    const int nt = tid + dt;
                    if (nt >= 0 && nt < n_tiles && q_added < q_quota) {
                        if (add_tile(nt)) ++q_added;
                    }
                }
            }
        }

        std::vector<int> nov_nms_centers;
        int nov_added = 0;
        for (size_t ni = 0; ni < nov_tiles.size() && nov_added < nov_quota; ++ni) {
            const int tid = nov_tiles[ni].tid;
            bool near_prev = false;
            for (int c : nov_nms_centers) {
                if (std::abs(tid - c) <= 3) { near_prev = true; break; }
            }
            if (near_prev) continue;
            nov_nms_centers.push_back(tid);
            if (add_tile(tid)) ++nov_added;
            if (nov_nms_centers.size() <= 5) {
                // Asymmetric causal header window [tid - 3, tid - 2, tid - 1, tid + 1] (5 tiles = 4x64 exact island!)
                for (int dt : {-1, -2, -3, +1}) {
                    const int nt = tid + dt;
                    if (nt >= 0 && nt < n_tiles && nov_added < nov_quota) {
                        if (add_tile(nt)) ++nov_added;
                    }
                }
            }
        }
        // Fill any remaining budget from q_tiles then nov_tiles
        for (const auto& qt : q_tiles) {
            if (static_cast<int>(sel_tids.size()) >= k_spans_budget) break;
            add_tile(qt.tid);
        }
        for (const auto& nt : nov_tiles) {
            if (static_cast<int>(sel_tids.size()) >= k_spans_budget) break;
            add_tile(nt.tid);
        }

        std::sort(sel_tids.begin(), sel_tids.end());
        picked_tiles_cnt = static_cast<int>(sel_tids.size());
        const int max_spans_batch = std::min(32, std::max(1, cfg_.max_prefill_chunk / 64));
        build_seeded_islands_from_tiles(
            sel_tids, eff_start, N_pre, max_spans_batch,
            refresh_starts, refresh_is_head, &lazy_exact_blk_mask_);

        if (std::getenv("HF_DEBUG_PHOTON") != nullptr) {
            int num_islands = 0;
            for (uint32_t h : refresh_is_head) if (h) ++num_islands;
            std::fprintf(stderr, "[PHOTON-DBG] eff_start=%d N_pre=%d n_tiles=%d q_tiles=%zu nov_tiles=%zu picked_tiles=%d chunks64=%zu islands=%d anchor=%d\n",
                         eff_start, N_pre, n_tiles, q_tiles.size(), nov_tiles.size(),
                         picked_tiles_cnt, refresh_starts.size(), num_islands, has_photon_gdn_anchor_ ? 1 : 0);
            std::fprintf(stderr, "  Top-10 nov tiles:");
            for (size_t i = 0; i < std::min<size_t>(10, nov_tiles.size()); ++i) {
                std::fprintf(stderr, " [t=%d pos=%d sc=%.5f]", nov_tiles[i].tid, eff_start + nov_tiles[i].tid * 48, nov_tiles[i].score);
            }
            std::fprintf(stderr, "\n  Top-10 q   tiles:");
            for (size_t i = 0; i < std::min<size_t>(10, q_tiles.size()); ++i) {
                std::fprintf(stderr, " [t=%d pos=%d sc=%.3f]", q_tiles[i].tid, eff_start + q_tiles[i].tid * 48, q_tiles[i].score);
            }
            std::fprintf(stderr, "\n");
        }
    } else {
        // Legacy fallback when eff_start < 16
        const int n_new_blks = N_pre / 4;
        std::vector<float> smooth(static_cast<size_t>(n_new_blks), 0.0f);
        for (int lb = 0; lb < n_new_blks; ++lb) {
            float v = h_excess[kv_blk_start + lb];
            if (lb > 0) v += 0.5f * h_excess[kv_blk_start + lb - 1];
            if (lb + 1 < n_new_blks) v += 0.5f * h_excess[kv_blk_start + lb + 1];
            smooth[lb] = v;
        }
        constexpr int SPAN_LEN = 64;
        auto local_blk_to_abs_p0 = [&](int lb) -> int32_t {
            int rel_p = ((lb * 4 - (SPAN_LEN / 2 - 2)) / 4) * 4;
            rel_p = std::max(0, std::min(N_pre - SPAN_LEN, rel_p));
            return static_cast<int32_t>(eff_start + rel_p);
        };
        for (int k = 0; k < k_spans_budget; ++k) {
            int best_lb = -1;
            float best_v = 1e-6f;
            for (int lb = 0; lb < n_new_blks; ++lb) {
                if (smooth[lb] > best_v) { best_v = smooth[lb]; best_lb = lb; }
            }
            if (best_lb < 0) break;
            const int32_t p0 = local_blk_to_abs_p0(best_lb);
            refresh_starts.push_back(p0);
            const int rel_p0 = p0 - eff_start;
            const int lb_lo = std::max(0, (rel_p0 - SPAN_LEN) / 4);
            const int lb_hi = std::min(n_new_blks, (rel_p0 + 2 * SPAN_LEN) / 4 + 1);
            for (int lb = lb_lo; lb < lb_hi; ++lb) {
                const int32_t pb = local_blk_to_abs_p0(lb);
                if (!(pb + SPAN_LEN <= p0 || pb >= p0 + SPAN_LEN)) smooth[lb] = 0.0f;
            }
        }
        std::sort(refresh_starts.begin(), refresh_starts.end());
        picked_tiles_cnt = static_cast<int>(refresh_starts.size());
    }

    // Stage 3b: Batched Halo-Warmed Seeded Contiguous Exact 1x Span Refresh!
    if (!refresh_starts.empty()) {
        refresh_compressed_spans_exact(
            full_tokens,
            refresh_starts.data(),
            refresh_is_head.empty() ? nullptr : refresh_is_head.data(),
            static_cast<int>(refresh_starts.size()),
            halo_toks);
    }

    if (halo_toks == 16) {
        check_cancel();
        lazy_exact_tiles_ = sel_tids;
        if (leaf_captured) prefix_ring_.attach_tiles(leaf_hash, sel_tids);
    }

    // Restore exact recurrent state & QSA idx_raw at pos = saved_kv_len (= total_M - 256), then run final 256 exact tokens!
    HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_state[c_slot], state_.gdn_state[w_slot], gdn_st_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
    HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_conv[c_slot],  state_.gdn_conv[w_slot],  gdn_cv_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
    HF_CUDA_CHECK(cudaMemcpyAsync(state_.ple_conv[c_slot],  state_.ple_conv[w_slot],  ple_cv_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
    HF_CUDA_CHECK(cudaMemcpyAsync(kv_.idx_raw,              kv_.idx_raw_saved,        idx_rw_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
    state_.ple_last_ids[0] = saved_ple_ids[0];
    state_.ple_last_ids[1] = saved_ple_ids[1];
    kv_.seq_len = saved_kv_len;

    const float* out_logits = forward_tokens(full_tokens + saved_kv_len, N_probe, compute_logits, nullptr);

    // Arm LazyPHOTON On-Demand Decode-Time Exact KV Materialization AFTER prefill completes!
    if (halo_toks == 16 && kv_blk_end <= kv_.max_blocks &&
        picked_tiles_cnt < (N_pre / 48) &&
        kv_.d_exact_blk_mask != nullptr && kv_.d_unexact_blk_hits != nullptr && kv_.d_lazy_max_blk != nullptr) {
        lazy_prompt_tokens_.assign(full_tokens, full_tokens + total_M);
        lazy_comp_start_    = eff_start;
        lazy_comp_end_      = eff_start + N_pre;
        lazy_decode_steps_  = 0;
        lazy_triggers_used_ = 0;
        lazy_active_        = true;

        HF_CUDA_CHECK(cudaMemcpyAsync(
            kv_.d_exact_blk_mask, lazy_exact_blk_mask_.data(),
            lazy_exact_blk_mask_.size() * sizeof(uint8_t),
            cudaMemcpyHostToDevice, stream_compute_));
        HF_CUDA_CHECK(cudaMemsetAsync(
            kv_.d_unexact_blk_hits + kv_blk_start, 0,
            static_cast<size_t>(kv_blk_end - kv_blk_start) * sizeof(uint32_t), stream_compute_));
        const int32_t max_b = kv_blk_end;
        HF_CUDA_CHECK(cudaMemcpyAsync(
            kv_.d_lazy_max_blk, &max_b, sizeof(int32_t), cudaMemcpyHostToDevice, stream_compute_));
    }

    return out_logits;
}

void HyperFoldEngine::compact_kv_mode_b(int num_exact_tokens) {
    if (!initialized_ || num_exact_tokens <= 0) return;
    if (cfg_.photon_rolling_kv) {
        throw std::runtime_error("compact_kv_mode_b cannot be used with --photon-rolling-kv");
    }
    disarm_lazy_photon();
    launch_photon_mode_b_compact(kv_, num_exact_tokens, stream_compute_);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
}

void HyperFoldEngine::prepare_rolling_kv_for_append(int num_tokens) {
    if (!cfg_.photon_rolling_kv || num_tokens <= 0) return;
    const int exact_tokens = kv_.seq_len - kv_.compressed_prefix_len;
    if (exact_tokens < 0 || kv_.logical_seq_len != kv_.compressed_prefix_len * 8 + exact_tokens) {
        throw std::runtime_error("rolling KV physical/logical layout is invalid");
    }

    const int tail = cfg_.rolling_kv_tail_tokens;
    constexpr int batch = QsaPagedKvCache::ROLLING_COMPACT_BATCH;
    const int compact_tokens = rolling_kv_compaction_batch_count(
        exact_tokens, kv_.seq_len, num_tokens, kv_.max_tokens, tail, batch) * batch;
    if (compact_tokens == 0) return;
    if (compact_tokens > exact_tokens) {
        throw std::runtime_error("rolling KV cannot preserve the exact tail within physical VRAM capacity");
    }

    const int old_prefix = kv_.compressed_prefix_len;
    const int compacted_slots = compact_tokens / 8;
    const int old_tail_start = old_prefix + compact_tokens;
    const int new_tail_start = old_prefix + compacted_slots;
    const int tail_tokens = kv_.seq_len - old_tail_start;

    // Mode B's dequantize-mean-requantize primitive summarizes committed exact KV; it is not the learned L2 adapter path.
    launch_photon_mode_b_compact_range(kv_, old_prefix, compact_tokens, old_prefix, stream_compute_);
    launch_photon_mode_b_shift_tail(kv_, old_tail_start, new_tail_start, tail_tokens, stream_compute_);
    kv_.compressed_prefix_len += compacted_slots;
    kv_.seq_len -= compact_tokens - compacted_slots;
    if (kv_.logical_seq_len != kv_.compressed_prefix_len * 8 +
                                   kv_.seq_len - kv_.compressed_prefix_len) {
        throw std::runtime_error("rolling KV compaction changed the logical token count");
    }
    if (kv_.seq_len + num_tokens > kv_.max_tokens) {
        throw std::runtime_error("rolling KV compaction did not free enough physical slots");
    }
}

void HyperFoldEngine::run_photon_trace_pair(
    const int64_t* tokens,
    int N_pre,
    uint16_t* h_out_hbar2_f16,
    uint16_t* h_out_exact_qsa_f16,
    uint16_t* h_out_coarse_qsa_f16,
    uint16_t* h_out_exact_gdn_s_f16,
    uint16_t* h_out_coarse_gdn_s_f16
) {
    if (cfg_.photon_rolling_kv) {
        throw std::runtime_error("run_photon_trace_pair requires exact KV and cannot use --photon-rolling-kv");
    }
    if (!initialized_ || N_pre <= 0 || (N_pre & 7) != 0 || N_pre > 8192) {
        throw std::runtime_error("run_photon_trace_pair requires 0 < N_pre <= 8192 multiple of 8");
    }
    const int M_c = N_pre / 8;

    // Temporary GPU staging buffers (offline tool only!)
    half*  d_hbar2   = nullptr;
    float* d_coarse2 = nullptr;
    half*  d_qk_tmp  = nullptr; // [1024, 512]
    half*  d_qv_tmp  = nullptr; // [1024, 512]
    half*  d_qi_tmp  = nullptr; // [1024, 128]
    half*  d_qpack   = nullptr; // [1024, 1152]
    half*  d_gdn_f16 = nullptr; // [27, 32, 128, 128]
    float* d_dmult8  = nullptr; // [32] = 8.0f
    float* d_ceff44  = nullptr; // [32] = 4.4f (closed-form multi-step DeltaNet baseline!)
    HF_CUDA_CHECK(cudaMalloc(&d_hbar2,   static_cast<size_t>(N_pre) * 2048 * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_coarse2, static_cast<size_t>(M_c) * ModelConfig::HC_FLAT_DIM * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_qk_tmp,  1024ULL * 512 * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_qv_tmp,  1024ULL * 512 * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_qi_tmp,  1024ULL * 128 * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_qpack,   1024ULL * 1152 * sizeof(half)));
    const size_t gdn_27_elems = 27ULL * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS;
    HF_CUDA_CHECK(cudaMalloc(&d_gdn_f16, gdn_27_elems * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_dmult8,  32 * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_ceff44,  32 * sizeof(float)));
    std::vector<float> h_eight(32, 8.0f), h_ceff(32, 4.4f);
    HF_CUDA_CHECK(cudaMemcpy(d_dmult8, h_eight.data(), 32 * sizeof(float), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_ceff44, h_ceff.data(),  32 * sizeof(float), cudaMemcpyHostToDevice));

    // ---- PASS 1: Exact 1x across all 40 layers, capturing H^(2) + exact 10x QSA raw KV + exact 27x GDN states ----
    reset_state();
    int off = 0;
    while (off < N_pre) {
        const int sub = std::min(cfg_.max_prefill_chunk, N_pre - off);
        const int past_len = kv_.seq_len;
        std::vector<int64_t> hist(static_cast<size_t>(2 + sub));
        hist[0] = state_.ple_last_ids[0];
        hist[1] = state_.ple_last_ids[1];
        for (int i = 0; i < sub; ++i) hist[2 + i] = tokens[off + i];

        if (ple_dma_in_flight_) {
            HF_CUDA_CHECK(cudaEventSynchronize(ev_ple_done_));
            ple_dma_in_flight_ = false;
        }
        const int num_unique = host_dma_.prefetch_tokens_async(
            hist.data(), 2, sub, d_embed_stage_, d_ngram_rows_, d_ngram_inv_, d_ngram_heads_, true);
        host_dma_.wait_dma_on_stream(stream_compute_);
        launch_expand_streams_bf16_to_f32(d_embed_stage_, d_streams_, sub, stream_compute_);

        const float* pend_y = nullptr;
        const float* pend_post = nullptr;
        float* cur_post = d_post_a_;
        float* alt_post = d_post_b_;

        for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
            if (l == ModelConfig::PLE_LAYER_IDX) {
                if (pend_y) {
                    launch_gated_residual_apply(d_streams_, pend_y, pend_post, sub, stream_compute_);
                    pend_y = nullptr; pend_post = nullptr;
                }
                launch_ple_engram_forward(
                    d_streams_, weights_.ple, d_ngram_rows_, d_ngram_heads_, d_ngram_inv_, num_unique,
                    state_, false, d_work_scratch_, cublas_, sub, stream_compute_);
                HF_CUDA_CHECK(cudaEventRecord(ev_ple_done_, stream_compute_));
                ple_dma_in_flight_ = true;
            }
            const auto& lw = weights_.layers[l];
            launch_gated_residual_mix(
                d_streams_, lw.attn_hc, pend_y, pend_post,
                d_mixed_, cur_post, d_work_scratch_, cublas_, sub, stream_compute_);
            if (lw.is_qsa) {
                const int qo = ModelConfig::qsa_layer_ordinal(l);
                QsaPhotonCoarseHooks dh{};
                dh.dump_k_raw_out     = d_qk_tmp;
                dh.dump_v_out         = d_qv_tmp;
                dh.dump_idx_k_raw_out = d_qi_tmp;
                launch_qsa_forward(
                    d_mixed_, lw.qsa, qo, kv_, past_len, d_sublayer_y_, d_work_scratch_,
                    sub, stream_compute_, nullptr, false, cublas_, false, &dh, nullptr);
                trace_pack_qsa_1152_kernel<<<sub, 256, 0, stream_compute_>>>(d_qk_tmp, d_qv_tmp, d_qi_tmp, d_qpack, sub);
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    h_out_exact_qsa_f16 + (static_cast<size_t>(qo) * N_pre + off) * 1152,
                    d_qpack, static_cast<size_t>(sub) * 1152 * sizeof(uint16_t),
                    cudaMemcpyDeviceToHost, stream_compute_));
            } else {
                launch_gdn_forward(
                    d_mixed_, lw.gdn, ModelConfig::gdn_layer_ordinal(l),
                    state_, false, d_sublayer_y_, d_work_scratch_, cublas_, sub, stream_compute_);
            }
            pend_y = d_sublayer_y_; pend_post = cur_post; std::swap(cur_post, alt_post);

            launch_gated_residual_mix(
                d_streams_, lw.mlp_hc, pend_y, pend_post,
                d_mixed_, cur_post, d_work_scratch_, cublas_, sub, stream_compute_);
            launch_moe_forward(d_mixed_, lw.moe, d_sublayer_y_, d_work_scratch_, sub, stream_compute_);
            pend_y = d_sublayer_y_; pend_post = cur_post; std::swap(cur_post, alt_post);

            if (l == 2) {
                // Capture exact Post-L2 H^(2) collapsed + mean-pooled C=8!
                launch_gated_residual_apply(d_streams_, pend_y, pend_post, sub, stream_compute_);
                pend_y = nullptr; pend_post = nullptr;
                trace_collapse_and_meanpool_c8_kernel<<<sub / 8, 256, 0, stream_compute_>>>(
                    d_streams_,
                    d_hbar2 + static_cast<size_t>(off) * 2048,
                    d_coarse2 + static_cast<size_t>(off / 8) * ModelConfig::HC_FLAT_DIM,
                    sub);
            }
        }
        if (pend_y) launch_gated_residual_apply(d_streams_, pend_y, pend_post, sub, stream_compute_);
        kv_.seq_len += sub;
        state_.ple_last_ids[0] = hist[sub];
        state_.ple_last_ids[1] = hist[sub + 1];
        off += sub;
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(h_out_hbar2_f16, d_hbar2, static_cast<size_t>(N_pre) * 2048 * sizeof(uint16_t),
                                  cudaMemcpyDeviceToHost, stream_compute_));
    if (h_out_exact_gdn_s_f16) {
        const float* s3 = state_.gdn_state[state_.committed] + 3ULL * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS;
        trace_f32_to_f16_kernel<<<(gdn_27_elems + 255) / 256, 256, 0, stream_compute_>>>(s3, d_gdn_f16, gdn_27_elems);
        HF_CUDA_CHECK(cudaMemcpyAsync(h_out_exact_gdn_s_f16, d_gdn_f16, gdn_27_elems * sizeof(uint16_t),
                                      cudaMemcpyDeviceToHost, stream_compute_));
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));

    // ---- PASS 2: Coarse C=8 Sweep through L3..L39 on d_coarse2 [M_c, 4, 2048] (exact runtime Mode-A RoPE 8m+3.5!) ----
    // Keep Pass-1's exact KV cache intact so Pass 2 attends with chunk-center RoPE (8m+3.5) over exact [0..N_pre-1]!
    state_.reset(stream_compute_);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
    ple_dma_in_flight_ = false;
    HF_CUDA_CHECK(cudaMemcpyAsync(d_streams_, d_coarse2,
                                  static_cast<size_t>(M_c) * ModelConfig::HC_FLAT_DIM * sizeof(float),
                                  cudaMemcpyDeviceToDevice, stream_compute_));
    const float* pend_y = nullptr;
    const float* pend_post = nullptr;
    float* cur_post = d_post_a_;
    float* alt_post = d_post_b_;
    PhotonGdnLayerGate default_gate{};
    default_gate.decay_mult = d_dmult8;
    default_gate.c_eff      = d_ceff44;

    for (int l = 3; l < ModelConfig::NUM_LAYERS; ++l) {
        const auto& lw = weights_.layers[l];
        launch_gated_residual_mix(
            d_streams_, lw.attn_hc, pend_y, pend_post,
            d_mixed_, cur_post, d_work_scratch_, cublas_, M_c, stream_compute_);
        if (lw.is_qsa) {
            const int qo = ModelConfig::qsa_layer_ordinal(l);
            QsaPhotonCoarseHooks dh{};
            dh.dump_k_raw_out        = d_qk_tmp;
            dh.dump_v_out            = d_qv_tmp;
            dh.dump_idx_k_raw_out    = d_qi_tmp;
            dh.trace_attend_exact_kv = true;
            launch_qsa_forward(
                d_mixed_, lw.qsa, qo, kv_, 0, d_sublayer_y_, d_work_scratch_,
                M_c, stream_compute_, nullptr, false, cublas_, false, &dh, nullptr);
            trace_pack_qsa_1152_kernel<<<M_c, 256, 0, stream_compute_>>>(d_qk_tmp, d_qv_tmp, d_qi_tmp, d_qpack, M_c);
            HF_CUDA_CHECK(cudaMemcpyAsync(
                h_out_coarse_qsa_f16 + static_cast<size_t>(qo) * M_c * 1152,
                d_qpack, static_cast<size_t>(M_c) * 1152 * sizeof(uint16_t),
                cudaMemcpyDeviceToHost, stream_compute_));
        } else {
            launch_gdn_forward(
                d_mixed_, lw.gdn, ModelConfig::gdn_layer_ordinal(l),
                state_, false, d_sublayer_y_, d_work_scratch_, cublas_, M_c, stream_compute_,
                nullptr, nullptr, nullptr, &default_gate);
        }
        pend_y = d_sublayer_y_; pend_post = cur_post; std::swap(cur_post, alt_post);

        launch_gated_residual_mix(
            d_streams_, lw.mlp_hc, pend_y, pend_post,
            d_mixed_, cur_post, d_work_scratch_, cublas_, M_c, stream_compute_);
        launch_moe_forward(d_mixed_, lw.moe, d_sublayer_y_, d_work_scratch_, M_c, stream_compute_);
        pend_y = d_sublayer_y_; pend_post = cur_post; std::swap(cur_post, alt_post);
    }
    if (h_out_coarse_gdn_s_f16) {
        const float* s3 = state_.gdn_state[state_.committed] + 3ULL * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS;
        trace_f32_to_f16_kernel<<<(gdn_27_elems + 255) / 256, 256, 0, stream_compute_>>>(s3, d_gdn_f16, gdn_27_elems);
        HF_CUDA_CHECK(cudaMemcpyAsync(h_out_coarse_gdn_s_f16, d_gdn_f16, gdn_27_elems * sizeof(uint16_t),
                                      cudaMemcpyDeviceToHost, stream_compute_));
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));

    HF_CUDA_CHECK(cudaFree(d_hbar2));
    HF_CUDA_CHECK(cudaFree(d_coarse2));
    HF_CUDA_CHECK(cudaFree(d_qk_tmp));
    HF_CUDA_CHECK(cudaFree(d_qv_tmp));
    HF_CUDA_CHECK(cudaFree(d_qi_tmp));
    HF_CUDA_CHECK(cudaFree(d_qpack));
    HF_CUDA_CHECK(cudaFree(d_gdn_f16));
    HF_CUDA_CHECK(cudaFree(d_dmult8));
    HF_CUDA_CHECK(cudaFree(d_ceff44));
}

const float* HyperFoldEngine::forward_verify_speculative(const int64_t* tokens, int M) {
    if (!initialized_ || M <= 0 || M > DualSlotRecurrentState::MAX_VERIFY_TOK) {
        throw std::runtime_error("forward_verify_speculative requires 1 <= M <= 8");
    }
    const int current_len = cfg_.photon_rolling_kv ? kv_.logical_seq_len : kv_.seq_len;
    if (current_len + M > total_context_capacity()) {
        throw std::runtime_error("QSA KV cache capacity exceeded during speculative verify");
    }
    prepare_rolling_kv_for_append(M);
    last_fwd_computed_argmax_ = false;
    const int past_len = kv_.seq_len;

    int64_t hist[2 + DualSlotRecurrentState::MAX_VERIFY_TOK];
    hist[0] = state_.ple_last_ids[0];
    hist[1] = state_.ple_last_ids[1];
    for (int i = 0; i < M; ++i) hist[2 + i] = tokens[i];

    // ULTRA-FAST STATIC CUDA GRAPH PATH FOR M=1..8 SPECULATIVE VERIFY (eliminates ~1,000 eager launches!)
    if (use_m1_cuda_graph_ && !cfg_.photon_rolling_kv &&
        host_dma_.has_disjoint_heads() && kv_.seq_len + M <= kv_.max_tokens) {
        for (int i = 0; i < M; ++i) {
            host_dma_.pack_m1_token_host(
                hist + i,
                h_ver_pkt_->embed + static_cast<size_t>(i) * ModelConfig::HIDDEN_SIZE,
                h_ver_pkt_->ngram_rows + static_cast<size_t>(i) * ModelConfig::PLE_NUM_HEADS * host_dma_.ple_row_words());
        }
        h_ver_pkt_->past_len = past_len;

        const int slot = state_.committed;
        const int is_sparse = ((past_len + M - 1) >= ModelConfig::QSA_SPARSE_THRESHOLD) ? 1 : 0;
        if (graph_ver_exec_[slot][M][is_sparse] == nullptr) {
            capture_verify_graph(slot, M, is_sparse);
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_ver_pkt_, h_ver_pkt_, sizeof(VerifyInputPacket), cudaMemcpyHostToDevice, stream_compute_));
        HF_CUDA_CHECK(cudaGraphLaunch(graph_ver_exec_[slot][M][is_sparse], stream_compute_));
        return d_logits_;
    }

    if (ple_dma_in_flight_) {
        HF_CUDA_CHECK(cudaEventSynchronize(ev_ple_done_));
        ple_dma_in_flight_ = false;
    }
    const int num_unique = host_dma_.prefetch_tokens_async(
        hist, /*ctx_len=*/2, M,
        d_embed_stage_, d_ngram_rows_, d_ngram_inv_, d_ngram_heads_, /*fetch_embed=*/true);
    host_dma_.wait_dma_on_stream(stream_compute_);

    launch_expand_streams_bf16_to_f32(d_embed_stage_, d_streams_, M, stream_compute_);

    const float* pend_y = nullptr;
    const float* pend_post = nullptr;
    float* cur_post = d_post_a_;
    float* alt_post = d_post_b_;

    for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
        if (l == ModelConfig::PLE_LAYER_IDX) {
            if (pend_y != nullptr) {
                launch_gated_residual_apply(d_streams_, pend_y, pend_post, M, stream_compute_);
                pend_y = nullptr;
                pend_post = nullptr;
            }
            launch_ple_engram_forward(
                d_streams_, weights_.ple,
                d_ngram_rows_, d_ngram_heads_, d_ngram_inv_, num_unique,
                state_, /*speculative_verify=*/true,
                d_work_scratch_, cublas_, M, stream_compute_);
            HF_CUDA_CHECK(cudaEventRecord(ev_ple_done_, stream_compute_));
            ple_dma_in_flight_ = true;
        }

        const auto& lw = weights_.layers[l];
        launch_gated_residual_mix(
            d_streams_, lw.attn_hc, pend_y, pend_post,
            d_mixed_, cur_post, d_work_scratch_, cublas_, M, stream_compute_);

        if (lw.is_qsa) {
            launch_qsa_forward(
                d_mixed_, lw.qsa, ModelConfig::qsa_layer_ordinal(l),
                kv_, past_len, d_sublayer_y_, d_work_scratch_, M, stream_compute_,
                nullptr, false, cublas_, /*speculative_verify=*/true,
                nullptr, tier2_kv_.enabled ? &tier2_kv_ : nullptr);
        } else {
            launch_gdn_forward(
                d_mixed_, lw.gdn, ModelConfig::gdn_layer_ordinal(l),
                state_, /*speculative_verify=*/true,
                d_sublayer_y_, d_work_scratch_, cublas_, M, stream_compute_,
                stream_aux_, ev_fork_, ev_join_);
        }
        pend_y = d_sublayer_y_;
        pend_post = cur_post;
        std::swap(cur_post, alt_post);

        launch_gated_residual_mix(
            d_streams_, lw.mlp_hc, pend_y, pend_post,
            d_mixed_, cur_post, d_work_scratch_, cublas_, M, stream_compute_);

        launch_moe_forward(d_mixed_, lw.moe, d_sublayer_y_, d_work_scratch_, M, stream_compute_,
                           stream_aux_, ev_fork_, ev_join_);
        pend_y = d_sublayer_y_;
        pend_post = cur_post;
        std::swap(cur_post, alt_post);
    }

    launch_gated_residual_mix(
        d_streams_, weights_.final_mixer, pend_y, pend_post,
        d_mixed_, nullptr, d_work_scratch_, cublas_, M, stream_compute_);

    // Preserve all M pre-collapse 4-stream stacks for the drafter's next step!
    HF_CUDA_CHECK(cudaMemcpyAsync(d_verify_streams_, d_streams_,
                                  static_cast<size_t>(M) * ModelConfig::HC_FLAT_DIM * sizeof(float),
                                  cudaMemcpyDeviceToDevice, stream_compute_));

    // Project ALL M verify positions through 6-bpw lm_head -> d_logits_ [M, 248320]!
    launch_exl3_linear(d_mixed_, d_work_scratch_, weights_.lm_head, d_logits_, nullptr, M, stream_compute_);
    if (weights_.lm_head_lora.loaded) {
        launch_lm_head_lora_add(d_mixed_, weights_.lm_head_lora, d_logits_, d_work_scratch_, M, stream_compute_);
    }
    return d_logits_;
}

void HyperFoldEngine::commit_speculative(const int64_t* verify_tokens, int num_accepted, int total_verify) {
    if (num_accepted <= 0 || num_accepted > total_verify) {
        throw std::runtime_error("commit_speculative: invalid num_accepted");
    }
    const int past_before = kv_.seq_len;
    launch_commit_recurrent_state(state_, weights_, num_accepted, total_verify, stream_compute_);
    launch_commit_qsa_indexer_state(kv_, weights_, past_before, num_accepted, total_verify, stream_compute_);

    // Update committed pre-collapse stream stack & collapsed hidden for accepted position `num_accepted - 1`
    const int last_acc = num_accepted - 1;
    HF_CUDA_CHECK(cudaMemcpyAsync(d_prev_streams_,
                                  d_verify_streams_ + static_cast<size_t>(last_acc) * ModelConfig::HC_FLAT_DIM,
                                  ModelConfig::HC_FLAT_DIM * sizeof(float),
                                  cudaMemcpyDeviceToDevice, stream_compute_));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_last_mixed_,
                                  d_mixed_ + static_cast<size_t>(last_acc) * ModelConfig::HIDDEN_SIZE,
                                  ModelConfig::HIDDEN_SIZE * sizeof(half),
                                  cudaMemcpyDeviceToDevice, stream_compute_));

    kv_.seq_len += num_accepted;
    if (cfg_.photon_rolling_kv) kv_.logical_seq_len += num_accepted;
    if (num_accepted == 1) {
        state_.ple_last_ids[0] = state_.ple_last_ids[1];
        state_.ple_last_ids[1] = verify_tokens[0];
    } else {
        state_.ple_last_ids[0] = verify_tokens[num_accepted - 2];
        state_.ple_last_ids[1] = verify_tokens[num_accepted - 1];
    }
}

SpeculativeAcceptResult HyperFoldEngine::decode_step_speculative_mtp(
    int64_t pending_token,
    int draft_k,
    const SamplingParams& params,
    uint64_t step_counter
) {
    if (!weights_.mtp.loaded) {
        throw std::runtime_error("decode_step_speculative_mtp requires cfg.load_mtp = true");
    }
    draft_k = std::max(1, std::min(draft_k, DualSlotRecurrentState::MAX_VERIFY_TOK - 1));

    // 1. Draft K tokens autoregressively on GPU via static CUDA/HIP Graph (1x 40B H2D + 1x GraphLaunch!)
    int64_t verify_tokens[DualSlotRecurrentState::MAX_VERIFY_TOK] = {};
    verify_tokens[0] = pending_token;

    int mtp_base_pos = mtp_kv_.seq_len;
    if (cfg_.photon_rolling_kv &&
        (mtp_rolling_saturated_ || mtp_base_pos + draft_k > mtp_kv_.max_tokens)) {
        // The independent draft cache has no logical/physical rolling map. Stop drafting at saturation;
        // exact target-only decode below preserves global RoPE positions and cannot read stale draft KV.
        mtp_rolling_saturated_ = true;
        const int64_t* pending = &pending_token;
        forward_tokens(pending, 1, /*compute_logits=*/true, nullptr);
        SpeculativeAcceptResult result{};
        result.num_emitted = 1;
        result.emitted_tokens[0] = sample_token_gpu(params, step_counter);
        return result;
    }
    SamplingParams draft_greedy{};
    draft_greedy.temperature = 0.0f;

    if (use_m1_cuda_graph_ && draft_k <= 5 && (mtp_base_pos + draft_k) <= mtp_kv_.max_tokens) {
        const int is_sparse = ((mtp_base_pos + draft_k - 1) >= ModelConfig::QSA_SPARSE_THRESHOLD) ? 1 : 0;
        if (graph_mtp_exec_[draft_k][is_sparse] == nullptr) {
            cudaGraph_t g = nullptr;
            HF_CUDA_CHECK(cudaStreamBeginCapture(stream_compute_, cudaStreamCaptureModeRelaxed));
            const float* cur_streams = d_prev_streams_;
            float* next_streams = d_mtp_streams_a_;
            float* alt_streams  = d_mtp_streams_b_;
            for (int k = 0; k < draft_k; ++k) {
                const int64_t* tok_ptr = (k == 0) ? &d_mtp_pkt_->pending_token : (d_spec_draft_ + k);
                launch_mtp_single_step_gpu_tok(
                    cur_streams, d_embed_mapped_, tok_ptr, /*mtp_pos=*/0,
                    weights_, mtp_kv_,
                    next_streams, d_mtp_logits_, d_work_scratch_, cublas_, stream_compute_,
                    &d_mtp_pkt_->pos[k], is_sparse != 0);
                launch_sample_single_248k(d_mtp_logits_, draft_greedy, static_cast<uint64_t>(k),
                                          d_work_scratch_, d_spec_draft_ + k + 1, stream_compute_);
                cur_streams = next_streams;
                std::swap(next_streams, alt_streams);
            }
            HF_CUDA_CHECK(cudaStreamEndCapture(stream_compute_, &g));
            HF_CUDA_CHECK(cudaGraphInstantiate(&graph_mtp_exec_[draft_k][is_sparse], g, nullptr, nullptr, 0));
            HF_CUDA_CHECK(cudaGraphDestroy(g));
        }

        h_mtp_pkt_->pending_token = pending_token;
        for (int k = 0; k < draft_k; ++k) {
            h_mtp_pkt_->pos[k] = mtp_base_pos + k;
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(d_mtp_pkt_, h_mtp_pkt_, sizeof(MtpDraftPacket),
                                      cudaMemcpyHostToDevice, stream_compute_));
        HF_CUDA_CHECK(cudaGraphLaunch(graph_mtp_exec_[draft_k][is_sparse], stream_compute_));
    } else {
        const float* cur_streams = d_prev_streams_;
        float* next_streams = d_mtp_streams_a_;
        float* alt_streams  = d_mtp_streams_b_;
        HF_CUDA_CHECK(cudaMemcpyAsync(d_spec_draft_, &pending_token, sizeof(int64_t),
                                      cudaMemcpyHostToDevice, stream_compute_));
        for (int k = 0; k < draft_k; ++k) {
            launch_mtp_single_step_gpu_tok(
                cur_streams, d_embed_mapped_, d_spec_draft_ + k, mtp_base_pos + k,
                weights_, mtp_kv_,
                next_streams, d_mtp_logits_, d_work_scratch_, cublas_, stream_compute_);
            launch_sample_single_248k(d_mtp_logits_, draft_greedy, step_counter * 16 + k,
                                      d_work_scratch_, d_spec_draft_ + k + 1, stream_compute_);
            cur_streams = next_streams;
            std::swap(next_streams, alt_streams);
        }
    }
    // Single D2H copy + sync for all draft_k tokens at once
    HF_CUDA_CHECK(cudaMemcpyAsync(verify_tokens + 1, d_spec_draft_ + 1,
                                  static_cast<size_t>(draft_k) * sizeof(int64_t),
                                  cudaMemcpyDeviceToHost, stream_compute_));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));

    // 2. Parallel target verification on M = draft_k + 1 tokens!
    const int M = draft_k + 1;
    forward_verify_speculative(verify_tokens, M);

    // 3. Exact full-248K speculative verification on GPU (d_spec_draft_ + 1 already on GPU!)
    launch_speculative_verify_248k(
        d_logits_, d_spec_draft_ + 1,
        /*draft_probs_full=*/nullptr, /*draft_probs_sub=*/nullptr, /*sub_to_full=*/nullptr, 0,
        draft_k, params, step_counter, d_work_scratch_,
        d_spec_acc_, d_spec_emitted_, stream_compute_);

    SpeculativeAcceptResult res{};
    HF_CUDA_CHECK(cudaMemcpyAsync(&res.num_accepted_drafts, d_spec_acc_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_compute_));
    HF_CUDA_CHECK(cudaMemcpyAsync(res.emitted_tokens, d_spec_emitted_, static_cast<size_t>(M) * sizeof(int64_t),
                                  cudaMemcpyDeviceToHost, stream_compute_));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));

    res.num_emitted = res.num_accepted_drafts + 1;

    // 4. Commit (num_accepted_drafts + 1) tokens via 0 ns swap or ~18 us parallel replay!
    commit_speculative(verify_tokens, res.num_emitted, M);
    mtp_kv_.seq_len = mtp_base_pos + res.num_emitted;
    return res;
}

SpeculativeAcceptResult HyperFoldEngine::decode_step_speculative_dfly2(
    int64_t pending_token,
    int draft_k,
    const SamplingParams& params,
    uint64_t step_counter,
    double* out_draft_ms,
    double* out_verify_ms
) {
    if (!dfly2_.loaded) {
        throw std::runtime_error("decode_step_speculative_dfly2 requires cfg.load_dfly2 = true");
    }
    const int avail_toks = total_context_capacity() - kv_.seq_len;
    if (avail_toks <= 1) {
        throw std::runtime_error("QSA KV cache capacity reached during speculative decode");
    }
    draft_k = std::max(1, std::min({draft_k, 5, avail_toks - 1}));
    const int M = draft_k + 1;

    // 1. Static CUDA Graph 5-step Cross-QSA DFly2 Draft purely on GPU (<= 0.95 ms, ZERO host sync across steps!)
    if (graph_dfly2_exec_[draft_k] == nullptr) {
        cudaGraph_t g = nullptr;
        HF_CUDA_CHECK(cudaStreamBeginCapture(stream_compute_, cudaStreamCaptureModeRelaxed));
        launch_dfly2_draft_k_gpu(
            dfly2_, d_last_mixed_, d_embed_mapped_, kv_, d_dfly_pkt_,
            draft_k, d_spec_draft_, d_dfly_probs_sub_, d_work_scratch_, stream_compute_,
            tier2_kv_.enabled ? &tier2_kv_ : nullptr);
        HF_CUDA_CHECK(cudaStreamEndCapture(stream_compute_, &g));
        HF_CUDA_CHECK(cudaGraphInstantiate(&graph_dfly2_exec_[draft_k], g, nullptr, nullptr, 0));
        HF_CUDA_CHECK(cudaGraphDestroy(g));
    }

    h_dfly_pkt_->pending_token   = pending_token;
    h_dfly_pkt_->seed            = params.seed;
    h_dfly_pkt_->step_counter    = step_counter;
    h_dfly_pkt_->target_past_len = kv_.seq_len;
    h_dfly_pkt_->temperature     = params.temperature;
    h_dfly_pkt_->top_p           = params.top_p;
    h_dfly_pkt_->top_k           = params.top_k;

    cudaEvent_t td0 = nullptr, td1 = nullptr, tv1 = nullptr;
    if (out_draft_ms || out_verify_ms) {
        HF_CUDA_CHECK(cudaEventCreate(&td0));
        HF_CUDA_CHECK(cudaEventCreate(&td1));
        HF_CUDA_CHECK(cudaEventCreate(&tv1));
        HF_CUDA_CHECK(cudaEventRecord(td0, stream_compute_));
    }

    HF_CUDA_CHECK(cudaMemcpyAsync(d_dfly_pkt_, h_dfly_pkt_, sizeof(DFly2RuntimePacket),
                                  cudaMemcpyHostToDevice, stream_compute_));
    HF_CUDA_CHECK(cudaGraphLaunch(graph_dfly2_exec_[draft_k], stream_compute_));

    int64_t verify_tokens[DualSlotRecurrentState::MAX_VERIFY_TOK] = {};
    verify_tokens[0] = pending_token;
    HF_CUDA_CHECK(cudaMemcpyAsync(verify_tokens + 1, d_spec_draft_,
                                  static_cast<size_t>(draft_k) * sizeof(int64_t),
                                  cudaMemcpyDeviceToHost, stream_compute_));
    if (td1) HF_CUDA_CHECK(cudaEventRecord(td1, stream_compute_));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));

    // 2. Parallel Target Verify on M = draft_k + 1 tokens (full 40-layer EXL3 backbone!)
    forward_verify_speculative(verify_tokens, M);

    // 3. Exact mathematically lossless Leviathan verification + full-248,320 residual/bonus sampling!
    const float* draft_probs_sub = (params.temperature > 1e-5f) ? d_dfly_probs_sub_ : nullptr;
    launch_speculative_verify_248k(
        d_logits_, d_spec_draft_,
        /*draft_probs_full=*/nullptr, draft_probs_sub, dfly2_.sub_to_full, static_cast<int>(dfly2_.hdr.sub_vocab),
        draft_k, params, step_counter, d_work_scratch_,
        d_spec_acc_, d_spec_emitted_, stream_compute_);

    SpeculativeAcceptResult res{};
    HF_CUDA_CHECK(cudaMemcpyAsync(&res.num_accepted_drafts, d_spec_acc_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_compute_));
    HF_CUDA_CHECK(cudaMemcpyAsync(res.emitted_tokens, d_spec_emitted_, static_cast<size_t>(M) * sizeof(int64_t),
                                  cudaMemcpyDeviceToHost, stream_compute_));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
    res.num_emitted = res.num_accepted_drafts + 1;

    // 4. Dual-slot commit (0 ns pointer swap on full accept, ~370 us exact parallel replay on partial!)
    commit_speculative(verify_tokens, res.num_emitted, M);

    // 5. LazyPHOTON On-Demand Decode-Time Exact KV Materialization (zero cost unless attention shifts onto un-refreshed spans!)
    if (lazy_active_) {
        maybe_lazy_refresh_decode();
    }

    if (tv1) {
        HF_CUDA_CHECK(cudaEventRecord(tv1, stream_compute_));
        HF_CUDA_CHECK(cudaEventSynchronize(tv1));
        float dms = 0.0f, vms = 0.0f;
        HF_CUDA_CHECK(cudaEventElapsedTime(&dms, td0, td1));
        HF_CUDA_CHECK(cudaEventElapsedTime(&vms, td1, tv1));
        if (out_draft_ms)  *out_draft_ms  = dms;
        if (out_verify_ms) *out_verify_ms = vms;
        HF_CUDA_CHECK(cudaEventDestroy(td0));
        HF_CUDA_CHECK(cudaEventDestroy(td1));
        HF_CUDA_CHECK(cudaEventDestroy(tv1));
    }
    return res;
}

int64_t HyperFoldEngine::sample_token_gpu(const SamplingParams& params, uint64_t step_counter) {
    if (params.temperature <= 1e-5f) return sample_argmax_gpu();
    launch_sample_single_248k(d_logits_, params, step_counter, d_work_scratch_, d_argmax_out_, stream_compute_);
    int64_t id = 0;
    HF_CUDA_CHECK(cudaMemcpyAsync(&id, d_argmax_out_, sizeof(int64_t), cudaMemcpyDeviceToHost, stream_compute_));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
    return id;
}

int64_t HyperFoldEngine::sample_argmax_gpu() {
    if (!last_fwd_computed_argmax_) {
        launch_fast_argmax_vocab(d_logits_, d_work_scratch_, d_argmax_out_, ModelConfig::VOCAB_SIZE, stream_compute_);
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }
    int64_t id = 0;
    HF_CUDA_CHECK(cudaMemcpyAsync(&id, d_argmax_out_, sizeof(int64_t), cudaMemcpyDeviceToHost, stream_compute_));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
    return id;
}

void HyperFoldEngine::copy_last_logits_to_host(std::vector<float>& out_logits) const {
    out_logits.resize(ModelConfig::VOCAB_SIZE);
    HF_CUDA_CHECK(cudaMemcpyAsync(out_logits.data(), d_logits_,
                                  ModelConfig::VOCAB_SIZE * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream_compute_));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
}

} // namespace hf
