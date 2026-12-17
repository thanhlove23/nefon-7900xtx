// GPU parity tests for the HIP QSA optimization paths added in PR #19.
// Includes the kernel translation unit directly so the internal kernels can be
// exercised without exporting them from the library ABI.

#include "../csrc/attention/qsa_paged_int8.cu"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace hf {
namespace {

template <typename T>
T* alloc_device(size_t count, bool zero = false) {
    void* ptr = nullptr;
    const size_t bytes = (count == 0 ? 1 : count) * sizeof(T);
    HF_CUDA_CHECK(cudaMalloc(&ptr, bytes));
    if (zero) HF_CUDA_CHECK(cudaMemset(ptr, 0, bytes));
    return static_cast<T*>(ptr);
}

template <typename T>
void free_device(T* ptr) {
    if (ptr != nullptr) HF_CUDA_CHECK(cudaFree(ptr));
}

struct ErrorStats {
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    int nonfinite = 0;
};

ErrorStats compare_f32(const std::vector<float>& got, const std::vector<float>& ref,
                       float rel_floor = 0.1f) {
    ErrorStats stats;
    if (got.size() != ref.size()) {
        stats.nonfinite += 1;
        return stats;
    }
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            ++stats.nonfinite;
            continue;
        }
        const float diff = std::fabs(got[i] - ref[i]);
        stats.max_abs = std::max(stats.max_abs, diff);
        if (std::fabs(ref[i]) > rel_floor) {
            stats.max_rel = std::max(stats.max_rel, diff / std::fabs(ref[i]));
        }
    }
    return stats;
}

bool stats_pass(const ErrorStats& stats, float atol, float rtol) {
    return stats.nonfinite == 0 && stats.max_abs <= atol && stats.max_rel <= rtol;
}

// ---------------------------------------------------------------------------
// (a) Register-resident FP16-dot2 indexer scorer vs 1-warp baseline scorer.
// ---------------------------------------------------------------------------
template <int MF>
int run_indexer_reg_f16_case(int total_blks, int seed) {
    constexpr float kAtol = 2e-3f;
    constexpr float kRtol = 1e-2f;
    const int past_len = total_blks * 4 - MF;
    const int score_stride = total_blks;

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> h_q(static_cast<size_t>(MF) * 4 * 128);
    for (float& v : h_q) v = dist(rng);
    std::vector<half> h_pool(static_cast<size_t>(total_blks) * 128);
    for (half& v : h_pool) v = __float2half(dist(rng));

    float* d_q = alloc_device<float>(h_q.size());
    half* d_pool = alloc_device<half>(h_pool.size());
    float* d_ref = alloc_device<float>(static_cast<size_t>(MF) * score_stride, true);
    float* d_reg = alloc_device<float>(static_cast<size_t>(MF) * score_stride, true);
    HF_CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_pool, h_pool.data(), h_pool.size() * sizeof(half), cudaMemcpyHostToDevice));

    qsa_indexer_score_blocks_warp_kernel<MF><<<64, 256>>>(
        d_q, d_pool, d_ref, past_len, nullptr, score_stride, total_blks, nullptr);
    qsa_indexer_score_blocks_warp_reg_f16_kernel<MF><<<64, 256>>>(
        d_q, d_pool, d_reg, past_len, nullptr, score_stride, total_blks, nullptr);
    HF_CUDA_CHECK(cudaGetLastError());
    HF_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_ref(static_cast<size_t>(MF) * score_stride);
    std::vector<float> h_reg(static_cast<size_t>(MF) * score_stride);
    HF_CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(h_reg.data(), d_reg, h_reg.size() * sizeof(float), cudaMemcpyDeviceToHost));

    const ErrorStats stats = compare_f32(h_reg, h_ref);
    int masked = 0;
    int bad_causal = 0;
    for (int m = 0; m < MF; ++m) {
        const int nb_q = (past_len + m + 1) >> 2;
        for (int b = 0; b < total_blks; ++b) {
            const size_t idx = static_cast<size_t>(m) * score_stride + b;
            if (b >= nb_q) {
                ++masked;
                if (h_ref[idx] != -1e30f || h_reg[idx] != -1e30f) ++bad_causal;
            } else if (!(h_ref[idx] > -1e20f) || !(h_reg[idx] > -1e20f)) {
                ++bad_causal;
            }
        }
    }

    const bool ok = stats_pass(stats, kAtol, kRtol) && bad_causal == 0;
    std::printf("[%s] indexer_reg_f16 M=%d total_blks=%d causal_masked=%d max_abs=%.6g max_rel=%.6g nonfinite=%d bad_causal=%d\n",
                ok ? "PASS" : "FAIL", MF, total_blks, masked,
                stats.max_abs, stats.max_rel, stats.nonfinite, bad_causal);

    free_device(d_q);
    free_device(d_pool);
    free_device(d_ref);
    free_device(d_reg);
    return ok ? 0 : 1;
}

// ---------------------------------------------------------------------------
// (b) Union8 mask grouping vs flat union: identical (block, mask) multiset,
//     grouped masks in non-increasing order.
// ---------------------------------------------------------------------------
int run_union8_grouping_case(int seed) {
    constexpr int M = 9; // two groups, second group partial
    constexpr int kPastLen = 320;
    constexpr int kQueryStride = 1;
    constexpr int kMaxBlock = 4096;
    const int n_groups = (M + 7) / 8;
    const int counts[M] = {17, 63, 0, 128, 5, 512, 256, 32, 64};

    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> block_dist(0, kMaxBlock - 1);
    std::vector<int32_t> h_sel(static_cast<size_t>(M) * 512, 0);
    std::vector<int32_t> h_cnt(M, 0);
    for (int m = 0; m < M; ++m) {
        h_cnt[m] = counts[m];
        std::vector<bool> seen(kMaxBlock, false);
        std::vector<int32_t> row;
        row.reserve(static_cast<size_t>(counts[m]));
        const int common = std::min(32, counts[m]);
        for (int i = 0; i < common; ++i) {
            const int32_t b = 3 + i * 7;
            if (!seen[b]) {
                seen[b] = true;
                row.push_back(b);
            }
        }
        while (static_cast<int>(row.size()) < counts[m]) {
            const int b = block_dist(rng);
            if (!seen[b]) {
                seen[b] = true;
                row.push_back(b);
            }
        }
        for (size_t i = 0; i < row.size(); ++i) {
            h_sel[static_cast<size_t>(m) * 512 + i] = row[i];
        }
    }

    const size_t u_elems = static_cast<size_t>(n_groups) * QSA_UNION8_STRIDE;
    int32_t* d_sel = alloc_device<int32_t>(h_sel.size());
    int32_t* d_cnt = alloc_device<int32_t>(h_cnt.size());
    int32_t* d_blks0 = alloc_device<int32_t>(u_elems, true);
    uint8_t* d_masks0 = alloc_device<uint8_t>(u_elems, true);
    int32_t* d_cnts0 = alloc_device<int32_t>(n_groups, true);
    int32_t* d_blks1 = alloc_device<int32_t>(u_elems, true);
    uint8_t* d_masks1 = alloc_device<uint8_t>(u_elems, true);
    int32_t* d_cnts1 = alloc_device<int32_t>(n_groups, true);
    HF_CUDA_CHECK(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_cnt, h_cnt.data(), h_cnt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    qsa_build_union8_kernel<false><<<n_groups, 256>>>(
        d_sel, d_cnt, d_blks0, d_masks0, d_cnts0, kPastLen, M, kQueryStride);
    qsa_build_union8_kernel<true><<<n_groups, 256>>>(
        d_sel, d_cnt, d_blks1, d_masks1, d_cnts1, kPastLen, M, kQueryStride);
    HF_CUDA_CHECK(cudaGetLastError());
    HF_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> h_blks0(u_elems), h_blks1(u_elems);
    std::vector<uint8_t> h_masks0(u_elems), h_masks1(u_elems);
    std::vector<int32_t> h_cnts0(n_groups), h_cnts1(n_groups);
    HF_CUDA_CHECK(cudaMemcpy(h_blks0.data(), d_blks0, u_elems * sizeof(int32_t), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(h_blks1.data(), d_blks1, u_elems * sizeof(int32_t), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(h_masks0.data(), d_masks0, u_elems, cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(h_masks1.data(), d_masks1, u_elems, cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(h_cnts0.data(), d_cnts0, n_groups * sizeof(int32_t), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(h_cnts1.data(), d_cnts1, n_groups * sizeof(int32_t), cudaMemcpyDeviceToHost));

    int failures = 0;
    int total_pairs = 0;
    for (int g = 0; g < n_groups; ++g) {
        const int c0 = h_cnts0[g];
        const int c1 = h_cnts1[g];
        if (c0 != c1 || c1 <= 0 || c1 > QSA_UNION8_STRIDE) {
            std::printf("[FAIL] union8 group %d count mismatch/range: flat=%d grouped=%d\n", g, c0, c1);
            ++failures;
            continue;
        }
        const size_t g_off = static_cast<size_t>(g) * QSA_UNION8_STRIDE;
        std::vector<std::pair<int32_t, uint8_t>> flat_pairs;
        std::vector<std::pair<int32_t, uint8_t>> grouped_pairs;
        flat_pairs.reserve(static_cast<size_t>(c0));
        grouped_pairs.reserve(static_cast<size_t>(c1));
        for (int i = 0; i < c0; ++i) flat_pairs.emplace_back(h_blks0[g_off + i], h_masks0[g_off + i]);
        for (int i = 0; i < c1; ++i) grouped_pairs.emplace_back(h_blks1[g_off + i], h_masks1[g_off + i]);
        std::sort(flat_pairs.begin(), flat_pairs.end());
        std::sort(grouped_pairs.begin(), grouped_pairs.end());
        if (flat_pairs != grouped_pairs) {
            std::printf("[FAIL] union8 group %d (block, mask) multiset differs (%d vs %d)\n",
                        g, c0, c1);
            ++failures;
        }
        for (int i = 1; i < c1; ++i) {
            if (grouped_pairs[i] == grouped_pairs[i - 1]) {
                std::printf("[FAIL] union8 group %d duplicate (block, mask) pair at %d\n", g, i);
                ++failures;
                break;
            }
        }
        for (int i = 1; i < c1; ++i) {
            if (h_masks1[g_off + i - 1] < h_masks1[g_off + i]) {
                std::printf("[FAIL] union8 group %d masks not descending at %d: %u < %u\n",
                            g, i, static_cast<unsigned>(h_masks1[g_off + i - 1]),
                            static_cast<unsigned>(h_masks1[g_off + i]));
                ++failures;
                break;
            }
        }
        total_pairs += c1;
    }

    std::printf("[%s] union8_grouping groups=%d total_pairs=%d failures=%d\n",
                failures == 0 ? "PASS" : "FAIL", n_groups, total_pairs, failures);

    free_device(d_sel);
    free_device(d_cnt);
    free_device(d_blks0);
    free_device(d_masks0);
    free_device(d_cnts0);
    free_device(d_blks1);
    free_device(d_masks1);
    free_device(d_cnts1);
    return failures == 0 ? 0 : 1;
}

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA

// ---------------------------------------------------------------------------
// (c1) Fused WMMA indexer scorer vs FP32 ReLU-sum CPU reference.
// ---------------------------------------------------------------------------
int run_fused_indexer_wmma_case(int total_blks, int M, int past_len, int seed) {
    constexpr int kQHeads = 4;
    constexpr int kDim = ModelConfig::QSA_IDX_HEAD_DIM;
    constexpr int kBlocksPerTile = 64;
    constexpr float kAtol = 2e-3f;
    constexpr float kRtol = 2e-3f;
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    const int query_stride = 1;
    const int t2_blocks = std::min(17, total_blks);
    const int vram_blocks = total_blks - t2_blocks;

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<half> h_q(static_cast<size_t>(M) * kQHeads * kDim);
    for (half& v : h_q) v = __float2half(dist(rng));
    std::vector<half> h_pool(static_cast<size_t>(total_blks) * kDim);
    for (half& v : h_pool) v = __float2half(dist(rng));

    std::vector<float> h_ref(static_cast<size_t>(M) * total_blks);
    for (int lm = 0; lm < M; ++lm) {
        const int nb_q = (past_len + (lm + 1) * query_stride) >> 2;
        for (int b = 0; b < total_blks; ++b) {
            const size_t idx = static_cast<size_t>(lm) * total_blks + b;
            if (b >= nb_q) {
                h_ref[idx] = -1e30f;
                continue;
            }
            const half* prow = h_pool.data() + static_cast<size_t>(b) * kDim;
            float relu_sum = 0.0f;
            for (int h = 0; h < kQHeads; ++h) {
                const half* qrow = h_q.data() + (static_cast<size_t>(lm) * kQHeads + h) * kDim;
                float dot = 0.0f;
                for (int d = 0; d < kDim; ++d) {
                    dot += __half2float(qrow[d]) * __half2float(prow[d]);
                }
                relu_sum += std::max(dot, 0.0f);
            }
            h_ref[idx] = relu_sum * kInvSqrt128;
        }
    }

    half* d_q = alloc_device<half>(h_q.size());
    half* d_pool0 = alloc_device<half>(static_cast<size_t>(vram_blocks) * kDim);
    half* d_pool1 = alloc_device<half>(static_cast<size_t>(t2_blocks) * kDim);
    float* d_scores0 = alloc_device<float>(static_cast<size_t>(M) * total_blks, true);
    float* d_scores1 = alloc_device<float>(static_cast<size_t>(M) * total_blks, true);
    HF_CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_pool0, h_pool.data(),
                             static_cast<size_t>(vram_blocks) * kDim * sizeof(half), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_pool1, h_pool.data() + static_cast<size_t>(vram_blocks) * kDim,
                             static_cast<size_t>(t2_blocks) * kDim * sizeof(half), cudaMemcpyHostToDevice));

    const dim3 grid((total_blks + kBlocksPerTile - 1) / kBlocksPerTile, (M + 31) / 32);
    qsa_indexer_fused_wmma_relu_sum_kernel<<<grid, 256>>>(
        d_q, d_pool0, d_pool1, d_scores0, past_len, M, total_blks,
        vram_blocks, t2_blocks, query_stride, false);
    qsa_indexer_fused_wmma_relu_sum_kernel<<<grid, 256>>>(
        d_q, d_pool0, d_pool1, d_scores1, past_len, M, total_blks,
        vram_blocks, t2_blocks, query_stride, true);
    HF_CUDA_CHECK(cudaGetLastError());
    HF_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_scores0(static_cast<size_t>(M) * total_blks);
    std::vector<float> h_scores1(static_cast<size_t>(M) * total_blks);
    HF_CUDA_CHECK(cudaMemcpy(h_scores0.data(), d_scores0, h_scores0.size() * sizeof(float), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(h_scores1.data(), d_scores1, h_scores1.size() * sizeof(float), cudaMemcpyDeviceToHost));

    const ErrorStats stats0 = compare_f32(h_scores0, h_ref);
    const ErrorStats stats1 = compare_f32(h_scores1, h_ref);
    const ErrorStats stats_cmp = compare_f32(h_scores1, h_scores0);
    int causal_masked = 0;
    int bad_causal = 0;
    for (int lm = 0; lm < M; ++lm) {
        const int nb_q = (past_len + (lm + 1) * query_stride) >> 2;
        for (int b = 0; b < total_blks; ++b) {
            const size_t idx = static_cast<size_t>(lm) * total_blks + b;
            if (b >= nb_q) {
                ++causal_masked;
                if (h_scores0[idx] != -1e30f || h_scores1[idx] != -1e30f) ++bad_causal;
            } else if (!(h_scores0[idx] > -1e20f) || !(h_scores1[idx] > -1e20f)) {
                ++bad_causal;
            }
        }
    }

    const bool ok = stats_pass(stats0, kAtol, kRtol) && stats_pass(stats1, kAtol, kRtol) &&
                    stats_cmp.max_abs <= kAtol && stats_cmp.max_rel <= kRtol &&
                    stats_cmp.nonfinite == 0 && bad_causal == 0;
    std::printf("[%s] fused_indexer_wmma total_blks=%d M=%d pf0_max_abs=%.6g pf1_max_abs=%.6g prefetch_diff=%.6g causal_masked=%d bad_causal=%d\n",
                ok ? "PASS" : "FAIL", total_blks, M,
                stats0.max_abs, stats1.max_abs, stats_cmp.max_abs, causal_masked, bad_causal);

    free_device(d_q);
    free_device(d_pool0);
    free_device(d_pool1);
    free_device(d_scores0);
    free_device(d_scores1);
    return ok ? 0 : 1;
}

// ---------------------------------------------------------------------------
// (c2) KVarN prefill WMMA Q_F16_DIRECT=true vs baseline Q_F16_DIRECT=false.
// ---------------------------------------------------------------------------
inline void store_half_bytes(uint8_t* base, size_t byte_off, half value) {
    uint16_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    std::memcpy(base + byte_off, &bits, sizeof(bits));
}

template <int V_BITS, bool UINT4_SCALES>
__global__ __launch_bounds__(32)
void test_kvarn_one_token_load(const float* q, const half* k, const half* v,
                              const uint8_t* tiles, float* out) {
    const int lane = threadIdx.x;
    float qr[8], a[8]{};
    for (int i=0;i<8;++i) qr[i] = q[lane*8+i] * 0.0625f;
    float mx=-1e30f, tot=0.f;
    // Force the scalar token path on two packed tokens: the local 'four' fast
    // path does not exercise either variant of these scale loads.
    for (int t=136;t<150;t+=13) {
        qsa_kvarn_attend_token<V_BITS, UINT4_SCALES>(qr,t,2,0,lane,k,v,k,v,tiles,mx,tot,a);
    }
    for (int i=0;i<8;++i) out[lane*8+i] = a[i];
    if (lane==0) { out[256]=mx; out[257]=tot; }
}

template <int V_BITS>
int run_prefill_kvarn_wmma_case(const char* label, int M, int past_len, bool sparse,
                                bool expect_zero, int seed, float atol, float rtol,
                                bool verify_rejected = false) {
    constexpr int D = 256;
    constexpr int G = kvarn::KVARN_GROUP;
    constexpr kvarn::KVarNTileLayout L = kvarn::KVarNTileLayout::make(D, 4, V_BITS);
    const int query_stride = 1;
    const int num_tiles = std::max(2, ((past_len + M * query_stride) >> 7) + 1);
    const size_t n_heads = static_cast<size_t>(M) * 16;

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> sym(-1.0f, 1.0f);
    std::uniform_real_distribution<float> ksc_dist(0.04f, 0.12f);
    std::uniform_real_distribution<float> kzp_dist(-0.4f, 0.4f);
    std::uniform_real_distribution<float> ksr_dist(0.05f, 0.20f);
    std::uniform_real_distribution<float> vsc_dist(0.04f, 0.12f);
    std::uniform_real_distribution<float> vsr_dist(0.05f, 0.20f);
    std::uniform_real_distribution<float> vzp_dist(-0.5f, 0.5f);
    std::uniform_int_distribution<int> byte_dist(0, 255);

    std::vector<float> h_q(n_heads * D);
    for (float& v : h_q) v = sym(rng);
    std::vector<half> h_gate(n_heads * D);
    for (half& v : h_gate) v = __float2half(sym(rng));

    std::vector<half> h_k_sink(128ULL * 2 * D);
    std::vector<half> h_v_sink(128ULL * 2 * D);
    std::vector<half> h_k_tail(256ULL * 2 * D);
    std::vector<half> h_v_tail(256ULL * 2 * D);
    for (half& v : h_k_sink) v = __float2half(sym(rng) * 0.5f);
    for (half& v : h_v_sink) v = __float2half(sym(rng) * 0.5f);
    for (half& v : h_k_tail) v = __float2half(sym(rng) * 0.5f);
    for (half& v : h_v_tail) v = __float2half(sym(rng) * 0.5f);

    std::vector<uint8_t> h_tiles(static_cast<size_t>(num_tiles) * 2 * L.tile_bytes);
    for (uint8_t& v : h_tiles) v = static_cast<uint8_t>(byte_dist(rng));
    for (int t = 0; t < num_tiles; ++t) {
        for (int kvh = 0; kvh < 2; ++kvh) {
            const size_t base = (static_cast<size_t>(t) * 2 + kvh) * L.tile_bytes;
            for (int d = 0; d < D; ++d) {
                store_half_bytes(h_tiles.data(), base + static_cast<size_t>(L.k_s_col_off) + d * 2, __float2half(ksc_dist(rng)));
                store_half_bytes(h_tiles.data(), base + static_cast<size_t>(L.k_zp_off) + d * 2, __float2half(kzp_dist(rng)));
                store_half_bytes(h_tiles.data(), base + static_cast<size_t>(L.v_s_col_off) + d * 2, __float2half(vsc_dist(rng)));
            }
            for (int g = 0; g < G; ++g) {
                store_half_bytes(h_tiles.data(), base + static_cast<size_t>(L.k_s_row_off) + g * 2, __float2half(ksr_dist(rng)));
                store_half_bytes(h_tiles.data(), base + static_cast<size_t>(L.v_s_row_off) + g * 2, __float2half(vsr_dist(rng)));
                store_half_bytes(h_tiles.data(), base + static_cast<size_t>(L.v_zp_off) + g * 2, __float2half(vzp_dist(rng)));
            }
        }
    }

    std::vector<int32_t> h_sel_blks(static_cast<size_t>(M) * 512, 0);
    std::vector<int32_t> h_sel_cnts(M, 0);

    float* d_q = alloc_device<float>(h_q.size());
    half* d_gate = alloc_device<half>(h_gate.size());
    half* d_k_sink = alloc_device<half>(h_k_sink.size());
    half* d_v_sink = alloc_device<half>(h_v_sink.size());
    half* d_k_tail = alloc_device<half>(h_k_tail.size());
    half* d_v_tail = alloc_device<half>(h_v_tail.size());
    uint8_t* d_tiles = alloc_device<uint8_t>(h_tiles.size());
    int32_t* d_sel_blks = alloc_device<int32_t>(h_sel_blks.size());
    int32_t* d_sel_cnts = alloc_device<int32_t>(h_sel_cnts.size());
    half* d_out_base = alloc_device<half>(n_heads * D, true);
    half* d_out_direct = alloc_device<half>(n_heads * D, true);

    HF_CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(half), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_k_sink, h_k_sink.data(), h_k_sink.size() * sizeof(half), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_v_sink, h_v_sink.data(), h_v_sink.size() * sizeof(half), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_k_tail, h_k_tail.data(), h_k_tail.size() * sizeof(half), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_v_tail, h_v_tail.data(), h_v_tail.size() * sizeof(half), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_tiles, h_tiles.data(), h_tiles.size(), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_sel_blks, h_sel_blks.data(), h_sel_blks.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_sel_cnts, h_sel_cnts.data(), h_sel_cnts.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    const int n_heads_i = static_cast<int>(n_heads);
    const int rot_ctas = (n_heads_i + 7) / 8;
    qsa_kvarn_wmma_rotate_vec_kernel<<<rot_ctas, 256>>>(d_q, d_out_direct, n_heads_i);
    qsa_gqa8_prefill_kvarn_wmma_kernel<V_BITS, true><<<dim3(M, 2), 256>>>(
        d_q, d_gate, d_k_sink, d_v_sink, d_k_tail, d_v_tail, d_tiles,
        d_sel_blks, d_sel_cnts, d_out_direct, past_len, M, sparse, query_stride);
    qsa_gqa8_prefill_kvarn_wmma_kernel<V_BITS, false><<<dim3(M, 2), 256>>>(
        d_q, d_gate, d_k_sink, d_v_sink, d_k_tail, d_v_tail, d_tiles,
        d_sel_blks, d_sel_cnts, d_out_base, past_len, M, sparse, query_stride);
    HF_CUDA_CHECK(cudaGetLastError());
    HF_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_out_direct(n_heads * D);
    std::vector<half> h_out_base(n_heads * D);
    HF_CUDA_CHECK(cudaMemcpy(h_out_direct.data(), d_out_direct, h_out_direct.size() * sizeof(half), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(h_out_base.data(), d_out_base, h_out_base.size() * sizeof(half), cudaMemcpyDeviceToHost));

    std::vector<float> f_direct(h_out_direct.size());
    std::vector<float> f_base(h_out_base.size());
    for (size_t i = 0; i < h_out_direct.size(); ++i) {
        f_direct[i] = __half2float(h_out_direct[i]);
        f_base[i] = __half2float(h_out_base[i]);
    }
    const ErrorStats stats = compare_f32(f_direct, f_base);
    bool zero_ok = true;
    if (expect_zero) {
        for (float v : f_direct) {
            if (!(std::fabs(v) <= 1e-5f)) zero_ok = false;
        }
        for (float v : f_base) {
            if (!(std::fabs(v) <= 1e-5f)) zero_ok = false;
        }
    }
    bool scalar_vector_ok = true;
    if (!sparse && (V_BITS == 2 || verify_rejected)) {
        float* x=alloc_device<float>(258);
        float* y=alloc_device<float>(258);
        test_kvarn_one_token_load<V_BITS,false><<<1,32>>>(d_q,d_k_sink,d_v_sink,d_tiles,x);
        test_kvarn_one_token_load<V_BITS,true><<<1,32>>>(d_q,d_k_sink,d_v_sink,d_tiles,y);
        HF_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> hx(258),hy(258);
        HF_CUDA_CHECK(cudaMemcpy(hx.data(),x,hx.size()*sizeof(float),cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(hy.data(),y,hy.size()*sizeof(float),cudaMemcpyDeviceToHost));
        const auto er=compare_f32(hx,hy);
        scalar_vector_ok=er.nonfinite==0 && std::memcmp(hx.data(),hy.data(),hx.size()*sizeof(float))==0;
        std::printf("[%s] scalar-vs-uint4 K4V%d exact=%d max_abs=%.6g nonfinite=%d\n",
                    scalar_vector_ok ? "PASS" : "FAIL",V_BITS,scalar_vector_ok,er.max_abs,er.nonfinite);
        free_device(x); free_device(y);
    }
    const bool ok = stats_pass(stats, atol, rtol) && zero_ok;
    std::printf("[%s] %s prefill_kvarn_wmma V_BITS=%d M=%d past_len=%d sparse=%d zero_tile=%d max_abs=%.6g max_rel=%.6g nonfinite=%d\n",
                ok ? "PASS" : "FAIL", label, V_BITS, M, past_len, sparse ? 1 : 0,
                expect_zero ? 1 : 0, stats.max_abs, stats.max_rel, stats.nonfinite);

    free_device(d_q);
    free_device(d_gate);
    free_device(d_k_sink);
    free_device(d_v_sink);
    free_device(d_k_tail);
    free_device(d_v_tail);
    free_device(d_tiles);
    free_device(d_sel_blks);
    free_device(d_sel_cnts);
    free_device(d_out_base);
    free_device(d_out_direct);
    return ok && scalar_vector_ok ? 0 : 1;
}

#endif // defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA

int run_all_checks(bool verify_rejected) {
    int failures = 0;
    failures += run_indexer_reg_f16_case<1>(256, 101);
    failures += run_indexer_reg_f16_case<4>(256, 102);
    failures += run_indexer_reg_f16_case<8>(256, 103);
    failures += run_indexer_reg_f16_case<1>(1024, 104);
    failures += run_indexer_reg_f16_case<4>(1024, 105);
    failures += run_indexer_reg_f16_case<8>(1024, 106);
    failures += run_union8_grouping_case(201);

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    failures += run_fused_indexer_wmma_case(128, 40, 200, 301);
    failures += run_fused_indexer_wmma_case(150, 40, 520, 302);
    failures += run_prefill_kvarn_wmma_case<2>("dense_k4v2", 3, 300, false, false, 401, 2e-3f, 2e-3f);
    failures += run_prefill_kvarn_wmma_case<4>(
        "dense_k4v4", 3, 300, false, false, 402, 2e-3f, 2e-3f, verify_rejected);
    // Sparse zero-tile edge: abs_pos = 2055 (>= threshold 2051), abs_pos + 1 = 2056
    // is divisible by 4, and sel_cnts[0] = 0 -> no process_tile calls.
    failures += run_prefill_kvarn_wmma_case<2>("zero_tile_k4v2", 1, 2055, true, true, 403, 1e-4f, 1e-4f);
    failures += run_prefill_kvarn_wmma_case<4>("zero_tile_k4v4", 1, 2055, true, true, 404, 1e-4f, 1e-4f);
#else
    std::printf("[SKIP] HIP-WMMA-only QSA fused indexer / prefill parity subtests (CUDA or no WMMA)\n");
#endif

    std::printf("%s: total_failures=%d\n", failures == 0 ? "ALL QSA PARITY TESTS PASSED" : "QSA PARITY TESTS FAILED", failures);
    return failures;
}

} // namespace

int run_hip_qsa_parity_tests(bool verify_rejected) {
    return run_all_checks(verify_rejected);
}

} // namespace hf

int main(int argc, char** argv) {
    try {
        const bool verify_rejected = argc == 2 && std::string_view(argv[1]) == "--verify-rejected-uint4-k4v4";
        if (argc != 1 && !verify_rejected) return 2;
        return hf::run_hip_qsa_parity_tests(verify_rejected);
    } catch (const std::exception& e) {
        std::printf("[FAIL] exception: %s\n", e.what());
        return 1;
    }
}
