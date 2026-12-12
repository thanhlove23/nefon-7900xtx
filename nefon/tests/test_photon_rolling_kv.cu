#include "photon_adapter.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using namespace hf;

bool check(cudaError_t error, const char* what) {
    if (error == cudaSuccess) return true;
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(error));
    return false;
}

} // namespace

int main() {
    int device_count = 0;
#if defined(NEFON_ROCM)
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) return 77;
#else
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) return 77;
#endif

    constexpr int kLayers = ModelConfig::NUM_QSA_LAYERS;
    constexpr int kTokens = 512;
    constexpr int kPages = kTokens / QsaPagedKvCache::PAGE_SIZE;
    constexpr int kSeq = 48;
    const size_t kv_count = static_cast<size_t>(kLayers) * kTokens * 2 * 256;
    const size_t scale_count = static_cast<size_t>(kLayers) * kTokens * 2 * 8;
    const size_t idx_count = static_cast<size_t>(kLayers) * kPages * QsaPagedKvCache::BLOCKS_PAGE * 128;

    QsaPagedKvCache kv{};
    kv.num_pages = kPages;
    kv.max_tokens = kTokens;
    kv.seq_len = kSeq;
    std::vector<int8_t> hk(kv_count), hv(kv_count);
    std::vector<half> hks(scale_count, __float2half(1.0f)), hvs(scale_count, __float2half(1.0f));
    std::vector<half> hidx(idx_count, __float2half(0.0f));

    for (int layer = 0; layer < kLayers; ++layer) {
        const size_t layer_kv = static_cast<size_t>(layer) * kTokens * 2 * 256;
        const size_t layer_sc = static_cast<size_t>(layer) * kTokens * 2 * 8;
        for (int tok = 0; tok < kSeq; ++tok) {
            for (int h = 0; h < 2; ++h) {
                const size_t kv_off = layer_kv + (static_cast<size_t>(tok) * 2 + h) * 256;
                const size_t sc_off = layer_sc + (static_cast<size_t>(tok) * 2 + h) * 8;
                for (int d = 0; d < 256; ++d) {
                    hk[kv_off + d] = static_cast<int8_t>(tok);
                    hv[kv_off + d] = static_cast<int8_t>(-tok);
                }
                for (int g = 0; g < 8; ++g) {
                    hks[sc_off + g] = __float2half(1.0f);
                    hvs[sc_off + g] = __float2half(1.0f);
                }
            }
        }
        const size_t layer_idx = static_cast<size_t>(layer) * kPages * QsaPagedKvCache::BLOCKS_PAGE * 128;
        for (int block = 0; block < kSeq / 4; ++block) {
            for (int d = 0; d < 128; ++d) hidx[layer_idx + static_cast<size_t>(block) * 128 + d] = __float2half(float(block));
        }
    }

    bool ok = true;
    ok &= check(cudaMalloc(reinterpret_cast<void**>(&kv.k_int8), kv_count * sizeof(int8_t)), "allocate K");
    ok &= check(cudaMalloc(reinterpret_cast<void**>(&kv.v_int8), kv_count * sizeof(int8_t)), "allocate V");
    ok &= check(cudaMalloc(reinterpret_cast<void**>(&kv.k_scale), scale_count * sizeof(half)), "allocate K scales");
    ok &= check(cudaMalloc(reinterpret_cast<void**>(&kv.v_scale), scale_count * sizeof(half)), "allocate V scales");
    ok &= check(cudaMalloc(reinterpret_cast<void**>(&kv.idx_pool), idx_count * sizeof(half)), "allocate index pool");
    if (!ok) return 1;

    ok &= check(cudaMemcpy(kv.k_int8, hk.data(), hk.size() * sizeof(int8_t), cudaMemcpyHostToDevice), "copy K");
    ok &= check(cudaMemcpy(kv.v_int8, hv.data(), hv.size() * sizeof(int8_t), cudaMemcpyHostToDevice), "copy V");
    ok &= check(cudaMemcpy(kv.k_scale, hks.data(), hks.size() * sizeof(half), cudaMemcpyHostToDevice), "copy K scales");
    ok &= check(cudaMemcpy(kv.v_scale, hvs.data(), hvs.size() * sizeof(half), cudaMemcpyHostToDevice), "copy V scales");
    ok &= check(cudaMemcpy(kv.idx_pool, hidx.data(), hidx.size() * sizeof(half), cudaMemcpyHostToDevice), "copy index pool");
    if (!ok) return 1;

    // The small fixture compacts 32 exact tokens to four summary slots, then shifts a 16-token exact tail.
    launch_photon_mode_b_compact_range(kv, 0, 32, 0, nullptr);
    launch_photon_mode_b_shift_tail(kv, 32, 4, 16, nullptr);
#if defined(NEFON_ROCM)
    ok &= check(hipDeviceSynchronize(), "run rolling KV compaction");
#else
    ok &= check(cudaDeviceSynchronize(), "run rolling KV compaction");
#endif

    std::vector<int8_t> out_k(kv_count), out_v(kv_count);
    std::vector<half> out_ks(scale_count), out_vs(scale_count), out_idx(idx_count);
    ok &= check(cudaMemcpy(out_k.data(), kv.k_int8, out_k.size() * sizeof(int8_t), cudaMemcpyDeviceToHost), "read K");
    ok &= check(cudaMemcpy(out_v.data(), kv.v_int8, out_v.size() * sizeof(int8_t), cudaMemcpyDeviceToHost), "read V");
    ok &= check(cudaMemcpy(out_ks.data(), kv.k_scale, out_ks.size() * sizeof(half), cudaMemcpyDeviceToHost), "read K scales");
    ok &= check(cudaMemcpy(out_vs.data(), kv.v_scale, out_vs.size() * sizeof(half), cudaMemcpyDeviceToHost), "read V scales");
    ok &= check(cudaMemcpy(out_idx.data(), kv.idx_pool, out_idx.size() * sizeof(half), cudaMemcpyDeviceToHost), "read index pool");

    const size_t layer_kv = static_cast<size_t>(kLayers - 1) * kTokens * 2 * 256;
    const size_t layer_sc = static_cast<size_t>(kLayers - 1) * kTokens * 2 * 8;
    const size_t layer_idx = static_cast<size_t>(kLayers - 1) * kPages * QsaPagedKvCache::BLOCKS_PAGE * 128;
    const size_t summary_k = layer_kv + (0 * 2) * 256;
    const size_t summary_v = layer_kv + (0 * 2 + 1) * 256;
    const size_t summary_ks = layer_sc + (0 * 2) * 8;
    const size_t summary_vs = layer_sc + (0 * 2 + 1) * 8;
    const size_t tail_k = layer_kv + (4 * 2) * 256;
    const size_t tail_v = layer_kv + (4 * 2 + 1) * 256;
    const size_t tail_ks = layer_sc + (4 * 2) * 8;
    const size_t tail_vs = layer_sc + (4 * 2 + 1) * 8;
    const float mean = 3.5f;
    ok &= out_k[summary_k] == 127 && std::fabs(__half2float(out_ks[summary_ks]) * out_k[summary_k] - mean) < 0.02f;
    ok &= out_v[summary_v] == -127 && std::fabs(__half2float(out_vs[summary_vs]) * out_v[summary_v] + mean) < 0.02f;
    ok &= out_k[tail_k] == 32 && out_v[tail_v] == -32;
    ok &= std::fabs(__half2float(out_ks[tail_ks]) - 1.0f) < 0.001f;
    ok &= std::fabs(__half2float(out_vs[tail_vs]) - 1.0f) < 0.001f;
    ok &= std::fabs(__half2float(out_idx[layer_idx]) - mean) < 0.01f;
    ok &= std::fabs(__half2float(out_idx[layer_idx + 128]) - 8.0f) < 0.01f;

    cudaFree(kv.k_int8);
    cudaFree(kv.v_int8);
    cudaFree(kv.k_scale);
    cudaFree(kv.v_scale);
    cudaFree(kv.idx_pool);
    if (!ok) {
        std::fprintf(stderr, "rolling KV compaction fixture failed\n");
        return 1;
    }
    std::fprintf(stderr, "rolling KV compaction fixture passed\n");
    return 0;
}
