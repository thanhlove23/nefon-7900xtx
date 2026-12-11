#include "cuda_runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <string>
#include <vector>

namespace hf {
void launch_qsa_select_top512_blocks_test(
    const float* scores,
    int32_t* sel_blocks,
    int32_t* sel_counts,
    int past_len_arg,
    const int32_t* d_past_len,
    int M,
    int score_stride,
    int query_stride,
    const int32_t* d_span_starts,
    int m_global_off,
    float* probe_blk_excess,
    int probe_prefix_blocks,
    int probe_m_start,
    const uint8_t* d_exact_blk_mask,
    uint32_t* d_unexact_blk_hits,
    const int32_t* d_lazy_max_blk,
    cudaStream_t stream);
} // namespace hf

namespace {

constexpr int kTopK = 512;
constexpr int kSkip = 77;
constexpr int kProbeBlocks = 32;

bool hip_ok(hipError_t err, const char* action) {
    if (err == hipSuccess) return true;
    std::fprintf(stderr, "%s failed: %s\n", action, hipGetErrorString(err));
    return false;
}

template <class T>
bool device_alloc(T** ptr, size_t count, const char* action) {
    return hip_ok(hipMalloc(reinterpret_cast<void**>(ptr), count * sizeof(T)), action);
}

std::vector<int32_t> cpu_topk(const std::vector<float>& scores) {
    std::vector<int32_t> ids(scores.size());
    std::iota(ids.begin(), ids.end(), 0);
    std::stable_sort(ids.begin(), ids.end(), [&](int32_t a, int32_t b) {
        return scores[a] > scores[b];
    });
    ids.resize(std::min<size_t>(kTopK, ids.size()));
    std::sort(ids.begin(), ids.end());
    return ids;
}

bool run_case(const char* name, const std::vector<float>& scores,
              bool use_span_starts = false, bool check_lazy_probe = false) {
    const int n = static_cast<int>(scores.size());
    const int abs_pos = n * 4 - 1;
    const int expected_count = std::min(kTopK, n);
    const std::vector<int32_t> expected = cpu_topk(scores);

    float* d_scores = nullptr;
    int32_t* d_selected = nullptr;
    int32_t* d_count = nullptr;
    int32_t* d_span = nullptr;
    uint8_t* d_exact = nullptr;
    uint32_t* d_hits = nullptr;
    int32_t* d_lazy_max = nullptr;
    float* d_probe = nullptr;

    auto cleanup = [&]() {
        if (d_scores) (void)hipFree(d_scores);
        if (d_selected) (void)hipFree(d_selected);
        if (d_count) (void)hipFree(d_count);
        if (d_span) (void)hipFree(d_span);
        if (d_exact) (void)hipFree(d_exact);
        if (d_hits) (void)hipFree(d_hits);
        if (d_lazy_max) (void)hipFree(d_lazy_max);
        if (d_probe) (void)hipFree(d_probe);
    };

    if (!device_alloc(&d_scores, scores.size(), "allocate scores") ||
        !device_alloc(&d_selected, kTopK, "allocate selected blocks") ||
        !device_alloc(&d_count, 1, "allocate selection count")) {
        cleanup();
        return false;
    }
    if (!hip_ok(hipMemcpy(d_scores, scores.data(), scores.size() * sizeof(float), hipMemcpyHostToDevice),
                "copy scores")) {
        cleanup();
        return false;
    }

    int32_t* span_ptr = nullptr;
    int m_global_off = 0;
    if (use_span_starts) {
        int32_t span_values[2] = {0, abs_pos - 2};
        if (!device_alloc(&d_span, 2, "allocate span starts") ||
            !hip_ok(hipMemcpy(d_span, span_values, sizeof(span_values), hipMemcpyHostToDevice),
                    "copy span starts")) {
            cleanup();
            return false;
        }
        span_ptr = d_span;
        m_global_off = 66; // element 1, offset 2: abs_pos = span_values[1] + 2
    }

    const uint8_t* exact_ptr = nullptr;
    uint32_t* hits_ptr = nullptr;
    int32_t* lazy_max_ptr = nullptr;
    float* probe_ptr = nullptr;
    std::vector<uint8_t> exact_host;
    std::vector<uint32_t> hits_host;
    std::vector<float> probe_host;
    if (check_lazy_probe) {
        exact_host.assign(n, 0u);
        hits_host.assign(n, 0u);
        probe_host.assign(kProbeBlocks, 0.0f);
        const int32_t lazy_max_host = n;
        if (!device_alloc(&d_exact, n, "allocate exact mask") ||
            !device_alloc(&d_hits, n, "allocate lazy hit counters") ||
            !device_alloc(&d_lazy_max, 1, "allocate lazy block limit") ||
            !device_alloc(&d_probe, kProbeBlocks, "allocate probe scores") ||
            !hip_ok(hipMemcpy(d_exact, exact_host.data(), n * sizeof(uint8_t), hipMemcpyHostToDevice),
                    "copy exact mask") ||
            !hip_ok(hipMemcpy(d_lazy_max, &lazy_max_host, sizeof(lazy_max_host), hipMemcpyHostToDevice),
                    "copy lazy block limit") ||
            !hip_ok(hipMemset(d_hits, 0, n * sizeof(uint32_t)), "clear lazy hit counters") ||
            !hip_ok(hipMemset(d_probe, 0, kProbeBlocks * sizeof(float)), "clear probe scores")) {
            cleanup();
            return false;
        }
        exact_ptr = d_exact;
        hits_ptr = d_hits;
        lazy_max_ptr = d_lazy_max;
        probe_ptr = d_probe;
    }

    hf::launch_qsa_select_top512_blocks_test(
        d_scores, d_selected, d_count, abs_pos, nullptr, 1, n, 1,
        span_ptr, m_global_off, probe_ptr, check_lazy_probe ? kProbeBlocks : 0, 0,
        exact_ptr, hits_ptr, lazy_max_ptr, nullptr);

    bool ok = hip_ok(hipGetLastError(), "launch QSA selector") &&
              hip_ok(hipDeviceSynchronize(), "synchronize QSA selector");
    int32_t got_count = 0;
    std::vector<int32_t> actual(kTopK, -1);
    if (ok) {
        ok = hip_ok(hipMemcpy(&got_count, d_count, sizeof(got_count), hipMemcpyDeviceToHost),
                    "copy selection count") &&
             hip_ok(hipMemcpy(actual.data(), d_selected, kTopK * sizeof(int32_t), hipMemcpyDeviceToHost),
                    "copy selected blocks");
    }
    if (ok && got_count != expected_count) {
        std::fprintf(stderr, "%s: expected count %d, got %d\n", name, expected_count, got_count);
        ok = false;
    }
    std::vector<int32_t> actual_set;
    if (ok) {
        actual_set.assign(actual.begin(), actual.begin() + got_count);
        std::sort(actual_set.begin(), actual_set.end());
    }
    if (ok && !std::equal(expected.begin(), expected.end(), actual_set.begin())) {
        size_t mismatch = 0;
        while (mismatch < expected.size() && expected[mismatch] == actual_set[mismatch]) ++mismatch;
        std::fprintf(stderr, "%s: mismatch at rank %zu (expected block %d, got %d)\n",
                     name, mismatch, expected[mismatch], actual_set[mismatch]);
        ok = false;
    }

    if (ok) {
        const int32_t boundary_id = *std::min_element(expected.begin(), expected.end(),
            [&](int32_t a, int32_t b) { return scores[a] < scores[b]; });
        const float threshold = scores[boundary_id];
        const int strict_count = static_cast<int>(std::count_if(scores.begin(), scores.end(),
            [&](float score) { return score > threshold; }));
        const int tied_count = static_cast<int>(std::count(scores.begin(), scores.end(), threshold));
        const int ties_needed = expected_count - strict_count;
        std::vector<int32_t> expected_order;
        if (tied_count > ties_needed) {
            for (int32_t id : expected) if (scores[id] > threshold) expected_order.push_back(id);
            for (int32_t id : expected) if (scores[id] == threshold) expected_order.push_back(id);
        } else {
            expected_order = expected;
        }
        if (!std::equal(expected_order.begin(), expected_order.end(), actual.begin())) {
            std::fprintf(stderr, "%s: unexpected compaction order at rank 0 (expected %d, got %d)\n",
                         name, expected_order[0], actual[0]);
            ok = false;
        }
    }

    if (ok && check_lazy_probe) {
        ok = hip_ok(hipMemcpy(hits_host.data(), d_hits, n * sizeof(uint32_t), hipMemcpyDeviceToHost),
                    "copy lazy hit counters") &&
             hip_ok(hipMemcpy(probe_host.data(), d_probe, kProbeBlocks * sizeof(float), hipMemcpyDeviceToHost),
                    "copy probe scores");
        if (ok) {
            const int32_t boundary_id = *std::min_element(expected.begin(), expected.end(),
                [&](int32_t a, int32_t b) { return scores[a] < scores[b]; });
            const float threshold = scores[boundary_id];
            for (int b = 0; b < n && ok; ++b) {
                const bool selected = std::binary_search(expected.begin(), expected.end(), b);
                const uint32_t hits = hits_host[b];
                if ((!selected && hits != 0u) || (selected && scores[b] > threshold && hits != 1u)) {
                    std::fprintf(stderr, "%s: unexpected hit count for block %d: %u\n", name, b, hits);
                    ok = false;
                }
            }
            for (int b = 0; b < kProbeBlocks && ok; ++b) {
                if (!(probe_host[b] > 0.0f) || !std::isfinite(probe_host[b]) ||
                    (b > 0 && !(probe_host[b - 1] > probe_host[b]))) {
                    std::fprintf(stderr, "%s: probe[%d] should be positive and decrease, got %.7g\n",
                                 name, b, probe_host[b]);
                    ok = false;
                }
            }
        }
    }

    cleanup();
    if (ok) std::printf("[PASS] %s (nb_q=%d, selected=%d)\n", name, n, expected_count);
    return ok;
}

std::vector<float> random_masked_scores(int n) {
    std::vector<float> scores(n);
    uint32_t state = 0x12345678u;
    for (int i = 0; i < n; ++i) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        scores[i] = static_cast<float>(state >> 8) * (1.0f / 16777216.0f) - 0.5f;
        if (i % 97 == 0) scores[i] = -1.0e30f;
    }
    return scores;
}

} // namespace

int main() {
    int device_count = 0;
    const hipError_t device_status = hipGetDeviceCount(&device_count);
    if (device_status != hipSuccess || device_count == 0) {
        std::printf("[SKIP] QSA Top-512 selector test needs a HIP device (%s)\n",
                    hipGetErrorString(device_status));
        return kSkip;
    }

    bool ok = true;
    for (const int n : {511, 512, 513, 8191, 8192, 8193}) {
        std::vector<float> scores(n);
        for (int i = 0; i < n; ++i) scores[i] = static_cast<float>((i * 37) % 101 - 50);
        ok = run_case(("threshold-" + std::to_string(n)).c_str(), scores, n == 8191) && ok;
    }

    {
        constexpr int n = 2048;
        std::vector<float> scores(n, -1.0e30f);
        for (int i = 0; i < 511; ++i) scores[i] = 2000.0f + i;
        for (int i = 511; i < 1024; ++i) scores[i] = 1000.0f;
        ok = run_case("boundary tie", scores) && ok;
    }
    {
        constexpr int n = 600;
        std::vector<float> scores(n, 0.0f);
        for (int i = 0; i < 511; ++i) scores[i] = static_cast<float>(i + 1);
        for (int i = 511; i < n; ++i) scores[i] = (i & 1) ? -0.0f : 0.0f;
        ok = run_case("signed-zero tie", scores) && ok;
    }
    {
        std::vector<float> scores(8193, 3.25f);
        ok = run_case("all equal", scores) && ok;
    }
    ok = run_case("64K random masked with span starts", random_masked_scores(16384), true) && ok;
    {
        std::vector<float> scores(8193);
        for (int i = 0; i < static_cast<int>(scores.size()); ++i) scores[i] = static_cast<float>(scores.size() - i);
        ok = run_case("PHOTON counters and probe", scores, false, true) && ok;
    }
    return ok ? 0 : 1;
}
