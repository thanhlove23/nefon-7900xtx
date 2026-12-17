// GPU parity tests for the fused paths added by PR #20.
//
// Covered paths:
//   1. HC single-pass 4-stream RMSNorm vs the baseline kernel.
//   2. Multi-WHT pair launcher vs two separate launch_wht128_in_f16 calls.
//   3. GDN prefill fusions (fused conv1d+SiLU+WY norm-prep, scatter bypass,
//      multi-WHT pair, and fused out_proj WHT) vs the all-off baseline path,
//      including a non-multiple-of-64 M=70 tail chunk and non-zero conv state.
//   4. MTP norm + suh*WHT-128 vs unfused norm followed by launch_wht128_in_f16.
//
// Needs a CUDA/HIP GPU; does not load model weights.
// Exit code: 0 = all checks passed, 1 = at least one check failed.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "arena_allocator.cuh"
#include "kernel_contract.cuh"
#if defined(NEFON_HIP_WMMA_GFX1100) && !defined(NEFON_MCG)
#include "../csrc/exl3_sm86/mcg_codebook.cuh"
#endif

namespace hf {

#if defined(NEFON_HIP_WMMA_GFX1100)
void test_launch_router_wht(bool fused, const half* x, const half* router, const half* shared,
                            const half* gate_suh, const half* up_suh, float* partials,
                            half* rotated, int M, cudaStream_t stream);
#endif

#if defined(NEFON_HIP_WMMA_GFX1100) && !defined(NEFON_MCG)
void test_launch_sum128(const float*, const float*, const int32_t*, const float*, const float*,
                        const half*, float*, float*, int, cudaStream_t);
#endif

// Test-only entry points defined in the corresponding production translation units.
void test_launch_gr_apply_rmsnorm_inject_4h(
    bool singlepass,
    float* streams,
    const float* y_prev,
    const float* post_prev,
    const half* norm_w_p1,
    const half* inject_w,
    half* normed_f16,
    float* out_post_f32,
    int M,
    cudaStream_t stream);

void test_launch_mtp_norm_hidden_flat(
    const float* streams_f32,
    const float* norm_w_p1,
    const half* out_suh,
    half* out_f16,
    int M,
    cudaStream_t stream);

void test_launch_mtp_norm_embed(
    const __nv_bfloat16* emb_bf16,
    const float* norm_w_p1,
    const half* out_suh,
    half* out_f16,
    int M,
    cudaStream_t stream);

bool test_mtp_can_prerotate(const MTPWeights& mtp, int tokens);

void launch_gdn_forward_for_test(
    const half* x_f16,
    const GDNWeights& gdn,
    int gdn_ord,
    DualSlotRecurrentState& state,
    float* out_f32,
    void* scratch,
    cublasHandle_t cublas,
    int M,
    cudaStream_t stream,
    bool bypass_scatter,
    bool fused_conv_norm,
    bool prefill_fused_wht);

} // namespace hf

using namespace hf;

namespace {

constexpr int kHidden = ModelConfig::HIDDEN_SIZE;       // 2048
constexpr int kHcFlat = ModelConfig::HC_FLAT_DIM;       // 8192
constexpr int kHcMult = ModelConfig::HC_MULT;           // 4
constexpr int kGdnQkv = ModelConfig::GDN_QKV_DIM;       // 8192
constexpr int kGdnV = ModelConfig::GDN_V_DIM;           // 4096

int g_pass = 0;
int g_fail = 0;

void check(bool condition, const char* label) {
    if (condition) {
        ++g_pass;
        std::printf("  [ok]   %s\n", label);
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", label);
    }
}

template <typename T>
struct DeviceBuffer {
    T* ptr = nullptr;
    size_t count = 0;

    explicit DeviceBuffer(size_t n) : count(n) {
        HF_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)));
    }
    ~DeviceBuffer() {
        if (ptr != nullptr) (void)cudaFree(ptr);
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void upload(const std::vector<T>& src) const {
        if (!src.empty()) {
            HF_CUDA_CHECK(cudaMemcpy(ptr, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
        }
    }
    void download(std::vector<T>& dst) const {
        if (!dst.empty()) {
            HF_CUDA_CHECK(cudaMemcpy(dst.data(), ptr, dst.size() * sizeof(T), cudaMemcpyDeviceToHost));
        }
    }
};

struct CublasHandle {
    cublasHandle_t handle = nullptr;

    CublasHandle() {
        if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("cublasCreate failed");
        }
    }
    ~CublasHandle() {
        if (handle != nullptr) (void)cublasDestroy(handle);
    }
    CublasHandle(const CublasHandle&) = delete;
    CublasHandle& operator=(const CublasHandle&) = delete;
};

uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    return x;
}

// Deterministic value in [-scale, +scale] from a linear index and salt.
float pattern_f(size_t i, uint32_t salt, float scale) {
    uint32_t x = static_cast<uint32_t>(i) * 2654435761u + salt * 2246822519u + 0x9e3779b9u;
    x = hash_u32(x);
    return (static_cast<float>(x & 0xFFFFu) * (2.0f / 65535.0f) - 1.0f) * scale;
}

std::vector<float> make_f32(size_t n, uint32_t salt, float scale) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = pattern_f(i, salt, scale);
    return v;
}

std::vector<half> make_f16(size_t n, uint32_t salt, float scale) {
    std::vector<half> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = __float2half_rn(pattern_f(i, salt, scale));
    return v;
}

uint16_t float_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__nv_bfloat16 make_bf16(float f) {
    const uint16_t bits = float_to_bf16_bits(f);
    __nv_bfloat16 v{};
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

std::vector<uint16_t> read_half_bits(const half* d_ptr, size_t n) {
    std::vector<uint16_t> bits(n);
    HF_CUDA_CHECK(cudaMemcpy(bits.data(), d_ptr, n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    return bits;
}

float half_bits_to_float(uint16_t bits) {
    half h;
    std::memcpy(&h, &bits, sizeof(h));
    return __half2float(h);
}

struct ParityStats {
    size_t bit_diffs = 0;
    float max_abs = 0.0f;
    float max_rel = 0.0f;
};

ParityStats compare_f32(const std::vector<float>& a, const std::vector<float>& b) {
    ParityStats s;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], sizeof(ua));
        std::memcpy(&ub, &b[i], sizeof(ub));
        if (ua != ub) ++s.bit_diffs;
        const float diff = std::fabs(a[i] - b[i]);
        s.max_abs = std::max(s.max_abs, diff);
        s.max_rel = std::max(s.max_rel, diff / std::max(1.0f, std::fabs(b[i])));
    }
    return s;
}

ParityStats compare_half_bits(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    ParityStats s;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) ++s.bit_diffs;
        const float fa = half_bits_to_float(a[i]);
        const float fb = half_bits_to_float(b[i]);
        const float diff = std::fabs(fa - fb);
        s.max_abs = std::max(s.max_abs, diff);
        s.max_rel = std::max(s.max_rel, diff / std::max(1.0f, std::fabs(fb)));
    }
    return s;
}

void check_parity(const char* label, const ParityStats& s, bool require_exact, float abs_tol, float rel_tol) {
    bool ok = (s.bit_diffs == 0);
    if (!ok && !require_exact) {
        ok = (s.max_abs <= abs_tol && s.max_rel <= rel_tol);
    }
    check(ok, label);
    if (!ok) {
        std::printf("         bit_diffs=%zu max_abs=%.6g max_rel=%.6g\n", s.bit_diffs, s.max_abs, s.max_rel);
    }
}

#if defined(NEFON_HIP_WMMA_GFX1100)
#if !defined(NEFON_MCG)
void test_sum128_parity() {
    constexpr int N = 2048;
    DeviceBuffer<half> svh(8 * N); svh.upload(make_f16(8 * N, 891u, 0.1f));
    for (int M : {3, 4}) {
        std::vector<int32_t> ids(M * 8);
        for (int m = 0; m < M; ++m) for (int e = 0; e < 8; ++e) ids[m * 8 + e] = (e + m * 3) % 8;
        DeviceBuffer<int32_t> dids(ids.size()); dids.upload(ids);
        DeviceBuffer<float> partials(M * 8 * N), shared(M * N), weights(M * 8), scales(M), old_out(M * N), new_out(M * N);
        partials.upload(make_f32(M * 8 * N, 892u + M, 0.1f));
        shared.upload(make_f32(M * N, 893u + M, 0.1f));
        weights.upload(make_f32(M * 8, 894u + M, 0.1f));
        scales.upload(make_f32(M, 895u + M, 0.1f));
        test_launch_sum128(partials.ptr, shared.ptr, dids.ptr, weights.ptr, scales.ptr, svh.ptr,
                           old_out.ptr, new_out.ptr, M, 0);
        HF_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> a(M * N), b(a.size()); old_out.download(a); new_out.download(b);
        check(std::all_of(a.begin(), a.end(), [](float x) { return std::isfinite(x); }) &&
              std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0,
              "sum128 exact parity");
    }
}

__global__ void test_dq5_kernel(const uint32_t* tiles, uint32_t* actual, uint32_t* reference) {
    const int lane = threadIdx.x;
    const uint32_t* tile = tiles + blockIdx.x * 40;
    const Dq5LaneMeta meta(lane);
    uint32_t a0, a1, a2, a3;
    dq8_mul1_5bit_mma_a(tile, meta, a0, a1, a2, a3);
    uint32_t w[8];
    for (int h = 0; h < 2; ++h) {
        const uint64_t bits = (static_cast<uint64_t>(tile[meta.idx0[h]]) << 32) | tile[meta.idx2[h]];
        for (int i = 0; i < 4; ++i)
            w[h * 4 + i] = static_cast<uint32_t>(bits >> (meta.sh[h] + (3 - i) * 5)) & 0xffffu;
    }
    const half2 f00 = decode_mul1_2(w[0], w[1]), f01 = decode_mul1_2(w[2], w[3]);
    const half2 f10 = decode_mul1_2(w[4], w[5]), f11 = decode_mul1_2(w[6], w[7]);
    const int off = (blockIdx.x * 32 + lane) * 4;
    actual[off] = a0; actual[off + 1] = a1; actual[off + 2] = a2; actual[off + 3] = a3;
    reference[off] = *reinterpret_cast<const uint32_t*>(&f00);
    reference[off + 1] = *reinterpret_cast<const uint32_t*>(&f10);
    reference[off + 2] = *reinterpret_cast<const uint32_t*>(&f01);
    reference[off + 3] = *reinterpret_cast<const uint32_t*>(&f11);
}

__global__ void test_dq5_prefetch_kernel(const uint32_t* tiles, uint32_t* actual, int count) {
    const int lane = threadIdx.x;
    const Dq5LaneMeta meta(lane);
    Dq5Words current = dq5_load_words(tiles, meta);
    for (int t = 0; t < count; ++t) {
        Dq5Words next;
        if (t + 1 < count) next = dq5_load_words(tiles + (t + 1) * 40, meta);
        uint32_t a0, a1, a2, a3;
        dq5_decode_words(current, meta, a0, a1, a2, a3);
        const int off = (t * 32 + lane) * 4;
        actual[off] = a0; actual[off + 1] = a1; actual[off + 2] = a2; actual[off + 3] = a3;
        if (t + 1 < count) current = next;
    }
}

void test_dq5_parity() {
    constexpr int tiles = 20;
    std::vector<uint32_t> input(tiles * 40);
    uint32_t state = 0x12345678u;
    for (int t = 0; t < tiles; ++t) {
        for (int i = 0; i < 40; ++i) {
            state ^= state << 13; state ^= state >> 17; state ^= state << 5;
            input[t * 40 + i] = t == 0 ? 0u : t == 1 ? ~0u :
                t == 2 ? (i & 1 ? 0xaaaaaaaau : 0x55555555u) :
                t == 3 ? (i == 0 ? ~0u : 0u) : t == 4 ? (i == 39 ? ~0u : 0u) : state;
        }
    }
    DeviceBuffer<uint32_t> data(input.size()), actual(tiles * 32 * 4), reference(tiles * 32 * 4);
    data.upload(input);
    test_dq5_kernel<<<tiles, 32>>>(data.ptr, actual.ptr, reference.ptr);
    HF_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint32_t> a(tiles * 32 * 4), b(a.size());
    actual.download(a); reference.download(b);
    check(a == b, "5-bit decoded packed values all lanes and edge tiles");
    test_dq5_prefetch_kernel<<<1, 32>>>(data.ptr, actual.ptr, tiles);
    HF_CUDA_CHECK(cudaDeviceSynchronize());
    actual.download(a);
    check(a == b, "5-bit prefetched sequence all lanes and edge tiles");
}
#endif

void test_router_wht_parity() {
    std::printf("[Test] router + shared WHT parity\n");
    DeviceBuffer<half> router(256 * kHidden), shared(kHidden), gate_suh(kHidden), up_suh(kHidden);
    router.upload(make_f16(256 * kHidden, 701u, 0.25f));
    shared.upload(make_f16(kHidden, 702u, 0.25f));
    gate_suh.upload(make_f16(kHidden, 703u, 0.25f));
    up_suh.upload(make_f16(kHidden, 704u, 0.25f));
    for (int M : {3, 4}) {
        DeviceBuffer<half> x(M * kHidden), rot_base(2 * M * kHidden), rot_fused(2 * M * kHidden);
        DeviceBuffer<float> base(2 * M * 257), fused(2 * M * 257);
        x.upload(make_f16(M * kHidden, 705u, 0.25f));
        test_launch_router_wht(false, x.ptr, router.ptr, shared.ptr, gate_suh.ptr, up_suh.ptr,
                               base.ptr, rot_base.ptr, M, nullptr);
        test_launch_router_wht(true, x.ptr, router.ptr, shared.ptr, gate_suh.ptr, up_suh.ptr,
                               fused.ptr, rot_fused.ptr, M, nullptr);
        HF_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> a(2 * M * 257), b(2 * M * 257);
        base.download(a); fused.download(b);
        char label[100];
        std::snprintf(label, sizeof(label), "router partials M=%d", M);
        check_parity(label, compare_f32(a, b), true, 0, 0);
        std::snprintf(label, sizeof(label), "shared WHT M=%d", M);
        check_parity(label, compare_half_bits(read_half_bits(rot_base.ptr, 2 * M * kHidden),
                                              read_half_bits(rot_fused.ptr, 2 * M * kHidden)), true, 0, 0);
    }
}

void test_hc_fused_epilogue_parity() {
    std::printf("[Test] HC fused epilogue parity\n");
    constexpr size_t weights = static_cast<size_t>(256) * kHcFlat;
    DeviceBuffer<half> norm(kHcFlat), down(weights), up(weights), inject(4 * kHcFlat);
    norm.upload(make_f16(kHcFlat, 101u, 0.25f));
    down.upload(make_f16(weights, 102u, 0.01f));
    up.upload(make_f16(weights, 103u, 0.01f));
    inject.upload(make_f16(4 * kHcFlat, 104u, 0.01f));
    DeviceBuffer<char> scratch(2 << 20);
    GatedResidualWeights gr;
    gr.hc_norm_plus1 = norm.ptr; gr.down = down.ptr; gr.up = up.ptr; gr.inject = inject.ptr;
    const char* previous = std::getenv("NEFON_HIP_HC_FUSED_EPILOGUE");
    const bool had_previous = previous != nullptr;
    const std::string saved = previous ? previous : "";
    for (int M : {3, 4}) {
        const size_t n = static_cast<size_t>(M) * kHcFlat;
        DeviceBuffer<float> streams(n), post_base(M * 4), post_fused(M * 4);
        DeviceBuffer<half> base(M * kHidden), fused(M * kHidden);
        const auto initial = make_f32(n, 105u, 0.25f);
        for (int mode = 0; mode < 3; ++mode) {
            gr.has_inject = mode != 0;
            gr.inject = gr.has_inject ? inject.ptr : nullptr;
            streams.upload(initial);
            setenv("NEFON_HIP_HC_FUSED_EPILOGUE", "0", 1);
            launch_gated_residual_mix(streams.ptr, gr, nullptr, nullptr, base.ptr,
                                      mode == 1 ? post_base.ptr : nullptr, scratch.ptr, nullptr, M, nullptr);
            streams.upload(initial);
            setenv("NEFON_HIP_HC_FUSED_EPILOGUE", "1", 1);
            launch_gated_residual_mix(streams.ptr, gr, nullptr, nullptr, fused.ptr,
                                      mode == 1 ? post_fused.ptr : nullptr, scratch.ptr, nullptr, M, nullptr);
            HF_CUDA_CHECK(cudaDeviceSynchronize());
            char label[100];
            std::snprintf(label, sizeof(label), "HC epilogue M=%d mode=%d mixed", M, mode);
            check_parity(label, compare_half_bits(read_half_bits(base.ptr, M * kHidden),
                                                  read_half_bits(fused.ptr, M * kHidden)), true, 0, 0);
            if (mode == 1) {
                std::vector<float> a(M * 4), b(M * 4);
                post_base.download(a); post_fused.download(b);
                std::snprintf(label, sizeof(label), "HC epilogue M=%d post", M);
                check_parity(label, compare_f32(a, b), true, 0, 0);
            }
        }
    }
    if (had_previous) setenv("NEFON_HIP_HC_FUSED_EPILOGUE", saved.c_str(), 1);
    else unsetenv("NEFON_HIP_HC_FUSED_EPILOGUE");
}

#endif

void test_hc_singlepass_parity() {
    std::printf("[Test 1] HC single-pass 4-stream RMSNorm parity\n");
    cudaStream_t stream = nullptr;
    constexpr int kMValues[] = {1, 4, 64};

    for (int M : kMValues) {
        std::vector<half> h_norm_w(kHcMult * kHidden);
        for (size_t i = 0; i < h_norm_w.size(); ++i) {
            h_norm_w[i] = __float2half_rn(1.0f + pattern_f(i, 101u, 0.25f));
        }
        DeviceBuffer<half> d_norm_w(h_norm_w.size());
        d_norm_w.upload(h_norm_w);

        for (int mode = 0; mode < 2; ++mode) {
            const bool with_y_inj = (mode == 0);
            const size_t n_streams = static_cast<size_t>(M) * kHcMult * kHidden;
            const std::vector<float> h_streams_init = make_f32(n_streams, 111u, 0.25f);

            DeviceBuffer<float> d_streams_base(n_streams);
            DeviceBuffer<float> d_streams_sp(n_streams);
            d_streams_base.upload(h_streams_init);
            d_streams_sp.upload(h_streams_init);

            std::vector<float> h_y_prev;
            std::vector<float> h_post_prev;
            std::vector<half> h_inject;
            if (with_y_inj) {
                h_y_prev = make_f32(static_cast<size_t>(M) * kHidden, 121u, 0.2f);
                h_post_prev = make_f32(static_cast<size_t>(M) * kHcMult, 131u, 0.5f);
                h_inject = make_f16(static_cast<size_t>(kHcMult) * kHcFlat, 141u, 0.15f);
            }
            DeviceBuffer<float> d_y_prev(with_y_inj ? static_cast<size_t>(M) * kHidden : 1);
            DeviceBuffer<float> d_post_prev(with_y_inj ? static_cast<size_t>(M) * kHcMult : 1);
            DeviceBuffer<half> d_inject(with_y_inj ? static_cast<size_t>(kHcMult) * kHcFlat : 1);
            if (with_y_inj) {
                d_y_prev.upload(h_y_prev);
                d_post_prev.upload(h_post_prev);
                d_inject.upload(h_inject);
            }

            const size_t n_normed = static_cast<size_t>(M) * kHcFlat;
            DeviceBuffer<half> d_normed_base(n_normed);
            DeviceBuffer<half> d_normed_sp(n_normed);
            DeviceBuffer<float> d_post_base(with_y_inj ? static_cast<size_t>(M) * kHcMult : 1);
            DeviceBuffer<float> d_post_sp(with_y_inj ? static_cast<size_t>(M) * kHcMult : 1);

            const float* y_ptr = with_y_inj ? d_y_prev.ptr : nullptr;
            const float* post_prev_ptr = with_y_inj ? d_post_prev.ptr : nullptr;
            const half* inject_ptr = with_y_inj ? d_inject.ptr : nullptr;
            float* post_base_ptr = with_y_inj ? d_post_base.ptr : nullptr;
            float* post_sp_ptr = with_y_inj ? d_post_sp.ptr : nullptr;

            test_launch_gr_apply_rmsnorm_inject_4h(
                false, d_streams_base.ptr, y_ptr, post_prev_ptr, d_norm_w.ptr, inject_ptr,
                d_normed_base.ptr, post_base_ptr, M, stream);
            test_launch_gr_apply_rmsnorm_inject_4h(
                true, d_streams_sp.ptr, y_ptr, post_prev_ptr, d_norm_w.ptr, inject_ptr,
                d_normed_sp.ptr, post_sp_ptr, M, stream);
            HF_CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> out_streams_base(n_streams), out_streams_sp(n_streams);
            d_streams_base.download(out_streams_base);
            d_streams_sp.download(out_streams_sp);
            const auto streams_stats = compare_f32(out_streams_base, out_streams_sp);
            const auto normed_stats = compare_half_bits(
                read_half_bits(d_normed_base.ptr, n_normed),
                read_half_bits(d_normed_sp.ptr, n_normed));

            char label[160];
            std::snprintf(label, sizeof(label), "HC RMS4 M=%d (%s) streams",
                          M, with_y_inj ? "y_prev+inject" : "no-y_prev/no-inject");
            check_parity(label, streams_stats, false, 1e-5f, 1e-5f);
            std::snprintf(label, sizeof(label), "HC RMS4 M=%d (%s) normed_f16",
                          M, with_y_inj ? "y_prev+inject" : "no-y_prev/no-inject");
            check_parity(label, normed_stats, false, 1e-5f, 1e-5f);

            if (with_y_inj) {
                std::vector<float> post_base(static_cast<size_t>(M) * kHcMult);
                std::vector<float> post_sp(static_cast<size_t>(M) * kHcMult);
                d_post_base.download(post_base);
                d_post_sp.download(post_sp);
                const auto post_stats = compare_f32(post_base, post_sp);
                std::snprintf(label, sizeof(label), "HC RMS4 M=%d post_gate", M);
                check_parity(label, post_stats, false, 1e-5f, 1e-5f);
            }
        }
    }
}

size_t exl3_trellis_words(int K, int N, int bits) {
    return static_cast<size_t>(K / 16) * static_cast<size_t>(N / 16) *
           static_cast<size_t>(16 * bits);
}

std::vector<uint16_t> make_trellis(size_t words, uint32_t salt) {
    std::vector<uint16_t> v(words);
    for (size_t i = 0; i < words; ++i) {
        const uint32_t x = hash_u32(static_cast<uint32_t>(i) * 2654435761u + salt * 97u);
        v[i] = static_cast<uint16_t>(x >> 16);
    }
    return v;
}

void test_gdn_prefill_fusion_parity(bool include_rejected) {
    std::printf("[Test 4] GDN prefill fusion parity (M=70, non-zero conv_state_in)\n");
    cudaStream_t stream = nullptr;
    constexpr int kM = 70;
    constexpr int kBits = 6;

    // Synthetic 6-bpw GDN projections.
    const size_t qkv_words = exl3_trellis_words(kHidden, kGdnQkv, kBits);
    const size_t z_words = exl3_trellis_words(kHidden, kGdnV, kBits);
    const size_t out_words = exl3_trellis_words(kGdnV, kHidden, kBits);

    DeviceBuffer<uint16_t> d_qkv_tr(qkv_words);
    DeviceBuffer<uint16_t> d_z_tr(z_words);
    DeviceBuffer<uint16_t> d_out_tr(out_words);
    d_qkv_tr.upload(make_trellis(qkv_words, 401u));
    d_z_tr.upload(make_trellis(z_words, 402u));
    d_out_tr.upload(make_trellis(out_words, 403u));

    DeviceBuffer<half> d_qkv_suh(kHidden);
    DeviceBuffer<half> d_qkv_svh(kGdnQkv);
    DeviceBuffer<half> d_z_suh(kHidden);
    DeviceBuffer<half> d_z_svh(kGdnV);
    DeviceBuffer<half> d_out_suh(kGdnV);
    DeviceBuffer<half> d_out_svh(kHidden);
    d_qkv_suh.upload(make_f16(kHidden, 411u, 0.5f));
    d_qkv_svh.upload(make_f16(kGdnQkv, 412u, 0.5f));
    d_z_suh.upload(make_f16(kHidden, 413u, 0.5f));
    d_z_svh.upload(make_f16(kGdnV, 414u, 0.5f));
    d_out_suh.upload(make_f16(kGdnV, 415u, 0.5f));
    d_out_svh.upload(make_f16(kHidden, 416u, 0.5f));

    GDNWeights gdn{};
    gdn.in_proj_qkv.trellis = d_qkv_tr.ptr;
    gdn.in_proj_qkv.suh = d_qkv_suh.ptr;
    gdn.in_proj_qkv.svh = d_qkv_svh.ptr;
    gdn.in_proj_qkv.in_features = kHidden;
    gdn.in_proj_qkv.out_features = kGdnQkv;
    gdn.in_proj_qkv.bits = kBits;

    gdn.in_proj_z.trellis = d_z_tr.ptr;
    gdn.in_proj_z.suh = d_z_suh.ptr;
    gdn.in_proj_z.svh = d_z_svh.ptr;
    gdn.in_proj_z.in_features = kHidden;
    gdn.in_proj_z.out_features = kGdnV;
    gdn.in_proj_z.bits = kBits;

    gdn.out_proj.trellis = d_out_tr.ptr;
    gdn.out_proj.suh = d_out_suh.ptr;
    gdn.out_proj.svh = d_out_svh.ptr;
    gdn.out_proj.in_features = kGdnV;
    gdn.out_proj.out_features = kHidden;
    gdn.out_proj.bits = kBits;

    DeviceBuffer<half> d_in_a(32 * kHidden);
    DeviceBuffer<half> d_in_b(32 * kHidden);
    DeviceBuffer<float> d_a_log(32);
    DeviceBuffer<float> d_dt_bias(32);
    DeviceBuffer<half> d_conv_w(kGdnQkv * ModelConfig::GDN_CONV_K);
    DeviceBuffer<float> d_norm_w(ModelConfig::GDN_K_HEAD_DIM);
    d_in_a.upload(make_f16(32 * kHidden, 421u, 0.12f));
    d_in_b.upload(make_f16(32 * kHidden, 422u, 0.12f));

    std::vector<float> h_a_log(32), h_dt_bias(32), h_norm_w(ModelConfig::GDN_K_HEAD_DIM);
    for (int i = 0; i < 32; ++i) {
        h_a_log[i] = -2.0f + 0.02f * static_cast<float>(i);
        h_dt_bias[i] = pattern_f(static_cast<size_t>(i), 423u, 0.1f);
    }
    for (int i = 0; i < ModelConfig::GDN_K_HEAD_DIM; ++i) {
        h_norm_w[i] = 1.0f + pattern_f(static_cast<size_t>(i), 424u, 0.25f);
    }
    d_a_log.upload(h_a_log);
    d_dt_bias.upload(h_dt_bias);
    d_norm_w.upload(h_norm_w);
    d_conv_w.upload(make_f16(kGdnQkv * ModelConfig::GDN_CONV_K, 425u, 0.08f));

    gdn.in_proj_a = d_in_a.ptr;
    gdn.in_proj_b = d_in_b.ptr;
    gdn.a_log = d_a_log.ptr;
    gdn.dt_bias = d_dt_bias.ptr;
    gdn.conv1d = d_conv_w.ptr;
    gdn.norm = d_norm_w.ptr;

    DeviceBuffer<half> d_x(static_cast<size_t>(kM) * kHidden);
    d_x.upload(make_f16(static_cast<size_t>(kM) * kHidden, 431u, 0.2f));

    const size_t state_elems = DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS;
    const size_t conv_elems = DualSlotRecurrentState::GDN_LAYER_CONV_HALFS;
    const std::vector<float> h_state_init = make_f32(state_elems, 441u, 0.05f);
    const std::vector<half> h_conv_init = make_f16(conv_elems, 442u, 0.1f);

    std::vector<uint16_t> conv_init_bits(conv_elems);
    std::memcpy(conv_init_bits.data(), h_conv_init.data(), conv_elems * sizeof(uint16_t));
    bool conv_init_nonzero = false;
    for (uint16_t bits : conv_init_bits) {
        if (half_bits_to_float(bits) != 0.0f) {
            conv_init_nonzero = true;
            break;
        }
    }
    check(conv_init_nonzero, "GDN test starts from non-zero conv_state_in");

    DeviceBuffer<float> d_state_base(state_elems);
    DeviceBuffer<float> d_state_fused(state_elems);
    DeviceBuffer<half> d_conv_base(conv_elems);
    DeviceBuffer<half> d_conv_fused(conv_elems);
    d_state_base.upload(h_state_init);
    d_state_fused.upload(h_state_init);
    d_conv_base.upload(h_conv_init);
    d_conv_fused.upload(h_conv_init);

    const size_t out_elems = static_cast<size_t>(kM) * kHidden;
    DeviceBuffer<float> d_out_base(out_elems);
    DeviceBuffer<float> d_out_fused(out_elems);
    DeviceBuffer<uint8_t> d_scratch(340ULL << 20);

    CublasHandle cublas;

    DualSlotRecurrentState st_base{};
    st_base.gdn_state[0] = d_state_base.ptr;
    st_base.gdn_state[1] = d_state_base.ptr;
    st_base.gdn_conv[0] = d_conv_base.ptr;
    st_base.gdn_conv[1] = d_conv_base.ptr;
    st_base.committed = 0;
    st_base.working = 1;

    DualSlotRecurrentState st_fused{};
    st_fused.gdn_state[0] = d_state_fused.ptr;
    st_fused.gdn_state[1] = d_state_fused.ptr;
    st_fused.gdn_conv[0] = d_conv_fused.ptr;
    st_fused.gdn_conv[1] = d_conv_fused.ptr;
    st_fused.committed = 0;
    st_fused.working = 1;

    launch_gdn_forward_for_test(
        d_x.ptr, gdn, 0, st_base, d_out_base.ptr, d_scratch.ptr, cublas.handle, kM, stream,
        false, false, false);
    HF_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> out_base(out_elems), state_base(state_elems);
    d_out_base.download(out_base);
    d_state_base.download(state_base);
    const auto conv_base = read_half_bits(d_conv_base.ptr, conv_elems);

    struct Mode { const char* name; bool scatter, norm, wht; };
    const Mode modes[] = {
        {"scatter bypass", true, false, false},
        {"Conv1D + SiLU + WY norm", false, true, false},
        {"combined scatter + Conv1D", true, true, false},
        {"norm + WHT for prerotated out_proj", false, false, true},
        {"combined prefill", true, true, true},
    };
    for (auto mode : modes) {
        if (mode.wht && !include_rejected) continue;
        d_state_fused.upload(h_state_init);
        d_conv_fused.upload(h_conv_init);
        launch_gdn_forward_for_test(
            d_x.ptr, gdn, 0, st_fused, d_out_fused.ptr, d_scratch.ptr, cublas.handle, kM, stream,
            mode.scatter, mode.norm, mode.wht);
        HF_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> out_fused(out_elems), state_fused(state_elems);
        d_out_fused.download(out_fused);
        d_state_fused.download(state_fused);
        const std::string label=std::string("GDN ")+mode.name;
        const auto conv_fused=read_half_bits(d_conv_fused.ptr,conv_elems);
        check_parity((label+" output").c_str(),compare_f32(out_base,out_fused),false,1e-5f,1e-5f);
        check_parity((label+" conv state").c_str(),compare_half_bits(conv_base,conv_fused),true,0.f,0.f);
        check(conv_fused!=conv_init_bits,(label+" conv tail advances").c_str());
        check_parity((label+" recurrent state").c_str(),compare_f32(state_base,state_fused),false,1e-5f,1e-5f);
    }
}

void test_mtp_projection_selection() {
    MTPWeights w{};
    check(!test_mtp_can_prerotate(w, 1), "MTP unloaded excluded");
    w.loaded = true;
    half scale{}, dense{};
    uint16_t packed{};
    const Exl3Linear exl3{&packed, &scale, &scale, kHidden, kHidden, 4, false};
    w.fc_hidden = exl3;
    check(!test_mtp_can_prerotate(w, 1), "MTP missing EXL3 embedding excluded");
    w.fc_embedding = exl3;
    check(test_mtp_can_prerotate(w, 1), "MTP MUL1 EXL3 pair eligible");
    check(test_mtp_can_prerotate(w, 7), "MTP 28 hidden rows preserve decode shape");
    check(!test_mtp_can_prerotate(w, 8), "MTP 32 hidden rows retain legacy prefill WMMA");
    check(!test_mtp_can_prerotate(w, 0), "MTP empty projection excluded");
    w.fc_hidden.is_mcg = w.fc_embedding.is_mcg = true;
    check(test_mtp_can_prerotate(w, 1), "MTP MCG EXL3 pair eligible");
    w.fc_hidden_f16 = &dense;
    check(!test_mtp_can_prerotate(w, 1), "MTP dense hidden / fdot2 stays legacy");
    w.fc_hidden_f16 = nullptr;
    w.fc_embedding_f16 = &dense;
    check(!test_mtp_can_prerotate(w, 1), "MTP dense embedding stays legacy");
    w.fc_embedding_f16 = nullptr;
    w.fc_embedding.suh = nullptr;
    check(!test_mtp_can_prerotate(w, 1), "MTP missing SUH excluded");
    w.fc_embedding = exl3;
    w.fc_embedding.in_features = kHidden - 1;
    check(!test_mtp_can_prerotate(w, 1), "MTP noncontract dimension excluded");
}

void test_mtp_norm_wht_parity() {
    std::printf("[Test 3] MTP fused norm + suh*WHT-128 parity\n");
    cudaStream_t stream = nullptr;
    constexpr int kMValues[] = {1, 4, 17, 128};

    for (int M : kMValues) {
        const size_t n_streams = static_cast<size_t>(M) * kHcFlat;
        const size_t n_hidden_out = n_streams;
        const size_t n_embed = static_cast<size_t>(M) * kHidden;

        const std::vector<float> h_streams = make_f32(n_streams, 301u, 0.5f);
        std::vector<float> h_norm_hidden(kHcFlat);
        for (size_t i = 0; i < h_norm_hidden.size(); ++i) {
            h_norm_hidden[i] = 1.0f + pattern_f(i, 311u, 0.25f);
        }
        std::vector<__nv_bfloat16> h_embed(n_embed);
        for (size_t i = 0; i < n_embed; ++i) h_embed[i] = make_bf16(pattern_f(i, 321u, 0.5f));
        std::vector<float> h_norm_embed(kHidden);
        for (size_t i = 0; i < h_norm_embed.size(); ++i) {
            h_norm_embed[i] = 1.0f + pattern_f(i, 331u, 0.25f);
        }
        const std::vector<half> h_suh_hidden = make_f16(kHidden, 341u, 1.0f);
        const std::vector<half> h_suh_embed = make_f16(kHidden, 351u, 1.0f);

        DeviceBuffer<float> d_streams(n_streams);
        DeviceBuffer<float> d_norm_hidden(kHcFlat);
        DeviceBuffer<float> d_norm_embed(kHidden);
        DeviceBuffer<__nv_bfloat16> d_embed(n_embed);
        DeviceBuffer<half> d_suh_hidden(kHidden);
        DeviceBuffer<half> d_suh_embed(kHidden);
        d_streams.upload(h_streams);
        d_norm_hidden.upload(h_norm_hidden);
        d_norm_embed.upload(h_norm_embed);
        d_embed.upload(h_embed);
        d_suh_hidden.upload(h_suh_hidden);
        d_suh_embed.upload(h_suh_embed);

        DeviceBuffer<half> d_hidden_fused(n_hidden_out);
        DeviceBuffer<half> d_hidden_unfused(n_hidden_out);
        DeviceBuffer<half> d_hidden_ref(n_hidden_out);
        DeviceBuffer<half> d_embed_fused(n_embed);
        DeviceBuffer<half> d_embed_unfused(n_embed);
        DeviceBuffer<half> d_embed_ref(n_embed);

        test_launch_mtp_norm_hidden_flat(
            d_streams.ptr, d_norm_hidden.ptr, d_suh_hidden.ptr, d_hidden_fused.ptr, M, stream);
        test_launch_mtp_norm_hidden_flat(
            d_streams.ptr, d_norm_hidden.ptr, nullptr, d_hidden_unfused.ptr, M, stream);
        launch_wht128_in_f16(
            d_hidden_unfused.ptr, d_suh_hidden.ptr, d_hidden_ref.ptr, M * kHcMult, kHidden, stream);

        test_launch_mtp_norm_embed(
            d_embed.ptr, d_norm_embed.ptr, d_suh_embed.ptr, d_embed_fused.ptr, M, stream);
        test_launch_mtp_norm_embed(
            d_embed.ptr, d_norm_embed.ptr, nullptr, d_embed_unfused.ptr, M, stream);
        launch_wht128_in_f16(
            d_embed_unfused.ptr, d_suh_embed.ptr, d_embed_ref.ptr, M, kHidden, stream);
        HF_CUDA_CHECK(cudaDeviceSynchronize());

        char label[128];
        std::snprintf(label, sizeof(label), "MTP hidden norm+WHT M=%d", M);
        const auto hidden_stats = compare_half_bits(
            read_half_bits(d_hidden_fused.ptr, n_hidden_out),
            read_half_bits(d_hidden_ref.ptr, n_hidden_out));
        check_parity(label, hidden_stats, true, 0.0f, 0.0f);

        std::snprintf(label, sizeof(label), "MTP embed norm+WHT M=%d", M);
        const auto embed_stats = compare_half_bits(
            read_half_bits(d_embed_fused.ptr, n_embed),
            read_half_bits(d_embed_ref.ptr, n_embed));
        check_parity(label, embed_stats, true, 0.0f, 0.0f);
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        const std::string_view mode = argc == 2 ? argv[1] : "";
        const bool include_rejected = mode == "--verify-rejected-wht";
        const bool mtp_only = mode == "--mtp-only";
        if (argc != 1 && !include_rejected && !mtp_only) return 2;
        if (!mtp_only) {
            HF_CUDA_CHECK(cudaSetDevice(0));
            test_hc_singlepass_parity();
#if defined(NEFON_HIP_WMMA_GFX1100)
            test_hc_fused_epilogue_parity();
            test_router_wht_parity();
#if !defined(NEFON_MCG)
            test_dq5_parity();
            test_sum128_parity();
#endif
#endif
            test_gdn_prefill_fusion_parity(include_rejected);
        }
        if (!include_rejected) {
            test_mtp_projection_selection();
            HF_CUDA_CHECK(cudaSetDevice(0));
            test_mtp_norm_wht_parity();
        }
    } catch (const std::exception& e) {
        std::printf("[FAIL] uncaught exception: %s\n", e.what());
        return 1;
    }
    std::printf("summary: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
