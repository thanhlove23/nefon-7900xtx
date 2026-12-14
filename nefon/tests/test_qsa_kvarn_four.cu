#include "../csrc/attention/qsa_paged_int8.cu"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace hf;

template <int V_BITS, bool FOUR>
__global__ void check_attention(const uint8_t* tiles, float* out) {
    const int lane = threadIdx.x;
    float q[8], acc[8] = {};
#pragma unroll
    for (int i = 0; i < 8; ++i) q[i] = 0.1f * sinf(float(lane * 8 + i));
    float max_l = -1e30f, sum_e = 0.0f;
    for (int b = 128; b < 256; b += 4) {
        if constexpr (FOUR) {
            qsa_kvarn_attend_four<V_BITS>(q, b, 0, lane, tiles, max_l, sum_e, acc);
        } else {
            for (int j = 0; j < 4; ++j)
                qsa_kvarn_attend_token<V_BITS>(q, b + j, 2, 0, lane,
                    nullptr, nullptr, nullptr, nullptr, tiles, max_l, sum_e, acc);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) out[lane * 8 + i] = acc[i];
    if (lane == 0) { out[256] = max_l; out[257] = sum_e; }
}

template <typename T>
T* gpu_buffer(size_t n) {
    T* p;
    HF_CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
    HF_CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}

template <int V_BITS>
bool check_wmma_prefill() {
    constexpr int M = 65, PAST = 2018, N = PAST + M, Q = 16 * 256, KV = 2 * 256;
    constexpr auto L = kvarn::KVarNTileLayout::make(256, 4, V_BITS);
    std::vector<half> hk(N * KV), hv(N * KV), hg(M * Q);
    std::vector<float> hq(M * Q);
    std::vector<int32_t> hs(M * 512), hc(M);
    for (size_t i = 0; i < hk.size(); ++i) {
        hk[i] = __float2half(0.4f * std::sin(float(i % 10007) * 0.013f) + 0.03f);
        hv[i] = __float2half(0.4f * std::cos(float(i % 9973) * 0.017f) + 0.02f);
    }
    for (size_t i = 0; i < hq.size(); ++i) {
        hq[i] = 0.3f * std::sin(float(i % 8191) * 0.01f) + 0.01f;
        hg[i] = __float2half(0.2f * std::cos(float(i % 4093) * 0.02f));
    }
    for (int m = 0; m < M; ++m) {
        const int n = (PAST + m + 1) / 4;
        hc[m] = std::min(n, 512);
        for (int i = 0; i < hc[m]; ++i)
            hs[m * 512 + i] = n <= 512 ? i : (i + (m % 8) * 3 + (m / 8) * 3) % n;
    }
    half *k = gpu_buffer<half>(hk.size()), *v = gpu_buffer<half>(hv.size());
    half *ks = gpu_buffer<half>(128 * KV), *vs = gpu_buffer<half>(128 * KV);
    half *kt = gpu_buffer<half>(256 * KV), *vt = gpu_buffer<half>(256 * KV);
    half *gate = gpu_buffer<half>(hg.size()), *ref = gpu_buffer<half>(M * Q);
    half *got = gpu_buffer<half>(M * Q + 16);
    float *q = gpu_buffer<float>(hq.size()), *qr = gpu_buffer<float>(hq.size());
    float *tmp = gpu_buffer<float>(hq.size()), *rot = gpu_buffer<float>(16 * 2 * 128 * 256);
    uint8_t* tiles = gpu_buffer<uint8_t>((N / 128 + 1) * 2 * L.tile_bytes);
    int32_t *sel = gpu_buffer<int32_t>(hs.size()), *cnt = gpu_buffer<int32_t>(hc.size());
    constexpr int GROUPS = (M + 7) / 8;
    int32_t *ub = gpu_buffer<int32_t>(GROUPS * QSA_UNION8_STRIDE), *uc = gpu_buffer<int32_t>(GROUPS);
    uint8_t* um = gpu_buffer<uint8_t>(GROUPS * QSA_UNION8_STRIDE);
    HF_CUDA_CHECK(cudaMemcpy(k, hk.data(), hk.size() * sizeof(half), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(v, hv.data(), hv.size() * sizeof(half), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(q, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(gate, hg.data(), hg.size() * sizeof(half), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(sel, hs.data(), hs.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(cnt, hc.data(), hc.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    launch_qsa_kvarn_write_and_flush(
        k, v, ks, vs, kt, vt, tiles, rot, N, 0, nullptr, N + 1, (V_BITS == 2 ? kvarn::KVarNMode::K4V2 : kvarn::KVarNMode::K4V4), 0);
    bool ok = true;
    for (bool sparse : {false, true}) {
        std::vector<half> sentinel(M * Q + 16, __float2half(3.0f));
        HF_CUDA_CHECK(cudaMemcpy(got, sentinel.data(), sentinel.size() * sizeof(half), cudaMemcpyHostToDevice));
        qsa_gqa8_prefill_kvarn_attend_kernel<V_BITS><<<dim3(M, 2), 256>>>(
            q, gate, ks, vs, kt, vt, tiles, sel, cnt, ref, PAST, M, sparse, 1);
        HF_CUDA_CHECK(cudaMemcpy(qr, q, hq.size() * sizeof(float), cudaMemcpyDeviceToDevice));
        qsa_kvarn_wmma_rotate<<<M * 16, 32>>>(qr, nullptr, nullptr, M * 16);
        if (sparse) {
            qsa_build_union8_kernel<<<GROUPS, 256>>>(sel, cnt, ub, um, uc, PAST, M, 1);
            qsa_gqa8_sparse_fa2_8q_kernel<true, V_BITS><<<dim3(GROUPS, 2), 256>>>(
                qr, gate, nullptr, nullptr, nullptr, nullptr, ub, um, uc, nullptr,
                PAST, M, 1, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                0.0f, ks, vs, kt, vt, tiles, tmp);
        } else {
            qsa_gqa8_dense_fa2_8q_kernel<true, V_BITS><<<dim3(GROUPS, 2), 256>>>(
                qr, gate, nullptr, nullptr, nullptr, nullptr, nullptr, PAST, M, 1, 0,
                nullptr, nullptr, nullptr, nullptr, ks, vs, kt, vt, tiles, tmp);
        }
        qsa_kvarn_wmma_rotate<<<M * 16, 32>>>(tmp, gate, got + 8, M * 16);
        std::vector<half> a(M * Q), b(M * Q + 16);
        HF_CUDA_CHECK(cudaMemcpy(a.data(), ref, a.size() * sizeof(half), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(b.data(), got, b.size() * sizeof(half), cudaMemcpyDeviceToHost));
        double error = 0, norm = 0, max_error = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            const float x = __half2float(a[i]), y = __half2float(b[i + 8]);
            if (!std::isfinite(x) || !std::isfinite(y)) ok = false;
            const double d = double(x) - double(y);
            error += d * d; norm += double(x) * x; max_error = std::max(max_error, std::fabs(d));
        }
        for (int i = 0; i < 8; ++i)
            if (__half2float(b[i]) != 3.0f || __half2float(b[M * Q + 8 + i]) != 3.0f) ok = false;
        const double rel = std::sqrt(error / (norm + 1e-30));
        if (!std::isfinite(rel) || rel >= 0.002 || max_error >= 0.002) ok = false;
        if (!ok) std::fprintf(stderr, "WMMA %s prefill: rel_l2=%.9g max_abs=%.9g or nonfinite/canary error\n", sparse ? "sparse" : "dense", rel, max_error);
    }
    HF_CUDA_CHECK(cudaFree(k)); HF_CUDA_CHECK(cudaFree(v)); HF_CUDA_CHECK(cudaFree(ks)); HF_CUDA_CHECK(cudaFree(vs));
    HF_CUDA_CHECK(cudaFree(kt)); HF_CUDA_CHECK(cudaFree(vt)); HF_CUDA_CHECK(cudaFree(gate)); HF_CUDA_CHECK(cudaFree(ref)); HF_CUDA_CHECK(cudaFree(got));
    HF_CUDA_CHECK(cudaFree(q)); HF_CUDA_CHECK(cudaFree(qr)); HF_CUDA_CHECK(cudaFree(tmp)); HF_CUDA_CHECK(cudaFree(rot)); HF_CUDA_CHECK(cudaFree(tiles));
    HF_CUDA_CHECK(cudaFree(sel)); HF_CUDA_CHECK(cudaFree(cnt)); HF_CUDA_CHECK(cudaFree(ub)); HF_CUDA_CHECK(cudaFree(um)); HF_CUDA_CHECK(cudaFree(uc));
    return ok;
}

template <int V_BITS>
bool check_four() {
    constexpr auto L = kvarn::KVarNTileLayout::make(256, 4, V_BITS);
    std::vector<uint8_t> h_tiles(4 * L.tile_bytes);
    uint8_t* tile = h_tiles.data() + 2 * L.tile_bytes;
    auto fill_half = [&](int off, int n, float scale, float bias) {
        half* p = reinterpret_cast<half*>(tile + off);
        for (int i = 0; i < n; ++i) p[i] = __float2half(bias + scale * float(i % 19));
    };
    fill_half(L.k_s_col_off, 256, 0.001f, 0.015f);
    fill_half(L.k_zp_off, 256, 0.002f, -0.12f);
    fill_half(L.k_s_row_off, 128, 0.01f, 0.8f);
    fill_half(L.v_s_col_off, 256, 0.002f, 0.5f);
    fill_half(L.v_s_row_off, 128, 0.001f, 0.02f);
    fill_half(L.v_zp_off, 128, 0.001f, -0.1f);
    for (int i = 0; i < 128 * L.k_row_bytes; ++i) tile[L.k_packed_off + i] = uint8_t(i * 37 + 11);
    for (int i = 0; i < 128 * L.v_row_bytes; ++i) tile[L.v_packed_off + i] = uint8_t(i * 23 + 17);

    uint8_t* tiles;
    float *scalar, *four;
    HF_CUDA_CHECK(cudaMalloc(&tiles, h_tiles.size()));
    HF_CUDA_CHECK(cudaMalloc(&scalar, 258 * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&four, 258 * sizeof(float)));
    HF_CUDA_CHECK(cudaMemcpy(tiles, h_tiles.data(), h_tiles.size(), cudaMemcpyHostToDevice));
    check_attention<V_BITS, false><<<1, 32>>>(tiles, scalar);
    check_attention<V_BITS, true><<<1, 32>>>(tiles, four);
    float a[258], b[258];
    HF_CUDA_CHECK(cudaMemcpy(a, scalar, sizeof(a), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(b, four, sizeof(b), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaFree(tiles));
    HF_CUDA_CHECK(cudaFree(scalar));
    HF_CUDA_CHECK(cudaFree(four));
    if (!std::isfinite(a[256]) || !std::isfinite(b[256]) ||
        !std::isfinite(a[257]) || !std::isfinite(b[257]) ||
        std::memcmp(a + 256, b + 256, 2 * sizeof(float)) != 0) {
        std::fprintf(stderr, "K4V%d four-token max or sum differs from scalar\n", V_BITS);
        return false;
    }
    for (int i = 0; i < 256; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i]) ||
            std::fabs(a[i] - b[i]) > 2e-6f * std::fmax(1.0f, std::fabs(a[i]))) {
            std::fprintf(stderr, "K4V%d four-token accumulator differs at %d: %.9g vs %.9g\n", V_BITS, i, a[i], b[i]);
            return false;
        }
    }
    return true;
}

int main() {
    return check_four<2>() && check_four<4>() && check_wmma_prefill<2>() && check_wmma_prefill<4>() ? 0 : 1;
}
