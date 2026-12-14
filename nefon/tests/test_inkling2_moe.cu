#include "inkling2_moe.cuh"
#include "inkling2_kernels.cuh"
#include "kernel_contract.cuh"
#include "nvfp4_mxfp8.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        g_fail++;
    } else {
        std::printf("[PASS] %s\n", msg);
    }
}

void chk(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[CUDA/HIP ERR] %s: %d\n", what, int(err));
        g_fail++;
    }
}

__nv_bfloat16 to_bf16(float f) { return __float2bfloat16(f); }
float from_bf16(__nv_bfloat16 b) { return __bfloat162float(b); }

float ref_swiglu(float g, float u, float gc, float uc) {
    float g_cap = std::tanh(g / gc) * gc;
    float g_sig = 1.0f / (1.0f + std::exp(-g));
    float u_cap = std::tanh(u / uc) * uc;
    return g_cap * g_sig * u_cap;
}

} // namespace

int main() {
    using namespace hf::inkling2;
    const int T = 2, E = 4, K_TOP = 2, H = 128, INTER = 64;
    const float GATE_CAP = 4.0f, UP_CAP = 25.0f;

    std::vector<__nv_bfloat16> h_x(T * H);
    for (int i = 0; i < T * H; ++i) h_x[i] = to_bf16(0.25f * std::sin(0.17f * i));

    std::vector<int32_t> h_idx = {1, 3, 0, 2};
    std::vector<float> h_w = {3.2f, 4.8f, 5.1f, 2.9f};

    __nv_bfloat16 *d_x, *d_inter, *d_out;
    int32_t* d_idx;
    float* d_tw;
    chk(cudaMalloc(&d_x, T * H * 2), "malloc");
    chk(cudaMalloc(&d_inter, T * K_TOP * INTER * 2), "malloc");
    chk(cudaMalloc(&d_out, T * H * 2), "malloc");
    chk(cudaMalloc(&d_idx, T * K_TOP * 4), "malloc");
    chk(cudaMalloc(&d_tw, T * K_TOP * 4), "malloc");
    chk(cudaMemcpy(d_x, h_x.data(), T * H * 2, cudaMemcpyHostToDevice), "h2d");
    chk(cudaMemcpy(d_idx, h_idx.data(), T * K_TOP * 4, cudaMemcpyHostToDevice), "h2d");
    chk(cudaMemcpy(d_tw, h_w.data(), T * K_TOP * 4, cudaMemcpyHostToDevice), "h2d");

    // 1. NVFP4 MoE parity test
    {
        std::vector<uint8_t> w13(E * (2 * INTER) * (H / 2));
        std::vector<uint8_t> s13(E * (2 * INTER) * (H / 16));
        std::vector<float>   a13 = {1.5f, 2.0f, 1.25f, 1.75f};
        const float denom13 = 16.0f;

        std::vector<uint8_t> w2(E * H * (INTER / 2));
        std::vector<uint8_t> s2(E * H * (INTER / 16));
        std::vector<float>   a2 = {1.0f, 1.5f, 2.0f, 0.75f};
        const float denom2 = 16.0f;

        for (size_t i = 0; i < w13.size(); ++i) w13[i] = uint8_t(((i * 7 + 3) & 0xF) | (((i * 11 + 5) & 0xF) << 4));
        for (size_t i = 0; i < s13.size(); ++i) s13[i] = (i & 1) ? 0x38 : 0x30; // 1.0 or 0.5 in E4M3FN
        for (size_t i = 0; i < w2.size(); ++i) w2[i] = uint8_t(((i * 5 + 1) & 0xF) | (((i * 13 + 7) & 0xF) << 4));
        for (size_t i = 0; i < s2.size(); ++i) s2[i] = (i & 1) ? 0x34 : 0x38; // 0.75 or 1.0 in E4M3FN

        uint8_t *d_w13, *d_s13, *d_w2, *d_s2;
        float *d_a13, *d_a2;
        chk(cudaMalloc(&d_w13, w13.size()), "malloc");
        chk(cudaMalloc(&d_s13, s13.size()), "malloc");
        chk(cudaMalloc(&d_a13, a13.size() * 4), "malloc");
        chk(cudaMalloc(&d_w2, w2.size()), "malloc");
        chk(cudaMalloc(&d_s2, s2.size()), "malloc");
        chk(cudaMalloc(&d_a2, a2.size() * 4), "malloc");
        chk(cudaMemcpy(d_w13, w13.data(), w13.size(), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_s13, s13.data(), s13.size(), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_a13, a13.data(), a13.size() * 4, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_w2, w2.data(), w2.size(), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_s2, s2.data(), s2.size(), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_a2, a2.data(), a2.size() * 4, cudaMemcpyHostToDevice), "h2d");

        Nvfp4ExpertsView view{d_w13, d_s13, d_a13, denom13, true, d_w2, d_s2, d_a2, denom2, true};
        launch_moe_nvfp4_bf16(d_x, d_idx, d_tw, view, d_inter, d_out, T, H, INTER, K_TOP, GATE_CAP, UP_CAP, nullptr);

        std::vector<__nv_bfloat16> h_out(T * H);
        chk(cudaMemcpy(h_out.data(), d_out, T * H * 2, cudaMemcpyDeviceToHost), "d2h");

        // CPU reference
        float max_err = 0.0f;
        for (int t = 0; t < T; ++t) {
            std::vector<float> acc(H, 0.0f);
            for (int ks = 0; ks < K_TOP; ++ks) {
                int e = h_idx[t * K_TOP + ks];
                float rw = h_w[t * K_TOP + ks];
                std::vector<float> mid(INTER, 0.0f);
                for (int r = 0; r < INTER; ++r) {
                    float g = 0.0f, u = 0.0f;
                    for (int k = 0; k < H; ++k) {
                        float xv = from_bf16(h_x[t * H + k]);
                        auto get_w = [&](int row_idx) {
                            uint8_t byte = w13[((e * 2 * INTER + row_idx) * (H / 2)) + (k / 2)];
                            uint32_t nib = (k & 1) ? (byte >> 4) : (byte & 0xF);
                            uint8_t sc = s13[((e * 2 * INTER + row_idx) * (H / 16)) + (k / 16)];
                            return hf::fp4_e2m1_to_f32(nib) * hf::fp8_e4m3fn_to_f32(sc) * (a13[e] / denom13);
                        };
                        g += xv * get_w(r);
                        u += xv * get_w(INTER + r);
                    }
                    mid[r] = from_bf16(to_bf16(ref_swiglu(g, u, GATE_CAP, UP_CAP)));
                }
                for (int r = 0; r < H; ++r) {
                    float d = 0.0f;
                    for (int k = 0; k < INTER; ++k) {
                        uint8_t byte = w2[((e * H + r) * (INTER / 2)) + (k / 2)];
                        uint32_t nib = (k & 1) ? (byte >> 4) : (byte & 0xF);
                        uint8_t sc = s2[((e * H + r) * (INTER / 16)) + (k / 16)];
                        d += mid[k] * hf::fp4_e2m1_to_f32(nib) * hf::fp8_e4m3fn_to_f32(sc) * (a2[e] / denom2);
                    }
                    acc[r] += rw * d;
                }
            }
            for (int r = 0; r < H; ++r) {
                max_err = std::max(max_err, std::fabs(from_bf16(h_out[t * H + r]) - acc[r]));
            }
        }
        check(max_err < 5e-2f, "NVFP4 MoE (w13+SwiGLU+w2) matches FP32 reference");

        // Also test batched WMMA prefill path with MoePrefillScratch (T=18 -> 16-tile + 2-tail)
        {
            const int TB = 18;
            std::vector<__nv_bfloat16> hb_x(TB * H), hb_out(TB * H);
            std::vector<int32_t> hb_idx(TB * K_TOP);
            std::vector<float> hb_w(TB * K_TOP);
            for (int i = 0; i < TB * H; ++i) hb_x[i] = to_bf16(0.2f * std::sin(0.11f * i));
            for (int t = 0; t < TB; ++t) {
                hb_idx[t * K_TOP + 0] = (t % E);
                hb_idx[t * K_TOP + 1] = ((t + 1) % E);
                hb_w[t * K_TOP + 0] = 3.5f;
                hb_w[t * K_TOP + 1] = 4.5f;
            }
            __nv_bfloat16 *db_x, *db_inter, *db_out;
            int32_t *db_idx;
            float *db_tw;
            MoePrefillScratch sc{};
            chk(cudaMalloc(&db_x, TB * H * 2), "malloc");
            chk(cudaMalloc(&db_inter, TB * K_TOP * INTER * 2), "malloc");
            chk(cudaMalloc(&db_out, TB * H * 2), "malloc");
            chk(cudaMalloc(&db_idx, TB * K_TOP * 4), "malloc");
            chk(cudaMalloc(&db_tw, TB * K_TOP * 4), "malloc");
            chk(cudaMalloc(&sc.expert_counts, E * 4), "malloc");
            chk(cudaMalloc(&sc.expert_offsets, (E + 1) * 4), "malloc");
            chk(cudaMalloc(&sc.sorted_pairs, TB * K_TOP * 4), "malloc");
            chk(cudaMalloc(&sc.out_f32, TB * H * 4), "malloc");
            chk(cudaMemcpy(db_x, hb_x.data(), TB * H * 2, cudaMemcpyHostToDevice), "h2d");
            chk(cudaMemcpy(db_idx, hb_idx.data(), TB * K_TOP * 4, cudaMemcpyHostToDevice), "h2d");
            chk(cudaMemcpy(db_tw, hb_w.data(), TB * K_TOP * 4, cudaMemcpyHostToDevice), "h2d");

            // Compare batched WMMA path against per-token decode path (exact parity!)
            std::vector<__nv_bfloat16> hb_ref(TB * H);
            launch_moe_nvfp4_bf16(db_x, db_idx, db_tw, view, db_inter, db_out, TB, H, INTER, K_TOP, GATE_CAP, UP_CAP, nullptr, nullptr, E);
            chk(cudaMemcpy(hb_ref.data(), db_out, TB * H * 2, cudaMemcpyDeviceToHost), "d2h");

            launch_moe_nvfp4_bf16(db_x, db_idx, db_tw, view, db_inter, db_out, TB, H, INTER, K_TOP, GATE_CAP, UP_CAP, nullptr, &sc, E);
            chk(cudaMemcpy(hb_out.data(), db_out, TB * H * 2, cudaMemcpyDeviceToHost), "d2h");

            float b_err = 0.0f;
            for (int i = 0; i < TB * H; ++i) {
                b_err = std::max(b_err, std::fabs(from_bf16(hb_out[i]) - from_bf16(hb_ref[i])));
            }
            check(b_err < 5e-2f, "NVFP4 MoE batched WMMA prefill (T=18) matches decode kernel");

            chk(cudaFree(db_x), "free");
            chk(cudaFree(db_inter), "free");
            chk(cudaFree(db_out), "free");
            chk(cudaFree(db_idx), "free");
            chk(cudaFree(db_tw), "free");
            chk(cudaFree(sc.expert_counts), "free");
            chk(cudaFree(sc.expert_offsets), "free");
            chk(cudaFree(sc.sorted_pairs), "free");
            chk(cudaFree(sc.out_f32), "free");
        }

        chk(cudaFree(d_w13), "free");
        chk(cudaFree(d_s13), "free");
        chk(cudaFree(d_a13), "free");
        chk(cudaFree(d_w2), "free");
        chk(cudaFree(d_s2), "free");
        chk(cudaFree(d_a2), "free");
    }

    // 2. MXFP8 MoE parity test
    {
        std::vector<uint8_t> w13(E * (2 * INTER) * H);
        std::vector<uint8_t> s13(E * ((2 * INTER) / 32) * (H / 32));
        std::vector<uint8_t> w2(E * H * INTER);
        std::vector<uint8_t> s2(E * (H / 32) * (INTER / 32));

        const uint8_t fp8_vals[4] = {0x38, 0xB8, 0x30, 0xB0}; // 1, -1, 0.5, -0.5
        for (size_t i = 0; i < w13.size(); ++i) w13[i] = fp8_vals[(i * 3 + 1) & 3];
        for (size_t i = 0; i < s13.size(); ++i) s13[i] = (i & 1) ? 125 : 126; // 0.25 or 0.5
        for (size_t i = 0; i < w2.size(); ++i) w2[i] = fp8_vals[(i * 5 + 2) & 3];
        for (size_t i = 0; i < s2.size(); ++i) s2[i] = (i & 1) ? 126 : 125;

        uint8_t *d_w13, *d_s13, *d_w2, *d_s2;
        chk(cudaMalloc(&d_w13, w13.size()), "malloc");
        chk(cudaMalloc(&d_s13, s13.size()), "malloc");
        chk(cudaMalloc(&d_w2, w2.size()), "malloc");
        chk(cudaMalloc(&d_s2, s2.size()), "malloc");
        chk(cudaMemcpy(d_w13, w13.data(), w13.size(), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_s13, s13.data(), s13.size(), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_w2, w2.data(), w2.size(), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_s2, s2.data(), s2.size(), cudaMemcpyHostToDevice), "h2d");

        Mxfp8ExpertsView view{d_w13, d_s13, d_w2, d_s2};
        launch_moe_mxfp8_bf16(d_x, d_idx, d_tw, view, d_inter, d_out, T, H, INTER, K_TOP, GATE_CAP, UP_CAP, nullptr);

        std::vector<__nv_bfloat16> h_out(T * H);
        chk(cudaMemcpy(h_out.data(), d_out, T * H * 2, cudaMemcpyDeviceToHost), "d2h");

        float max_err = 0.0f;
        for (int t = 0; t < T; ++t) {
            std::vector<float> acc(H, 0.0f);
            for (int ks = 0; ks < K_TOP; ++ks) {
                int e = h_idx[t * K_TOP + ks];
                float rw = h_w[t * K_TOP + ks];
                std::vector<float> mid(INTER, 0.0f);
                for (int r = 0; r < INTER; ++r) {
                    float g = 0.0f, u = 0.0f;
                    for (int k = 0; k < H; ++k) {
                        float xv = from_bf16(h_x[t * H + k]);
                        auto get_w = [&](int row_idx) {
                            uint8_t b = w13[(e * 2 * INTER + row_idx) * H + k];
                            uint8_t sc = s13[(e * ((2 * INTER) / 32) + (row_idx / 32)) * (H / 32) + (k / 32)];
                            return hf::fp8_e4m3fn_to_f32(b) * hf::ue8m0_to_f32(sc);
                        };
                        g += xv * get_w(r);
                        u += xv * get_w(INTER + r);
                    }
                    mid[r] = from_bf16(to_bf16(ref_swiglu(g, u, GATE_CAP, UP_CAP)));
                }
                for (int r = 0; r < H; ++r) {
                    float d = 0.0f;
                    for (int k = 0; k < INTER; ++k) {
                        uint8_t b = w2[(e * H + r) * INTER + k];
                        uint8_t sc = s2[(e * (H / 32) + (r / 32)) * (INTER / 32) + (k / 32)];
                        d += mid[k] * hf::fp8_e4m3fn_to_f32(b) * hf::ue8m0_to_f32(sc);
                    }
                    acc[r] += rw * d;
                }
            }
            for (int r = 0; r < H; ++r) {
                max_err = std::max(max_err, std::fabs(from_bf16(h_out[t * H + r]) - acc[r]));
            }
        }
        check(max_err < 5e-2f, "MXFP8 MoE (w13+SwiGLU+w2) matches FP32 reference");

        chk(cudaFree(d_w13), "free");
        chk(cudaFree(d_s13), "free");
        chk(cudaFree(d_w2), "free");
        chk(cudaFree(d_s2), "free");
    }

    // ------------------------------------------------------------------
    // 3. Native EXL3 (4-bpw & 6-bpw mul1): dequant vs launch_exl3_linear
    //    AND launch_moe_exl3_bf16 vs reference launch_moe_bf16!
    // ------------------------------------------------------------------
    for (int bits : {4, 6}) {
        const int E_ex = 4;
        const int H_ex = 256;
        const int I_ex = 128;
        const int T_ex = 4;
        const int K_ex = 2;
        const size_t TS_u16 = size_t(H_ex / 16) * (I_ex / 16) * 16 * bits;

        std::vector<uint16_t> h_gtr(E_ex * TS_u16), h_utr(E_ex * TS_u16), h_dtr(E_ex * TS_u16);
        std::vector<half> h_gsu(E_ex * H_ex), h_gsv(E_ex * I_ex);
        std::vector<half> h_usu(E_ex * H_ex), h_usv(E_ex * I_ex);
        std::vector<half> h_dsu(E_ex * I_ex), h_dsv(E_ex * H_ex);
        uint32_t rng = 0x12345678u + uint32_t(bits) * 97u;
        auto nxt = [&]() -> uint32_t { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
        for (auto& v : h_gtr) v = uint16_t(nxt() & 0xFFFFu);
        for (auto& v : h_utr) v = uint16_t(nxt() & 0xFFFFu);
        for (auto& v : h_dtr) v = uint16_t(nxt() & 0xFFFFu);
        auto fill_signs = [&](std::vector<half>& s) {
            for (auto& v : s) v = __float2half((nxt() & 1u) ? 0.15f : -0.15f);
        };
        fill_signs(h_gsu); fill_signs(h_gsv);
        fill_signs(h_usu); fill_signs(h_usv);
        fill_signs(h_dsu); fill_signs(h_dsv);

        uint16_t *d_gtr, *d_utr, *d_dtr;
        half *d_gsu, *d_gsv, *d_usu, *d_usv, *d_dsu, *d_dsv;
        chk(cudaMalloc(&d_gtr, h_gtr.size() * 2), "alloc gtr");
        chk(cudaMalloc(&d_utr, h_utr.size() * 2), "alloc utr");
        chk(cudaMalloc(&d_dtr, h_dtr.size() * 2), "alloc dtr");
        chk(cudaMalloc(&d_gsu, h_gsu.size() * 2), "alloc gsu");
        chk(cudaMalloc(&d_gsv, h_gsv.size() * 2), "alloc gsv");
        chk(cudaMalloc(&d_usu, h_usu.size() * 2), "alloc usu");
        chk(cudaMalloc(&d_usv, h_usv.size() * 2), "alloc usv");
        chk(cudaMalloc(&d_dsu, h_dsu.size() * 2), "alloc dsu");
        chk(cudaMalloc(&d_dsv, h_dsv.size() * 2), "alloc dsv");
        chk(cudaMemcpy(d_gtr, h_gtr.data(), h_gtr.size() * 2, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_utr, h_utr.data(), h_utr.size() * 2, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_dtr, h_dtr.data(), h_dtr.size() * 2, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_gsu, h_gsu.data(), h_gsu.size() * 2, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_gsv, h_gsv.data(), h_gsv.size() * 2, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_usu, h_usu.data(), h_usu.size() * 2, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_usv, h_usv.data(), h_usv.size() * 2, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_dsu, h_dsu.data(), h_dsu.size() * 2, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_dsv, h_dsv.data(), h_dsv.size() * 2, cudaMemcpyHostToDevice), "h2d");

        // Dequantize all E_ex experts via launch_exl3_dequant_to_bf16 -> reference BF16 MoE
        __nv_bfloat16 *d_w13_ref, *d_w2_ref;
        chk(cudaMalloc(&d_w13_ref, size_t(E_ex) * 2 * I_ex * H_ex * 2), "alloc w13 ref");
        chk(cudaMalloc(&d_w2_ref,  size_t(E_ex) * H_ex * I_ex * 2),     "alloc w2 ref");
        for (int e = 0; e < E_ex; ++e) {
            hf::inkling2::launch_exl3_dequant_to_bf16(
                d_gtr + e * TS_u16, d_gsu + e * H_ex, d_gsv + e * I_ex,
                d_w13_ref + size_t(e) * 2 * I_ex * H_ex, H_ex, I_ex, bits, nullptr);
            hf::inkling2::launch_exl3_dequant_to_bf16(
                d_utr + e * TS_u16, d_usu + e * H_ex, d_usv + e * I_ex,
                d_w13_ref + (size_t(e) * 2 + 1) * I_ex * H_ex, H_ex, I_ex, bits, nullptr);
            hf::inkling2::launch_exl3_dequant_to_bf16(
                d_dtr + e * TS_u16, d_dsu + e * I_ex, d_dsv + e * H_ex,
                d_w2_ref + size_t(e) * H_ex * I_ex, I_ex, H_ex, bits, nullptr);
        }

        // Inputs
        std::vector<__nv_bfloat16> hx(T_ex * H_ex);
        for (int i = 0; i < T_ex * H_ex; ++i) hx[i] = to_bf16(float(int(nxt() % 200) - 100) * 0.01f);
        std::vector<int32_t> hidx = {0, 2, 1, 3, 2, 0, 3, 1};
        std::vector<float>   htw  = {0.6f, 0.4f, 0.7f, 0.3f, 0.55f, 0.45f, 0.8f, 0.2f};

        __nv_bfloat16 *dx, *dinter, *dout_exl3, *dout_ref, *dw2p;
        int32_t* didx;
        float* dtw;
        chk(cudaMalloc(&dx,        hx.size() * 2), "alloc dx");
        chk(cudaMalloc(&dinter,    size_t(T_ex) * K_ex * I_ex * 2), "alloc dinter");
        chk(cudaMalloc(&dout_exl3, size_t(T_ex) * H_ex * 2), "alloc dout_exl3");
        chk(cudaMalloc(&dout_ref,  size_t(T_ex) * H_ex * 2), "alloc dout_ref");
        chk(cudaMalloc(&dw2p,      size_t(T_ex) * K_ex * H_ex * 2), "alloc dw2p");
        chk(cudaMalloc(&didx,      hidx.size() * 4), "alloc didx");
        chk(cudaMalloc(&dtw,       htw.size() * 4), "alloc dtw");
        chk(cudaMemcpy(dx,   hx.data(),   hx.size() * 2, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(didx, hidx.data(), hidx.size() * 4, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(dtw,  htw.data(),  htw.size() * 4, cudaMemcpyHostToDevice), "h2d");

        hf::inkling2::Exl3ExpertsView ev{};
        ev.gate_trellis = d_gtr; ev.gate_suh = d_gsu; ev.gate_svh = d_gsv;
        ev.up_trellis   = d_utr; ev.up_suh   = d_usu; ev.up_svh   = d_usv;
        ev.down_trellis = d_dtr; ev.down_suh = d_dsu; ev.down_svh = d_dsv;
        ev.bits = bits;

        hf::inkling2::MoePrefillScratch sc{};
        sc.w2_partial = dw2p;

        hf::inkling2::launch_moe_exl3_bf16(
            dx, didx, dtw, ev, dinter, dout_exl3,
            T_ex, H_ex, I_ex, K_ex, GATE_CAP, UP_CAP, nullptr, &sc, E_ex);

        hf::inkling2::Bf16ExpertsView bv{d_w13_ref, d_w2_ref};
        hf::inkling2::launch_moe_bf16(
            dx, didx, dtw, bv, dinter, dout_ref,
            T_ex, H_ex, I_ex, K_ex, GATE_CAP, UP_CAP, nullptr, nullptr, E_ex);
        chk(cudaDeviceSynchronize(), "sync exl3 moe");

        std::vector<__nv_bfloat16> ho_exl3(T_ex * H_ex), ho_ref(T_ex * H_ex);
        chk(cudaMemcpy(ho_exl3.data(), dout_exl3, ho_exl3.size() * 2, cudaMemcpyDeviceToHost), "d2h");
        chk(cudaMemcpy(ho_ref.data(),  dout_ref,  ho_ref.size() * 2,  cudaMemcpyDeviceToHost), "d2h");

        float max_e = 0.0f;
        for (int i = 0; i < T_ex * H_ex; ++i) {
            max_e = std::max(max_e, std::fabs(from_bf16(ho_exl3[i]) - from_bf16(ho_ref[i])));
        }
        std::printf("  EXL3 %d-bpw MoE max_err vs dequant BF16 ref = %.6f\n", bits, max_e);
        check(max_e < 2e-2f, bits == 4 ? "EXL3 4-bpw MoE matches dequant BF16 ref" : "EXL3 6-bpw MoE matches dequant BF16 ref");

        // Test both small-batch v_dot2 (T=6) and batched WMMA (T=70 -> BM=64 tile + 6-token tail)
        for (int T_b : {6, 70}) {
            std::vector<__nv_bfloat16> hxb(T_b * H_ex);
            std::vector<int32_t> hidxb(T_b * K_ex);
            std::vector<float> htwb(T_b * K_ex);
            for (int i = 0; i < T_b * H_ex; ++i) hxb[i] = to_bf16(float(int(nxt() % 200) - 100) * 0.01f);
            for (int t = 0; t < T_b; ++t) {
                hidxb[t * K_ex + 0] = 0; // expert 0 receives all 70 tokens (> 64!)
                hidxb[t * K_ex + 1] = 1 + (t % (E_ex - 1));
                htwb[t * K_ex + 0]  = 0.65f;
                htwb[t * K_ex + 1]  = 0.35f;
            }
            __nv_bfloat16 *dxb, *dinterb, *dout_b, *dout_bref, *dw2pb;
            int32_t *didxb, *dcnt, *doff, *dsort;
            float* dtwb;
            chk(cudaMalloc(&dxb,       hxb.size() * 2), "alloc dxb");
            chk(cudaMalloc(&dinterb,   size_t(T_b) * K_ex * I_ex * 2), "alloc dinterb");
            chk(cudaMalloc(&dout_b,    size_t(T_b) * H_ex * 2), "alloc dout_b");
            chk(cudaMalloc(&dout_bref, size_t(T_b) * H_ex * 2), "alloc dout_bref");
            chk(cudaMalloc(&dw2pb,     size_t(T_b) * K_ex * H_ex * 2), "alloc dw2pb");
            chk(cudaMalloc(&didxb,     hidxb.size() * 4), "alloc didxb");
            chk(cudaMalloc(&dtwb,      htwb.size() * 4), "alloc dtwb");
            chk(cudaMalloc(&dcnt,      size_t(E_ex) * 4), "alloc dcnt");
            chk(cudaMalloc(&doff,      size_t(E_ex + 1) * 4), "alloc doff");
            chk(cudaMalloc(&dsort,     size_t(T_b) * K_ex * 4), "alloc dsort");
            chk(cudaMemcpy(dxb,   hxb.data(),   hxb.size() * 2,   cudaMemcpyHostToDevice), "h2d");
            chk(cudaMemcpy(didxb, hidxb.data(), hidxb.size() * 4, cudaMemcpyHostToDevice), "h2d");
            chk(cudaMemcpy(dtwb,  htwb.data(),  htwb.size() * 4,  cudaMemcpyHostToDevice), "h2d");

            hf::inkling2::MoePrefillScratch scb{};
            scb.expert_counts  = dcnt;
            scb.expert_offsets = doff;
            scb.sorted_pairs   = dsort;
            scb.w2_partial     = dw2pb;

            hf::inkling2::launch_moe_exl3_bf16(
                dxb, didxb, dtwb, ev, dinterb, dout_b,
                T_b, H_ex, I_ex, K_ex, GATE_CAP, UP_CAP, nullptr, &scb, E_ex);
            hf::inkling2::launch_moe_bf16(
                dxb, didxb, dtwb, bv, dinterb, dout_bref,
                T_b, H_ex, I_ex, K_ex, GATE_CAP, UP_CAP, nullptr, nullptr, E_ex);
            chk(cudaDeviceSynchronize(), "sync exl3 moe batched");

            std::vector<__nv_bfloat16> hob(T_b * H_ex), hobr(T_b * H_ex);
            chk(cudaMemcpy(hob.data(),  dout_b,    hob.size() * 2,  cudaMemcpyDeviceToHost), "d2h");
            chk(cudaMemcpy(hobr.data(), dout_bref, hobr.size() * 2, cudaMemcpyDeviceToHost), "d2h");
            float max_eb = 0.0f;
            for (int i = 0; i < T_b * H_ex; ++i) {
                max_eb = std::max(max_eb, std::fabs(from_bf16(hob[i]) - from_bf16(hobr[i])));
            }
            std::printf("  EXL3 %d-bpw MoE grouped (T=%d) max_err = %.6f\n", bits, T_b, max_eb);
            check(max_eb < 2e-2f, bits == 4 ? "EXL3 4-bpw MoE grouped matches ref" : "EXL3 6-bpw MoE grouped matches ref");

            chk(cudaFree(dxb), "free"); chk(cudaFree(dinterb), "free");
            chk(cudaFree(dout_b), "free"); chk(cudaFree(dout_bref), "free");
            chk(cudaFree(dw2pb), "free"); chk(cudaFree(didxb), "free"); chk(cudaFree(dtwb), "free");
            chk(cudaFree(dcnt), "free"); chk(cudaFree(doff), "free"); chk(cudaFree(dsort), "free");
        }

        // Also check launch_exl3_linear vs dequantized expert 0 gate_proj
        void* d_lin_sc = nullptr;
        half* dx_f16 = nullptr;
        float* dy_exl3 = nullptr;
        chk(cudaMalloc(&d_lin_sc, 8ULL << 20), "alloc lin_sc");
        chk(cudaMalloc(&dx_f16, size_t(T_ex) * H_ex * 2), "alloc dx_f16");
        chk(cudaMalloc(&dy_exl3, size_t(T_ex) * I_ex * 4), "alloc dy_exl3");
        hf::inkling2::launch_bf16_to_f16(dx, dx_f16, T_ex * H_ex, nullptr);
        hf::Exl3Linear lin{d_gtr, d_gsu, d_gsv, H_ex, I_ex, bits};
        hf::launch_exl3_linear(dx_f16, d_lin_sc, lin, dy_exl3, nullptr, T_ex, nullptr);
        chk(cudaDeviceSynchronize(), "sync exl3 linear");
        std::vector<float> hy_exl3(T_ex * I_ex);
        std::vector<__nv_bfloat16> hw0(I_ex * H_ex);
        chk(cudaMemcpy(hy_exl3.data(), dy_exl3, hy_exl3.size() * 4, cudaMemcpyDeviceToHost), "d2h");
        chk(cudaMemcpy(hw0.data(), d_w13_ref, hw0.size() * 2, cudaMemcpyDeviceToHost), "d2h");
        float lin_err = 0.0f;
        for (int t = 0; t < T_ex; ++t) {
            for (int n = 0; n < I_ex; ++n) {
                float ref = 0.0f;
                for (int k = 0; k < H_ex; ++k) ref += from_bf16(hx[t * H_ex + k]) * from_bf16(hw0[n * H_ex + k]);
                lin_err = std::max(lin_err, std::fabs(hy_exl3[t * I_ex + n] - ref));
            }
        }
        std::printf("  EXL3 %d-bpw linear max_err vs dequant BF16 ref = %.6f\n", bits, lin_err);
        check(lin_err < 2e-2f, bits == 4 ? "EXL3 4-bpw linear matches dequant BF16 ref" : "EXL3 6-bpw linear matches dequant BF16 ref");

        chk(cudaFree(d_lin_sc), "free"); chk(cudaFree(dx_f16), "free"); chk(cudaFree(dy_exl3), "free");
        chk(cudaFree(dx), "free"); chk(cudaFree(dinter), "free"); chk(cudaFree(dout_exl3), "free");
        chk(cudaFree(dout_ref), "free"); chk(cudaFree(dw2p), "free"); chk(cudaFree(didx), "free"); chk(cudaFree(dtw), "free");
        chk(cudaFree(d_w13_ref), "free"); chk(cudaFree(d_w2_ref), "free");
        chk(cudaFree(d_gtr), "free"); chk(cudaFree(d_utr), "free"); chk(cudaFree(d_dtr), "free");
        chk(cudaFree(d_gsu), "free"); chk(cudaFree(d_gsv), "free");
        chk(cudaFree(d_usu), "free"); chk(cudaFree(d_usv), "free");
        chk(cudaFree(d_dsu), "free"); chk(cudaFree(d_dsv), "free");
    }

    chk(cudaFree(d_x), "free");
    chk(cudaFree(d_inter), "free");
    chk(cudaFree(d_out), "free");
    chk(cudaFree(d_idx), "free");
    chk(cudaFree(d_tw), "free");
    return g_fail ? 1 : 0;
}
