#include "nvfp4_mxfp8.cuh"
#include "inkling2_config.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        std::printf("  [ok]   %s\n", msg);
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", msg);
    }
}

__global__ void test_nvfp4_kernel(const uint32_t* packed, const uint8_t* blk_sc, float outer_sc, half* out) {
    int i = threadIdx.x;
    if (i < 2) { // 2 uint32_t = 16 elements = 1 NVFP4 block
        float sc = hf::fp8_e4m3fn_to_f32(blk_sc[0]) * outer_sc;
        *reinterpret_cast<uint4*>(out + i * 8) = hf::dequant_nvfp4x8_to_f16x8(packed[i], sc);
    }
}

__global__ void test_mxfp8_kernel(const uint32_t* packed, uint8_t ue8m0_sc, half* out) {
    int i = threadIdx.x;
    if (i < 8) { // 8 uint32_t = 32 elements = 1 MXFP8 block
        float sc = hf::ue8m0_to_f32(ue8m0_sc);
        *reinterpret_cast<uint2*>(out + i * 4) = hf::dequant_mxfp8x4_to_f16x4(packed[i], sc);
    }
}

} // namespace

int main() {
    std::printf("== nvfp4 / mxfp8 / inkling2_config ==\n");

    // 1. Verify Inkling2Config schedule (6 prelude + 3*12 core + 6 epilogue = 48 logical layers)
    hf::Inkling2Config cfg{};
    auto sched = cfg.build_schedule();
    check(cfg.num_logical_layers() == 48 && sched.size() == 48,
          "Inkling2Config produces 48 logical layers (6 + 3x12 + 6)");
    int n_global = 0, n_local = 0;
    for (const auto& s : sched) {
        if (s.is_local) ++n_local; else ++n_global;
    }
    check(n_global == 8 && n_local == 40,
          "Inkling2Config schedule has 40 SWA-1024 layers and 8 global layers");

    // 2. Host bit-exact E2M1, E4M3FN, UE8M0 checks
    const float expect_e2m1[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    bool e2m1_ok = true;
    for (uint32_t n = 0; n < 16; ++n) {
        if (hf::fp4_e2m1_to_f32(n) != expect_e2m1[n]) e2m1_ok = false;
    }
    check(e2m1_ok, "FP4 E2M1 LUT matches all 16 codepoints");

    check(hf::fp8_e4m3fn_to_f32(0x00) == 0.0f &&
          std::fabs(hf::fp8_e4m3fn_to_f32(0x38) - 1.0f) < 1e-6f &&
          std::fabs(hf::fp8_e4m3fn_to_f32(0x7E) - 448.0f) < 1e-3f &&
          std::fabs(hf::fp8_e4m3fn_to_f32(0x01) - (1.0f / 512.0f)) < 1e-7f &&
          std::isnan(hf::fp8_e4m3fn_to_f32(0x7F)),
          "FP8 E4M3FN matches zero, 1.0, max(448), subnormal(1/512), and NaN");

    check(std::fabs(hf::ue8m0_to_f32(127) - 1.0f) < 1e-7f &&
          std::fabs(hf::ue8m0_to_f32(128) - 2.0f) < 1e-7f &&
          std::fabs(hf::ue8m0_to_f32(125) - 0.25f) < 1e-7f &&
          std::isnan(hf::ue8m0_to_f32(255)),
          "UE8M0 scale matches 2^(e-127) and NaN");

    auto chk = [](cudaError_t err, const char* what) {
        if (err != cudaSuccess) {
            std::fprintf(stderr, "CUDA/HIP error at %s: %d\n", what, int(err));
            g_fail++;
        }
    };

    // 3. GPU NVFP4 dequant kernel test (all 16 E2M1 values in 1 block)
    uint32_t h_nv[2] = {0x76543210u, 0xFEDCBA98u};
    uint8_t h_sc = 0x40; // E4M3FN 2.0
    const float outer_sc = 0.25f; // effective scale = 0.5
    uint32_t* d_nv = nullptr;
    uint8_t* d_sc = nullptr;
    half* d_out = nullptr;
    chk(cudaMalloc(&d_nv, sizeof(h_nv)), "malloc d_nv");
    chk(cudaMalloc(&d_sc, 1), "malloc d_sc");
    chk(cudaMalloc(&d_out, 32 * sizeof(half)), "malloc d_out");
    chk(cudaMemcpy(d_nv, h_nv, sizeof(h_nv), cudaMemcpyHostToDevice), "memcpy d_nv");
    chk(cudaMemcpy(d_sc, &h_sc, 1, cudaMemcpyHostToDevice), "memcpy d_sc");
    test_nvfp4_kernel<<<1, 32>>>(d_nv, d_sc, outer_sc, d_out);
    std::vector<half> h_out(32);
    chk(cudaMemcpy(h_out.data(), d_out, 16 * sizeof(half), cudaMemcpyDeviceToHost), "memcpy nv out");
    bool gpu_nv_ok = true;
    for (int i = 0; i < 16; ++i) {
        float got = __half2float(h_out[i]);
        float ref = expect_e2m1[i] * 2.0f * outer_sc;
        if (std::fabs(got - ref) > 1e-3f) gpu_nv_ok = false;
    }
    check(gpu_nv_ok, "GPU dequant_nvfp4x8_to_f16x8 matches all 16 E2M1 values x FP8 scale x outer_scale");

    // 4. GPU MXFP8 dequant kernel test (32 values)
    uint32_t h_mx[8];
    for (int i = 0; i < 8; ++i) {
        uint8_t b0 = 0x38; // 1.0
        uint8_t b1 = 0x40; // 2.0
        uint8_t b2 = 0xB8; // -1.0
        uint8_t b3 = 0x30; // 0.5
        h_mx[i] = uint32_t(b0) | (uint32_t(b1) << 8) | (uint32_t(b2) << 16) | (uint32_t(b3) << 24);
    }
    uint32_t* d_mx = nullptr;
    chk(cudaMalloc(&d_mx, sizeof(h_mx)), "malloc d_mx");
    chk(cudaMemcpy(d_mx, h_mx, sizeof(h_mx), cudaMemcpyHostToDevice), "memcpy d_mx");
    test_mxfp8_kernel<<<1, 32>>>(d_mx, /*ue8m0=125 -> 0.25*/ 125, d_out);
    chk(cudaMemcpy(h_out.data(), d_out, 32 * sizeof(half), cudaMemcpyDeviceToHost), "memcpy mx out");
    bool gpu_mx_ok = true;
    const float ref4[4] = {0.25f, 0.50f, -0.25f, 0.125f};
    for (int i = 0; i < 32; ++i) {
        if (std::fabs(__half2float(h_out[i]) - ref4[i & 3]) > 1e-3f) gpu_mx_ok = false;
    }
    check(gpu_mx_ok, "GPU dequant_mxfp8x4_to_f16x4 matches all 32 values x UE8M0 scale");

    chk(cudaFree(d_nv), "free d_nv");
    chk(cudaFree(d_sc), "free d_sc");
    chk(cudaFree(d_mx), "free d_mx");
    chk(cudaFree(d_out), "free d_out");
    return g_fail ? 1 : 0;
}
