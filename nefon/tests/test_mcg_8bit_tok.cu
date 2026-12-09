#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "exl3_sm86/mcg_codebook.cuh"
#include "tokenizer.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(cmd) do { \
    cudaError_t e = (cmd); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

// Test dq8_exl3_8bit_vara_mma_a with MCG codebook (cb=1)
__global__ void test_dq8_8bit_mcg_kernel(const uint32_t* tile_u32, float* out_256) {
    int lane = threadIdx.x & 31;
    uint32_t a0, a1, a2, a3;
    hf::dq8_exl3_8bit_vara_mma_a(tile_u32, lane, a0, a1, a2, a3, /*is_mcg=*/true);
    // a0=f00(w0,w1), a2=f01(w2,w3), a1=f10(w4,w5), a3=f11(w6,w7)
    float2 f00 = __half22float2(*reinterpret_cast<const half2*>(&a0));
    float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&a2));
    float2 f10 = __half22float2(*reinterpret_cast<const half2*>(&a1));
    float2 f11 = __half22float2(*reinterpret_cast<const half2*>(&a3));
    out_256[lane * 8 + 0] = f00.x;
    out_256[lane * 8 + 1] = f00.y;
    out_256[lane * 8 + 2] = f01.x;
    out_256[lane * 8 + 3] = f01.y;
    out_256[lane * 8 + 4] = f10.x;
    out_256[lane * 8 + 5] = f10.y;
    out_256[lane * 8 + 6] = f11.x;
    out_256[lane * 8 + 7] = f11.y;
}

__global__ void test_dq8_3bit_mcg_kernel(const uint32_t* tile_u32, float* out_256) {
    int lane = threadIdx.x & 31;
    uint32_t a0, a1, a2, a3;
    hf::dq8_exl3_3bit_vara_mma_a(tile_u32, lane, a0, a1, a2, a3, /*is_mcg=*/true);
    float2 f00 = __half22float2(*reinterpret_cast<const half2*>(&a0));
    float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&a2));
    float2 f10 = __half22float2(*reinterpret_cast<const half2*>(&a1));
    float2 f11 = __half22float2(*reinterpret_cast<const half2*>(&a3));
    out_256[lane * 8 + 0] = f00.x;
    out_256[lane * 8 + 1] = f00.y;
    out_256[lane * 8 + 2] = f01.x;
    out_256[lane * 8 + 3] = f01.y;
    out_256[lane * 8 + 4] = f10.x;
    out_256[lane * 8 + 5] = f10.y;
    out_256[lane * 8 + 6] = f11.x;
    out_256[lane * 8 + 7] = f11.y;
}

static uint16_t cpu_window16_kbit(const uint32_t* p32, int bits, int v) {
    const int nw = 8 * bits;
    const int ring = 256 * bits;
    const int b0 = (v + 1) * bits - 16 + ring;
    const int b2 = b0 + 16;
    const int i0r = b0 >> 5, i1r = (b2 - 1) >> 5;
    const int s1 = (i1r + 1) * 32 - b2;
    const uint64_t m = (static_cast<uint64_t>(p32[i0r % nw]) << 32) | p32[i1r % nw];
    return static_cast<uint16_t>((m >> s1) & 0xFFFFu);
}

static uint16_t cpu_window16_8bit(const uint32_t* p32, int v) {
    const int nw = 64;
    const int b0 = (v + 1) * 8 - 16 + 2048;
    const int b2 = b0 + 16;
    const int i0r = b0 >> 5, i1r = (b2 - 1) >> 5;
    const int s1 = (i1r + 1) * 32 - b2;
    const uint64_t m = (static_cast<uint64_t>(p32[i0r % nw]) << 32) | p32[i1r % nw];
    return static_cast<uint16_t>((m >> s1) & 0xFFFFu);
}

static float cpu_decode_mcg(uint16_t w) {
    uint32_t x = static_cast<uint32_t>(w) * 0xCBAC1FEDu;
    x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
    uint16_t lo = static_cast<uint16_t>(x & 0xFFFFu);
    uint16_t hi = static_cast<uint16_t>(x >> 16);
    half hlo = *reinterpret_cast<const half*>(&lo);
    half hhi = *reinterpret_cast<const half*>(&hi);
    return __half2float(__hadd(hlo, hhi));
}

int main(int argc, char** argv) {
    // 1. Verify 8bpw + MCG unpacking on RX 7900 XTX against ExLlamaV3 CPU window16 reference
    std::vector<uint32_t> h_tile(64);
    for (int i = 0; i < 64; ++i) h_tile[i] = (i * 0x9E3779B9u) ^ 0xA5A55A5Au;
    uint32_t* d_tile = nullptr;
    float* d_out = nullptr;
    CHECK(cudaMalloc(&d_tile, 64 * sizeof(uint32_t)));
    CHECK(cudaMalloc(&d_out, 256 * sizeof(float)));
    CHECK(cudaMemcpy(d_tile, h_tile.data(), 64 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    test_dq8_8bit_mcg_kernel<<<1, 32>>>(d_tile, d_out);
    CHECK(cudaStreamSynchronize(0));
    std::vector<float> h_out(256);
    CHECK(cudaMemcpy(h_out.data(), d_out, 256 * sizeof(float), cudaMemcpyDeviceToHost));
    float max_err = 0.0f;
    for (int v = 0; v < 256; ++v) {
        float ref = cpu_decode_mcg(cpu_window16_8bit(h_tile.data(), v));
        max_err = fmaxf(max_err, fabsf(h_out[v] - ref));
    }
    printf("[PASS/CHECK] EXL3 8bpw + MCG decode (256 weights): max_err=%.6e\n", max_err);
    if (max_err > 1e-5f) { fprintf(stderr, "FAIL 8bpw MCG\n"); return 1; }

    // 1b. Verify 3bpw + MCG unpacking (24 u32 words = 768 bits)
    test_dq8_3bit_mcg_kernel<<<1, 32>>>(d_tile, d_out);
    CHECK(cudaStreamSynchronize(0));
    CHECK(cudaMemcpy(h_out.data(), d_out, 256 * sizeof(float), cudaMemcpyDeviceToHost));
    float max_err3 = 0.0f;
    for (int v = 0; v < 256; ++v) {
        float ref = cpu_decode_mcg(cpu_window16_kbit(h_tile.data(), 3, v));
        max_err3 = fmaxf(max_err3, fabsf(h_out[v] - ref));
    }
    printf("[PASS/CHECK] EXL3 3bpw + MCG decode (256 weights): max_err=%.6e\n", max_err3);
    if (max_err3 > 1e-5f) { fprintf(stderr, "FAIL 3bpw MCG\n"); return 1; }
    CHECK(cudaFree(d_tile));
    CHECK(cudaFree(d_out));

    // 2. Verify Qwen4Tokenizer fallback on tokenizer.json (pass model directory as argv[1])
    if (argc > 1) {
        hf::Qwen4Tokenizer tok;
        tok.load(argv[1]);
        std::string sample = "안녕하세요! Hello Qwen4 on RX 7900 XTX.";
        auto ids = tok.tokenize_segment(sample, false);
        std::string decoded = tok.decode(ids);
        printf("[PASS/CHECK] Tokenizer roundtrip (%zu tokens): '%s' -> '%s'\n",
               ids.size(), sample.c_str(), decoded.c_str());
        if (decoded != sample) {
            fprintf(stderr, "FAIL tokenizer roundtrip mismatch!\n");
            return 1;
        }
    } else {
        printf("[SKIP] Tokenizer test (pass model directory as argv[1] to enable)\n");
    }
    printf("ALL MCG + 8BPW + TOKENIZER TESTS PASSED!\n");
    return 0;
}
