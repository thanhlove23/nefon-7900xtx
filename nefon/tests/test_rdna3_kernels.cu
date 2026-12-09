#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "exl3_sm86/mcg_codebook.cuh"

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

// 1. Test EXL3 mul1 decode (sudot4 / dp4a + byte_perm + hfma2)
__global__ void test_decode_mul1_kernel(const uint16_t* in, float* out_pair, float* out_single, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n / 2) {
        half2 h2 = hf::decode_mul1_2(in[2 * i], in[2 * i + 1]);
        float2 f2 = __half22float2(h2);
        out_pair[2 * i]     = f2.x;
        out_pair[2 * i + 1] = f2.y;
        out_single[2 * i]     = __half2float(hf::decode_mul1_1(in[2 * i]));
        out_single[2 * i + 1] = __half2float(hf::decode_mul1_1(in[2 * i + 1]));
    }
}

// 2. Test WHT-128 warp butterfly
__global__ void test_wht128_kernel(const float* in, float* out) {
    int lane = threadIdx.x & 31;
    float v0 = in[lane * 4 + 0];
    float v1 = in[lane * 4 + 1];
    float v2 = in[lane * 4 + 2];
    float v3 = in[lane * 4 + 3];
    hf::wht128_warp_f32(v0, v1, v2, v3, lane);
    out[lane * 4 + 0] = v0;
    out[lane * 4 + 1] = v1;
    out[lane * 4 + 2] = v2;
    out[lane * 4 + 3] = v3;
}

// 3. Test mma_m16n8k8_f32_tf32: D(16x8) = A(16x8) * B(8x8) + C(16x8)
__global__ void test_mma_m16n8k8_kernel(const float* A, const float* B, const float* C, float* D) {
    int lane = threadIdx.x & 31;
    int g = lane >> 2; // 0..7
    int t = lane & 3;  // 0..3

    uint32_t a0 = hf::f32_to_tf32_rna(A[g * 8 + t]);
    uint32_t a1 = hf::f32_to_tf32_rna(A[(g + 8) * 8 + t]);
    uint32_t a2 = hf::f32_to_tf32_rna(A[g * 8 + (t + 4)]);
    uint32_t a3 = hf::f32_to_tf32_rna(A[(g + 8) * 8 + (t + 4)]);

    // B is col-major (K=8 x N=8) stored as B_rm[k * 8 + n]
    uint32_t b0 = hf::f32_to_tf32_rna(B[t * 8 + g]);
    uint32_t b1 = hf::f32_to_tf32_rna(B[(t + 4) * 8 + g]);

    float d0 = C[g * 8 + t * 2];
    float d1 = C[g * 8 + t * 2 + 1];
    float d2 = C[(g + 8) * 8 + t * 2];
    float d3 = C[(g + 8) * 8 + t * 2 + 1];

    hf::mma_m16n8k8_f32_tf32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

    D[g * 8 + t * 2]         = d0;
    D[g * 8 + t * 2 + 1]     = d1;
    D[(g + 8) * 8 + t * 2]   = d2;
    D[(g + 8) * 8 + t * 2 + 1] = d3;
}

// 4. Test mma_m16n8k16_f32_f16 & mma_m16n8k16_f16_f16 (RDNA3 Hardware WMMA 16x16x16)
__global__ void test_mma_m16n8k16_kernel(const half* A, const half* B, const float* C, float* D_f32, float* D_f16) {
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;

    auto pack2 = [](half x, half y) -> uint32_t {
        half2 h2 = __halves2half2(x, y);
        return *reinterpret_cast<const uint32_t*>(&h2);
    };

    uint32_t a0 = pack2(A[g * 16 + t * 2],         A[g * 16 + t * 2 + 1]);
    uint32_t a1 = pack2(A[(g + 8) * 16 + t * 2],   A[(g + 8) * 16 + t * 2 + 1]);
    uint32_t a2 = pack2(A[g * 16 + t * 2 + 8],     A[g * 16 + t * 2 + 9]);
    uint32_t a3 = pack2(A[(g + 8) * 16 + t * 2 + 8], A[(g + 8) * 16 + t * 2 + 9]);

    uint32_t b0 = pack2(B[(t * 2) * 8 + g],        B[(t * 2 + 1) * 8 + g]);
    uint32_t b1 = pack2(B[(t * 2 + 8) * 8 + g],    B[(t * 2 + 9) * 8 + g]);

    float d0 = C[g * 8 + t * 2];
    float d1 = C[g * 8 + t * 2 + 1];
    float d2 = C[(g + 8) * 8 + t * 2];
    float d3 = C[(g + 8) * 8 + t * 2 + 1];

    hf::mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

    D_f32[g * 8 + t * 2]         = d0;
    D_f32[g * 8 + t * 2 + 1]     = d1;
    D_f32[(g + 8) * 8 + t * 2]   = d2;
    D_f32[(g + 8) * 8 + t * 2 + 1] = d3;

    uint32_t h01 = pack2(__float2half(C[g * 8 + t * 2]), __float2half(C[g * 8 + t * 2 + 1]));
    uint32_t h23 = pack2(__float2half(C[(g + 8) * 8 + t * 2]), __float2half(C[(g + 8) * 8 + t * 2 + 1]));
    hf::mma_m16n8k16_f16_f16(h01, h23, a0, a1, a2, a3, b0, b1);

    float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&h01));
    float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&h23));
    D_f16[g * 8 + t * 2]         = f01.x;
    D_f16[g * 8 + t * 2 + 1]     = f01.y;
    D_f16[(g + 8) * 8 + t * 2]   = f23.x;
    D_f16[(g + 8) * 8 + t * 2 + 1] = f23.y;
}

static float cpu_decode_mul1(uint16_t w) {
    uint32_t x = static_cast<uint32_t>(w) * hf::EXL3_MUL1_CONST;
    int32_t s = static_cast<int32_t>(hf::EXL3_MUL1_ACC);
    for (int b = 0; b < 4; ++b) {
        int8_t sb = static_cast<int8_t>((x >> (b * 8)) & 0xFFu);
        s += sb;
    }
    uint16_t h16 = static_cast<uint16_t>(s);
    // Exact fp16 decode via __half
    half h = *reinterpret_cast<const half*>(&h16);
    uint16_t ki_u = 0x1eee, kb_u = 0xc931;
    float f = __half2float(h) * __half2float(*reinterpret_cast<const half*>(&ki_u))
            + __half2float(*reinterpret_cast<const half*>(&kb_u));
    return f;
}

int main() {
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Device 0: %s (%s), VRAM: %.2f GiB, warpSize: %d\n",
           prop.name, prop.gcnArchName, prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0), prop.warpSize);

    // Test 1: EXL3 mul1 decode
    {
        const int N = 1024;
        std::vector<uint16_t> h_in(N);
        for (int i = 0; i < N; ++i) h_in[i] = static_cast<uint16_t>((i * 2654435761u) >> 16);
        uint16_t* d_in; float *d_p, *d_s;
        CHECK(cudaMalloc(&d_in, N * sizeof(uint16_t)));
        CHECK(cudaMalloc(&d_p, N * sizeof(float)));
        CHECK(cudaMalloc(&d_s, N * sizeof(float)));
        CHECK(cudaMemcpy(d_in, h_in.data(), N * sizeof(uint16_t), cudaMemcpyHostToDevice));
        test_decode_mul1_kernel<<<(N/2 + 63)/64, 64>>>(d_in, d_p, d_s, N);
        CHECK(cudaStreamSynchronize(0));
        std::vector<float> h_p(N), h_s(N);
        CHECK(cudaMemcpy(h_p.data(), d_p, N * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(h_s.data(), d_s, N * sizeof(float), cudaMemcpyDeviceToHost));
        float max_err_p = 0, max_err_s = 0;
        for (int i = 0; i < N; ++i) {
            float ref = cpu_decode_mul1(h_in[i]);
            max_err_p = fmaxf(max_err_p, fabsf(h_p[i] - ref));
            max_err_s = fmaxf(max_err_s, fabsf(h_s[i] - ref));
        }
        printf("[PASS/CHECK] EXL3 decode_mul1: max_err_pair=%.6e, max_err_single=%.6e\n", max_err_p, max_err_s);
        if (max_err_p > 1e-2f || max_err_s > 1e-2f) { fprintf(stderr, "FAIL decode_mul1\n"); return 1; }
        CHECK(cudaFree(d_in)); CHECK(cudaFree(d_p)); CHECK(cudaFree(d_s));
    }

    // Test 2: WHT-128 (involution: WHT(WHT(x)) == x!)
    {
        std::vector<float> h_in(128), h_out(128);
        for (int i = 0; i < 128; ++i) h_in[i] = sinf(i * 0.37f) * 2.0f - 0.5f;
        float *d_a, *d_b;
        CHECK(cudaMalloc(&d_a, 128 * sizeof(float)));
        CHECK(cudaMalloc(&d_b, 128 * sizeof(float)));
        CHECK(cudaMemcpy(d_a, h_in.data(), 128 * sizeof(float), cudaMemcpyHostToDevice));
        test_wht128_kernel<<<1, 32>>>(d_a, d_b);
        test_wht128_kernel<<<1, 32>>>(d_b, d_a);
        CHECK(cudaStreamSynchronize(0));
        CHECK(cudaMemcpy(h_out.data(), d_a, 128 * sizeof(float), cudaMemcpyDeviceToHost));
        float max_err = 0;
        for (int i = 0; i < 128; ++i) max_err = fmaxf(max_err, fabsf(h_out[i] - h_in[i]));
        printf("[PASS/CHECK] WHT-128 involution (WHT(WHT(x))==x): max_err=%.6e\n", max_err);
        if (max_err > 1e-5f) { fprintf(stderr, "FAIL WHT-128\n"); return 1; }
        CHECK(cudaFree(d_a)); CHECK(cudaFree(d_b));
    }

    // Test 3: mma_m16n8k8_f32_tf32
    {
        std::vector<float> hA(16 * 8), hB(8 * 8), hC(16 * 8), hD(16 * 8);
        for (int i = 0; i < 128; ++i) hA[i] = ((i * 17) % 19 - 9) * 0.125f;
        for (int i = 0; i < 64; ++i)  hB[i] = ((i * 13) % 17 - 8) * 0.125f;
        for (int i = 0; i < 128; ++i) hC[i] = ((i * 7) % 11 - 5) * 0.25f;
        float *dA, *dB, *dC, *dD;
        CHECK(cudaMalloc(&dA, 128 * sizeof(float)));
        CHECK(cudaMalloc(&dB, 64 * sizeof(float)));
        CHECK(cudaMalloc(&dC, 128 * sizeof(float)));
        CHECK(cudaMalloc(&dD, 128 * sizeof(float)));
        CHECK(cudaMemcpy(dA, hA.data(), 128 * sizeof(float), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(dB, hB.data(), 64 * sizeof(float), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(dC, hC.data(), 128 * sizeof(float), cudaMemcpyHostToDevice));
        test_mma_m16n8k8_kernel<<<1, 32>>>(dA, dB, dC, dD);
        CHECK(cudaStreamSynchronize(0));
        CHECK(cudaMemcpy(hD.data(), dD, 128 * sizeof(float), cudaMemcpyDeviceToHost));
        float max_err = 0;
        for (int m = 0; m < 16; ++m) {
            for (int n = 0; n < 8; ++n) {
                float ref = hC[m * 8 + n];
                for (int k = 0; k < 8; ++k) ref += hA[m * 8 + k] * hB[k * 8 + n];
                max_err = fmaxf(max_err, fabsf(hD[m * 8 + n] - ref));
            }
        }
        printf("[PASS/CHECK] mma_m16n8k8_f32_tf32: max_err=%.6e\n", max_err);
        if (max_err > 1e-5f) { fprintf(stderr, "FAIL mma_m16n8k8\n"); return 1; }
        CHECK(cudaFree(dA)); CHECK(cudaFree(dB)); CHECK(cudaFree(dC)); CHECK(cudaFree(dD));
    }

    // Test 4: mma_m16n8k16_f32_f16 & f16_f16 (RDNA3 Hardware WMMA!)
    {
        std::vector<half> hA(16 * 16), hB(16 * 8);
        std::vector<float> hC(16 * 8), hDf32(16 * 8), hDf16(16 * 8);
        for (int i = 0; i < 256; ++i) hA[i] = __float2half(((i * 19) % 23 - 11) * 0.125f);
        for (int i = 0; i < 128; ++i) hB[i] = __float2half(((i * 11) % 19 - 9) * 0.125f);
        for (int i = 0; i < 128; ++i) hC[i] = ((i * 5) % 13 - 6) * 0.25f;
        half *dA, *dB; float *dC, *dDf32, *dDf16;
        CHECK(cudaMalloc(&dA, 256 * sizeof(half)));
        CHECK(cudaMalloc(&dB, 128 * sizeof(half)));
        CHECK(cudaMalloc(&dC, 128 * sizeof(float)));
        CHECK(cudaMalloc(&dDf32, 128 * sizeof(float)));
        CHECK(cudaMalloc(&dDf16, 128 * sizeof(float)));
        CHECK(cudaMemcpy(dA, hA.data(), 256 * sizeof(half), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(dB, hB.data(), 128 * sizeof(half), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(dC, hC.data(), 128 * sizeof(float), cudaMemcpyHostToDevice));

        // Also test inside a HIP Graph capture & replay!
        cudaStream_t st;
        CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
        test_mma_m16n8k16_kernel<<<1, 32, 0, st>>>(dA, dB, dC, dDf32, dDf16);
        CHECK(cudaStreamEndCapture(st, &graph));
        CHECK(cudaGraphInstantiate(&exec, graph, 0));
        CHECK(cudaGraphLaunch(exec, st));
        CHECK(cudaStreamSynchronize(st));

        CHECK(cudaMemcpy(hDf32.data(), dDf32, 128 * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(hDf16.data(), dDf16, 128 * sizeof(float), cudaMemcpyDeviceToHost));
        float max_err32 = 0, max_err16 = 0;
        for (int m = 0; m < 16; ++m) {
            for (int n = 0; n < 8; ++n) {
                float ref = hC[m * 8 + n];
                for (int k = 0; k < 16; ++k) {
                    ref += __half2float(hA[m * 16 + k]) * __half2float(hB[k * 8 + n]);
                }
                max_err32 = fmaxf(max_err32, fabsf(hDf32[m * 8 + n] - ref));
                max_err16 = fmaxf(max_err16, fabsf(hDf16[m * 8 + n] - __half2float(__float2half(ref))));
            }
        }
        printf("[PASS/CHECK] RDNA3 WMMA mma_m16n8k16_f32_f16 (via hipGraph): max_err=%.6e\n", max_err32);
        printf("[PASS/CHECK] RDNA3 WMMA mma_m16n8k16_f16_f16 (via hipGraph): max_err=%.6e\n", max_err16);
        if (max_err32 > 1e-4f || max_err16 > 5e-3f) { fprintf(stderr, "FAIL mma_m16n8k16\n"); return 1; }
        CHECK(cudaGraphExecDestroy(exec));
        CHECK(cudaGraphDestroy(graph));
        CHECK(cudaStreamDestroy(st));
        CHECK(cudaFree(dA)); CHECK(cudaFree(dB)); CHECK(cudaFree(dC));
        CHECK(cudaFree(dDf32)); CHECK(cudaFree(dDf16));
    }

    printf("ALL RDNA3 KERNEL TESTS PASSED!\n");
    return 0;
}
