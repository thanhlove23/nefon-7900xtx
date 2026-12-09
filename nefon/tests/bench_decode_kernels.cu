#include "kernel_contract.cuh"
#include "model_weights.cuh"
#include <cstdio>
#include <vector>
#include <cuda_runtime.h>

using namespace hf;

static float bench_fn(cudaStream_t stream, int warmup, int iters, auto&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    cudaStreamSynchronize(stream);
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    cudaEventRecord(t0, stream);
    for (int i = 0; i < iters; ++i) fn();
    cudaEventRecord(t1, stream);
    cudaEventSynchronize(t1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, t0, t1);
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    return (ms * 1000.0f) / iters; // us
}

int main() {
    cudaStream_t stream;
    (void)hipStreamCreate(&stream);

    // Allocate synthetic workspace + weights (~560 MB total, fits easily alongside nefon-serve)
    constexpr int MAX_N = 248320;
    constexpr int MAX_K = 4096;
    size_t max_trellis_bytes = (size_t(2048) * MAX_N); // 508.6 MB for 8-bpw lm_head
    uint16_t* d_trellis = nullptr;
    half* d_svh = nullptr;
    half* d_x = nullptr;
    float* d_y = nullptr;
    void* d_scratch = nullptr;
    cudaMalloc(&d_trellis, max_trellis_bytes);
    cudaMalloc(&d_svh, (MAX_N + MAX_K) * sizeof(half));
    cudaMalloc(&d_x, 8 * MAX_K * sizeof(half));
    cudaMalloc(&d_y, 8 * MAX_N * sizeof(float));
    cudaMalloc(&d_scratch, 64ULL << 20);
    cudaMemset(d_trellis, 0x55, max_trellis_bytes);
    cudaMemset(d_svh, 0, (MAX_N + MAX_K) * sizeof(half));
    cudaMemset(d_x, 0, 8 * MAX_K * sizeof(half));

    auto run_linear = [&](const char* name, int K, int N, int bits, int M, int iters) {
        Exl3Linear w{};
        w.trellis = d_trellis;
        w.svh = d_svh;
        w.suh = d_svh;
        w.in_features = K;
        w.out_features = N;
        w.bits = bits;
        w.is_mcg = true;
        double bytes = double(K) * double(N) * double(bits) / 8.0;
        float us = bench_fn(stream, 5, iters, [&]() {
            launch_exl3_linear_prerotated(d_x, d_scratch, w, d_y, nullptr, M, stream);
        });
        double gbps = (bytes / 1e9) / (us / 1e6);
        printf("%-32s M=%d | %7.1f us | %6.1f MB | %6.1f GB/s (%4.1f%% of 960)\n",
               name, M, us, bytes / (1024.0 * 1024.0), gbps, gbps / 9.60);
    };

    printf("=== RX 7900 XTX (gfx1100, 960 GB/s) EXL3 Decode Kernel Roofline ===\n");
    run_linear("lm_head (2048->248320, 8b)",     2048, 248320, 8, 1, 20);
    run_linear("lm_head (2048->248320, 8b)",     2048, 248320, 8, 4, 20);
    run_linear("gdn_qkv (2048->8192, 8b)",       2048,   8192, 8, 1, 50);
    run_linear("gdn_qkv (2048->8192, 8b)",       2048,   8192, 8, 4, 50);
    run_linear("gdn_z   (2048->4096, 8b)",       2048,   4096, 8, 1, 50);
    run_linear("gdn_z   (2048->4096, 8b)",       2048,   4096, 8, 4, 50);
    run_linear("gdn_out (4096->2048, 8b)",       4096,   2048, 8, 1, 50);
    run_linear("gdn_out (4096->2048, 8b)",       4096,   2048, 8, 4, 50);
    run_linear("moe_shd (2048->2048, 4b)",       2048,   2048, 4, 1, 50);
    run_linear("moe_shd (2048->2048, 4b)",       2048,   2048, 4, 4, 50);

    cudaFree(d_trellis);
    cudaFree(d_svh);
    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_scratch);
    cudaStreamDestroy(stream);
    return 0;
}
