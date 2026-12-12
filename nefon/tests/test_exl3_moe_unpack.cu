#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "exl3_sm86/mcg_codebook.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#if defined(__HIP_PLATFORM_AMD__)
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaGetDeviceCount hipGetDeviceCount
#endif

#define CHECK(cmd) do { \
    cudaError_t e = (cmd); \
    if (e != cudaSuccess) { \
        std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
        return 1; \
    } \
} while (0)

__global__ void unpack_moe_tile(const uint32_t* tile, int bits, float* out) {
    const int lane = threadIdx.x;
    uint32_t a0, a1, a2, a3;
    if (bits == 4) {
        hf::dq8_mul1_4bit_reg_mma_a(tile[lane], lane, a0, a1, a2, a3);
    } else if (bits == 5) {
        const hf::Dq5LaneMeta m5(lane);
        hf::dq8_mul1_5bit_mma_a(tile, m5, a0, a1, a2, a3);
    } else if (bits == 6) {
        const hf::Dq6LaneMeta m6(lane);
        hf::dq8_mul1_6bit_vara_mma_a(tile, m6, a0, a1, a2, a3);
    } else {
        hf::dq8_exl3_8bit_vara_mma_a(tile, lane, a0, a1, a2, a3);
    }

    const float2 f00 = __half22float2(*reinterpret_cast<const half2*>(&a0));
    const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&a2));
    const float2 f10 = __half22float2(*reinterpret_cast<const half2*>(&a1));
    const float2 f11 = __half22float2(*reinterpret_cast<const half2*>(&a3));
    const int base = lane * 8;
    out[base + 0] = f00.x; out[base + 1] = f00.y;
    out[base + 2] = f01.x; out[base + 3] = f01.y;
    out[base + 4] = f10.x; out[base + 5] = f10.y;
    out[base + 6] = f11.x; out[base + 7] = f11.y;
}

__global__ void unpack_k8_engram_ring(const uint8_t* ring, float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 128) out[i] = __half2float(hf::decode_mul1_k8_ring(ring, i));
}

static uint16_t cpu_window16(const uint32_t* tile, int bits, int value) {
    const int words = 8 * bits;
    const int b0 = (value + 1) * bits - 16 + 256 * bits;
    const int b2 = b0 + 16;
    const int i0 = b0 >> 5;
    const int i2 = (b2 - 1) >> 5;
    const int shift = (i2 + 1) * 32 - b2;
    const uint64_t packed = (static_cast<uint64_t>(tile[i0 % words]) << 32) | tile[i2 % words];
    return static_cast<uint16_t>((packed >> shift) & 0xFFFFu);
}

static float cpu_decode_mul1(uint16_t state) {
    const uint32_t product = static_cast<uint32_t>(state) * hf::EXL3_MUL1_CONST;
    int32_t sum = static_cast<int32_t>(hf::EXL3_MUL1_ACC);
    for (int b = 0; b < 4; ++b)
        sum += static_cast<int>((product >> (b * 8)) & 0xFFu);
    const half biased = __ushort_as_half(static_cast<uint16_t>(sum));
    const half scale = __ushort_as_half(static_cast<uint16_t>(hf::EXL3_MUL1_KINV2));
    const half offset = __ushort_as_half(static_cast<uint16_t>(hf::EXL3_MUL1_KBIAS2));
    const float decoded = std::fma(__half2float(biased), __half2float(scale), __half2float(offset));
    return __half2float(__float2half_rn(decoded));
}

static int check_k8_engram_ring() {
    std::vector<uint8_t> host_ring(128);
    for (int i = 0; i < 128; ++i)
        host_ring[i] = static_cast<uint8_t>((i * 73 + (i >> 1) * 19 + 0xA7) & 0xFF);
    host_ring[0] = 0;
    host_ring[127] = 0;

    uint8_t* device_ring = nullptr;
    float* device_out = nullptr;
    if (cudaMalloc(&device_ring, host_ring.size() * sizeof(uint8_t)) != cudaSuccess ||
        cudaMalloc(&device_out, host_ring.size() * sizeof(float)) != cudaSuccess) return 1;
    if (cudaMemcpy(device_ring, host_ring.data(), host_ring.size() * sizeof(uint8_t), cudaMemcpyHostToDevice) != cudaSuccess)
        return 1;

    unpack_k8_engram_ring<<<4, 32>>>(device_ring, device_out);
    if (cudaDeviceSynchronize() != cudaSuccess) return 1;
    std::vector<float> actual(128);
    if (cudaMemcpy(actual.data(), device_out, actual.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
        return 1;

    float max_error = 0.0f;
    for (int i = 0; i < 128; ++i) {
        const uint16_t state = static_cast<uint16_t>(host_ring[i]) |
                              (static_cast<uint16_t>(host_ring[(i + 127) & 127]) << 8);
        max_error = fmaxf(max_error, fabsf(actual[i] - cpu_decode_mul1(state)));
    }
    std::printf("EXL3 MUL1 K8 Engram ring max error: %.7g\n", max_error);
    cudaFree(device_ring);
    cudaFree(device_out);
    return max_error <= 1e-5f && actual[0] == -3.453125f ? 0 : 1;
}

static int check_bits(int bits) {
    constexpr int WORDS_MAX = 64;
    std::vector<uint32_t> host_tile(WORDS_MAX);
    for (int i = 0; i < WORDS_MAX; ++i)
        host_tile[i] = static_cast<uint32_t>(i * 0x9E3779B9u) ^ (0xA5A55A5Au + bits * 0x1020304u);

    uint32_t* device_tile = nullptr;
    float* device_out = nullptr;
    if (cudaMalloc(&device_tile, WORDS_MAX * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&device_out, 256 * sizeof(float)) != cudaSuccess) return 1;
    if (cudaMemcpy(device_tile, host_tile.data(), WORDS_MAX * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess)
        return 1;
    unpack_moe_tile<<<1, 32>>>(device_tile, bits, device_out);
    if (cudaDeviceSynchronize() != cudaSuccess) return 1;

    std::vector<float> actual(256);
    if (cudaMemcpy(actual.data(), device_out, actual.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
        return 1;
    float max_error = 0.0f;
    for (int value = 0; value < 256; ++value) {
        const float expected = cpu_decode_mul1(cpu_window16(host_tile.data(), bits, value));
        max_error = fmaxf(max_error, fabsf(actual[value] - expected));
    }
    std::printf("EXL3 MUL1 %dbit tile unpack max error: %.7g\n", bits, max_error);
    cudaFree(device_tile);
    cudaFree(device_out);
    return max_error <= 1e-5f ? 0 : 1;
}

int main() {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::puts("SKIP: no GPU available");
        return 77;
    }
    if (cpu_decode_mul1(0) != -3.453125f || cpu_decode_mul1(1) != 0.64111328125f) {
        std::fputs("EXL3 MUL1 unsigned-byte reference values changed\n", stderr);
        return 1;
    }
    if (check_bits(4) || check_bits(5) || check_bits(6) || check_bits(8) || check_k8_engram_ring()) {
        std::fputs("EXL3 MoE tile unpack parity failed\n", stderr);
        return 1;
    }
    return 0;
}
