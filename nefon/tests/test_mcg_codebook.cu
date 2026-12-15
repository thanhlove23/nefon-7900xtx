#include "exl3_sm86/mcg_codebook.cuh"
#include "arena_allocator.cuh"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

__global__ void decode(uint32_t* out) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 65536) {
        half2 h = hf::decode_mul1_2(i, i ^ 0xa5a5u);
        out[i] = *reinterpret_cast<uint32_t*>(&h);
    }
}
__global__ void decode3(const uint32_t* tile, uint32_t* out) {
    int lane = threadIdx.x;
    uint32_t a, b, c, d;
    hf::dq8_exl3_3bit_vara_mma_a(tile, lane, a, b, c, d);
    out[4 * lane] = a; out[4 * lane + 1] = b;
    out[4 * lane + 2] = c; out[4 * lane + 3] = d;
}
static uint16_t reference(uint32_t state) {
    uint32_t v = ((state * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    uint16_t a = uint16_t(v), b = uint16_t(v >> 16), result;
    _Float16 x, y, z;
    std::memcpy(&x, &a, 2); std::memcpy(&y, &b, 2);
    z = static_cast<_Float16>(static_cast<float>(x) + static_cast<float>(y));
    std::memcpy(&result, &z, 2);
    return result;
}
int main() {
    uint32_t* device = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&device, 65536 * sizeof(uint32_t)));
    decode<<<256, 256>>>(device);
    HF_CUDA_CHECK(cudaGetLastError());
    std::vector<uint32_t> host(65536);
    HF_CUDA_CHECK(cudaMemcpy(host.data(), device, host.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaFree(device));
    for (unsigned i = 0; i < host.size(); ++i) {
        uint32_t expected = reference(i) | (uint32_t(reference(i ^ 0xa5a5u)) << 16);
        if (host[i] != expected) { std::fprintf(stderr, "MCG mismatch at %u: %08x != %08x\n", i, host[i], expected); return 1; }
    }
    uint32_t tile[24], got[128];
    for (unsigned i = 0; i < 24; ++i) tile[i] = 0x9e3779b9u * (i + 1);
    uint32_t *d_tile = nullptr, *d_out = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&d_tile, sizeof(tile)));
    HF_CUDA_CHECK(cudaMalloc(&d_out, sizeof(got)));
    HF_CUDA_CHECK(cudaMemcpy(d_tile, tile, sizeof(tile), cudaMemcpyHostToDevice));
    decode3<<<1, 32>>>(d_tile, d_out);
    HF_CUDA_CHECK(cudaGetLastError());
    HF_CUDA_CHECK(cudaMemcpy(got, d_out, sizeof(got), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaFree(d_out)); HF_CUDA_CHECK(cudaFree(d_tile));
    for (int lane = 0; lane < 32; ++lane) {
        uint16_t w[8];
        for (int i = 0; i < 8; ++i) {
            int b = (lane * 8 + i + 1) * 3 - 16 + 768, end = b + 16;
            int lo = (b >> 5) % 24, hi = ((end - 1) >> 5) % 24;
            int shift = (((end - 1) >> 5) + 1) * 32 - end;
            w[i] = static_cast<uint16_t>(((uint64_t(tile[lo]) << 32) | tile[hi]) >> shift);
        }
        int offsets[] = {0, 4, 2, 6};
        for (int i = 0; i < 4; ++i) {
            int j = offsets[i];
            uint32_t expected = reference(w[j]) | (uint32_t(reference(w[j + 1])) << 16);
            if (got[4 * lane + i] != expected) {
                std::fprintf(stderr, "3-bit tile mismatch at lane %d fragment %d\n", lane, i); return 1;
            }
        }
    }
    return 0;
}
