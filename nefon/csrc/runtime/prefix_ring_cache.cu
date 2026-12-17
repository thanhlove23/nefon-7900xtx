#include "w5_vram_trim.hpp"
#include "prefix_ring_cache.cuh"
#include "arena_allocator.cuh"
#include "photon_adapter.cuh"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cstring>

namespace hf {

namespace {

constexpr size_t align_tail256(size_t x) { return (x + 255) & ~size_t(255); }

// Tail tile/index/FP16 geometry follows upstream 30c7de1; the fork keeps a
// separate, unchanged full-block MTP and disk layout.
struct KVarNTailLayout {
    size_t main_tiles_off;       // 0 (relative to packed region)
    size_t main_tiles_layer_bytes;
    size_t main_tiles_bytes;
    size_t main_idx_off;
    size_t main_idx_layer_bytes;
    size_t main_idx_bytes;
    size_t main_tail_off;
    size_t main_tail_k_bytes;    // one direction (10 layers)
    size_t packed_end;
};

static KVarNTailLayout make_kvarn_tail_layout(int tile_bytes, int n_tiles, int n_idx_blks) {
    KVarNTailLayout l{};
    l.main_tiles_off = 0;
    l.main_tiles_layer_bytes = static_cast<size_t>(n_tiles) * 2ULL * static_cast<size_t>(tile_bytes);
    l.main_tiles_bytes = 10ULL * l.main_tiles_layer_bytes;
    l.main_idx_off = align_tail256(l.main_tiles_bytes);
    l.main_idx_layer_bytes = static_cast<size_t>(n_idx_blks) * 128ULL * sizeof(half);
    l.main_idx_bytes = 10ULL * l.main_idx_layer_bytes;
    l.main_tail_off = align_tail256(l.main_idx_off + l.main_idx_bytes);
    l.main_tail_k_bytes = 10ULL * 256ULL * 2ULL * 256ULL * sizeof(half);
    l.packed_end = align_tail256(l.main_tail_off + 2ULL * l.main_tail_k_bytes);
    return l;
}
// ============================================================================
// Pure C++20 BLAKE3-128 (exact RFC/spec G-function & 7 rounds, zero external deps!)
// ============================================================================
constexpr uint32_t B3_IV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
};

constexpr uint8_t B3_MSG_PERM[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};

inline uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

inline void b3_g(uint32_t s[16], int a, int b, int c, int d, uint32_t mx, uint32_t my) {
    s[a] = s[a] + s[b] + mx;
    s[d] = rotr32(s[d] ^ s[a], 16);
    s[c] = s[c] + s[d];
    s[b] = rotr32(s[b] ^ s[c], 12);
    s[a] = s[a] + s[b] + my;
    s[d] = rotr32(s[d] ^ s[a], 8);
    s[c] = s[c] + s[d];
    s[b] = rotr32(s[b] ^ s[c], 7);
}

inline void b3_round(uint32_t s[16], const uint32_t m[16]) {
    b3_g(s, 0, 4,  8, 12, m[0],  m[1]);
    b3_g(s, 1, 5,  9, 13, m[2],  m[3]);
    b3_g(s, 2, 6, 10, 14, m[4],  m[5]);
    b3_g(s, 3, 7, 11, 15, m[6],  m[7]);
    b3_g(s, 0, 5, 10, 15, m[8],  m[9]);
    b3_g(s, 1, 6, 11, 12, m[10], m[11]);
    b3_g(s, 2, 7,  8, 13, m[12], m[13]);
    b3_g(s, 3, 4,  9, 14, m[14], m[15]);
}

inline void b3_compress(uint32_t cv[8], const uint32_t block[16], uint64_t counter, uint32_t block_len, uint32_t flags) {
    uint32_t s[16] = {
        cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
        B3_IV[0], B3_IV[1], B3_IV[2], B3_IV[3],
        static_cast<uint32_t>(counter), static_cast<uint32_t>(counter >> 32),
        block_len, flags
    };
    uint32_t m[16];
    std::memcpy(m, block, 64);
    for (int r = 0; r < 7; ++r) {
        b3_round(s, m);
        if (r < 6) {
            uint32_t pm[16];
            for (int i = 0; i < 16; ++i) pm[i] = m[B3_MSG_PERM[i]];
            std::memcpy(m, pm, 64);
        }
    }
    for (int i = 0; i < 8; ++i) cv[i] = s[i] ^ s[i + 8];
}

// ============================================================================
// GPU Pack / Unpack Kernels for 2,048-token QSA KV Chunks (22.5 MiB contiguous)
// Overlaps 100% with PCIe Gen4 DMA (~0.8 ms GPU vs ~0.92 ms PCIe per chunk!)
// ============================================================================
__global__ __launch_bounds__(256)
void prefix_pack_kv_chunk_kernel(
    const int8_t* __restrict__ k_int8,
    const int8_t* __restrict__ v_int8,
    const half* __restrict__ k_scale,
    const half* __restrict__ v_scale,
    const half* __restrict__ idx_pool,
    uint8_t* __restrict__ packed_dst,
    int max_tokens,
    int max_blocks,
    int tok_start,
    const int8_t* __restrict__ t2_k = nullptr,
    const int8_t* __restrict__ t2_v = nullptr,
    const half* __restrict__ t2_ks = nullptr,
    const half* __restrict__ t2_vs = nullptr,
    const half* __restrict__ t2_idx = nullptr,
    int cold_max_tokens = 0
) {
    constexpr int T = PrefixRingCache::BLOCK_TOKENS; // 2048
    constexpr int B = PrefixRingCache::BLOCK_IDX_BLKS; // 512
    const int l = blockIdx.y; // 0..9
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const bool all_vram = (tok_start + T <= max_tokens);

    // 1. K & V int8: per layer T * 512 = 1,048,576 bytes = 65,536 uint4 (32 uint4 per token)
    constexpr int KV_U4 = (T * 512) / 16;
    const size_t l_kv_stride = static_cast<size_t>(max_tokens) * 512;
    const size_t t2_kv_stride = static_cast<size_t>(cold_max_tokens) * 512;
    uint4* dst_k = reinterpret_cast<uint4*>(packed_dst + static_cast<size_t>(l) * T * 512);
    uint4* dst_v = reinterpret_cast<uint4*>(packed_dst + PrefixRingCache::KV_CHUNK_K_BYTES + static_cast<size_t>(l) * T * 512);
    if (all_vram) {
        const uint4* src_k = reinterpret_cast<const uint4*>(k_int8 + l * l_kv_stride + static_cast<size_t>(tok_start) * 512);
        const uint4* src_v = reinterpret_cast<const uint4*>(v_int8 + l * l_kv_stride + static_cast<size_t>(tok_start) * 512);
        for (int i = tid; i < KV_U4; i += stride) {
            dst_k[i] = src_k[i];
            dst_v[i] = src_v[i];
        }
    } else {
        const uint4* vram_k = reinterpret_cast<const uint4*>(k_int8 + l * l_kv_stride);
        const uint4* vram_v = reinterpret_cast<const uint4*>(v_int8 + l * l_kv_stride);
        const uint4* cold_k = reinterpret_cast<const uint4*>(t2_k + l * t2_kv_stride);
        const uint4* cold_v = reinterpret_cast<const uint4*>(t2_v + l * t2_kv_stride);
        for (int i = tid; i < KV_U4; i += stride) {
            const int pos = tok_start + (i >> 5);
            const int lane = i & 31;
            if (pos < max_tokens) {
                const size_t idx = static_cast<size_t>(pos) * 32 + lane;
                dst_k[i] = vram_k[idx];
                dst_v[i] = vram_v[idx];
            } else {
                const size_t idx = static_cast<size_t>(pos - max_tokens) * 32 + lane;
                dst_k[i] = cold_k[idx];
                dst_v[i] = cold_v[idx];
            }
        }
    }

    // 2. K & V scales: per layer T * 16 halfs = 65,536 bytes = 4,096 uint4 (2 uint4 per token)
    constexpr int SC_U4 = (T * 16 * 2) / 16;
    const size_t l_sc_stride = static_cast<size_t>(max_tokens) * 16;
    const size_t t2_sc_stride = static_cast<size_t>(cold_max_tokens) * 16;
    const size_t sc_base = 2 * PrefixRingCache::KV_CHUNK_K_BYTES;
    uint4* dst_ks = reinterpret_cast<uint4*>(packed_dst + sc_base + static_cast<size_t>(l) * T * 16 * 2);
    uint4* dst_vs = reinterpret_cast<uint4*>(packed_dst + sc_base + PrefixRingCache::KV_CHUNK_SC_BYTES + static_cast<size_t>(l) * T * 16 * 2);
    if (all_vram) {
        const uint4* src_ks = reinterpret_cast<const uint4*>(k_scale + l * l_sc_stride + static_cast<size_t>(tok_start) * 16);
        const uint4* src_vs = reinterpret_cast<const uint4*>(v_scale + l * l_sc_stride + static_cast<size_t>(tok_start) * 16);
        for (int i = tid; i < SC_U4; i += stride) {
            dst_ks[i] = src_ks[i];
            dst_vs[i] = src_vs[i];
        }
    } else {
        const uint4* vram_ks = reinterpret_cast<const uint4*>(k_scale + l * l_sc_stride);
        const uint4* vram_vs = reinterpret_cast<const uint4*>(v_scale + l * l_sc_stride);
        const uint4* cold_ks = reinterpret_cast<const uint4*>(t2_ks + l * t2_sc_stride);
        const uint4* cold_vs = reinterpret_cast<const uint4*>(t2_vs + l * t2_sc_stride);
        for (int i = tid; i < SC_U4; i += stride) {
            const int pos = tok_start + (i >> 1);
            const int lane = i & 1;
            if (pos < max_tokens) {
                const size_t idx = static_cast<size_t>(pos) * 2 + lane;
                dst_ks[i] = vram_ks[idx];
                dst_vs[i] = vram_vs[idx];
            } else {
                const size_t idx = static_cast<size_t>(pos - max_tokens) * 2 + lane;
                dst_ks[i] = cold_ks[idx];
                dst_vs[i] = cold_vs[idx];
            }
        }
    }

    // 3. Indexer pool: per layer 512 * 128 halfs = 131,072 bytes = 8,192 uint4 (16 uint4 per block)
    constexpr int IDX_U4 = (B * 128 * 2) / 16;
    const size_t l_idx_stride = static_cast<size_t>(max_blocks) * 128;
    const size_t t2_idx_stride = static_cast<size_t>(cold_max_tokens >> 2) * 128;
    const int blk_start = tok_start >> 2;
    const size_t idx_base = 2 * PrefixRingCache::KV_CHUNK_K_BYTES + 2 * PrefixRingCache::KV_CHUNK_SC_BYTES;
    uint4* dst_idx = reinterpret_cast<uint4*>(packed_dst + idx_base + static_cast<size_t>(l) * B * 128 * 2);
    if (all_vram) {
        const uint4* src_idx = reinterpret_cast<const uint4*>(idx_pool + l * l_idx_stride + static_cast<size_t>(blk_start) * 128);
        for (int i = tid; i < IDX_U4; i += stride) {
            dst_idx[i] = src_idx[i];
        }
    } else {
        const uint4* vram_idx = reinterpret_cast<const uint4*>(idx_pool + l * l_idx_stride);
        const uint4* cold_idx = reinterpret_cast<const uint4*>(t2_idx + l * t2_idx_stride);
        for (int i = tid; i < IDX_U4; i += stride) {
            const int blk = blk_start + (i >> 4);
            const int lane = i & 15;
            if (blk < max_blocks) {
                dst_idx[i] = vram_idx[static_cast<size_t>(blk) * 16 + lane];
            } else {
                dst_idx[i] = cold_idx[static_cast<size_t>(blk - max_blocks) * 16 + lane];
            }
        }
    }
}

__global__ __launch_bounds__(256)
void prefix_unpack_kv_chunk_kernel(
    const uint8_t* __restrict__ packed_src,
    int8_t* __restrict__ k_int8,
    int8_t* __restrict__ v_int8,
    half* __restrict__ k_scale,
    half* __restrict__ v_scale,
    half* __restrict__ idx_pool,
    int max_tokens,
    int max_blocks,
    int tok_start,
    int8_t* __restrict__ t2_k = nullptr,
    int8_t* __restrict__ t2_v = nullptr,
    half* __restrict__ t2_ks = nullptr,
    half* __restrict__ t2_vs = nullptr,
    half* __restrict__ t2_idx = nullptr,
    int cold_max_tokens = 0
) {
    constexpr int T = PrefixRingCache::BLOCK_TOKENS;
    constexpr int B = PrefixRingCache::BLOCK_IDX_BLKS;
    const int l = blockIdx.y; // 0..9
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const bool all_vram = (tok_start + T <= max_tokens);

    constexpr int KV_U4 = (T * 512) / 16;
    const size_t l_kv_stride = static_cast<size_t>(max_tokens) * 512;
    const size_t t2_kv_stride = static_cast<size_t>(cold_max_tokens) * 512;
    const uint4* src_k = reinterpret_cast<const uint4*>(packed_src + static_cast<size_t>(l) * T * 512);
    const uint4* src_v = reinterpret_cast<const uint4*>(packed_src + PrefixRingCache::KV_CHUNK_K_BYTES + static_cast<size_t>(l) * T * 512);
    if (all_vram) {
        uint4* dst_k = reinterpret_cast<uint4*>(k_int8 + l * l_kv_stride + static_cast<size_t>(tok_start) * 512);
        uint4* dst_v = reinterpret_cast<uint4*>(v_int8 + l * l_kv_stride + static_cast<size_t>(tok_start) * 512);
        for (int i = tid; i < KV_U4; i += stride) {
            dst_k[i] = src_k[i];
            dst_v[i] = src_v[i];
        }
    } else {
        uint4* vram_k = reinterpret_cast<uint4*>(k_int8 + l * l_kv_stride);
        uint4* vram_v = reinterpret_cast<uint4*>(v_int8 + l * l_kv_stride);
        uint4* cold_k = reinterpret_cast<uint4*>(t2_k + l * t2_kv_stride);
        uint4* cold_v = reinterpret_cast<uint4*>(t2_v + l * t2_kv_stride);
        for (int i = tid; i < KV_U4; i += stride) {
            const int pos = tok_start + (i >> 5);
            const int lane = i & 31;
            if (pos < max_tokens) {
                const size_t idx = static_cast<size_t>(pos) * 32 + lane;
                vram_k[idx] = src_k[i];
                vram_v[idx] = src_v[i];
            } else {
                const size_t idx = static_cast<size_t>(pos - max_tokens) * 32 + lane;
                cold_k[idx] = src_k[i];
                cold_v[idx] = src_v[i];
            }
        }
    }

    constexpr int SC_U4 = (T * 16 * 2) / 16;
    const size_t l_sc_stride = static_cast<size_t>(max_tokens) * 16;
    const size_t t2_sc_stride = static_cast<size_t>(cold_max_tokens) * 16;
    const size_t sc_base = 2 * PrefixRingCache::KV_CHUNK_K_BYTES;
    const uint4* src_ks = reinterpret_cast<const uint4*>(packed_src + sc_base + static_cast<size_t>(l) * T * 16 * 2);
    const uint4* src_vs = reinterpret_cast<const uint4*>(packed_src + sc_base + PrefixRingCache::KV_CHUNK_SC_BYTES + static_cast<size_t>(l) * T * 16 * 2);
    if (all_vram) {
        uint4* dst_ks = reinterpret_cast<uint4*>(k_scale + l * l_sc_stride + static_cast<size_t>(tok_start) * 16);
        uint4* dst_vs = reinterpret_cast<uint4*>(v_scale + l * l_sc_stride + static_cast<size_t>(tok_start) * 16);
        for (int i = tid; i < SC_U4; i += stride) {
            dst_ks[i] = src_ks[i];
            dst_vs[i] = src_vs[i];
        }
    } else {
        uint4* vram_ks = reinterpret_cast<uint4*>(k_scale + l * l_sc_stride);
        uint4* vram_vs = reinterpret_cast<uint4*>(v_scale + l * l_sc_stride);
        uint4* cold_ks = reinterpret_cast<uint4*>(t2_ks + l * t2_sc_stride);
        uint4* cold_vs = reinterpret_cast<uint4*>(t2_vs + l * t2_sc_stride);
        for (int i = tid; i < SC_U4; i += stride) {
            const int pos = tok_start + (i >> 1);
            const int lane = i & 1;
            if (pos < max_tokens) {
                const size_t idx = static_cast<size_t>(pos) * 2 + lane;
                vram_ks[idx] = src_ks[i];
                vram_vs[idx] = src_vs[i];
            } else {
                const size_t idx = static_cast<size_t>(pos - max_tokens) * 2 + lane;
                cold_ks[idx] = src_ks[i];
                cold_vs[idx] = src_vs[i];
            }
        }
    }

    constexpr int IDX_U4 = (B * 128 * 2) / 16;
    const size_t l_idx_stride = static_cast<size_t>(max_blocks) * 128;
    const size_t t2_idx_stride = static_cast<size_t>(cold_max_tokens >> 2) * 128;
    const int blk_start = tok_start >> 2;
    const size_t idx_base = 2 * PrefixRingCache::KV_CHUNK_K_BYTES + 2 * PrefixRingCache::KV_CHUNK_SC_BYTES;
    const uint4* src_idx = reinterpret_cast<const uint4*>(packed_src + idx_base + static_cast<size_t>(l) * B * 128 * 2);
    if (all_vram) {
        uint4* dst_idx = reinterpret_cast<uint4*>(idx_pool + l * l_idx_stride + static_cast<size_t>(blk_start) * 128);
        for (int i = tid; i < IDX_U4; i += stride) {
            dst_idx[i] = src_idx[i];
        }
    } else {
        uint4* vram_idx = reinterpret_cast<uint4*>(idx_pool + l * l_idx_stride);
        uint4* cold_idx = reinterpret_cast<uint4*>(t2_idx + l * t2_idx_stride);
        for (int i = tid; i < IDX_U4; i += stride) {
            const int blk = blk_start + (i >> 4);
            const int lane = i & 15;
            if (blk < max_blocks) {
                vram_idx[static_cast<size_t>(blk) * 16 + lane] = src_idx[i];
            } else {
                cold_idx[static_cast<size_t>(blk - max_blocks) * 16 + lane] = src_idx[i];
            }
        }
    }
}

// 1-layer MTP QSA KV pack/unpack (2.25 MiB per 2048-token chunk).
// Note the exact off-by-1 shift: at prefix_len = 2048*k, mtp_kv holds tokens [0 .. 2048*k - 2]
// and idx blocks [0 .. 512*k - 2]. Chunk 0 packs [0..2046] / [0..510]; chunk c>=1 packs
// [2048*c - 1 .. 2048*(c+1) - 2] / [512*c - 1 .. 512*(c+1) - 2].
__global__ __launch_bounds__(256)
void prefix_pack_mtp_chunk_kernel(
    const int8_t* __restrict__ k_int8,
    const int8_t* __restrict__ v_int8,
    const half* __restrict__ k_scale,
    const half* __restrict__ v_scale,
    const half* __restrict__ idx_pool,
    uint8_t* __restrict__ packed_dst,
    int tok_start
) {
    constexpr int T = PrefixRingCache::BLOCK_TOKENS;   // 2048
    constexpr int B = PrefixRingCache::BLOCK_IDX_BLKS; // 512
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    const int tok_base = (tok_start == 0) ? 0 : (tok_start - 1);
    const int n_tok    = (tok_start == 0) ? (T - 1) : T;
    const int kv_u4    = (n_tok * 512) / 16;
    const uint4* src_k = reinterpret_cast<const uint4*>(k_int8 + static_cast<size_t>(tok_base) * 512);
    const uint4* src_v = reinterpret_cast<const uint4*>(v_int8 + static_cast<size_t>(tok_base) * 512);
    uint4* dst_k = reinterpret_cast<uint4*>(packed_dst);
    uint4* dst_v = reinterpret_cast<uint4*>(packed_dst + PrefixRingCache::MTP_CHUNK_K_BYTES);
    for (int i = tid; i < kv_u4; i += stride) {
        dst_k[i] = src_k[i];
        dst_v[i] = src_v[i];
    }

    const int sc_u4 = (n_tok * 16 * 2) / 16;
    const size_t sc_base = 2 * PrefixRingCache::MTP_CHUNK_K_BYTES;
    const uint4* src_ks = reinterpret_cast<const uint4*>(k_scale + static_cast<size_t>(tok_base) * 16);
    const uint4* src_vs = reinterpret_cast<const uint4*>(v_scale + static_cast<size_t>(tok_base) * 16);
    uint4* dst_ks = reinterpret_cast<uint4*>(packed_dst + sc_base);
    uint4* dst_vs = reinterpret_cast<uint4*>(packed_dst + sc_base + PrefixRingCache::MTP_CHUNK_SC_BYTES);
    for (int i = tid; i < sc_u4; i += stride) {
        dst_ks[i] = src_ks[i];
        dst_vs[i] = src_vs[i];
    }

    const int blk_base = (tok_start == 0) ? 0 : ((tok_start >> 2) - 1);
    const int n_blk    = (tok_start == 0) ? (B - 1) : B;
    const int idx_u4   = (n_blk * 128 * 2) / 16;
    const size_t idx_base = sc_base + 2 * PrefixRingCache::MTP_CHUNK_SC_BYTES;
    const uint4* src_idx = reinterpret_cast<const uint4*>(idx_pool + static_cast<size_t>(blk_base) * 128);
    uint4* dst_idx = reinterpret_cast<uint4*>(packed_dst + idx_base);
    for (int i = tid; i < idx_u4; i += stride) {
        dst_idx[i] = src_idx[i];
    }
}

__global__ __launch_bounds__(256)
void prefix_unpack_mtp_chunk_kernel(
    const uint8_t* __restrict__ packed_src,
    int8_t* __restrict__ k_int8,
    int8_t* __restrict__ v_int8,
    half* __restrict__ k_scale,
    half* __restrict__ v_scale,
    half* __restrict__ idx_pool,
    int tok_start
) {
    constexpr int T = PrefixRingCache::BLOCK_TOKENS;   // 2048
    constexpr int B = PrefixRingCache::BLOCK_IDX_BLKS; // 512
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    const int tok_base = (tok_start == 0) ? 0 : (tok_start - 1);
    const int n_tok    = (tok_start == 0) ? (T - 1) : T;
    const int kv_u4    = (n_tok * 512) / 16;
    const uint4* src_k = reinterpret_cast<const uint4*>(packed_src);
    const uint4* src_v = reinterpret_cast<const uint4*>(packed_src + PrefixRingCache::MTP_CHUNK_K_BYTES);
    uint4* dst_k = reinterpret_cast<uint4*>(k_int8 + static_cast<size_t>(tok_base) * 512);
    uint4* dst_v = reinterpret_cast<uint4*>(v_int8 + static_cast<size_t>(tok_base) * 512);
    for (int i = tid; i < kv_u4; i += stride) {
        dst_k[i] = src_k[i];
        dst_v[i] = src_v[i];
    }

    const int sc_u4 = (n_tok * 16 * 2) / 16;
    const size_t sc_base = 2 * PrefixRingCache::MTP_CHUNK_K_BYTES;
    const uint4* src_ks = reinterpret_cast<const uint4*>(packed_src + sc_base);
    const uint4* src_vs = reinterpret_cast<const uint4*>(packed_src + sc_base + PrefixRingCache::MTP_CHUNK_SC_BYTES);
    uint4* dst_ks = reinterpret_cast<uint4*>(k_scale + static_cast<size_t>(tok_base) * 16);
    uint4* dst_vs = reinterpret_cast<uint4*>(v_scale + static_cast<size_t>(tok_base) * 16);
    for (int i = tid; i < sc_u4; i += stride) {
        dst_ks[i] = src_ks[i];
        dst_vs[i] = src_vs[i];
    }

    const int blk_base = (tok_start == 0) ? 0 : ((tok_start >> 2) - 1);
    const int n_blk    = (tok_start == 0) ? (B - 1) : B;
    const int idx_u4   = (n_blk * 128 * 2) / 16;
    const size_t idx_base = sc_base + 2 * PrefixRingCache::MTP_CHUNK_SC_BYTES;
    const uint4* src_idx = reinterpret_cast<const uint4*>(packed_src + idx_base);
    uint4* dst_idx = reinterpret_cast<uint4*>(idx_pool + static_cast<size_t>(blk_base) * 128);
    for (int i = tid; i < idx_u4; i += stride) {
        dst_idx[i] = src_idx[i];
    }
}

// The original disk-capable INT8 tag stays 1; compact records are RAM-only.
static uint8_t mtp_prefix_layout(const QsaPagedKvCache& kv) {
    return kv.kvarn_mode==kvarn::KVarNMode::K4V2?2:kv.kvarn_mode==kvarn::KVarNMode::K4V4?3:1;
}

static void copy_packed_mtp_chunk(const QsaPagedKvCache& kv,uint8_t* stage,int tok_start,
                                  bool save,bool leaf,cudaStream_t stream) {
    static_assert(mtp_link::packed_prefix_bytes(mtp_link::Format::K4V2)<=PrefixRingCache::MTP_CHUNK_BYTES &&
                  mtp_link::packed_prefix_bytes(mtp_link::Format::K4V4)<=PrefixRingCache::MTP_CHUNK_BYTES);
    constexpr size_t fp16_kv_side_per_row=2*256*sizeof(half);
    const auto fmt=kv_link_format(kv.kvarn_mode);
    const auto p=mtp_link::prefix_span(tok_start+PrefixRingCache::BLOCK_TOKENS);
    if (!kv.is_mtp_layer || !mtp_link::packed(fmt) || p.open_tile>=kv.kvarn_num_tiles ||
        kv.kvarn_tile_bytes!=static_cast<int>(mtp_link::tile_bytes(fmt)) ||
        p.first_index+p.index_count>kv.num_pages*QsaPagedKvCache::BLOCKS_PAGE)
        throw std::runtime_error("invalid packed one-layer MTP prefix span");
    if (save) HF_CUDA_CHECK(cudaMemsetAsync(stage,0,PrefixRingCache::MTP_CHUNK_BYTES,stream));
    auto copy=[&](uint8_t* wire,void* native,size_t bytes) {
        HF_CUDA_CHECK(cudaMemcpyAsync(save?wire:native,save?native:wire,bytes,cudaMemcpyDeviceToDevice,stream));
    };
    const size_t tile=2*mtp_link::tile_bytes(fmt);
    copy(stage,kv.kvarn_tiles+size_t(p.first_tile)*tile,size_t(p.tile_count)*tile);
    copy(stage+mtp_link::prefix_index_off(fmt),kv.idx_pool+size_t(p.first_index)*128,
         size_t(p.index_count)*mtp_link::idx_row_bytes);
    if (p.sink) {
        const size_t off=mtp_link::prefix_sink_off(fmt), side=mtp_link::rotated_sink/2;
        copy(stage+off,kv.k_kvarn_sink,side);
        copy(stage+off+side,kv.v_kvarn_sink,side);
    }
    // Ancestors contribute only complete tiles. The committed leaf owns the open tile.
    if (save || leaf) {
        const size_t off=mtp_link::prefix_tail_off(fmt), side=mtp_link::rotated_sink/2;
        const size_t row=static_cast<size_t>(p.open_tile&1)*128*2*256;
        const size_t bytes=static_cast<size_t>(p.open_rows)*fp16_kv_side_per_row;
        copy(stage+off,kv.k_kvarn_tail+row,bytes);
        copy(stage+off+side,kv.v_kvarn_tail+row,bytes);
    }
}

static void save_mtp_prefix_chunk(const QsaPagedKvCache& kv,uint8_t* stage,int start,cudaStream_t stream) {
    if (kv.kvarn_mode!=kvarn::KVarNMode::OFF) {
        copy_packed_mtp_chunk(kv,stage,start,true,true,stream);
    } else {
        if (start==0) HF_CUDA_CHECK(cudaMemsetAsync(stage,0,PrefixRingCache::MTP_CHUNK_BYTES,stream));
        prefix_pack_mtp_chunk_kernel<<<64,256,0,stream>>>(
            kv.k_int8,kv.v_int8,kv.k_scale,kv.v_scale,kv.idx_pool,stage,start);
    }
}

__global__ __launch_bounds__(256)
void prefix_pack_kvarn_chunk_kernel(
    const uint8_t* __restrict__ kvarn_tiles,
    const half* __restrict__ k_sink,
    const half* __restrict__ v_sink,
    const half* __restrict__ idx_pool,
    uint8_t* __restrict__ packed_dst,
    int kvarn_num_tiles,
    int kvarn_tile_bytes,
    int max_blocks,
    int tok_start
) {
    constexpr int TILES_CHUNK = PrefixRingCache::BLOCK_TOKENS / 128; // 16
    constexpr int B = PrefixRingCache::BLOCK_IDX_BLKS;               // 512
    const int l = blockIdx.y; // 0..9
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    // 1. KVarN tiles: 16 tiles * 2 KV heads * kvarn_tile_bytes per layer (<= 10.7 MiB total)
    const size_t layer_chunk_bytes = static_cast<size_t>(TILES_CHUNK) * 2ULL * kvarn_tile_bytes;
    const size_t tile_u4 = layer_chunk_bytes / 16;
    const size_t l_tile_stride = static_cast<size_t>(kvarn_num_tiles) * 2ULL * kvarn_tile_bytes;
    const int tile_start = tok_start >> 7;
    const uint4* src_t = reinterpret_cast<const uint4*>(
        kvarn_tiles + l * l_tile_stride + static_cast<size_t>(tile_start) * 2ULL * kvarn_tile_bytes);
    uint4* dst_t = reinterpret_cast<uint4*>(packed_dst + static_cast<size_t>(l) * layer_chunk_bytes);
    for (size_t i = tid; i < tile_u4; i += stride) {
        dst_t[i] = src_t[i];
    }

    // 2. Indexer pool at fixed 16 MiB offset: 512 * 128 halfs = 131,072 B per layer (1.25 MiB total)
    const size_t IDX_BASE = static_cast<size_t>(TILES_CHUNK) * 2 * kvarn_tile_bytes * 10;
    constexpr int IDX_U4 = (B * 128 * 2) / 16;
    const size_t l_idx_stride = static_cast<size_t>(max_blocks) * 128;
    const int blk_start = tok_start >> 2;
    const uint4* src_idx = reinterpret_cast<const uint4*>(idx_pool + l * l_idx_stride + static_cast<size_t>(blk_start) * 128);
    uint4* dst_idx = reinterpret_cast<uint4*>(packed_dst + IDX_BASE + static_cast<size_t>(l) * B * 128 * 2);
    for (int i = tid; i < IDX_U4; i += stride) {
        dst_idx[i] = src_idx[i];
    }

    // 3. Rotated FP16 sink tile 0 (only when tok_start == 0) at fixed 18 MiB offset (2.5 MiB total)
    if (tok_start == 0) {
        const size_t SINK_BASE = IDX_BASE + PrefixRingCache::KV_CHUNK_IDX_BYTES;
        constexpr size_t SINK_LAYER_BYTES = 128ULL * 2ULL * 256ULL * sizeof(half); // 131,072 B
        constexpr size_t SINK_U4 = SINK_LAYER_BYTES / 16;
        const uint4* src_ks = reinterpret_cast<const uint4*>(k_sink + l * (128ULL * 2ULL * 256ULL));
        const uint4* src_vs = reinterpret_cast<const uint4*>(v_sink + l * (128ULL * 2ULL * 256ULL));
        uint4* dst_ks = reinterpret_cast<uint4*>(packed_dst + SINK_BASE + static_cast<size_t>(l) * SINK_LAYER_BYTES);
        uint4* dst_vs = reinterpret_cast<uint4*>(packed_dst + SINK_BASE + 10ULL * SINK_LAYER_BYTES + static_cast<size_t>(l) * SINK_LAYER_BYTES);
        for (size_t i = tid; i < SINK_U4; i += stride) {
            dst_ks[i] = src_ks[i];
            dst_vs[i] = src_vs[i];
        }
    }
}

__global__ __launch_bounds__(256)
void prefix_unpack_kvarn_chunk_kernel(
    const uint8_t* __restrict__ packed_src,
    uint8_t* __restrict__ kvarn_tiles,
    half* __restrict__ k_sink,
    half* __restrict__ v_sink,
    half* __restrict__ idx_pool,
    int kvarn_num_tiles,
    int kvarn_tile_bytes,
    int max_blocks,
    int tok_start
) {
    constexpr int TILES_CHUNK = PrefixRingCache::BLOCK_TOKENS / 128; // 16
    constexpr int B = PrefixRingCache::BLOCK_IDX_BLKS;               // 512
    const int l = blockIdx.y; // 0..9
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    const size_t layer_chunk_bytes = static_cast<size_t>(TILES_CHUNK) * 2ULL * kvarn_tile_bytes;
    const size_t tile_u4 = layer_chunk_bytes / 16;
    const size_t l_tile_stride = static_cast<size_t>(kvarn_num_tiles) * 2ULL * kvarn_tile_bytes;
    const int tile_start = tok_start >> 7;
    const uint4* src_t = reinterpret_cast<const uint4*>(packed_src + static_cast<size_t>(l) * layer_chunk_bytes);
    uint4* dst_t = reinterpret_cast<uint4*>(
        kvarn_tiles + l * l_tile_stride + static_cast<size_t>(tile_start) * 2ULL * kvarn_tile_bytes);
    for (size_t i = tid; i < tile_u4; i += stride) {
        dst_t[i] = src_t[i];
    }

    const size_t IDX_BASE = static_cast<size_t>(TILES_CHUNK) * 2 * kvarn_tile_bytes * 10;
    constexpr int IDX_U4 = (B * 128 * 2) / 16;
    const size_t l_idx_stride = static_cast<size_t>(max_blocks) * 128;
    const int blk_start = tok_start >> 2;
    const uint4* src_idx = reinterpret_cast<const uint4*>(packed_src + IDX_BASE + static_cast<size_t>(l) * B * 128 * 2);
    uint4* dst_idx = reinterpret_cast<uint4*>(idx_pool + l * l_idx_stride + static_cast<size_t>(blk_start) * 128);
    for (int i = tid; i < IDX_U4; i += stride) {
        dst_idx[i] = src_idx[i];
    }

    if (tok_start == 0) {
        const size_t SINK_BASE = IDX_BASE + PrefixRingCache::KV_CHUNK_IDX_BYTES;
        constexpr size_t SINK_LAYER_BYTES = 128ULL * 2ULL * 256ULL * sizeof(half);
        constexpr size_t SINK_U4 = SINK_LAYER_BYTES / 16;
        const uint4* src_ks = reinterpret_cast<const uint4*>(packed_src + SINK_BASE + static_cast<size_t>(l) * SINK_LAYER_BYTES);
        const uint4* src_vs = reinterpret_cast<const uint4*>(packed_src + SINK_BASE + 10ULL * SINK_LAYER_BYTES + static_cast<size_t>(l) * SINK_LAYER_BYTES);
        uint4* dst_ks = reinterpret_cast<uint4*>(k_sink + l * (128ULL * 2ULL * 256ULL));
        uint4* dst_vs = reinterpret_cast<uint4*>(v_sink + l * (128ULL * 2ULL * 256ULL));
        for (size_t i = tid; i < SINK_U4; i += stride) {
            dst_ks[i] = src_ks[i];
            dst_vs[i] = src_vs[i];
        }
    }
}

__global__ __launch_bounds__(256)
void prefix_pack_kvarn_tail_kernel(
    const uint8_t* __restrict__ kvarn_tiles,
    const half* __restrict__ idx_pool,
    const half* __restrict__ k_tail,
    const half* __restrict__ v_tail,
    uint8_t* __restrict__ packed_dst,
    int kvarn_num_tiles,
    int kvarn_tile_bytes,
    int max_blocks,
    int tile_start,
    int idx_blk_start,
    size_t main_tiles_off,
    size_t main_tiles_layer_bytes,
    size_t main_idx_off,
    size_t main_idx_layer_bytes,
    size_t main_tail_off,
    size_t main_tail_k_bytes
) {
    const int l = blockIdx.y; // 0..9
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    if (main_tiles_layer_bytes > 0) {
        const size_t l_tile_stride = static_cast<size_t>(kvarn_num_tiles) * 2ULL * kvarn_tile_bytes;
        const uint4* src = reinterpret_cast<const uint4*>(
            kvarn_tiles + static_cast<size_t>(l) * l_tile_stride + static_cast<size_t>(tile_start) * 2ULL * kvarn_tile_bytes);
        uint4* dst = reinterpret_cast<uint4*>(
            packed_dst + main_tiles_off + static_cast<size_t>(l) * main_tiles_layer_bytes);
        const size_t u4 = main_tiles_layer_bytes / 16;
        for (size_t i = tid; i < u4; i += stride) dst[i] = src[i];
    }
    if (main_idx_layer_bytes > 0) {
        const size_t l_idx_stride = static_cast<size_t>(max_blocks) * 128;
        const uint4* src = reinterpret_cast<const uint4*>(
            idx_pool + static_cast<size_t>(l) * l_idx_stride + static_cast<size_t>(idx_blk_start) * 128);
        uint4* dst = reinterpret_cast<uint4*>(
            packed_dst + main_idx_off + static_cast<size_t>(l) * main_idx_layer_bytes);
        const size_t u4 = main_idx_layer_bytes / 16;
        for (size_t i = tid; i < u4; i += stride) dst[i] = src[i];
    }
    constexpr size_t TAIL_HALF_BYTES = 256ULL * 2ULL * 256ULL * sizeof(half); // one direction, one layer
    constexpr size_t TAIL_U4 = TAIL_HALF_BYTES / 16;
    const uint4* src_k = reinterpret_cast<const uint4*>(k_tail + static_cast<size_t>(l) * (256ULL * 2ULL * 256ULL));
    const uint4* src_v = reinterpret_cast<const uint4*>(v_tail + static_cast<size_t>(l) * (256ULL * 2ULL * 256ULL));
    uint4* dst_k = reinterpret_cast<uint4*>(packed_dst + main_tail_off + static_cast<size_t>(l) * TAIL_HALF_BYTES);
    uint4* dst_v = reinterpret_cast<uint4*>(packed_dst + main_tail_off + main_tail_k_bytes + static_cast<size_t>(l) * TAIL_HALF_BYTES);
    for (size_t i = tid; i < TAIL_U4; i += stride) {
        dst_k[i] = src_k[i];
        dst_v[i] = src_v[i];
    }
}

__global__ __launch_bounds__(256)
void prefix_unpack_kvarn_tail_kernel(
    const uint8_t* __restrict__ packed_src,
    uint8_t* __restrict__ kvarn_tiles,
    half* __restrict__ idx_pool,
    half* __restrict__ k_tail,
    half* __restrict__ v_tail,
    int kvarn_num_tiles,
    int kvarn_tile_bytes,
    int max_blocks,
    int tile_start,
    int idx_blk_start,
    size_t main_tiles_off,
    size_t main_tiles_layer_bytes,
    size_t main_idx_off,
    size_t main_idx_layer_bytes,
    size_t main_tail_off,
    size_t main_tail_k_bytes
) {
    const int l = blockIdx.y; // 0..9
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    if (main_tiles_layer_bytes > 0) {
        const size_t l_tile_stride = static_cast<size_t>(kvarn_num_tiles) * 2ULL * kvarn_tile_bytes;
        const uint4* src = reinterpret_cast<const uint4*>(
            packed_src + main_tiles_off + static_cast<size_t>(l) * main_tiles_layer_bytes);
        uint4* dst = reinterpret_cast<uint4*>(
            kvarn_tiles + static_cast<size_t>(l) * l_tile_stride + static_cast<size_t>(tile_start) * 2ULL * kvarn_tile_bytes);
        const size_t u4 = main_tiles_layer_bytes / 16;
        for (size_t i = tid; i < u4; i += stride) dst[i] = src[i];
    }
    if (main_idx_layer_bytes > 0) {
        const size_t l_idx_stride = static_cast<size_t>(max_blocks) * 128;
        const uint4* src = reinterpret_cast<const uint4*>(
            packed_src + main_idx_off + static_cast<size_t>(l) * main_idx_layer_bytes);
        uint4* dst = reinterpret_cast<uint4*>(
            idx_pool + static_cast<size_t>(l) * l_idx_stride + static_cast<size_t>(idx_blk_start) * 128);
        const size_t u4 = main_idx_layer_bytes / 16;
        for (size_t i = tid; i < u4; i += stride) dst[i] = src[i];
    }
    constexpr size_t TAIL_HALF_BYTES = 256ULL * 2ULL * 256ULL * sizeof(half);
    constexpr size_t TAIL_U4 = TAIL_HALF_BYTES / 16;
    const uint4* src_k = reinterpret_cast<const uint4*>(packed_src + main_tail_off + static_cast<size_t>(l) * TAIL_HALF_BYTES);
    const uint4* src_v = reinterpret_cast<const uint4*>(packed_src + main_tail_off + main_tail_k_bytes + static_cast<size_t>(l) * TAIL_HALF_BYTES);
    uint4* dst_k = reinterpret_cast<uint4*>(k_tail + static_cast<size_t>(l) * (256ULL * 2ULL * 256ULL));
    uint4* dst_v = reinterpret_cast<uint4*>(v_tail + static_cast<size_t>(l) * (256ULL * 2ULL * 256ULL));
    for (size_t i = tid; i < TAIL_U4; i += stride) {
        dst_k[i] = src_k[i];
        dst_v[i] = src_v[i];
    }
}

// The host prefix format stores FP16 indices; the hot tier may instead own INT8 indices.
__global__ void prefix_sync_cold_idx(half* pool, int8_t* quant, half* scales,
                                     int cold_blocks, int first, int count, bool to_pool) {
    const int cb = first + blockIdx.x;
    const int layer = blockIdx.y;
    const int d = threadIdx.x;
    if (blockIdx.x >= count || d >= 128) return;
    const size_t block = static_cast<size_t>(layer) * cold_blocks + cb;
    const size_t idx = block * 128 + d;
    if (to_pool) {
        pool[idx] = __float2half(static_cast<float>(quant[idx]) * __half2float(scales[block]));
        return;
    }
    __shared__ float values[128];
    const float v = __half2float(pool[idx]);
    values[d] = fabsf(v);
    __syncthreads();
    for (int step = 64; step > 0; step >>= 1) {
        if (d < step) values[d] = fmaxf(values[d], values[d + step]);
        __syncthreads();
    }
    const float scale = values[0] > 1e-8f ? values[0] / 127.0f : 1.0f;
    quant[idx] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(v / scale, -127.0f), 127.0f)));
    if (d == 0) scales[block] = __float2half(scale);
}

void sync_chunk_idx(const Tier2ColdKvPool* tier2, int max_blocks, int tok_start,
                    cudaStream_t stream, bool to_pool) {
    if (!tier2 || !tier2->enabled || !tier2->has_vram_idx_i8 ||
        !tier2->d_idx_pool || !tier2->d_idx_i8 || !tier2->d_idx_sc) return;
    const int first = std::max(0, (tok_start >> 2) - max_blocks);
    const int end = std::min(tier2->cold_max_tokens >> 2,
                             ((tok_start + PrefixRingCache::BLOCK_TOKENS) >> 2) - max_blocks);
    if (end > first)
        prefix_sync_cold_idx<<<dim3(end - first, 10), 128, 0, stream>>>(
            tier2->d_idx_pool, tier2->d_idx_i8, tier2->d_idx_sc,
            tier2->cold_max_tokens >> 2, first, end - first, to_pool);
}

} // namespace

void kv_chunk_pack(const QsaPagedKvCache& kv, int tok_start, uint8_t* d_dst, cudaStream_t stream, const Tier2ColdKvPool* tier2) {
    const int max_blocks = kv.num_pages * QsaPagedKvCache::BLOCKS_PAGE;
    if (kv.kvarn_mode != kvarn::KVarNMode::OFF) {
        prefix_pack_kvarn_chunk_kernel<<<dim3(64, 10), 256, 0, stream>>>(
            kv.kvarn_tiles, kv.k_kvarn_sink, kv.v_kvarn_sink, kv.idx_pool, d_dst,
            kv.kvarn_num_tiles, kv.kvarn_tile_bytes, max_blocks, tok_start);
        return;
    }
    sync_chunk_idx(tier2, max_blocks, tok_start, stream, true);
    prefix_pack_kv_chunk_kernel<<<dim3(64, 10), 256, 0, stream>>>(
        kv.k_int8, kv.v_int8, kv.k_scale, kv.v_scale, kv.idx_pool, d_dst,
        kv.max_tokens, max_blocks, tok_start,
        tier2 && tier2->enabled ? tier2->d_k_int8 : nullptr,
        tier2 && tier2->enabled ? tier2->d_v_int8 : nullptr,
        tier2 && tier2->enabled ? tier2->d_k_scale : nullptr,
        tier2 && tier2->enabled ? tier2->d_v_scale : nullptr,
        tier2 && tier2->enabled ? tier2->d_idx_pool : nullptr,
        tier2 && tier2->enabled ? tier2->cold_max_tokens : 0);
}

void kv_chunk_unpack(QsaPagedKvCache& kv, int tok_start, const uint8_t* d_src, cudaStream_t stream, const Tier2ColdKvPool* tier2) {
    const int max_blocks = kv.num_pages * QsaPagedKvCache::BLOCKS_PAGE;
    if (kv.kvarn_mode != kvarn::KVarNMode::OFF) {
        prefix_unpack_kvarn_chunk_kernel<<<dim3(64, 10), 256, 0, stream>>>(
            d_src, kv.kvarn_tiles, kv.k_kvarn_sink, kv.v_kvarn_sink, kv.idx_pool,
            kv.kvarn_num_tiles, kv.kvarn_tile_bytes, max_blocks, tok_start);
        return;
    }
    prefix_unpack_kv_chunk_kernel<<<dim3(64, 10), 256, 0, stream>>>(
        d_src, kv.k_int8, kv.v_int8, kv.k_scale, kv.v_scale, kv.idx_pool,
        kv.max_tokens, max_blocks, tok_start,
        tier2 && tier2->enabled ? tier2->d_k_int8 : nullptr,
        tier2 && tier2->enabled ? tier2->d_v_int8 : nullptr,
        tier2 && tier2->enabled ? tier2->d_k_scale : nullptr,
        tier2 && tier2->enabled ? tier2->d_v_scale : nullptr,
        tier2 && tier2->enabled ? tier2->d_idx_pool : nullptr,
        tier2 && tier2->enabled ? tier2->cold_max_tokens : 0);
    sync_chunk_idx(tier2, max_blocks, tok_start, stream, false);
}

Hash128 blake3_128_chain(const Hash128& parent, const int64_t* tokens, int count) {
    uint32_t cv[8];
    std::memcpy(cv, B3_IV, sizeof(cv));

    // Block 0: inject 16-byte parent hash + count + first 10 int32-low/high words
    uint32_t blk[16] = {};
    blk[0] = static_cast<uint32_t>(parent.hi);
    blk[1] = static_cast<uint32_t>(parent.hi >> 32);
    blk[2] = static_cast<uint32_t>(parent.lo);
    blk[3] = static_cast<uint32_t>(parent.lo >> 32);
    blk[4] = static_cast<uint32_t>(count);
    b3_compress(cv, blk, 0, 64, 1u); // CHUNK_START

    uint64_t ctr = 1;
    int idx = 0;
    while (idx < count) {
        std::memset(blk, 0, sizeof(blk));
        int take = std::min(8, count - idx); // 8 x int64 = 64 bytes
        std::memcpy(blk, tokens + idx, static_cast<size_t>(take) * sizeof(int64_t));
        uint32_t flags = (idx + take >= count) ? (2u | 8u) : 0u; // CHUNK_END | ROOT on last block
        b3_compress(cv, blk, ctr++, static_cast<uint32_t>(take * 8), flags);
        idx += take;
    }

    Hash128 out;
    out.hi = (static_cast<uint64_t>(cv[1]) << 32) | cv[0];
    out.lo = (static_cast<uint64_t>(cv[3]) << 32) | cv[2];
    return out;
}

Hash128 PrefixRingCache::chain_hash(const int64_t* tokens, int n_blocks) {
    Hash128 h{};
    for (int b = 0; b < n_blocks; ++b) {
        h = blake3_128_chain(h, tokens + static_cast<size_t>(b) * BLOCK_TOKENS, BLOCK_TOKENS);
    }
    return h;
}

void PrefixRingCache::pack_exact_mask_512(const uint8_t* bytes_512, uint64_t out_mask[8]) {
    if (!bytes_512) {
        for (int w = 0; w < 8; ++w) out_mask[w] = ~0ULL;
        return;
    }
    for (int w = 0; w < 8; ++w) {
        uint64_t word = 0;
        const uint8_t* p = bytes_512 + w * 64;
        for (int b = 0; b < 64; ++b) {
            if (p[b] != 0) word |= (1ULL << b);
        }
        out_mask[w] = word;
    }
}

void PrefixRingCache::unpack_exact_mask_512(const uint64_t in_mask[8], uint8_t* out_bytes_512) {
    for (int w = 0; w < 8; ++w) {
        uint64_t word = in_mask[w];
        uint8_t* p = out_bytes_512 + w * 64;
        for (int b = 0; b < 64; ++b) {
            p[b] = static_cast<uint8_t>((word >> b) & 1ULL);
        }
    }
}

bool PrefixRingCache::kv_slot_live(const ImprintEntry& e) const {
    return e.kv_slot >= 0 && e.kv_slot < num_kv_slots_ && kv_slot_gen_[e.kv_slot] == e.kv_gen;
}

bool PrefixRingCache::state_slot_live(const ImprintEntry& e) const {
    return e.state_slot >= 0 && e.state_slot < num_state_slots_ && state_slot_gen_[e.state_slot] == e.state_gen;
}

void PrefixRingCache::init(void* hugepage_base, size_t total_bytes, int kv_pct, int kvarn_tile_bytes, bool enable_mtp, bool exact_only) {
    exact_only_=exact_only;
    clear(/*clear_disk=*/false);
    tail_slots_.clear();
    tail_pool_ = nullptr;
    tail_slot_bytes_ = 0;
    kvarn_tile_bytes_ = kvarn_tile_bytes;
    mtp_enabled_ = enable_mtp;
    main_chunk_bytes_ = kvarn_tile_bytes > 0 ? 320ULL * kvarn_tile_bytes + KV_CHUNK_IDX_BYTES + KVARN_SINK_BYTES : MAIN_KV_CHUNK_BYTES;
    kv_slot_bytes_ = main_chunk_bytes_ + (enable_mtp ? MTP_CHUNK_BYTES : 0);
    if (!hugepage_base || total_bytes < kv_slot_bytes_ + STATE_TOTAL_BYTES) {
        enabled_ = false;
        return;
    }

    // Carve out up to 1/8 of existing pinned ring budget; keep full disk slots byte-compatible.
    // Default off until real forced-suffix parity and A/B performance are known.
    size_t usable = total_bytes;
    const char* tail_env = std::getenv("NEFON_PREFIX_TAIL_CACHE");
    if (!enable_mtp && kvarn_tile_bytes > 0 && tail_env && std::strcmp(tail_env, "1") == 0) {
        tail_slot_bytes_ = align_tail256(TAIL_STATE_BYTES) +
            make_kvarn_tail_layout(kvarn_tile_bytes, BLOCK_TOKENS / 128 - 1, BLOCK_IDX_BLKS - 1).packed_end;
        const size_t slots = std::min<size_t>(12, (total_bytes / 8) / tail_slot_bytes_);
        if (slots) {
            usable = (total_bytes - slots * tail_slot_bytes_) & ~size_t(255);
            tail_pool_ = static_cast<uint8_t*>(hugepage_base) + usable;
            tail_slots_.resize(slots);
        }
    }

    // Default kv_pct == 67 preserves the exact 2/3 KV : 1/3 state split.
    // Higher kv_pct (e.g. 85) dedicates more pinned DRAM to KV chunks for 200K+ multi-user workloads.
    const size_t kv_budget = (kv_pct == 67)
        ? ((usable * 2) / 3)
        : ((usable * static_cast<size_t>(std::clamp(kv_pct, 50, 92))) / 100);
    const size_t state_budget = usable - kv_budget;

    num_kv_slots_    = static_cast<int>(kv_budget / kv_slot_bytes_);
    num_state_slots_ = static_cast<int>(state_budget / STATE_TOTAL_BYTES);
    kv_pool_base_    = static_cast<uint8_t*>(hugepage_base);
    state_pool_base_ = kv_pool_base_ + static_cast<size_t>(num_kv_slots_) * kv_slot_bytes_;

    kv_slot_gen_.assign(num_kv_slots_, 0);
    kv_slot_owner_.assign(num_kv_slots_, Hash128{});
    kv_slot_epoch_.assign(num_kv_slots_, 0);
    kv_slot_hits_.assign(num_kv_slots_, 0);
    kv_slot_pinned_.assign(num_kv_slots_, 0);
    kv_slot_has_exact_mask_.assign(num_kv_slots_, 0);
    kv_slot_has_mtp_.assign(num_kv_slots_, 0);
    kv_slot_exact_mask_.assign(static_cast<size_t>(num_kv_slots_) * 8, ~0ULL);

    state_slot_gen_.assign(num_state_slots_, 0);
    state_slot_owner_.assign(num_state_slots_, Hash128{});
    state_slot_epoch_.assign(num_state_slots_, 0);
    state_slot_hits_.assign(num_state_slots_, 0);
    state_slot_pinned_.assign(num_state_slots_, 0);

    gen_counter_ = 1;
    access_epoch_ = 1;
    enabled_ = (num_kv_slots_ > 0 && num_state_slots_ > 0);

    std::fprintf(stderr,
                 "[PrefixRing] Initialized %.2f GiB HugePage ring (kv_pct=%d%%): %d KV chunks (%.2fM tok) + %d recurrent imprints\n",
                 double(total_bytes) / double(1ULL << 30), kv_pct,
                 num_kv_slots_, double(num_kv_slots_ * BLOCK_TOKENS) / 1e6, num_state_slots_);
}

bool PrefixRingCache::init_disk_spill(const std::string& spill_dir, size_t max_bytes, uint32_t kv_layout_tag) {
    if (!enabled_ || spill_dir.empty()) return false;
    if (exact_only_) throw std::invalid_argument("W5 exact-only prefix ring cannot spill");
    return spill_.init(spill_dir, max_bytes, kv_slot_bytes_, STATE_TOTAL_BYTES, kv_layout_tag);
}

void PrefixRingCache::spill_all_live_to_disk() {
    if (!enabled_ || !spill_.enabled()) return;
    int queued = 0;
    for (int i = 0; i < num_kv_slots_; ++i) {
        if (kv_slot_gen_[i] == 0) continue;
        if (kv_slot_hits_[i] == 0 && !kv_slot_pinned_[i]) continue;
        const Hash128 owner = kv_slot_owner_[i];
        if (spill_.has_kv(owner)) continue;
        spill_kv_slot_if_protected(i);
        if (++queued >= 4) {
            spill_.flush();
            queued = 0;
        }
    }
    for (int i = 0; i < num_state_slots_; ++i) {
        if (state_slot_gen_[i] == 0) continue;
        const Hash128 owner = state_slot_owner_[i];
        auto it = entries_.find(owner);
        if (it == entries_.end()) continue;
        const ImprintEntry& se = it->second;
        if (state_slot_hits_[i] == 0 && !state_slot_pinned_[i] && se.prefix_len < 4 * BLOCK_TOKENS) continue;
        // Also persist live ancestor KV chunks of this state leaf (even if hits == 0),
        // so a single-turn cold session survives graceful restart with an intact chain.
        Hash128 cur = owner;
        const int max_hops = std::max(1, se.prefix_len / BLOCK_TOKENS);
        for (int hop = 0; hop < max_hops && !cur.is_zero(); ++hop) {
            auto cit = entries_.find(cur);
            if (cit == entries_.end()) break;
            const ImprintEntry& ce = cit->second;
            if (kv_slot_live(ce) && !spill_.has_kv(cur)) {
                PrefixDiskSpill::KvDiskMeta km{};
                km.parent_hash = ce.parent_hash;
                km.prefix_tokens = ce.prefix_len;
                km.has_exact_mask = (kv_slot_has_exact_mask_[ce.kv_slot] != 0);
                km.has_mtp_kv = kv_slot_has_mtp_[ce.kv_slot] != 0;
                std::memcpy(km.exact_mask, &kv_slot_exact_mask_[static_cast<size_t>(ce.kv_slot) * 8], sizeof(km.exact_mask));
                const uint8_t* payload = kv_pool_base_ + static_cast<size_t>(ce.kv_slot) * kv_slot_bytes_;
                spill_.enqueue_kv(cur, km, payload, kv_slot_bytes_);
                if (++queued >= 4) {
                    spill_.flush();
                    queued = 0;
                }
            }
            cur = ce.parent_hash;
        }
        if (!spill_.has_state(owner)) {
            spill_state_slot_if_protected(i);
            if (++queued >= 4) {
                spill_.flush();
                queued = 0;
            }
        }
    }
    spill_.flush();
}

void PrefixRingCache::flush_disk_spill() {
    spill_.flush();
}

bool PrefixRingCache::resident_skip_enabled() const {
    static const bool enabled = [] {
        const char* e = std::getenv("NEFON_PREFIX_VRAM_SKIP");
        return e && std::strcmp(e, "1") == 0;
    }();
    return vram_skip_override_ >= 0 ? vram_skip_override_ != 0 : enabled;
}

bool PrefixRingCache::track_resident(const QsaPagedKvCache& kv) const {
    return (!tier2_kv_ || !tier2_kv_->enabled) && kv.idx_pool != nullptr &&
           (resident_skip_enabled() || !tail_slots_.empty());
}

bool PrefixRingCache::resident_owner_matches(const QsaPagedKvCache& kv) const {
    const void* k = (kv.kvarn_mode == kvarn::KVarNMode::OFF)
        ? static_cast<const void*>(kv.k_int8) : static_cast<const void*>(kv.kvarn_tiles);
    return k && resident_k_ptr_ == k && resident_idx_ptr_ == kv.idx_pool;
}

void PrefixRingCache::bind_resident_owner(const QsaPagedKvCache& kv) const {
    if (resident_owner_matches(kv)) return;
    resident_chunks_.clear();
    resident_preserved_ = 0;
    resident_k_ptr_ = (kv.kvarn_mode == kvarn::KVarNMode::OFF)
        ? static_cast<const void*>(kv.k_int8) : static_cast<const void*>(kv.kvarn_tiles);
    resident_idx_ptr_ = kv.idx_pool;
}

void PrefixRingCache::invalidate_vram_tracking(int keep_tokens) {
    const size_t keep = static_cast<size_t>(std::max(0, keep_tokens) / BLOCK_TOKENS);
    if (keep < resident_chunks_.size()) resident_chunks_.resize(keep);
    resident_preserved_ = 0;
    if (!keep) {
        resident_k_ptr_ = nullptr;
        resident_idx_ptr_ = nullptr;
    }
}

void PrefixRingCache::preserve_vram_for_restore(int valid_tokens) {
    invalidate_vram_tracking(valid_tokens);
    resident_preserved_ = static_cast<int>(resident_chunks_.size()) * BLOCK_TOKENS;
}

void PrefixRingCache::note_resident_capture(const ImprintEntry& e, const QsaPagedKvCache& kv) const {
    if (!track_resident(kv) || e.comp_start || e.comp_end || kv_slot_has_exact_mask_[e.kv_slot]) return;
    bind_resident_owner(kv);
    const auto index = static_cast<size_t>(e.prefix_len / BLOCK_TOKENS - 1);
    resident_preserved_ = 0;
    if (index > resident_chunks_.size()) return; // do not infer missing ancestors from a leaf
    if (index && resident_chunks_[index - 1].hash != e.parent_hash) {
        resident_chunks_.clear();
        return;
    }
    resident_chunks_.resize(index);
    resident_chunks_.push_back({e.hash, e.kv_gen});
}

void PrefixRingCache::clear(bool clear_disk) {
    invalidate_vram_tracking();
    restored_tail_kv_ = nullptr;
    std::fill(tail_slots_.begin(), tail_slots_.end(), TailSlot{});
    tail_hits_.store(0, std::memory_order_relaxed);
    tail_captures_.store(0, std::memory_order_relaxed);
    tail_restore_us_.store(0, std::memory_order_relaxed);
    restore_us_.store(0, std::memory_order_relaxed);
    restore_skipped_.store(0, std::memory_order_relaxed);
    restore_copied_.store(0, std::memory_order_relaxed);
    entries_.clear();
    std::fill(kv_slot_gen_.begin(), kv_slot_gen_.end(), 0);
    std::fill(kv_slot_owner_.begin(), kv_slot_owner_.end(), Hash128{});
    std::fill(kv_slot_epoch_.begin(), kv_slot_epoch_.end(), 0);
    std::fill(kv_slot_hits_.begin(), kv_slot_hits_.end(), 0);
    std::fill(kv_slot_pinned_.begin(), kv_slot_pinned_.end(), 0);
    std::fill(kv_slot_has_exact_mask_.begin(), kv_slot_has_exact_mask_.end(), 0);
    std::fill(kv_slot_has_mtp_.begin(), kv_slot_has_mtp_.end(), 0);
    std::fill(kv_slot_exact_mask_.begin(), kv_slot_exact_mask_.end(), ~0ULL);

    std::fill(state_slot_gen_.begin(), state_slot_gen_.end(), 0);
    std::fill(state_slot_owner_.begin(), state_slot_owner_.end(), Hash128{});
    std::fill(state_slot_epoch_.begin(), state_slot_epoch_.end(), 0);
    std::fill(state_slot_hits_.begin(), state_slot_hits_.end(), 0);
    std::fill(state_slot_pinned_.begin(), state_slot_pinned_.end(), 0);

    gen_counter_ = 1;
    access_epoch_ = 1;
    if (clear_disk) spill_.clear();
}

int PrefixRingCache::live_kv_slots() const {
    int n = 0;
    for (uint64_t g : kv_slot_gen_) if (g != 0) ++n;
    return n;
}

int PrefixRingCache::live_state_slots() const {
    int n = 0;
    for (uint64_t g : state_slot_gen_) if (g != 0) ++n;
    return n;
}

int PrefixRingCache::pinned_kv_slots() const {
    int n = 0;
    for (int i = 0; i < num_kv_slots_; ++i) if (kv_slot_gen_[i] != 0 && kv_slot_pinned_[i]) ++n;
    return n;
}

int PrefixRingCache::pinned_state_slots() const {
    int n = 0;
    for (int i = 0; i < num_state_slots_; ++i) if (state_slot_gen_[i] != 0 && state_slot_pinned_[i]) ++n;
    return n;
}

void PrefixRingCache::pin_boundary(const Hash128& boundary_hash) {
    if (!enabled_) return;
    auto it = entries_.find(boundary_hash);
    if (it == entries_.end()) return;
    const ImprintEntry& e = it->second;
    const int max_pin_kv = std::max(1, num_kv_slots_ / 5);       // <= 20% of KV pool
    const int max_pin_st = std::max(1, num_state_slots_ / 4);    // <= 25% of state pool
    if (kv_slot_live(e) && !kv_slot_pinned_[e.kv_slot] && pinned_kv_slots() < max_pin_kv) {
        kv_slot_pinned_[e.kv_slot] = 1;
    }
    if (state_slot_live(e) && !state_slot_pinned_[e.state_slot] && pinned_state_slots() < max_pin_st) {
        state_slot_pinned_[e.state_slot] = 1;
    }
}

void PrefixRingCache::spill_kv_slot_if_protected(int slot) const {
    if (!spill_.enabled() || slot < 0 || slot >= num_kv_slots_ || kv_slot_gen_[slot] == 0) return;
    // Spill protected (re-used) or pinned chunks to L3 NVMe; drop one-shot probation scans
    if (kv_slot_hits_[slot] == 0 && !kv_slot_pinned_[slot]) return;
    const Hash128 owner = kv_slot_owner_[slot];
    auto it = entries_.find(owner);
    if (it == entries_.end()) return;
    const ImprintEntry& e = it->second;
    PrefixDiskSpill::KvDiskMeta meta{};
    meta.parent_hash = e.parent_hash;
    meta.prefix_tokens = e.prefix_len;
    meta.has_exact_mask = (kv_slot_has_exact_mask_[slot] != 0);
    meta.has_mtp_kv = kv_slot_has_mtp_[slot] != 0;
    std::memcpy(meta.exact_mask, &kv_slot_exact_mask_[static_cast<size_t>(slot) * 8], sizeof(meta.exact_mask));
    const uint8_t* payload = kv_pool_base_ + static_cast<size_t>(slot) * kv_slot_bytes_;
    spill_.enqueue_kv(owner, meta, payload, kv_slot_bytes_);
}

void PrefixRingCache::spill_state_slot_if_protected(int slot) const {
    if (!spill_.enabled() || slot < 0 || slot >= num_state_slots_ || state_slot_gen_[slot] == 0) return;
    // Always spill protected/pinned states, and also spill deep multi-turn leaves (>= 8K) so cold users survive eviction
    const Hash128 owner = state_slot_owner_[slot];
    auto it = entries_.find(owner);
    if (it == entries_.end()) return;
    const ImprintEntry& e = it->second;
    if (state_slot_hits_[slot] == 0 && !state_slot_pinned_[slot] && e.prefix_len < 4 * BLOCK_TOKENS) return;
    PrefixDiskSpill::StateDiskMeta meta{};
    meta.parent_hash = e.parent_hash;
    meta.prefix_tokens = e.prefix_len;
    meta.comp_start = e.comp_start;
    meta.comp_end = e.comp_end;
    meta.n_tiles = std::min(e.n_tiles, PrefixDiskSpill::MAX_HDR_TILES);
    std::memcpy(meta.tiles, e.tiles, static_cast<size_t>(meta.n_tiles) * sizeof(int));
    meta.ple_last_ids[0] = e.ple_last_ids[0];
    meta.ple_last_ids[1] = e.ple_last_ids[1];
    meta.kv_has_exact_mask = e.kv_has_exact_mask;
    meta.has_mtp_kv = e.has_mtp_kv;
    const uint8_t* payload = state_pool_base_ + static_cast<size_t>(slot) * STATE_TOTAL_BYTES;
    spill_.enqueue_state(owner, meta, payload, STATE_TOTAL_BYTES);
}

int PrefixRingCache::alloc_kv_slot_locked(const Hash128* skip_hashes, size_t skip_count) const {
    // 1. First free slot
    for (int i = 0; i < num_kv_slots_; ++i) {
        if (kv_slot_gen_[i] == 0) return i;
    }

    auto is_skipped = [&](int i) -> bool {
        if (!skip_hashes || skip_count == 0) return false;
        const Hash128& o = kv_slot_owner_[i];
        for (size_t k = 0; k < skip_count; ++k) {
            if (skip_hashes[k] == o) return true;
        }
        return false;
    };

    // 2. Scan-resistant 2Q LRU: never self-evict chunks captured during the current request
    //    (epoch >= capture_guard_epoch_). If >20% of pool is un-reused probation from PRIOR
    //    requests (hits == 0), evict oldest prior probation first; otherwise evict oldest
    //    unpinned slot (spilling protected entries to L3 NVMe).
    const uint64_t guard_ep = capture_guard_epoch_;
    int prob_count = 0;
    int best_prob = -1;
    uint64_t best_prob_ep = UINT64_MAX;
    int best_unpinned = -1;
    uint64_t best_unpinned_ep = UINT64_MAX;
    int best_any = -1;
    uint64_t best_any_ep = UINT64_MAX;

    for (int i = 0; i < num_kv_slots_; ++i) {
        if (is_skipped(i)) continue;
        const uint64_t ep = kv_slot_epoch_[i];
        if (ep < best_any_ep) {
            best_any_ep = ep;
            best_any = i;
        }
        const bool in_current_capture = (guard_ep != 0 && ep >= guard_ep);
        if (!kv_slot_pinned_[i] && !in_current_capture) {
            if (ep < best_unpinned_ep) {
                best_unpinned_ep = ep;
                best_unpinned = i;
            }
            if (kv_slot_hits_[i] == 0) {
                ++prob_count;
                if (ep < best_prob_ep) {
                    best_prob_ep = ep;
                    best_prob = i;
                }
            }
        }
    }

    const int prob_threshold = std::max(1, num_kv_slots_ / 5);
    int victim = -1;
    if (best_prob >= 0 && prob_count > prob_threshold) {
        victim = best_prob;
    } else if (best_unpinned >= 0) {
        victim = best_unpinned;
    } else {
        victim = best_any;
    }
    if (victim < 0) return -1;

    spill_kv_slot_if_protected(victim);
    return victim;
}

int PrefixRingCache::alloc_state_slot_locked(const Hash128& preferred_parent, bool supersede_parent) const {
    // Leaf supersede: when growing a single branch, reuse the parent's unpinned intermediate
    // state slot (keeping its KV chunk alive as a KV-only link) unless parent is a 32K anchor.
    if (supersede_parent && !preferred_parent.is_zero()) {
        auto pit = entries_.find(preferred_parent);
        if (pit != entries_.end()) {
            const ImprintEntry& pe = pit->second;
            constexpr int SPARSE_ANCHOR_TOKENS = 16 * BLOCK_TOKENS; // 32,768
            if (state_slot_live(pe) &&
                !state_slot_pinned_[pe.state_slot] &&
                pe.prefix_len > 0 &&
                (pe.prefix_len % SPARSE_ANCHOR_TOKENS) != 0) {
                return pe.state_slot;
            }
        }
    }

    // 1. First free slot
    for (int i = 0; i < num_state_slots_; ++i) {
        if (state_slot_gen_[i] == 0) return i;
    }

    // 2. 2Q LRU over unpinned state slots (skip slots from the active capture session)
    const uint64_t guard_ep = capture_guard_epoch_;
    int prob_count = 0;
    int best_prob = -1;
    uint64_t best_prob_ep = UINT64_MAX;
    int best_unpinned = -1;
    uint64_t best_unpinned_ep = UINT64_MAX;
    int best_any = 0;
    uint64_t best_any_ep = UINT64_MAX;

    for (int i = 0; i < num_state_slots_; ++i) {
        const uint64_t ep = state_slot_epoch_[i];
        if (ep < best_any_ep) {
            best_any_ep = ep;
            best_any = i;
        }
        const bool in_current_capture = (guard_ep != 0 && ep >= guard_ep);
        if (!state_slot_pinned_[i] && !in_current_capture) {
            if (ep < best_unpinned_ep) {
                best_unpinned_ep = ep;
                best_unpinned = i;
            }
            if (state_slot_hits_[i] == 0) {
                ++prob_count;
                if (ep < best_prob_ep) {
                    best_prob_ep = ep;
                    best_prob = i;
                }
            }
        }
    }

    const int prob_threshold = std::max(1, num_state_slots_ / 5);
    int victim = -1;
    if (best_prob >= 0 && prob_count > prob_threshold) {
        victim = best_prob;
    } else if (best_unpinned >= 0) {
        victim = best_unpinned;
    } else {
        victim = best_any;
    }

    spill_state_slot_if_protected(victim);
    return victim;
}

int PrefixRingCache::lookup_longest_prefix(
    const int64_t* tokens,
    int total_len,
    Hash128& out_hash,
    const std::vector<Hash128>* block_extra_hash
) const {
    if (!enabled_ || total_len <= BLOCK_TOKENS) return 0;

    Hash128 h{};
    int best_len = 0;
    Hash128 best_hash{};
    std::vector<int> touched_kv_slots;
    int best_touched_count = 0;
    int best_state_slot = -1;

    // Leave at least 1 token un-restored so forward_tokens computes exact final logits!
    const int max_prefix = ((total_len - 1) / BLOCK_TOKENS) * BLOCK_TOKENS;
    touched_kv_slots.reserve(static_cast<size_t>(max_prefix / BLOCK_TOKENS));

    for (int off = 0; off < max_prefix; off += BLOCK_TOKENS) {
        h = blake3_128_chain(h, tokens + off, BLOCK_TOKENS);
        const size_t blk_idx = static_cast<size_t>(off / BLOCK_TOKENS);
        if (block_extra_hash != nullptr && blk_idx < block_extra_hash->size() &&
            !(*block_extra_hash)[blk_idx].is_zero()) {
            const int64_t extra[2] = {
                static_cast<int64_t>((*block_extra_hash)[blk_idx].hi),
                static_cast<int64_t>((*block_extra_hash)[blk_idx].lo)
            };
            h = blake3_128_chain(h, extra, 2);
        }
        const int cur_prefix = off + BLOCK_TOKENS;

        bool kv_ok = false;
        bool st_ok = false;
        int cur_kv_slot = -1;
        int cur_st_slot = -1;

        auto it = entries_.find(h);
        if (it != entries_.end()) {
            const auto& e = it->second;
            if (kv_slot_live(e)) {
                kv_ok = true;
                cur_kv_slot = e.kv_slot;
            }
            if (state_slot_live(e)) {
                st_ok = true;
                cur_st_slot = e.state_slot;
            }
        }

        if (!kv_ok && spill_.enabled() && spill_.has_kv(h)) {
            kv_ok = true;
        }
        if (!kv_ok) break; // chain broken in both L2 and L3

        touched_kv_slots.push_back(cur_kv_slot);

        if (!st_ok && spill_.enabled() && spill_.has_state(h)) {
            st_ok = true;
        }
        if (st_ok) {
            best_len = cur_prefix;
            best_hash = h;
            best_touched_count = static_cast<int>(touched_kv_slots.size());
            best_state_slot = cur_st_slot;
        }
    }

    if (best_len > 0) {
        out_hash = best_hash;
        for (int i = 0; i < best_touched_count; ++i) {
            const int ks = touched_kv_slots[static_cast<size_t>(i)];
            if (ks >= 0) {
                kv_slot_epoch_[ks] = ++access_epoch_;
                if (kv_slot_hits_[ks] < UINT32_MAX) ++kv_slot_hits_[ks];
            }
        }
        if (best_state_slot >= 0) {
            state_slot_epoch_[best_state_slot] = ++access_epoch_;
            if (state_slot_hits_[best_state_slot] < UINT32_MAX) ++state_slot_hits_[best_state_slot];
        }
    }
    return best_len;
}

int PrefixRingCache::restore_prefix(
    const Hash128& target_hash,
    DualSlotRecurrentState& state,
    QsaPagedKvCache& kv,
    void* gpu_scratch,
    cudaStream_t stream_dma,
    cudaStream_t stream_compute,
    LeafInfo* out_info,
    std::vector<uint8_t>* out_exact_blk_mask
) const {
    if (!enabled_ || (exact_only_ && spill_.enabled())) return 0;
    restore_us_.store(0, std::memory_order_relaxed);
    restore_skipped_.store(0, std::memory_order_relaxed);
    restore_copied_.store(0, std::memory_order_relaxed);
    const auto restore_start = std::chrono::steady_clock::now();
    restored_tail_kv_ = nullptr;
    const int valid_resident_len = kv.seq_len > 0 ? kv.seq_len : resident_preserved_;
    resident_preserved_ = 0; // one-shot logical-reset allowance

    // 1. Resolve leaf state (L2 live, or promote from L3 disk spill)
    int leaf_state_slot = -1;
    ImprintEntry leaf_meta{};
    {
        auto it = entries_.find(target_hash);
        if (it != entries_.end() && state_slot_live(it->second)) {
            leaf_meta = it->second;
            if (exact_only_ && !w5_trim::exact_entry(leaf_meta.comp_start,leaf_meta.comp_end,leaf_meta.kv_has_exact_mask)) {
                return 0;
            }
            leaf_state_slot = leaf_meta.state_slot;
            state_slot_epoch_[leaf_state_slot] = ++access_epoch_;
            if (state_slot_hits_[leaf_state_slot] < UINT32_MAX) ++state_slot_hits_[leaf_state_slot];
        } else if (spill_.enabled() && spill_.has_state(target_hash)) {
            PrefixDiskSpill::StateDiskMeta sm{};
            const int st_slot = alloc_state_slot_locked(Hash128{}, /*supersede_parent=*/false);
            if (st_slot < 0) return 0;
            state_slot_gen_[st_slot] = 0; // invalidate victim before overwriting its buffer
            uint8_t* h_st = state_pool_base_ + static_cast<size_t>(st_slot) * STATE_TOTAL_BYTES;
            if (!spill_.read_state(target_hash, h_st, STATE_TOTAL_BYTES, &sm)) return 0;
            const uint64_t st_gen = ++gen_counter_;
            state_slot_gen_[st_slot] = st_gen;
            state_slot_owner_[st_slot] = target_hash;
            state_slot_epoch_[st_slot] = ++access_epoch_;
            state_slot_hits_[st_slot] = 1;
            state_slot_pinned_[st_slot] = 0;

            ImprintEntry& e = entries_[target_hash];
            e.hash = target_hash;
            e.parent_hash = sm.parent_hash;
            e.prefix_len = sm.prefix_tokens;
            e.state_slot = st_slot;
            e.state_gen = st_gen;
            e.comp_start = sm.comp_start;
            e.comp_end = sm.comp_end;
            e.n_tiles = std::min(sm.n_tiles, MAX_LEAF_TILES);
            std::memcpy(e.tiles, sm.tiles, static_cast<size_t>(e.n_tiles) * sizeof(int));
            e.ple_last_ids[0] = sm.ple_last_ids[0];
            e.ple_last_ids[1] = sm.ple_last_ids[1];
            e.kv_has_exact_mask = sm.kv_has_exact_mask;
            e.has_mtp_kv = sm.has_mtp_kv;
            leaf_meta = e;
            leaf_state_slot = st_slot;
        } else {
            return 0;
        }
    }

    const int total_cap = kv.max_tokens + ((tier2_kv_ && tier2_kv_->enabled) ? tier2_kv_->cold_max_tokens : 0);
    if (leaf_meta.prefix_len <= 0 || (leaf_meta.prefix_len % BLOCK_TOKENS) != 0 || leaf_meta.prefix_len > total_cap) {
        return 0;
    }

    // 2. Walk ancestor chain from leaf back to block 0 (checking both L2 and L3 metadata first)
    const int num_chunks = leaf_meta.prefix_len / BLOCK_TOKENS;
    std::vector<Hash128> chain_hashes(static_cast<size_t>(num_chunks));
    std::vector<int> kv_slots(static_cast<size_t>(num_chunks), -1);
    Hash128 cur = target_hash;
    for (int c = num_chunks - 1; c >= 0; --c) {
        chain_hashes[static_cast<size_t>(c)] = cur;
        auto cit = entries_.find(cur);
        if (cit != entries_.end() && kv_slot_live(cit->second)) {
            if (exact_only_ && !w5_trim::exact_entry(cit->second.comp_start,cit->second.comp_end,
                    cit->second.kv_has_exact_mask || kv_slot_has_exact_mask_[cit->second.kv_slot]))
                return 0; // synthetic match is a miss before any DMA or promotion
            kv_slots[static_cast<size_t>(c)] = cit->second.kv_slot;
            kv_slot_epoch_[cit->second.kv_slot] = ++access_epoch_;
            if (kv_slot_hits_[cit->second.kv_slot] < UINT32_MAX) ++kv_slot_hits_[cit->second.kv_slot];
            cur = cit->second.parent_hash;
        } else if (spill_.enabled()) {
            PrefixDiskSpill::KvDiskMeta km{};
            if (!spill_.has_kv(cur, &km)) return 0;
            cur = km.parent_hash;
        } else {
            return 0;
        }
    }

    // 3. Promote any L3-only chunks into L2 pinned slots (protecting the active chain from self-eviction)
    for (int c = 0; c < num_chunks; ++c) {
        if (kv_slots[static_cast<size_t>(c)] >= 0) continue;
        const Hash128 ch = chain_hashes[static_cast<size_t>(c)];
        const int ks = alloc_kv_slot_locked(chain_hashes.data(), chain_hashes.size());
        if (ks < 0) return 0;
        kv_slot_gen_[ks] = 0; // invalidate victim before overwriting its buffer
        uint8_t* h_kv = kv_pool_base_ + static_cast<size_t>(ks) * kv_slot_bytes_;
        PrefixDiskSpill::KvDiskMeta km{};
        if (!spill_.read_kv(ch, h_kv, kv_slot_bytes_, &km)) return 0;
        const uint64_t kg = ++gen_counter_;
        kv_slot_gen_[ks] = kg;
        kv_slot_owner_[ks] = ch;
        kv_slot_epoch_[ks] = ++access_epoch_;
        kv_slot_hits_[ks] = 1;
        kv_slot_pinned_[ks] = 0;
        kv_slot_has_exact_mask_[ks] = km.has_exact_mask ? 1 : 0;
        kv_slot_has_mtp_[ks] = km.has_mtp_kv ? 1 : 0;
        std::memcpy(&kv_slot_exact_mask_[static_cast<size_t>(ks) * 8], km.exact_mask, 8 * sizeof(uint64_t));

        ImprintEntry& ce = entries_[ch];
        ce.hash = ch;
        ce.parent_hash = km.parent_hash;
        ce.prefix_len = km.prefix_tokens;
        ce.kv_slot = ks;
        ce.kv_gen = kg;
        kv_slots[static_cast<size_t>(c)] = ks;
    }

    // 4. The recurrent imprint and shifted MTP data are ALWAYS restored.
    // Token equality and physical main KV residency do not certify MTP or recurrence.
    static const bool default_async_dma = [] {
        const char* e = std::getenv("NEFON_PREFIX_ASYNC_DMA");
        return !e || std::strcmp(e, "0") != 0;
    }();
    const bool use_async_dma = async_dma_override_ >= 0 ? async_dma_override_ != 0 : default_async_dma;
    const bool can_track = track_resident(kv) && !leaf_meta.comp_start && !leaf_meta.comp_end;
    int skip_main = 0;
    if (can_track && resident_skip_enabled() && resident_owner_matches(kv)) {
        const int max_skip = std::min({num_chunks, valid_resident_len / BLOCK_TOKENS,
                                      static_cast<int>(resident_chunks_.size())});
        for (; skip_main < max_skip; ++skip_main) {
            const int slot = kv_slots[static_cast<size_t>(skip_main)];
            const auto& r = resident_chunks_[static_cast<size_t>(skip_main)];
            if (r.hash != chain_hashes[static_cast<size_t>(skip_main)] ||
                r.generation != kv_slot_gen_[slot] || kv_slot_has_exact_mask_[slot]) break;
        }
    }
    resident_chunks_.clear(); // a partial failed restore must not certify the old suffix
    const cudaStream_t state_stream = use_async_dma ? stream_dma : stream_compute;
    bool restore_mtp = (mtp_enabled_ && mtp_kv_ != nullptr && mtp_kv_->max_tokens > 0 && d_prev_streams_ != nullptr &&
                        leaf_meta.has_mtp_kv && leaf_meta.prefix_len <= mtp_kv_->token_limit());
    if (restore_mtp) {
        const auto layout=mtp_prefix_layout(*mtp_kv_);
        for (int c = 0; c < num_chunks; ++c) {
            if (kv_slot_has_mtp_[kv_slots[static_cast<size_t>(c)]]!=layout) {
                restore_mtp = false;
                break;
            }
        }
    }
    const uint8_t* st_src = state_pool_base_ + static_cast<size_t>(leaf_state_slot) * STATE_TOTAL_BYTES;
    const size_t off_gdn_conv     = STATE_GDN_BYTES;
    const size_t off_ple_conv     = off_gdn_conv + STATE_GDN_CONV_BYTES;
    const size_t off_idx_raw      = off_ple_conv + STATE_PLE_CONV_BYTES;
    const size_t off_mtp_idx_raw  = off_idx_raw  + STATE_IDX_RAW_BYTES;
    const size_t off_prev_streams = off_mtp_idx_raw + STATE_MTP_IDX_RAW_BYTES;

    HF_CUDA_CHECK(cudaMemcpyAsync(state.gdn_state[state.committed], st_src, STATE_GDN_BYTES, cudaMemcpyHostToDevice, state_stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(state.gdn_conv[state.committed],  st_src + off_gdn_conv, STATE_GDN_CONV_BYTES, cudaMemcpyHostToDevice, state_stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(state.ple_conv[state.committed],  st_src + off_ple_conv, STATE_PLE_CONV_BYTES, cudaMemcpyHostToDevice, state_stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(kv.idx_raw,                       st_src + off_idx_raw,  STATE_IDX_RAW_BYTES,  cudaMemcpyHostToDevice, state_stream));
    if (restore_mtp) {
        HF_CUDA_CHECK(cudaMemcpyAsync(mtp_kv_->idx_raw, st_src + off_mtp_idx_raw,  STATE_MTP_IDX_RAW_BYTES,  cudaMemcpyHostToDevice, state_stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_prev_streams_,  st_src + off_prev_streams, STATE_PREV_STREAMS_BYTES, cudaMemcpyHostToDevice, state_stream));
    }

    // 5. Stage only the necessary bytes. The existing layout and non-first sink
    // skip are unchanged even when using the new single-stream batching.
    const int first_dma = restore_mtp ? 0 : skip_main;
    const int dma_count = num_chunks - first_dma;
    auto copy_chunk = [&](int c, uint8_t* stage, cudaStream_t stream) {
        const int slot = kv_slots[static_cast<size_t>(c)];
        const uint8_t* host = kv_pool_base_ + static_cast<size_t>(slot) * kv_slot_bytes_;
        if (c >= skip_main) {
            const size_t n = (kvarn_tile_bytes_ > 0 && c > 0)
                ? main_chunk_bytes_ - KVARN_SINK_BYTES : main_chunk_bytes_;
            HF_CUDA_CHECK(cudaMemcpyAsync(stage, host, n, cudaMemcpyHostToDevice, stream));
        }
        if (restore_mtp) {
            HF_CUDA_CHECK(cudaMemcpyAsync(stage + main_chunk_bytes_, host + main_chunk_bytes_,
                                          MTP_CHUNK_BYTES, cudaMemcpyHostToDevice, stream));
        }
    };
    auto unpack_chunk = [&](int c, uint8_t* stage) {
        if (c >= skip_main) kv_chunk_unpack(kv, c * BLOCK_TOKENS, stage, stream_compute, tier2_kv_);
        if (restore_mtp && mtp_kv_->kvarn_mode!=kvarn::KVarNMode::OFF) {
            copy_packed_mtp_chunk(*mtp_kv_,stage+main_chunk_bytes_,c*BLOCK_TOKENS,false,c+1==num_chunks,stream_compute);
        } else if (restore_mtp) {
            prefix_unpack_mtp_chunk_kernel<<<64, 256, 0, stream_compute>>>(
                stage + main_chunk_bytes_, mtp_kv_->k_int8, mtp_kv_->v_int8, mtp_kv_->k_scale,
                mtp_kv_->v_scale, mtp_kv_->idx_pool, c * BLOCK_TOKENS);
        }
    };
    if (out_exact_blk_mask) {
        out_exact_blk_mask->assign(static_cast<size_t>(num_chunks) * BLOCK_IDX_BLKS, 1u);
        for (int c = 0; c < num_chunks; ++c) {
            const int slot = kv_slots[static_cast<size_t>(c)];
            unpack_exact_mask_512(&kv_slot_exact_mask_[static_cast<size_t>(slot) * 8],
                                  out_exact_blk_mask->data() + static_cast<size_t>(c) * BLOCK_IDX_BLKS);
        }
    }

    if (use_async_dma) {
        if (dma_count > 0) {
            ScratchBumpAllocator sb(gpu_scratch, 64ULL << 20);
            uint8_t* stage[2] = {
                static_cast<uint8_t*>(sb.alloc(kv_slot_bytes_, 256)),
                static_cast<uint8_t*>(sb.alloc(kv_slot_bytes_, 256))
            };
            cudaEvent_t ev_dma_done[2], ev_gpu_done[2];
            for (int i = 0; i < 2; ++i) {
                HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_dma_done[i], cudaEventDisableTiming));
                HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_gpu_done[i], cudaEventDisableTiming));
            }
            for (int c = first_dma; c < num_chunks; ++c) {
                const int idx = c - first_dma;
                const int buf = idx & 1;
                if (idx >= 2) HF_CUDA_CHECK(cudaStreamWaitEvent(stream_dma, ev_gpu_done[buf], 0));
                copy_chunk(c, stage[buf], stream_dma);
                HF_CUDA_CHECK(cudaEventRecord(ev_dma_done[buf], stream_dma));
                HF_CUDA_CHECK(cudaStreamWaitEvent(stream_compute, ev_dma_done[buf], 0));
                unpack_chunk(c, stage[buf]);
                HF_CUDA_CHECK(cudaEventRecord(ev_gpu_done[buf], stream_compute));
            }
            for (int i = 0; i < 2; ++i) {
                HF_CUDA_CHECK(cudaEventDestroy(ev_dma_done[i]));
                HF_CUDA_CHECK(cudaEventDestroy(ev_gpu_done[i]));
            }
        }
        // Also order recurrent H2D when all main chunks were resident and MTP was off.
        cudaEvent_t state_ready;
        HF_CUDA_CHECK(cudaEventCreateWithFlags(&state_ready, cudaEventDisableTiming));
        HF_CUDA_CHECK(cudaEventRecord(state_ready, stream_dma));
        HF_CUDA_CHECK(cudaStreamWaitEvent(stream_compute, state_ready, 0));
        HF_CUDA_CHECK(cudaEventDestroy(state_ready));
    } else if (dma_count > 0) {
        const int batch = std::min({4, dma_count, std::max(1, static_cast<int>((64ULL << 20) / kv_slot_bytes_))});
        ScratchBumpAllocator sb(gpu_scratch, 64ULL << 20);
        auto* stage = static_cast<uint8_t*>(sb.alloc(static_cast<size_t>(batch) * kv_slot_bytes_, 256));
        for (int c0 = first_dma; c0 < num_chunks; c0 += batch) {
            const int n = std::min(batch, num_chunks - c0);
            for (int i = 0; i < n; ++i) copy_chunk(c0 + i, stage + static_cast<size_t>(i) * kv_slot_bytes_, stream_compute);
            for (int i = 0; i < n; ++i) unpack_chunk(c0 + i, stage + static_cast<size_t>(i) * kv_slot_bytes_);
        }
    }

    if (tier2_kv_ && tier2_kv_->enabled && skip_main < num_chunks &&
        kv.kvarn_mode == kvarn::KVarNMode::OFF) {
        tier2_kv_->reset_cache(stream_compute);
        tier2_kv_->sync_local_ring_from_cold(leaf_meta.prefix_len, stream_compute);
    }

    // Experimental paths measure completed restore, not only host enqueue time.
    // The legacy fallback's ordering and lack of a caller-CPU synchronization stay intact.
    if (can_track || !use_async_dma) {
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute));
        restore_us_.store(static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - restore_start).count()), std::memory_order_relaxed);
    }
    if (can_track) {
        bind_resident_owner(kv);
        resident_chunks_.clear();
        for (int c = 0; c < num_chunks; ++c) {
            const int slot = kv_slots[static_cast<size_t>(c)];
            if (kv_slot_has_exact_mask_[slot]) break;
            resident_chunks_.push_back({chain_hashes[static_cast<size_t>(c)], kv_slot_gen_[slot]});
        }
    } else {
        resident_chunks_.clear();
    }
    restore_skipped_.store(skip_main, std::memory_order_relaxed);
    restore_copied_.store(num_chunks - skip_main, std::memory_order_relaxed);

    kv.seq_len = leaf_meta.prefix_len;
    if (mtp_kv_) {
        mtp_kv_->seq_len = restore_mtp ? (leaf_meta.prefix_len - 1) : 0;
        if (restore_mtp && mtp_kv_->kvarn_mode!=kvarn::KVarNMode::OFF) {
            std::fprintf(stderr,"[MTP prefix] restored %d packed MTP rows, body=%d format=%s main_skip=%d\n",
                         mtp_kv_->seq_len,leaf_meta.prefix_len,kvarn::kvarn_mode_name(mtp_kv_->kvarn_mode),skip_main);
        }
    }
    state.ple_last_ids[0] = leaf_meta.ple_last_ids[0];
    state.ple_last_ids[1] = leaf_meta.ple_last_ids[1];
    if (out_info) {
        out_info->comp_start = leaf_meta.comp_start;
        out_info->comp_end   = leaf_meta.comp_end;
        out_info->n_tiles    = std::min(leaf_meta.n_tiles, MAX_LEAF_TILES);
        for (int i = 0; i < out_info->n_tiles; ++i) out_info->tiles[i] = leaf_meta.tiles[i];
        out_info->kv_has_exact_mask = leaf_meta.kv_has_exact_mask;
    }
    if (!tail_slots_.empty() && !leaf_meta.comp_start && !leaf_meta.comp_end) {
        restored_tail_base_ = target_hash;
        restored_tail_kv_ = &kv;
    }
    return leaf_meta.prefix_len;
}

void PrefixRingCache::attach_tiles(const Hash128& leaf_hash, const std::vector<int>& sorted_tiles) {
    if (!enabled_) return;
    auto it = entries_.find(leaf_hash);
    if (it == entries_.end()) return;
    ImprintEntry& e = it->second;
    e.n_tiles = std::min(static_cast<int>(sorted_tiles.size()), MAX_LEAF_TILES);
    for (int i = 0; i < e.n_tiles; ++i) e.tiles[i] = sorted_tiles[static_cast<size_t>(i)];
}

void PrefixRingCache::mark_leaf_exact_mask_live(const Hash128& leaf_hash) {
    if (!enabled_) return;
    if (exact_only_) throw std::runtime_error("PHOTON mask arm on W5 exact-only ring");
    auto it = entries_.find(leaf_hash);
    if (it == entries_.end()) return;
    it->second.kv_has_exact_mask = true;
}

bool PrefixRingCache::update_kv_chunk_exact(
    const Hash128& chunk_hash,
    int prefix_len,
    const QsaPagedKvCache& kv,
    const uint8_t* chunk_exact_blk_mask_512,
    void* gpu_scratch,
    cudaStream_t stream_compute
) {
    if (exact_only_) throw std::runtime_error("PHOTON mask update on W5 exact-only ring");
    if (!enabled_ || prefix_len < BLOCK_TOKENS || (prefix_len % BLOCK_TOKENS) != 0) return false;
    const int total_cap = kv.max_tokens + ((tier2_kv_ && tier2_kv_->enabled) ? tier2_kv_->cold_max_tokens : 0);
    if (prefix_len > total_cap) return false;
    // Exact-refinement rewrites a snapshot under its existing hash and generation.
    invalidate_vram_tracking();
    auto it = entries_.find(chunk_hash);
    if (it == entries_.end() || !kv_slot_live(it->second)) return false;

    const int kv_slot = it->second.kv_slot;
    ScratchBumpAllocator sb(gpu_scratch, 32ULL << 20);
    uint8_t* stage = static_cast<uint8_t*>(sb.alloc(kv_slot_bytes_, 256));
    kv_chunk_pack(kv, prefix_len - BLOCK_TOKENS, stage, stream_compute, tier2_kv_);

    uint8_t* h_kv = kv_pool_base_ + static_cast<size_t>(kv_slot) * kv_slot_bytes_;
    const size_t main_copy = (kvarn_tile_bytes_ > 0 && prefix_len > BLOCK_TOKENS) ? main_chunk_bytes_ - KVARN_SINK_BYTES : main_chunk_bytes_;
    HF_CUDA_CHECK(cudaMemcpyAsync(h_kv, stage, main_copy, cudaMemcpyDeviceToHost, stream_compute));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute));

    uint64_t new_mask[8];
    pack_exact_mask_512(chunk_exact_blk_mask_512, new_mask);
    uint64_t* dst_mask = &kv_slot_exact_mask_[static_cast<size_t>(kv_slot) * 8];
    if (kv_slot_has_exact_mask_[kv_slot]) {
        for (int w = 0; w < 8; ++w) dst_mask[w] |= new_mask[w];
    } else {
        std::memcpy(dst_mask, new_mask, sizeof(new_mask));
        kv_slot_has_exact_mask_[kv_slot] = 1;
    }
    kv_slot_epoch_[kv_slot] = ++access_epoch_;

    // Keep L3 copy in sync if this chunk was already spilled to disk
    if (spill_.enabled() && spill_.has_kv(chunk_hash)) {
        PrefixDiskSpill::KvDiskMeta meta{};
        meta.parent_hash = it->second.parent_hash;
        meta.prefix_tokens = it->second.prefix_len;
        meta.has_exact_mask = true;
        meta.has_mtp_kv = kv_slot_has_mtp_[kv_slot] != 0;
        std::memcpy(meta.exact_mask, dst_mask, sizeof(meta.exact_mask));
        spill_.enqueue_kv(chunk_hash, meta, h_kv, kv_slot_bytes_);
    }
    return true;
}

bool PrefixRingCache::leaf_info(const Hash128& leaf_hash, LeafInfo& out) const {
    if (!enabled_) return false;
    auto it = entries_.find(leaf_hash);
    if (it != entries_.end()) {
        const ImprintEntry& e = it->second;
        LeafInfo info;
        info.comp_start = e.comp_start;
        info.comp_end   = e.comp_end;
        info.n_tiles    = std::min(e.n_tiles, MAX_LEAF_TILES);
        for (int i = 0; i < info.n_tiles; ++i) info.tiles[i] = e.tiles[i];
        info.kv_has_exact_mask = e.kv_has_exact_mask;
        out = info;
        return true;
    }
    if (spill_.enabled()) {
        PrefixDiskSpill::StateDiskMeta sm{};
        if (spill_.has_state(leaf_hash, &sm)) {
            LeafInfo info;
            info.comp_start = sm.comp_start;
            info.comp_end   = sm.comp_end;
            info.n_tiles    = std::min(sm.n_tiles, MAX_LEAF_TILES);
            for (int i = 0; i < info.n_tiles; ++i) info.tiles[i] = sm.tiles[i];
            info.kv_has_exact_mask = sm.kv_has_exact_mask;
            out = info;
            return true;
        }
    }
    return false;
}

bool PrefixRingCache::copy_gdn_state(const Hash128& leaf_hash, void* dst_gpu, cudaStream_t stream) const {
    if (!enabled_ || dst_gpu == nullptr) return false;
    auto it = entries_.find(leaf_hash);
    if (it != entries_.end() && state_slot_live(it->second)) {
        const ImprintEntry& e = it->second;
        state_slot_epoch_[e.state_slot] = ++access_epoch_;
        const uint8_t* st_src = state_pool_base_ + static_cast<size_t>(e.state_slot) * STATE_TOTAL_BYTES;
        HF_CUDA_CHECK(cudaMemcpyAsync(dst_gpu, st_src, STATE_GDN_BYTES, cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        return true;
    }
    if (spill_.enabled() && spill_.has_state(leaf_hash)) {
        PrefixDiskSpill::StateDiskMeta sm{};
        const int st_slot = alloc_state_slot_locked(Hash128{}, /*supersede_parent=*/false);
        if (st_slot < 0) return false;
        state_slot_gen_[st_slot] = 0; // invalidate victim before overwriting its buffer
        uint8_t* h_st = state_pool_base_ + static_cast<size_t>(st_slot) * STATE_TOTAL_BYTES;
        if (!spill_.read_state(leaf_hash, h_st, STATE_TOTAL_BYTES, &sm)) return false;
        const uint64_t st_gen = ++gen_counter_;
        state_slot_gen_[st_slot] = st_gen;
        state_slot_owner_[st_slot] = leaf_hash;
        state_slot_epoch_[st_slot] = ++access_epoch_;
        state_slot_hits_[st_slot] = 1;
        state_slot_pinned_[st_slot] = 0;

        ImprintEntry& e = entries_[leaf_hash];
        e.hash = leaf_hash;
        e.parent_hash = sm.parent_hash;
        e.prefix_len = sm.prefix_tokens;
        e.state_slot = st_slot;
        e.state_gen = st_gen;
        e.comp_start = sm.comp_start;
        e.comp_end = sm.comp_end;
        e.n_tiles = std::min(sm.n_tiles, MAX_LEAF_TILES);
        std::memcpy(e.tiles, sm.tiles, static_cast<size_t>(e.n_tiles) * sizeof(int));
        e.ple_last_ids[0] = sm.ple_last_ids[0];
        e.ple_last_ids[1] = sm.ple_last_ids[1];
        e.kv_has_exact_mask = sm.kv_has_exact_mask;
        e.has_mtp_kv = sm.has_mtp_kv;

        HF_CUDA_CHECK(cudaMemcpyAsync(dst_gpu, h_st, STATE_GDN_BYTES, cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        return true;
    }
    return false;
}

void PrefixRingCache::capture_boundary(
    const Hash128& parent_hash,
    const Hash128& boundary_hash,
    int prefix_len,
    const DualSlotRecurrentState& state,
    const QsaPagedKvCache& kv,
    void* gpu_scratch,
    cudaStream_t stream_compute,
    int comp_start,
    int comp_end,
    bool pin,
    bool supersede_parent_state,
    const uint8_t* chunk_exact_blk_mask_512
) {
    if (exact_only_ && !w5_trim::exact_entry(comp_start,comp_end,chunk_exact_blk_mask_512!=nullptr))
        throw std::runtime_error("compressed prefix writer on W5 exact-only ring");
    if (!enabled_ || prefix_len < BLOCK_TOKENS || (prefix_len % BLOCK_TOKENS) != 0) return;
    const int total_cap = kv.max_tokens + ((tier2_kv_ && tier2_kv_->enabled) ? tier2_kv_->cold_max_tokens : 0);
    if (prefix_len > total_cap) return;

    // Prune evicted stale entries periodically so long multi-day sessions never grow entries_ unbounded
    if (entries_.size() > 4096) {
        for (auto it = entries_.begin(); it != entries_.end(); ) {
            const auto& e = it->second;
            if (!kv_slot_live(e) && !state_slot_live(e)) it = entries_.erase(it);
            else ++it;
        }
    }

    // Skip if already present and both slots are still live (still honor pin request)
    auto existing = entries_.find(boundary_hash);
    if (existing != entries_.end()) {
        const auto& e = existing->second;
        if (kv_slot_live(e) && state_slot_live(e)) {
            if (pin) pin_boundary(boundary_hash);
            return;
        }
    }

    const int kv_slot = (existing != entries_.end() && kv_slot_live(existing->second))
        ? existing->second.kv_slot
        : alloc_kv_slot_locked();
    if (kv_slot < 0) return;
    const bool reuse_live_kv = (existing != entries_.end() && kv_slot_live(existing->second));
    const uint64_t kv_gen = reuse_live_kv ? existing->second.kv_gen : ++gen_counter_;
    if (!reuse_live_kv) {
        kv_slot_gen_[kv_slot] = kv_gen;
        kv_slot_owner_[kv_slot] = boundary_hash;
        kv_slot_epoch_[kv_slot] = ++access_epoch_;
        kv_slot_hits_[kv_slot] = 0;
        kv_slot_pinned_[kv_slot] = 0;
    }

    const int st_slot = alloc_state_slot_locked(parent_hash, supersede_parent_state);
    const uint64_t st_gen = ++gen_counter_;
    state_slot_gen_[st_slot] = st_gen;
    state_slot_owner_[st_slot] = boundary_hash;
    state_slot_epoch_[st_slot] = ++access_epoch_;
    state_slot_hits_[st_slot] = 0;
    state_slot_pinned_[st_slot] = 0;

    const bool cap_mtp = (mtp_enabled_ && mtp_kv_ != nullptr && mtp_kv_->max_tokens > 0 && d_prev_streams_ != nullptr &&
                          prefix_len <= mtp_kv_->token_limit() && mtp_kv_->seq_len == prefix_len - 1 &&
                          (mtp_kv_->kvarn_mode==kvarn::KVarNMode::OFF || (mtp_origin_ && *mtp_origin_==0 && kv.seq_len==prefix_len)));
    if (!reuse_live_kv) {
        // Pack the newest 2,048-token QSA KV chunk (+ optional 1-layer MTP KV) -> D2H
        ScratchBumpAllocator sb(gpu_scratch, 32ULL << 20);
        uint8_t* stage = static_cast<uint8_t*>(sb.alloc(kv_slot_bytes_, 256));
        kv_chunk_pack(kv, prefix_len - BLOCK_TOKENS, stage, stream_compute, tier2_kv_);
        if (cap_mtp) save_mtp_prefix_chunk(*mtp_kv_,stage+main_chunk_bytes_,prefix_len-BLOCK_TOKENS,stream_compute);

        uint8_t* h_kv = kv_pool_base_ + static_cast<size_t>(kv_slot) * kv_slot_bytes_;
        const size_t main_copy = (kvarn_tile_bytes_ > 0 && prefix_len > BLOCK_TOKENS) ? main_chunk_bytes_ - KVARN_SINK_BYTES : main_chunk_bytes_;
        if (main_copy < main_chunk_bytes_) std::memset(h_kv + main_copy, 0, main_chunk_bytes_ - main_copy);
        if (mtp_enabled_ && !cap_mtp) std::memset(h_kv + main_chunk_bytes_, 0, MTP_CHUNK_BYTES);
        HF_CUDA_CHECK(cudaMemcpyAsync(h_kv, stage, main_copy, cudaMemcpyDeviceToHost, stream_compute));
        if (cap_mtp) HF_CUDA_CHECK(cudaMemcpyAsync(h_kv + main_chunk_bytes_, stage + main_chunk_bytes_, MTP_CHUNK_BYTES, cudaMemcpyDeviceToHost, stream_compute));

        pack_exact_mask_512(chunk_exact_blk_mask_512, &kv_slot_exact_mask_[static_cast<size_t>(kv_slot) * 8]);
        kv_slot_has_exact_mask_[kv_slot] = (chunk_exact_blk_mask_512 != nullptr) ? 1 : 0;
        kv_slot_has_mtp_[kv_slot] = cap_mtp ? mtp_prefix_layout(*mtp_kv_) : 0;
    }

    // Copy recurrent state (+ MTP idx_raw & prev_streams) -> HugePage state slot
    uint8_t* h_st = state_pool_base_ + static_cast<size_t>(st_slot) * STATE_TOTAL_BYTES;
    const size_t off_gdn_conv     = STATE_GDN_BYTES;
    const size_t off_ple_conv     = off_gdn_conv + STATE_GDN_CONV_BYTES;
    const size_t off_idx_raw      = off_ple_conv + STATE_PLE_CONV_BYTES;
    const size_t off_mtp_idx_raw  = off_idx_raw  + STATE_IDX_RAW_BYTES;
    const size_t off_prev_streams = off_mtp_idx_raw + STATE_MTP_IDX_RAW_BYTES;

    HF_CUDA_CHECK(cudaMemcpyAsync(h_st,                state.gdn_state[state.committed], STATE_GDN_BYTES,      cudaMemcpyDeviceToHost, stream_compute));
    HF_CUDA_CHECK(cudaMemcpyAsync(h_st + off_gdn_conv, state.gdn_conv[state.committed],  STATE_GDN_CONV_BYTES, cudaMemcpyDeviceToHost, stream_compute));
    HF_CUDA_CHECK(cudaMemcpyAsync(h_st + off_ple_conv, state.ple_conv[state.committed],  STATE_PLE_CONV_BYTES, cudaMemcpyDeviceToHost, stream_compute));
    HF_CUDA_CHECK(cudaMemcpyAsync(h_st + off_idx_raw,  kv.idx_raw,                       STATE_IDX_RAW_BYTES,  cudaMemcpyDeviceToHost, stream_compute));
    if (!cap_mtp) std::memset(h_st + off_mtp_idx_raw, 0, STATE_MTP_IDX_RAW_BYTES + STATE_PREV_STREAMS_BYTES);
    if (cap_mtp) {
        HF_CUDA_CHECK(cudaMemcpyAsync(h_st + off_mtp_idx_raw,  mtp_kv_->idx_raw, STATE_MTP_IDX_RAW_BYTES,  cudaMemcpyDeviceToHost, stream_compute));
        HF_CUDA_CHECK(cudaMemcpyAsync(h_st + off_prev_streams, d_prev_streams_,  STATE_PREV_STREAMS_BYTES, cudaMemcpyDeviceToHost, stream_compute));
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute));

    ImprintEntry e{};
    e.hash = boundary_hash;
    e.parent_hash = parent_hash;
    e.prefix_len = prefix_len;
    e.state_slot = st_slot;
    e.state_gen = st_gen;
    e.kv_slot = kv_slot;
    e.kv_gen = kv_gen;
    e.has_mtp_kv = cap_mtp && kv_slot_has_mtp_[kv_slot]==mtp_prefix_layout(*mtp_kv_);
    e.ple_last_ids[0] = state.ple_last_ids[0];
    e.ple_last_ids[1] = state.ple_last_ids[1];
    e.comp_start = comp_start;
    e.comp_end   = comp_end;
    entries_[boundary_hash] = e;
    if (!reuse_live_kv) note_resident_capture(e, kv);

    if (pin) pin_boundary(boundary_hash);
}

void PrefixRingCache::capture_kv_only_boundary(
    const Hash128& parent_hash,
    const Hash128& boundary_hash,
    int prefix_len,
    const QsaPagedKvCache& kv,
    void* gpu_scratch,
    cudaStream_t stream_compute,
    bool pin,
    const uint8_t* chunk_exact_blk_mask_512
) {
    if (exact_only_) throw std::runtime_error("PHOTON KV-only writer on W5 exact-only ring");
    if (!enabled_ || prefix_len < BLOCK_TOKENS || (prefix_len % BLOCK_TOKENS) != 0) return;
    const int total_cap = kv.max_tokens + ((tier2_kv_ && tier2_kv_->enabled) ? tier2_kv_->cold_max_tokens : 0);
    if (prefix_len > total_cap) return;

    auto existing = entries_.find(boundary_hash);
    if (existing != entries_.end()) {
        const auto& e = existing->second;
        if (kv_slot_live(e)) {
            if (pin) pin_boundary(boundary_hash);
            return; // KV chunk already live (preserve any existing state_slot too!)
        }
    }

    const int kv_slot = alloc_kv_slot_locked();
    if (kv_slot < 0) return;
    const uint64_t kv_gen = ++gen_counter_;
    kv_slot_gen_[kv_slot] = kv_gen;
    kv_slot_owner_[kv_slot] = boundary_hash;
    kv_slot_epoch_[kv_slot] = ++access_epoch_;
    kv_slot_hits_[kv_slot] = 0;
    kv_slot_pinned_[kv_slot] = 0;

    ScratchBumpAllocator sb(gpu_scratch, 32ULL << 20);
    uint8_t* stage = static_cast<uint8_t*>(sb.alloc(kv_slot_bytes_, 256));
    const bool cap_mtp = (mtp_enabled_ && mtp_kv_ != nullptr && mtp_kv_->max_tokens > 0 && d_prev_streams_ != nullptr &&
                          prefix_len <= mtp_kv_->token_limit() && mtp_kv_->seq_len == prefix_len - 1 &&
                          (mtp_kv_->kvarn_mode==kvarn::KVarNMode::OFF || (mtp_origin_ && *mtp_origin_==0 && kv.seq_len==prefix_len)));
    kv_chunk_pack(kv, prefix_len - BLOCK_TOKENS, stage, stream_compute, tier2_kv_);
    if (cap_mtp) save_mtp_prefix_chunk(*mtp_kv_,stage+main_chunk_bytes_,prefix_len-BLOCK_TOKENS,stream_compute);

    uint8_t* h_kv = kv_pool_base_ + static_cast<size_t>(kv_slot) * kv_slot_bytes_;
    const size_t main_copy = (kvarn_tile_bytes_ > 0 && prefix_len > BLOCK_TOKENS) ? main_chunk_bytes_ - KVARN_SINK_BYTES : main_chunk_bytes_;
    if (main_copy < main_chunk_bytes_) std::memset(h_kv + main_copy, 0, main_chunk_bytes_ - main_copy);
    if (mtp_enabled_ && !cap_mtp) std::memset(h_kv + main_chunk_bytes_, 0, MTP_CHUNK_BYTES);
    HF_CUDA_CHECK(cudaMemcpyAsync(h_kv, stage, main_copy, cudaMemcpyDeviceToHost, stream_compute));
    if (cap_mtp) HF_CUDA_CHECK(cudaMemcpyAsync(h_kv + main_chunk_bytes_, stage + main_chunk_bytes_, MTP_CHUNK_BYTES, cudaMemcpyDeviceToHost, stream_compute));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute));

    pack_exact_mask_512(chunk_exact_blk_mask_512, &kv_slot_exact_mask_[static_cast<size_t>(kv_slot) * 8]);
    kv_slot_has_exact_mask_[kv_slot] = (chunk_exact_blk_mask_512 != nullptr) ? 1 : 0;
    kv_slot_has_mtp_[kv_slot] = cap_mtp ? mtp_prefix_layout(*mtp_kv_) : 0;

    ImprintEntry e{};
    e.hash = boundary_hash;
    e.parent_hash = parent_hash;
    e.prefix_len = prefix_len;
    // An existing entry keeps its imprint: this call only replaces an evicted KV chunk,
    // and a leaf that was a restore point must stay one.
    if (existing != entries_.end()) {
        e.state_slot    = existing->second.state_slot;
        e.state_gen     = existing->second.state_gen;
        e.comp_start    = existing->second.comp_start;
        e.comp_end      = existing->second.comp_end;
        e.n_tiles       = existing->second.n_tiles;
        e.kv_has_exact_mask = existing->second.kv_has_exact_mask;
        std::memcpy(e.tiles, existing->second.tiles, sizeof(e.tiles));
        e.ple_last_ids[0] = existing->second.ple_last_ids[0];
        e.ple_last_ids[1] = existing->second.ple_last_ids[1];
    } else {
        e.state_slot = -1;
        e.state_gen  = 0;
    }
    e.kv_slot = kv_slot;
    e.kv_gen = kv_gen;
    entries_[boundary_hash] = e;
    note_resident_capture(e, kv);

    if (pin) pin_boundary(boundary_hash);
}

bool PrefixRingCache::tail_chain_version(const Hash128& base, int aligned_len,
                                        Hash128& version, bool require_resident) const {
    int remaining = aligned_len / BLOCK_TOKENS;
    if (remaining <= 0 || (require_resident && resident_chunks_.size() < static_cast<size_t>(remaining))) return false;
    std::vector<int64_t> generations(static_cast<size_t>(remaining));
    Hash128 key = base;
    while (remaining) {
        const auto it = entries_.find(key);
        if (it == entries_.end()) return false;
        const auto& e = it->second;
        if (e.prefix_len != remaining * BLOCK_TOKENS || !kv_slot_live(e) ||
            e.comp_start || e.comp_end || kv_slot_has_exact_mask_[e.kv_slot]) return false;
        --remaining;
        if (require_resident) {
            const auto& r = resident_chunks_[static_cast<size_t>(remaining)];
            if (r.hash != key || r.generation != e.kv_gen) return false;
        }
        generations[static_cast<size_t>(remaining)] = static_cast<int64_t>(e.kv_gen);
        key = e.parent_hash;
    }
    if (!key.is_zero()) return false;
    version = blake3_128_chain(base, generations.data(), static_cast<int>(generations.size()));
    return true;
}

bool PrefixRingCache::tail_base_matches(const TailSlot& m) const {
    const auto it = entries_.find(m.base);
    if (it == entries_.end()) return false;
    const auto& e = it->second;
    Hash128 version{};
    return !e.comp_start && !e.comp_end && e.prefix_len == m.aligned_len &&
           kv_slot_live(e) && state_slot_live(e) && e.kv_gen == m.base_kv_gen &&
           e.state_gen == m.base_state_gen && !kv_slot_has_exact_mask_[e.kv_slot] &&
           tail_chain_version(m.base, m.aligned_len, version, false) && version == m.chain_version;
}

PrefixRingCache::TailMatch PrefixRingCache::lookup_tail(
    const int64_t* tokens, int total_len, int aligned_len, const Hash128& base) const {
    TailMatch best;
    if (!enabled_ || mtp_enabled_ || !tokens || aligned_len < BLOCK_TOKENS) return best;
    for (size_t i = 0; i < tail_slots_.size(); ++i) {
        const auto& m = tail_slots_[i];
        if (m.full_len <= std::max(aligned_len, best.full_len) || m.full_len >= total_len ||
            m.aligned_len != aligned_len || m.base != base || !tail_base_matches(m)) continue;
        if (m.suffix == blake3_128_chain(base, tokens + aligned_len, m.full_len - aligned_len)) {
            best = {static_cast<int>(i), m.full_len, m.stamp, m.suffix};
        }
    }
    return best;
}

void PrefixRingCache::capture_tail(
    const Hash128& base, int aligned_len, int full_len, const int64_t* tail_tokens,
    const DualSlotRecurrentState& state, const QsaPagedKvCache& kv, void* scratch, cudaStream_t stream) {
    if (!enabled_ || tail_slots_.empty() || mtp_enabled_ || kv.kvarn_mode == kvarn::KVarNMode::OFF ||
        kv.kvarn_tile_bytes != kvarn_tile_bytes_ || aligned_len < BLOCK_TOKENS || aligned_len % BLOCK_TOKENS ||
        full_len <= aligned_len || full_len - aligned_len >= BLOCK_TOKENS || !tail_tokens ||
        full_len != kv.seq_len || full_len > kv.max_tokens) return;
    const auto it = entries_.find(base);
    if (it == entries_.end()) return;
    TailSlot m{};
    m.base = base;
    m.aligned_len = aligned_len;
    m.full_len = full_len;
    m.base_kv_gen = it->second.kv_gen;
    m.base_state_gen = it->second.state_gen;
    if (!resident_owner_matches(kv) ||
        !tail_chain_version(base, aligned_len, m.chain_version, true) ||
        !tail_base_matches(m)) return;

    const int n_tiles = (full_len - aligned_len) / 128;
    const int n_idx = (full_len - aligned_len) / ModelConfig::QSA_IDX_COMPRESS;
    const int max_blocks = kv.num_pages * QsaPagedKvCache::BLOCKS_PAGE;
    const int tile_start = aligned_len / 128;
    const int idx_start = aligned_len / ModelConfig::QSA_IDX_COMPRESS;
    if (tile_start + n_tiles > kv.kvarn_num_tiles || idx_start + n_idx > max_blocks) return;
    const auto lay = make_kvarn_tail_layout(kv.kvarn_tile_bytes,n_tiles,n_idx);
    constexpr size_t tail_payload_offset = align_tail256(TAIL_STATE_BYTES);
    if (tail_payload_offset + lay.packed_end > tail_slot_bytes_) return;
    m.suffix = blake3_128_chain(base,tail_tokens,full_len-aligned_len);
    size_t pick = 0;
    for (size_t i = 0; i < tail_slots_.size(); ++i) {
        auto& t = tail_slots_[i];
        if (t.full_len == full_len && t.base == base && t.suffix == m.suffix &&
            t.base_kv_gen == m.base_kv_gen && t.base_state_gen == m.base_state_gen &&
            t.chain_version == m.chain_version) {
            t.last_used = ++tail_epoch_;
            return;
        }
        if (t.last_used < tail_slots_[pick].last_used) pick = i;
    }
    tail_slots_[pick] = TailSlot{}; // never expose partly-written tail data
    uint8_t* host = tail_pool_ + pick * tail_slot_bytes_;
    ScratchBumpAllocator sb(scratch,64ULL<<20);
    auto* stage = static_cast<uint8_t*>(sb.alloc(lay.packed_end,256));
    prefix_pack_kvarn_tail_kernel<<<dim3(64,10),256,0,stream>>>(
        kv.kvarn_tiles,kv.idx_pool,kv.k_kvarn_tail,kv.v_kvarn_tail,stage,kv.kvarn_num_tiles,
        kv.kvarn_tile_bytes,max_blocks,tile_start,idx_start,lay.main_tiles_off,lay.main_tiles_layer_bytes,
        lay.main_idx_off,lay.main_idx_layer_bytes,lay.main_tail_off,lay.main_tail_k_bytes);
    const size_t conv = STATE_GDN_BYTES, ple = conv + STATE_GDN_CONV_BYTES, idx = ple + STATE_PLE_CONV_BYTES;
    HF_CUDA_CHECK(cudaMemcpyAsync(host,state.gdn_state[state.committed],STATE_GDN_BYTES,cudaMemcpyDeviceToHost,stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(host+conv,state.gdn_conv[state.committed],STATE_GDN_CONV_BYTES,cudaMemcpyDeviceToHost,stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(host+ple,state.ple_conv[state.committed],STATE_PLE_CONV_BYTES,cudaMemcpyDeviceToHost,stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(host+idx,kv.idx_raw,STATE_IDX_RAW_BYTES,cudaMemcpyDeviceToHost,stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(host+tail_payload_offset,stage,lay.packed_end,cudaMemcpyDeviceToHost,stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::copy_n(state.ple_last_ids,2,m.ple_ids);
    m.stamp = m.last_used = ++tail_epoch_;
    tail_slots_[pick] = m;
    tail_captures_.fetch_add(1,std::memory_order_relaxed);
}

bool PrefixRingCache::restore_tail(
    const TailMatch& match,const Hash128& base,DualSlotRecurrentState& state,
    QsaPagedKvCache& kv,void* scratch,cudaStream_t stream) const {
    const auto start = std::chrono::steady_clock::now();
    if (!enabled_ || mtp_enabled_ || match.slot < 0 ||
        static_cast<size_t>(match.slot) >= tail_slots_.size() || restored_tail_kv_ != &kv ||
        restored_tail_base_ != base || kv.kvarn_mode == kvarn::KVarNMode::OFF ||
        kv.kvarn_tile_bytes != kvarn_tile_bytes_) return false;
    restored_tail_kv_ = nullptr; // one-shot proof from the immediately preceding full restore
    auto& m = tail_slots_[static_cast<size_t>(match.slot)];
    if (m.stamp != match.stamp || m.suffix != match.suffix || m.base != base || m.aligned_len != kv.seq_len ||
        m.full_len != match.full_len || m.full_len <= m.aligned_len ||
        m.full_len > kv.max_tokens || !tail_base_matches(m)) return false;
    const int n_tiles = (m.full_len - m.aligned_len) / 128;
    const int n_idx = (m.full_len - m.aligned_len) / ModelConfig::QSA_IDX_COMPRESS;
    const int max_blocks = kv.num_pages * QsaPagedKvCache::BLOCKS_PAGE;
    const int tile_start = m.aligned_len / 128;
    const int idx_start = m.aligned_len / ModelConfig::QSA_IDX_COMPRESS;
    if (tile_start + n_tiles > kv.kvarn_num_tiles || idx_start + n_idx > max_blocks) return false;
    const auto lay = make_kvarn_tail_layout(kv.kvarn_tile_bytes,n_tiles,n_idx);
    constexpr size_t tail_payload_offset = align_tail256(TAIL_STATE_BYTES);
    if (tail_payload_offset + lay.packed_end > tail_slot_bytes_) return false;
    const uint8_t* host = tail_pool_ + static_cast<size_t>(match.slot) * tail_slot_bytes_;
    const size_t conv = STATE_GDN_BYTES, ple = conv + STATE_GDN_CONV_BYTES, idx = ple + STATE_PLE_CONV_BYTES;
    HF_CUDA_CHECK(cudaMemcpyAsync(state.gdn_state[state.committed],host,STATE_GDN_BYTES,cudaMemcpyHostToDevice,stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(state.gdn_conv[state.committed],host+conv,STATE_GDN_CONV_BYTES,cudaMemcpyHostToDevice,stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(state.ple_conv[state.committed],host+ple,STATE_PLE_CONV_BYTES,cudaMemcpyHostToDevice,stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(kv.idx_raw,host+idx,STATE_IDX_RAW_BYTES,cudaMemcpyHostToDevice,stream));
    ScratchBumpAllocator sb(scratch,64ULL<<20);
    auto* stage = static_cast<uint8_t*>(sb.alloc(lay.packed_end,256));
    HF_CUDA_CHECK(cudaMemcpyAsync(stage,host+tail_payload_offset,lay.packed_end,cudaMemcpyHostToDevice,stream));
    prefix_unpack_kvarn_tail_kernel<<<dim3(64,10),256,0,stream>>>(
        stage,kv.kvarn_tiles,kv.idx_pool,kv.k_kvarn_tail,kv.v_kvarn_tail,kv.kvarn_num_tiles,
        kv.kvarn_tile_bytes,max_blocks,tile_start,idx_start,lay.main_tiles_off,lay.main_tiles_layer_bytes,
        lay.main_idx_off,lay.main_idx_layer_bytes,lay.main_tail_off,lay.main_tail_k_bytes);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::copy_n(m.ple_ids,2,state.ple_last_ids);
    kv.seq_len = m.full_len;
    m.last_used = ++tail_epoch_;
    tail_hits_.fetch_add(1,std::memory_order_relaxed);
    tail_restore_us_.store(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now()-start).count()),std::memory_order_relaxed);
    return true;
}

} // namespace hf
