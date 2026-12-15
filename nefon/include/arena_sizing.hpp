#pragma once
#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>

namespace hf {
inline size_t arena_safe_free(size_t hip_free, size_t total, size_t used, bool use_global, bool have_global, size_t reserve) {
    const bool valid = use_global && have_global && total && used <= total;
    const size_t free_bytes = valid ? std::min(hip_free, total - used) : hip_free;
    const size_t cushion = use_global && !valid ? size_t(1536ULL << 20) : reserve;
    return free_bytes > cushion ? free_bytes - cushion : 0;
}
inline size_t arena_segmented_capacity(size_t target, size_t physical, size_t available) {
    return physical >= target ? target : physical + std::min(target - physical, available);
}
inline size_t arena_kv_pages(int context, int kv_cap, int slots, size_t page_size) {
    size_t pages = 0;
    if (context > 0)
        pages = ((static_cast<size_t>(context) + page_size - 1) / page_size) * static_cast<size_t>(slots);
    if (kv_cap > 0) {
        const size_t cap = std::max(size_t(1), static_cast<size_t>(kv_cap) / page_size);
        pages = pages ? std::min(pages, cap) : cap;
    }
    return std::min(pages, static_cast<size_t>(INT_MAX) / page_size);
}
inline size_t arena_qsa_page_bytes(size_t page_size, size_t kv_heads, size_t head_dim,
                                   size_t groups, size_t blocks, size_t idx_dim, size_t tile_bytes) {
    return tile_bytes ? 10 * (2 * kv_heads * tile_bytes + blocks * idx_dim * 2)
                      : 10 * (2 * page_size * kv_heads * head_dim + 2 * page_size * kv_heads * groups * 2 + blocks * idx_dim * 2);
}
inline size_t arena_fit_pages(size_t available, size_t fixed, size_t page_bytes, size_t wanted) {
    return available > fixed ? std::min(wanted, (available - fixed) / page_bytes) : 0;
}
}
