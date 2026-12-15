#include "arena_sizing.hpp"
#include <cstdlib>
#include <climits>
using namespace hf;
static void check(bool v) { if (!v) std::abort(); }
int main() {
    constexpr size_t mib = 1ULL << 20;
    check(arena_safe_free(1000, 2000, 1500, true, true, 100) == 400);
    check(arena_safe_free(300, 2000, 1500, true, true, 100) == 200);
    check(arena_safe_free(1000, 2000, 500, true, true, 100) == 900);
    check(arena_safe_free(2048 * mib, 0, 0, true, false, 384 * mib) == 512 * mib);
    check(arena_safe_free(2048 * mib, 1, 2, true, true, 384 * mib) == 512 * mib);
    check(arena_safe_free(100, 2000, 1950, true, true, 100) == 0);
    check(arena_safe_free(2048 * mib, 1, 0, false, true, 320 * mib) == 1728 * mib);
    check(arena_safe_free(1024 * mib, 0, 0, true, false, 384 * mib) == 0);
    // A different process can release VRAM after initialization.
    check(arena_segmented_capacity(SIZE_MAX, 3 * mib, 1 * mib) == 4 * mib);
    check(arena_segmented_capacity(SIZE_MAX, 3 * mib, 20 * mib) == 23 * mib);
    check(arena_segmented_capacity(10 * mib, 3 * mib, 20 * mib) == 10 * mib);
    check(arena_segmented_capacity(SIZE_MAX, SIZE_MAX - 1, 100) == SIZE_MAX);
    check(arena_kv_pages(262144, 0, 1, 256) == 1024);
    check(arena_kv_pages(257, 0, 4, 256) == 8);
    check(arena_kv_pages(262144, 1000, 4, 256) == 3);
    check(arena_kv_pages(0, 1, 1, 256) == 1);
    check(arena_kv_pages(0, 0, 1, 256) == 0);
    check(arena_kv_pages(INT_MAX, 0, 8, 256) == INT_MAX / 256);
    check(arena_qsa_page_bytes(256, 2, 256, 8, 64, 128, 0) == 2949120);
    check(arena_qsa_page_bytes(256, 2, 256, 8, 64, 128, 26880) == 1239040);
    check(arena_qsa_page_bytes(256, 2, 256, 8, 64, 128, 35072) == 1566720);
    for (size_t page : {size_t(2949120), size_t(1239040), size_t(1566720)}) {
        check(arena_fit_pages(4096 + page * 1024, 4096, page, 1024) == 1024);
        check(arena_fit_pages(4096 + page * 3 - 1, 4096, page, 1024) == 2);
        check(arena_fit_pages(4096, 4096, page, 1024) == 0);
    }
}
