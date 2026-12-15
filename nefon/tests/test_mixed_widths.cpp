#include "exl3_width_contract.hpp"

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdint>
#include <vector>

int main() {
    using namespace hf;
    size_t numel = 0;
    assert(float_tensor_size({2, 3}, "BF16", 12, numel) && numel == 6);
    assert(!float_tensor_size({2, 3}, "BF16", 11, numel));
    assert(!float_tensor_size({INT64_MAX, 8}, "F32", 0, numel));
    assert(!float_tensor_size({-1}, "F16", 0, numel));
    assert(tensor_offsets_valid(8, 20, {0, 12}));
    assert(!tensor_offsets_valid(8, 20, {0}));
    assert(!tensor_offsets_valid(8, 20, {3, 2}));
    assert(!tensor_offsets_valid(8, 20, {0, 13}));
    assert(!tensor_offsets_valid(SIZE_MAX, 20, {0, 0}));
    for (int bits : {4, 5, 6, 8}) {
        std::vector<int64_t> shape{8, 16, 16 * bits};
        size_t bytes = 8 * 16 * 16 * bits * sizeof(uint16_t);
        assert(exl3_trellis_bits(shape, bytes, 128, 256) == bits);
        assert(exl3_trellis_bits(shape, bytes - 2, 128, 256) == 0);
        assert(exl3_trellis_bits(shape, bytes, 129, 256) == 0);
    }
    assert(exl3_trellis_bits({8, 16, 48}, 8 * 16 * 48 * 2, 128, 256) == 0);
    assert(exl3_trellis_bits({8, 16, 48}, 8 * 16 * 48 * 2, 128, 256, true) == 3);
    assert(exl3_trellis_bits({8, 16, 48}, 1, 128, 256, true) == 0);
    for (bool mcg : {false, true}) for (bool mul1 : {false, true}) {
        assert(exl3_codebook_matches(mcg, mul1, true) == (mcg && !mul1));
        assert(exl3_codebook_matches(mcg, mul1, false) == (mul1 && !mcg));
    }
    assert(exl3_trellis_bits({8, 16, 81}, 8 * 16 * 81 * 2, 128, 256) == 0);
    assert(exl3_trellis_bits({8, 16}, 0, 128, 256) == 0);
    for (int width : {5, 6, 8}) {
        int widths[] = {width, width};
        assert(exl3_multi_fusible(widths, 2, 1, 16));
        assert(exl3_multi_fusible(widths, 2, 8, 16));
        assert(exl3_multi_fusible(widths, 2, 9, 16) == (width == 6));
        assert(!exl3_multi_fusible(widths, 2, 17, 16));
    }
    int four[] = {4, 4};
    int mixed[] = {5, 6};
    assert(!exl3_multi_fusible(four, 2, 1, 16));
    assert(!exl3_multi_fusible(mixed, 2, 1, 16));
    assert(!exl3_multi_fusible(mixed, 0, 1, 16));
    assert(!exl3_multi_fusible(mixed, 2, 0, 16));
}
