#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include <limits>
#include <string>

namespace hf {

inline bool tensor_offsets_valid(size_t base, size_t file_size, const std::vector<size_t>& offsets) {
    return base <= file_size && offsets.size() == 2 && offsets[0] <= offsets[1] &&
           offsets[1] <= file_size - base;
}

inline bool float_tensor_size(const std::vector<int64_t>& shape, const std::string& dtype,
                              size_t bytes, size_t& numel) {
    const size_t width = dtype == "F32" ? 4 : (dtype == "F16" || dtype == "BF16" ? 2 : 0);
    if (!width) return false;
    numel = 1;
    for (auto d : shape) {
        if (d < 0 || static_cast<uint64_t>(d) > std::numeric_limits<size_t>::max() ||
            (d && numel > std::numeric_limits<size_t>::max() / static_cast<size_t>(d))) return false;
        numel *= static_cast<size_t>(d);
    }
    return numel <= std::numeric_limits<size_t>::max() / sizeof(float) &&
           numel <= std::numeric_limits<size_t>::max() / width && numel * width == bytes;
}

inline bool exl3_codebook_matches(bool mcg, bool mul1, bool want_mcg) {
    return want_mcg ? (mcg && !mul1) : (mul1 && !mcg);
}

inline bool exl3_supported_bits(int bits) {
    return bits == 4 || bits == 5 || bits == 6 || bits == 8;
}

inline int exl3_trellis_bits(const std::vector<int64_t>& shape, size_t bytes,
                             int64_t in_features, int64_t out_features, bool allow_three = false) {
    if (in_features <= 0 || out_features <= 0 || in_features % 16 || out_features % 16 ||
        shape.size() != 3 || shape[0] != in_features / 16 || shape[1] != out_features / 16 ||
        shape[2] <= 0 || shape[2] % 16 || shape[2] > 128) return 0;
    const int bits = static_cast<int>(shape[2] / 16);
    if ((!exl3_supported_bits(bits) && !(allow_three && bits == 3)) ||
        bytes != static_cast<size_t>(shape[0]) * static_cast<size_t>(shape[1]) *
                     static_cast<size_t>(shape[2]) * sizeof(uint16_t)) return 0;
    return bits;
}

inline bool exl3_multi_fusible(const int* bits, int count, int m, int max_decode_m) {
    if (count < 1 || count > 4 || m < 1 || m > max_decode_m) return false;
    const int first = bits[0];
    if (first != 5 && first != 6 && first != 8) return false;
    if (first != 6 && m > 8) return false;
    for (int i = 1; i < count; ++i) if (bits[i] != first) return false;
    return true;
}

} // namespace hf
