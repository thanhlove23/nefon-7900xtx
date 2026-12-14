#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace hf {

// Subset of GGML tensor types needed for Inkling-2 GGUF loading.
enum class GgmlType : uint32_t {
    F32   = 0,
    F16   = 1,
    Q4_0  = 2,  // block_q4_0: 18 bytes per 32 elements (fp16 scale + 16 split-half nibble bytes)
    Q8_0  = 8,  // block_q8_0: 34 bytes per 32 elements (fp16 scale + 32 int8)
    Q4_K  = 12, // block_q4_K: 144 bytes per 256 elements (d, dmin, 12B scales, 128B nibbles)
    Q6_K  = 14, // block_q6_K: 210 bytes per 256 elements (128B ql, 64B qh, 16B scales, fp16 d)
    BF16  = 30,
    NVFP4 = 40, // block_nvfp4: 36 bytes per 64 elements (4 UE4M3 scales + 32 split-half E2M1 bytes)
};

struct GgufTensorInfo {
    std::string name;
    std::vector<int64_t> dims; // GGUF order: dims[0] is innermost (contiguous) dimension
    uint32_t type = 0;
    size_t data_offset = 0;    // absolute byte offset inside mmap'd GGUF file
    size_t nbytes = 0;
};

// Pure C++20 zero-copy POSIX mmap GGUF v3 reader.
class GgufLoader {
public:
    GgufLoader() = default;
    ~GgufLoader();

    GgufLoader(const GgufLoader&) = delete;
    GgufLoader& operator=(const GgufLoader&) = delete;

    void open(const std::string& path);
    void close();

    bool has_tensor(const std::string& name) const;
    const GgufTensorInfo& get_tensor(const std::string& name) const;
    const void* raw_ptr(const std::string& name) const;

    // Metadata queries (populated for scalar & string keys)
    std::string get_string(const std::string& key, const std::string& def = "") const;
    int64_t get_int(const std::string& key, int64_t def = 0) const;
    double get_float(const std::string& key, double def = 0.0) const;

    const std::unordered_map<std::string, GgufTensorInfo>& tensors() const { return tensors_; }

private:
    int fd_ = -1;
    void* addr_ = nullptr;
    size_t size_ = 0;
    size_t data_base_ = 0;

    std::unordered_map<std::string, std::string> kv_str_;
    std::unordered_map<std::string, int64_t> kv_int_;
    std::unordered_map<std::string, double> kv_flt_;
    std::unordered_map<std::string, GgufTensorInfo> tensors_;
};

// Bit-exact lossless repack of one row of GGUF block_nvfp4 (64 values = 4 UE4M3 scales + 32B split-half nibbles)
// into sequential E2M1 nibbles (cols/2 bytes) + E4M3FN scales (cols/16 bytes).
inline void repack_gguf_nvfp4_row(
    const uint8_t* src_row,
    uint8_t* dst_packed,
    uint8_t* dst_scales,
    int64_t cols) noexcept
{
    const int64_t n_blk64 = cols / 64;
    for (int64_t b = 0; b < n_blk64; ++b) {
        const uint8_t* blk = src_row + size_t(b) * 36;
        for (int s = 0; s < 4; ++s) {
            dst_scales[b * 4 + s] = blk[s] & 0x7Fu;
        }
        const uint8_t* qs = blk + 4;
        uint8_t* out = dst_packed + size_t(b) * 32;
        for (int s = 0; s < 4; ++s) {
            const uint8_t* sq = qs + s * 8;
            uint8_t* so = out + s * 8;
            so[0] = uint8_t((sq[0] & 0x0Fu) | ((sq[1] & 0x0Fu) << 4));
            so[1] = uint8_t((sq[2] & 0x0Fu) | ((sq[3] & 0x0Fu) << 4));
            so[2] = uint8_t((sq[4] & 0x0Fu) | ((sq[5] & 0x0Fu) << 4));
            so[3] = uint8_t((sq[6] & 0x0Fu) | ((sq[7] & 0x0Fu) << 4));
            so[4] = uint8_t(((sq[0] >> 4) & 0x0Fu) | (sq[1] & 0xF0u));
            so[5] = uint8_t(((sq[2] >> 4) & 0x0Fu) | (sq[3] & 0xF0u));
            so[6] = uint8_t(((sq[4] >> 4) & 0x0Fu) | (sq[5] & 0xF0u));
            so[7] = uint8_t(((sq[6] >> 4) & 0x0Fu) | (sq[7] & 0xF0u));
        }
    }
}

} // namespace hf
