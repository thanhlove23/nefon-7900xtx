#pragma once

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <sys/types.h>
#include <unistd.h>

namespace hf::safetensors_detail {

template <class Read>
inline void pread_tensor_exact_with(void* dst, size_t offset, size_t bytes, size_t file_bytes,
                                    size_t max_read, std::string_view name, Read&& read) {
    const auto off_limit = static_cast<uintmax_t>(std::numeric_limits<off_t>::max());
    if (!max_read || max_read > static_cast<size_t>(std::numeric_limits<ssize_t>::max()) ||
        offset > file_bytes || bytes > file_bytes - offset ||
        static_cast<uintmax_t>(offset) > off_limit || static_cast<uintmax_t>(bytes) > off_limit - offset ||
        (bytes && !dst)) {
        throw std::runtime_error("SafetensorsLoader: invalid pread range for '" + std::string(name) + "'");
    }

    auto* out = static_cast<unsigned char*>(dst);
    while (bytes != 0) {
        const size_t want = std::min(bytes, max_read);
        const ssize_t n = read(out, want, static_cast<off_t>(offset));
        if (n < 0) {
            const int error = errno;
            if (error == EINTR) continue;
            throw std::system_error(error, std::generic_category(),
                                    "SafetensorsLoader: pread '" + std::string(name) + "'");
        }
        if (n == 0 || static_cast<size_t>(n) > want) {
            throw std::runtime_error("SafetensorsLoader: short pread for '" + std::string(name) + "'");
        }
        out += n;
        offset += static_cast<size_t>(n);
        bytes -= static_cast<size_t>(n);
    }
}

inline void pread_tensor_exact(int fd, void* dst, size_t offset, size_t bytes, size_t file_bytes,
                               size_t max_read, std::string_view name) {
    pread_tensor_exact_with(dst, offset, bytes, file_bytes, max_read, name,
        [fd](void* p, size_t len, off_t file_offset) {
            return ::pread(fd, p, len, file_offset);
        });
}

} // namespace hf::safetensors_detail
