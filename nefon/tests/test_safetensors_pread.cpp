#include "safetensors_pread.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <stdexcept>
#include <vector>

using hf::safetensors_detail::pread_tensor_exact;
using hf::safetensors_detail::pread_tensor_exact_with;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template <class F> void must_throw(F&& run, const char* message) {
    try { run(); } catch (const std::exception&) { return; }
    throw std::runtime_error(message);
}

int main() {
    try {
        const std::vector<unsigned char> source = [] {
            std::vector<unsigned char> out(1 << 16);
            for (size_t i = 0; i < out.size(); ++i)
                out[i] = static_cast<unsigned char>((i * 131 + (i >> 6) * 17) & 255);
            return out;
        }();
        std::vector<unsigned char> dest(8192, 0xBD);
        constexpr size_t base = 37;
        const size_t extent = dest.size() - 2;
        int steps = 0;
        size_t max_read = 0;
        pread_tensor_exact_with(dest.data() + 1, base, extent, source.size(), 1024, "injected shards",
            [&](void* target, size_t requested, off_t off) -> ssize_t {
                ++steps;
                max_read = std::max(max_read, requested);
                if (steps == 1) { errno = EINTR; return -1; }
                const size_t n = std::min<size_t>(127, requested);
                std::copy_n(source.data() + off, n, static_cast<unsigned char*>(target));
                return static_cast<ssize_t>(n);
            });
        require(steps > 60 && max_read == 1024, "bounded short reads were not exercised");
        require(dest.front() == 0xBD && dest.back() == 0xBD, "destination guards changed");
        require(std::equal(dest.begin() + 1, dest.end() - 1, source.begin() + base),
                "partial/EINTR reference bytes differ");

        int bad_calls = 0;
        auto bad = [&](void*, size_t, off_t) -> ssize_t { ++bad_calls; return 0; };
        must_throw([&] { pread_tensor_exact_with(dest.data(), source.size() + 1, 1,
                   source.size(), 512, "out of file", bad); }, "bad offset accepted");
        must_throw([&] { pread_tensor_exact_with(dest.data(), source.size() - 1,
                   SIZE_MAX, source.size(), 512, "overflow", bad); }, "overflow span accepted");
        require(bad_calls == 0, "invalid span reached read");

        char path[] = "nefon-pread-test.XXXXXX";
        int fd = mkstemp(path);
        require(fd >= 0, "mkstemp failed");
        struct Cleanup { int fd; const char* path; ~Cleanup(){ if (fd >= 0) ::close(fd); ::unlink(path); } };
        Cleanup clean{fd,path};
        require(::write(fd, source.data(), source.size()) == static_cast<ssize_t>(source.size()),
                "write source failed");
        const off_t original_position = ::lseek(fd, 3, SEEK_SET);

        // Unlink the original name and put different bytes at the same name.
        // The helper must read the original open descriptor, not resolve the path again.
        require(::unlink(path) == 0, "could not unlink original fixture");
        const int replacement = ::open(path, O_WRONLY | O_CREAT | O_EXCL, 0600);
        require(replacement >= 0, "failed to replace fixture");
        require(::write(replacement, dest.data(), dest.size()) == static_cast<ssize_t>(dest.size()),
                "write replacement failed");
        ::close(replacement);
        const off_t token_offset = 4093;
        pread_tensor_exact(fd, dest.data() + 1, token_offset, extent, source.size(), 4096, "same file descriptor");
        require(std::equal(dest.begin()+1, dest.end()-1, source.begin()+token_offset),
                "same FD bytes differ across page boundaries");
        require(::lseek(fd, 0, SEEK_CUR) == original_position, "pread changed shared file offset");
        require(::ftruncate(fd, token_offset + 2) == 0, "fixture truncate failed");
        must_throw([&] { pread_tensor_exact(fd, dest.data(), token_offset, 8, source.size(),
                   4, "truncated original"); }, "short/truncated file accepted");
        require(dest.front() == source[token_offset] && dest[1] == source[token_offset + 1],
                "valid prefix of a short read was not copied");
        std::puts("PASS: range/overflow, partial and EINTR, bounded chunks, raw bytes, same FD, truncation");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
