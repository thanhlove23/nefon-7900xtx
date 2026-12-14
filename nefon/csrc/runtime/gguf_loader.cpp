#include "gguf_loader.hpp"

#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace hf {

namespace {

class MemReader {
public:
    MemReader(const uint8_t* base, size_t size) : base_(base), size_(size) {}

    template <typename T>
    T read() {
        if (pos_ + sizeof(T) > size_) {
            throw std::runtime_error("GgufLoader: unexpected EOF");
        }
        T val;
        std::memcpy(&val, base_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return val;
    }

    std::string read_str() {
        uint64_t len = read<uint64_t>();
        if (pos_ + len > size_) {
            throw std::runtime_error("GgufLoader: string exceeds file size");
        }
        std::string s(reinterpret_cast<const char*>(base_ + pos_), size_t(len));
        pos_ += size_t(len);
        return s;
    }

    void skip(size_t n) {
        if (pos_ + n > size_) {
            throw std::runtime_error("GgufLoader: skip exceeds file size");
        }
        pos_ += n;
    }

    size_t pos() const { return pos_; }

private:
    const uint8_t* base_;
    size_t size_;
    size_t pos_ = 0;
};

void skip_gguf_value(MemReader& r, uint32_t vtype) {
    switch (vtype) {
        case 0: case 1: case 7: r.skip(1); break;
        case 2: case 3: r.skip(2); break;
        case 4: case 5: case 6: r.skip(4); break;
        case 10: case 11: case 12: r.skip(8); break;
        case 8: (void)r.read_str(); break;
        case 9: {
            uint32_t elem_type = r.read<uint32_t>();
            uint64_t count = r.read<uint64_t>();
            if (elem_type == 0 || elem_type == 1 || elem_type == 7) {
                r.skip(size_t(count));
            } else if (elem_type == 2 || elem_type == 3) {
                r.skip(size_t(count) * 2);
            } else if (elem_type == 4 || elem_type == 5 || elem_type == 6) {
                r.skip(size_t(count) * 4);
            } else if (elem_type == 10 || elem_type == 11 || elem_type == 12) {
                r.skip(size_t(count) * 8);
            } else {
                for (uint64_t i = 0; i < count; ++i) skip_gguf_value(r, elem_type);
            }
            break;
        }
        default:
            throw std::runtime_error("GgufLoader: unknown KV value type " + std::to_string(vtype));
    }
}

size_t ggml_nbytes(uint32_t type, size_t nelems) {
    switch (type) {
        case uint32_t(GgmlType::F32):   return nelems * 4;
        case uint32_t(GgmlType::F16):   return nelems * 2;
        case uint32_t(GgmlType::Q4_0):  return (nelems / 32) * 18;
        case uint32_t(GgmlType::Q8_0):  return (nelems / 32) * 34;
        case uint32_t(GgmlType::Q4_K):  return (nelems / 256) * 144;
        case uint32_t(GgmlType::Q6_K):  return (nelems / 256) * 210;
        case uint32_t(GgmlType::BF16):  return nelems * 2;
        case uint32_t(GgmlType::NVFP4): return (nelems / 64) * 36;
        default: return 0; // computed from next offset if unknown
    }
}

} // namespace

GgufLoader::~GgufLoader() {
    close();
}

void GgufLoader::close() {
    if (addr_ && addr_ != MAP_FAILED) {
        munmap(addr_, size_);
    }
    addr_ = nullptr;
    size_ = 0;
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    kv_str_.clear();
    kv_int_.clear();
    kv_flt_.clear();
    tensors_.clear();
}

void GgufLoader::open(const std::string& path) {
    close();

    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        throw std::runtime_error("GgufLoader: failed to open " + path);
    }
    struct stat st{};
    if (fstat(fd_, &st) != 0 || st.st_size < 24) {
        ::close(fd_);
        fd_ = -1;
        throw std::runtime_error("GgufLoader: invalid file " + path);
    }
    size_ = size_t(st.st_size);
    addr_ = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (addr_ == MAP_FAILED) {
        addr_ = nullptr;
        ::close(fd_);
        fd_ = -1;
        throw std::runtime_error("GgufLoader: mmap failed for " + path);
    }

    MemReader r(static_cast<const uint8_t*>(addr_), size_);
    uint32_t magic = r.read<uint32_t>();
    if (magic != 0x46554747u) { // "GGUF"
        close();
        throw std::runtime_error("GgufLoader: bad magic in " + path);
    }
    uint32_t version = r.read<uint32_t>();
    if (version < 2 || version > 3) {
        close();
        throw std::runtime_error("GgufLoader: unsupported GGUF version " + std::to_string(version));
    }
    uint64_t n_tensors = r.read<uint64_t>();
    uint64_t n_kv = r.read<uint64_t>();

    // Parse KV metadata
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = r.read_str();
        uint32_t vt = r.read<uint32_t>();
        switch (vt) {
            case 0: kv_int_[key] = int64_t(r.read<uint8_t>()); break;
            case 1: kv_int_[key] = int64_t(r.read<int8_t>()); break;
            case 2: kv_int_[key] = int64_t(r.read<uint16_t>()); break;
            case 3: kv_int_[key] = int64_t(r.read<int16_t>()); break;
            case 4: kv_int_[key] = int64_t(r.read<uint32_t>()); break;
            case 5: kv_int_[key] = int64_t(r.read<int32_t>()); break;
            case 6: kv_flt_[key] = double(r.read<float>()); break;
            case 7: kv_int_[key] = int64_t(r.read<uint8_t>() != 0); break;
            case 8: kv_str_[key] = r.read_str(); break;
            case 10: kv_int_[key] = int64_t(r.read<uint64_t>()); break;
            case 11: kv_int_[key] = r.read<int64_t>(); break;
            case 12: kv_flt_[key] = r.read<double>(); break;
            case 9: skip_gguf_value(r, 9); break;
            default: skip_gguf_value(r, vt); break;
        }
    }

    // Parse tensor directory
    std::vector<GgufTensorInfo> list;
    list.reserve(size_t(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensorInfo ti;
        ti.name = r.read_str();
        uint32_t nd = r.read<uint32_t>();
        ti.dims.resize(nd);
        size_t ne = 1;
        for (uint32_t d = 0; d < nd; ++d) {
            ti.dims[d] = int64_t(r.read<uint64_t>());
            ne *= size_t(ti.dims[d]);
        }
        ti.type = r.read<uint32_t>();
        ti.data_offset = size_t(r.read<uint64_t>()); // relative to data_base_
        ti.nbytes = ggml_nbytes(ti.type, ne);
        list.push_back(std::move(ti));
    }

    const size_t align = size_t(get_int("general.alignment", 32));
    data_base_ = (r.pos() + align - 1) & ~(align - 1);

    for (auto& ti : list) {
        ti.data_offset += data_base_;
        tensors_[ti.name] = std::move(ti);
    }

    std::printf("[GgufLoader] Opened %s (v%u, %zu tensors, arch=%s)\n",
                path.c_str(), version, tensors_.size(), get_string("general.architecture", "unknown").c_str());
}

bool GgufLoader::has_tensor(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
}

const GgufTensorInfo& GgufLoader::get_tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::runtime_error("GgufLoader: tensor not found: " + name);
    }
    return it->second;
}

const void* GgufLoader::raw_ptr(const std::string& name) const {
    const auto& ti = get_tensor(name);
    return static_cast<const uint8_t*>(addr_) + ti.data_offset;
}

std::string GgufLoader::get_string(const std::string& key, const std::string& def) const {
    auto it = kv_str_.find(key);
    return (it != kv_str_.end()) ? it->second : def;
}

int64_t GgufLoader::get_int(const std::string& key, int64_t def) const {
    auto it = kv_int_.find(key);
    return (it != kv_int_.end()) ? it->second : def;
}

double GgufLoader::get_float(const std::string& key, double def) const {
    auto it = kv_flt_.find(key);
    return (it != kv_flt_.end()) ? it->second : def;
}

} // namespace hf
