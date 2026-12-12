#include "safetensors_loader.hpp"
#include "arena_allocator.cuh"
#include "hyperfold_config.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <thread>

#include "json.hpp"

namespace fs = std::filesystem;

namespace hf {

SafetensorsLoader::~SafetensorsLoader() {
    close();
}

void SafetensorsLoader::close() {
    if (h_stage_ != nullptr) {
        cudaFreeHost(h_stage_);
        h_stage_ = nullptr;
    }
    for (auto& f : files_) {
        if (f.addr != nullptr && f.addr != MAP_FAILED) {
            munmap(f.addr, f.size);
        }
        if (f.fd >= 0) {
            ::close(f.fd);
        }
    }
    files_.clear();
    tensors_.clear();
}

void SafetensorsLoader::add_file(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("SafetensorsLoader: failed to open " + path);
    }
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < 8) {
        ::close(fd);
        throw std::runtime_error("SafetensorsLoader: invalid file size " + path);
    }
    size_t fsize = static_cast<size_t>(st.st_size);
    void* addr = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    if (addr == MAP_FAILED) {
        ::close(fd);
        throw std::runtime_error("SafetensorsLoader: mmap failed for " + path);
    }

    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, addr, sizeof(uint64_t));
    if (8 + hdr_len > fsize) {
        munmap(addr, fsize);
        ::close(fd);
        throw std::runtime_error("SafetensorsLoader: corrupt header length in " + path);
    }

    const char* hdr_ptr = static_cast<const char*>(addr) + 8;
    auto j = nlohmann::json::parse(hdr_ptr, hdr_ptr + hdr_len);
    const size_t data_base = 8 + static_cast<size_t>(hdr_len);

    int fidx = static_cast<int>(files_.size());
    files_.push_back(MappedFile{path, fd, addr, fsize});

    for (auto it = j.begin(); it != j.end(); ++it) {
        if (it.key() == "__metadata__") continue;
        const auto& val = it.value();
        TensorInfo info;
        info.name = it.key();
        info.dtype = val.at("dtype").get<std::string>();
        info.shape = val.at("shape").get<std::vector<int64_t>>();
        auto offs = val.at("data_offsets").get<std::vector<size_t>>();
        info.file_idx = fidx;
        info.data_offset = data_base + offs[0];
        info.nbytes = offs[1] - offs[0];
        tensors_.emplace(info.name, std::move(info));
    }
}

void SafetensorsLoader::open_directory(const std::string& model_dir) {
    close();
    std::vector<std::string> shard_paths;
    for (const auto& entry : fs::directory_iterator(model_dir)) {
        if (!entry.is_regular_file()) continue;
        std::string fname = entry.path().filename().string();
        if (fname.ends_with(".safetensors")) {
            shard_paths.push_back(entry.path().string());
        }
    }
    std::sort(shard_paths.begin(), shard_paths.end());
    if (shard_paths.empty()) {
        throw std::runtime_error("SafetensorsLoader: no .safetensors files in " + model_dir);
    }
    for (const auto& p : shard_paths) {
        add_file(p);
    }
    HF_CUDA_CHECK(cudaHostAlloc(&h_stage_, STAGE_BYTES, cudaHostAllocDefault));
    std::fprintf(stderr, "[Loader] Indexed %zu safetensors files (%zu tensors) from %s\n",
                 files_.size(), tensors_.size(), model_dir.c_str());
}

bool SafetensorsLoader::has_tensor(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
}

const TensorInfo& SafetensorsLoader::get_info(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::runtime_error("SafetensorsLoader: missing tensor '" + name + "'");
    }
    return it->second;
}

const void* SafetensorsLoader::raw_ptr(const std::string& name) const {
    const auto& info = get_info(name);
    const auto& f = files_[static_cast<size_t>(info.file_idx)];
    return static_cast<const uint8_t*>(f.addr) + info.data_offset;
}

void SafetensorsLoader::copy_to_host(const std::string& name, void* dst, size_t expected_bytes) const {
    const auto& info = get_info(name);
    if (expected_bytes != 0 && info.nbytes != expected_bytes) {
        throw std::runtime_error("SafetensorsLoader: size mismatch for '" + name + "': got " +
                                 std::to_string(info.nbytes) + ", expected " + std::to_string(expected_bytes));
    }
    std::memcpy(dst, raw_ptr(name), info.nbytes);
}

void SafetensorsLoader::copy_to_gpu(const std::string& name, void* d_dst, size_t expected_bytes,
                                    cudaStream_t stream) const {
    const auto& info = get_info(name);
    if (expected_bytes != 0 && info.nbytes != expected_bytes) {
        throw std::runtime_error("SafetensorsLoader: GPU size mismatch for '" + name + "': got " +
                                 std::to_string(info.nbytes) + ", expected " + std::to_string(expected_bytes));
    }
    const uint8_t* src = static_cast<const uint8_t*>(raw_ptr(name));
    uint8_t* dst = static_cast<uint8_t*>(d_dst);
    size_t remaining = info.nbytes;
    size_t off = 0;
    while (remaining > 0) {
        size_t chunk = std::min(remaining, STAGE_BYTES);
        std::memcpy(h_stage_, src + off, chunk);
        HF_CUDA_CHECK(cudaMemcpyAsync(dst + off, h_stage_, chunk, cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        off += chunk;
        remaining -= chunk;
    }
}

static inline uint16_t f32_to_f16_bits_cpu(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = static_cast<int>((u >> 23) & 0xFFu) - 127;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7BFFu);
    if (exp < -14) {
        if (exp < -24) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        uint32_t sh = static_cast<uint32_t>(14 - exp);
        return static_cast<uint16_t>(sign | (mant >> sh));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 15) << 10) | (mant >> 13));
}

void SafetensorsLoader::load_ngram_shards_to_host(int16_t* dst_base, size_t dst_bytes, int ple_format) const {
    const std::string pfx = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_";
    if (ple_format == 3) {
        const size_t expected = static_cast<size_t>(ModelConfig::PLE_TOTAL_ROWS) * ModelConfig::PLE_K8_ROW_BYTES;
        if (expected > dst_bytes) {
            throw std::runtime_error("SafetensorsLoader: ngram_table HugePage buffer too small for EXL3-8bpw");
        }
        size_t total_copied = 0;
        for (int s = 0; s < ModelConfig::PLE_NGRAM_SHARDS; ++s) {
            const std::string key = pfx + std::to_string(s) + ".trellis";
            const auto& info = get_info(key);
            if (info.dtype != "I16" || info.shape.size() != 2 ||
                info.shape[0] != ModelConfig::PLE_SHARD_ROWS || info.shape[1] != ModelConfig::PLE_K8_ROW_WORDS ||
                info.nbytes != static_cast<size_t>(ModelConfig::PLE_SHARD_ROWS) * ModelConfig::PLE_K8_ROW_BYTES) {
                throw std::runtime_error("SafetensorsLoader: unexpected EXL3-8bpw ngram shard layout for " + key);
            }
            std::memcpy(reinterpret_cast<uint8_t*>(dst_base) + total_copied, raw_ptr(key), info.nbytes);
            total_copied += info.nbytes;
        }
        if (total_copied != expected) {
            throw std::runtime_error("SafetensorsLoader: EXL3-8bpw ngram shard byte count mismatch");
        }
        std::fprintf(stderr, "[Loader] Loaded 128 EXL3-8bpw mul1 ngram shards (%.2f GiB) into 2MB HugePages\n",
                     double(total_copied) / double(1ULL << 30));
        return;
    }
    if (ple_format == 2) {
        // On-the-fly multithreaded BF16 -> per-row symmetric INT8 + FP16 scale (132 B/row = 19.67 GiB!)
        const size_t expected = static_cast<size_t>(ModelConfig::PLE_TOTAL_ROWS) * ModelConfig::PLE_Q8_ROW_BYTES;
        if (expected > dst_bytes) {
            throw std::runtime_error("SafetensorsLoader: ngram_table HugePage buffer too small for Q8");
        }
        std::vector<const uint16_t*> shard_ptrs(ModelConfig::PLE_NGRAM_SHARDS);
        std::vector<size_t> shard_rows(ModelConfig::PLE_NGRAM_SHARDS);
        std::vector<size_t> shard_row_off(ModelConfig::PLE_NGRAM_SHARDS);
        size_t cum_rows = 0;
        for (int s = 0; s < ModelConfig::PLE_NGRAM_SHARDS; ++s) {
            std::string key = pfx + std::to_string(s) + ".weight";
            const auto& info = get_info(key);
            shard_ptrs[s] = static_cast<const uint16_t*>(raw_ptr(key));
            shard_rows[s] = info.nbytes / (ModelConfig::PLE_HEAD_DIM * 2);
            shard_row_off[s] = cum_rows;
            cum_rows += shard_rows[s];
        }

        const unsigned n_threads = std::min(16u, std::max(1u, std::thread::hardware_concurrency()));
        std::atomic<int> next_shard{0};
        uint8_t* dst_u8 = reinterpret_cast<uint8_t*>(dst_base);
        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        for (unsigned t = 0; t < n_threads; ++t) {
            workers.emplace_back([&]() {
                while (true) {
                    int s = next_shard.fetch_add(1, std::memory_order_relaxed);
                    if (s >= ModelConfig::PLE_NGRAM_SHARDS) break;
                    const uint16_t* src = shard_ptrs[s];
                    const size_t nrows = shard_rows[s];
                    uint8_t* out_row = dst_u8 + shard_row_off[s] * ModelConfig::PLE_Q8_ROW_BYTES;
                    float vals[ModelConfig::PLE_HEAD_DIM];
                    for (size_t r = 0; r < nrows; ++r) {
                        const uint16_t* bf = src + r * ModelConfig::PLE_HEAD_DIM;
                        float max_abs = 0.0f;
                        for (int d = 0; d < ModelConfig::PLE_HEAD_DIM; ++d) {
                            uint32_t u = static_cast<uint32_t>(bf[d]) << 16;
                            float v = 0.0f;
                            std::memcpy(&v, &u, 4);
                            vals[d] = v;
                            float av = std::fabs(v);
                            if (av > max_abs) max_abs = av;
                        }
                        float scale = (max_abs > 1e-12f) ? (max_abs / 127.0f) : 1.0f;
                        uint16_t sc_h = f32_to_f16_bits_cpu(scale);
                        // Reconstruct exact fp16 scale for quantization accuracy
                        float inv_scale = (max_abs > 1e-12f) ? (127.0f / max_abs) : 0.0f;
                        uint8_t* dst = out_row + r * ModelConfig::PLE_Q8_ROW_BYTES;
                        std::memcpy(dst, &sc_h, 2);
                        dst[2] = 0; dst[3] = 0;
                        int8_t* qdst = reinterpret_cast<int8_t*>(dst + 4);
                        for (int d = 0; d < ModelConfig::PLE_HEAD_DIM; ++d) {
                            int q = static_cast<int>(std::lrintf(vals[d] * inv_scale));
                            if (q > 127) q = 127;
                            else if (q < -127) q = -127;
                            qdst[d] = static_cast<int8_t>(q);
                        }
                    }
                }
            });
        }
        for (auto& w : workers) w.join();
        std::fprintf(stderr, "[Loader] Quantized 128 BF16 ngram shards -> Q8 on-the-fly (%.2f GiB, %u threads)\n",
                     double(expected) / double(1ULL << 30), n_threads);
        return;
    }

    const std::string sfx = (ple_format == 1) ? ".weight" : ".trellis";
    size_t total_copied = 0;
    for (int s = 0; s < ModelConfig::PLE_NGRAM_SHARDS; ++s) {
        std::string key = pfx + std::to_string(s) + sfx;
        const auto& info = get_info(key);
        if (total_copied + info.nbytes > dst_bytes) {
            throw std::runtime_error("SafetensorsLoader: ngram_table HugePage buffer too small");
        }
        std::memcpy(reinterpret_cast<uint8_t*>(dst_base) + total_copied, raw_ptr(key), info.nbytes);
        total_copied += info.nbytes;
    }
    std::fprintf(stderr, "[Loader] Loaded 128 %s ngram shards (%.2f GiB) into 2MB HugePages\n",
                 (ple_format == 1) ? "BF16" : "EXL3-4bpw",
                 double(total_copied) / double(1ULL << 30));
}

} // namespace hf
