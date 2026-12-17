#include "arena_allocator.cuh"
#include "arena_sizing.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>

namespace hf {

StaticGpuArena::~StaticGpuArena() {
    release();
}

void StaticGpuArena::init(int device_id, size_t target_bytes, size_t driver_headroom_bytes, bool segmented) {
    release();
    device_id_ = device_id;
    HF_CUDA_CHECK(cudaSetDevice(device_id_));

    cudaDeviceProp prop{};
    HF_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id_));
#if defined(NEFON_USE_HIP)
    max_l2_persist_bytes_ = 0;
#else
    max_l2_persist_bytes_ = prop.persistingL2CacheMaxSize;
#endif

    size_t free_mem = 0, total_mem = 0;
    HF_CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));

#if defined(NEFON_USE_HIP) && defined(__linux__)
    use_global_vram_ = segmented && !prop.integrated;
    if (segmented && prop.integrated) driver_headroom_bytes = 320ULL << 20;
    if (use_global_vram_) {
        char bus_id[32]{};
        unsigned domain = 0, bus = 0, device = 0, function = 0;
        int consumed = 0;
        if (hipDeviceGetPCIBusId(bus_id, sizeof(bus_id), device_id_) == hipSuccess &&
            std::sscanf(bus_id, "%x:%x:%x.%x%n", &domain, &bus, &device, &function, &consumed) == 4 &&
            bus_id[consumed] == '\0' && domain <= 0xffff && bus <= 0xff && device <= 0x1f && function <= 7) {
            char path[96];
            std::snprintf(path, sizeof(path), "/sys/bus/pci/devices/%04x:%02x:%02x.%x/mem_info_vram_", domain, bus, device, function);
            vram_sysfs_ = path;
        }
    }
#endif
    headroom_ = driver_headroom_bytes;
    size_t max_safe = segmented ? safe_free() : ((free_mem > driver_headroom_bytes) ? (free_mem - driver_headroom_bytes) : 0);
    size_t alloc_bytes = std::min(target_bytes, max_safe);
    alloc_bytes = alloc_bytes & ~((1ULL << 20) - 1); // 1 MiB granularity

    if (alloc_bytes == 0 && !(segmented && target_bytes == SIZE_MAX)) {
        throw std::runtime_error("StaticGpuArena: insufficient free VRAM on GPU " +
                                 std::to_string(device_id_));
    }

    segmented_ = segmented;
    if (!segmented_) HF_CUDA_CHECK(cudaMalloc(&base_, alloc_bytes));
    capacity_ = segmented_ ? target_bytes : alloc_bytes;
    if (segmented_) {
        std::fprintf(stderr, "[Arena] GPU %d: initial safe free %.1f MiB (headroom %.1f MiB)\n", device_id_, double(alloc_bytes) / (1024.0 * 1024.0), double(driver_headroom_bytes) / (1024.0 * 1024.0));
        return;
    }
    offset_ = 0;
    frozen_ = false;

#if defined(NEFON_USE_HIP)
    std::fprintf(stderr,
                 "[Arena] GPU %d (%s, %s, %d CUs, integrated=%d): allocated static %.1f MiB / %.1f MiB total "
                 "(free before %.1f MiB)\n",
                 device_id_, prop.name, prop.gcnArchName, prop.multiProcessorCount, prop.integrated,
                 double(capacity_) / (1024.0 * 1024.0),
                 double(total_mem) / (1024.0 * 1024.0),
                 double(free_mem) / (1024.0 * 1024.0));
#else
    std::fprintf(stderr,
                 "[Arena] GPU %d (%s, sm_%d%d): allocated static %.1f MiB / %.1f MiB total "
                 "(free before %.1f MiB, L2 persist max %.2f MiB)\n",
                 device_id_, prop.name, prop.major, prop.minor,
                 double(capacity_) / (1024.0 * 1024.0),
                 double(total_mem) / (1024.0 * 1024.0),
                 double(free_mem) / (1024.0 * 1024.0),
                 double(max_l2_persist_bytes_) / (1024.0 * 1024.0));
#endif
}

void StaticGpuArena::release() {
    for (const auto& block : blocks_) {
        cudaSetDevice(device_id_);
        cudaFree(block.ptr);
    }
    blocks_.clear();
    physical_ = 0;
    vram_sysfs_.clear();
    vram_warning_printed_ = false;
    use_global_vram_ = false;
    segmented_ = false;
    if (base_ != nullptr) {
        cudaSetDevice(device_id_);
        cudaFree(base_);
        base_ = nullptr;
    }
    capacity_ = 0;
    offset_ = 0;
    frozen_ = false;
}

void* StaticGpuArena::alloc(size_t bytes, const char* tag, size_t alignment) {
    if (frozen_) {
        throw std::runtime_error(std::string("StaticGpuArena is frozen; attempted runtime alloc: ") + tag);
    }
    if (segmented_) {
        if (alignment > 256 || alignment == 0 || (alignment & (alignment - 1)) || bytes > SIZE_MAX - 255)
            throw std::runtime_error("StaticGpuArena: invalid size or alignment");
        for (auto& block : blocks_) {
            size_t pos = align_up(block.used, alignment);
            if (pos <= block.size && bytes <= block.size - pos) {
                block.used = pos + bytes;
                offset_ += bytes;
                return static_cast<uint8_t*>(block.ptr) + pos;
            }
        }
        const size_t safe = std::min(capacity_ - physical_, safe_free());
        size_t size = std::max(align_up(bytes, 256), size_t(16ULL << 20));
        if (size > safe) size = align_up(bytes, 256);
        if (size > safe)
            throw AllocationExhausted(std::string("StaticGpuArena protected-budget OOM on '") + tag + "'");
        void* ptr = nullptr;
        const auto status=cudaMalloc(&ptr,size);
        if(status!=cudaSuccess) {
            if(ptr) HF_CUDA_CHECK(cudaFree(ptr)); // not published to blocks_/physical_/offset_
            if(status==cudaErrorMemoryAllocation) {
                (void)cudaGetLastError();
                throw AllocationExhausted(std::string("StaticGpuArena driver allocation OOM on '")+tag+"'");
            }
            HF_CUDA_CHECK(status);
        }
        try { blocks_.push_back({ptr, size, bytes}); }
        catch (...) { cudaFree(ptr); throw; }
        physical_ += size;
        offset_ += bytes;
        return ptr;
    }
    size_t aligned_off = align_up(offset_, alignment);
    size_t next = aligned_off + bytes;
    if (next > capacity_) {
        throw std::runtime_error(std::string("StaticGpuArena OOM on '") + tag + "': need " +
                                 std::to_string(bytes / (1024.0 * 1024.0)) + " MiB, only " +
                                 std::to_string((capacity_ - aligned_off) / (1024.0 * 1024.0)) + " MiB left");
    }
    offset_ = next;
    return static_cast<uint8_t*>(base_) + aligned_off;
}

size_t StaticGpuArena::safe_free(size_t* effective_reserve) const {
    size_t free_mem = 0, total_mem = 0;
    HF_CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
#if defined(NEFON_USE_HIP) && defined(__linux__)
    uint64_t total = 0, used = 0;
    bool valid = false;
    if (!vram_sysfs_.empty()) {
        std::ifstream total_file(vram_sysfs_ + "total"), used_file(vram_sysfs_ + "used");
        valid = bool(total_file >> total) && bool(used_file >> used) && total > 0 &&
                total <= std::numeric_limits<size_t>::max() && used <= total;
    }
    if (use_global_vram_ && !valid && !vram_warning_printed_) {
        std::fprintf(stderr, "[Arena] Warning: global AMD VRAM statistics unavailable; using a larger fallback reserve.\n");
        vram_warning_printed_ = true;
    }
    if (effective_reserve) *effective_reserve = use_global_vram_ && !valid ? (1536ULL << 20) : headroom_;
    return arena_safe_free(free_mem, static_cast<size_t>(total), static_cast<size_t>(used), use_global_vram_, valid, headroom_);
#else
    if (effective_reserve) *effective_reserve = headroom_;
    return free_mem > headroom_ ? free_mem - headroom_ : 0;
#endif
}

size_t StaticGpuArena::capacity() const {
    return segmented_ ? arena_segmented_capacity(capacity_, physical_, safe_free()) : capacity_;
}

size_t StaticGpuArena::largest_available(Availability* receipt) const {
    if (!segmented_) return remaining();
    size_t reserve = 0;
    const size_t safe = safe_free(receipt ? &reserve : nullptr);
    const size_t fresh = std::min(capacity_ - physical_, safe) & ~size_t(255);
    size_t tail = 0;
    for (const auto& block : blocks_) tail = std::max(tail, block.size - align_up(block.used, 256));
    if (receipt) *receipt = {safe, fresh, tail, reserve};
    return std::max(fresh, tail);
}

void* StaticGpuArena::alloc_remaining(size_t* out_bytes, const char* tag, size_t alignment) {
    if (frozen_) {
        throw std::runtime_error(std::string("StaticGpuArena is frozen; attempted alloc_remaining: ") + tag);
    }
    if (segmented_) throw std::runtime_error("StaticGpuArena: alloc_remaining requires a contiguous arena");
    size_t aligned_off = align_up(offset_, alignment);
    if (aligned_off >= capacity_) {
        *out_bytes = 0;
        return nullptr;
    }
    size_t avail = capacity_ - aligned_off;
    offset_ = capacity_;
    *out_bytes = avail;
    std::fprintf(stderr, "[Arena] Claimed remaining %.2f MiB for '%s'\n",
                 double(avail) / (1024.0 * 1024.0), tag);
    return static_cast<uint8_t*>(base_) + aligned_off;
}

void StaticGpuArena::enable_l2_persistence(size_t window_bytes) {
#if defined(NEFON_USE_HIP)
    (void)window_bytes;
#else
    if (max_l2_persist_bytes_ == 0) return;
    size_t sz = std::min(window_bytes, max_l2_persist_bytes_);
    HF_CUDA_CHECK(cudaSetDevice(device_id_));
    HF_CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, sz));
#endif
}

void StaticGpuArena::pin_l2_buffer(cudaStream_t stream, void* ptr, size_t bytes, float hit_ratio) {
#if defined(NEFON_USE_HIP)
    (void)stream; (void)ptr; (void)bytes; (void)hit_ratio;
#else
    if (max_l2_persist_bytes_ == 0 || bytes == 0) return;
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = ptr;
    attr.accessPolicyWindow.num_bytes = std::min(bytes, max_l2_persist_bytes_);
    attr.accessPolicyWindow.hitRatio = hit_ratio;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    HF_CUDA_CHECK(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr));
#endif
}

void StaticGpuArena::reset_l2_policy(cudaStream_t stream) {
#if defined(NEFON_USE_HIP)
    (void)stream;
#else
    if (max_l2_persist_bytes_ == 0) return;
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.num_bytes = 0;
    HF_CUDA_CHECK(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr));
    HF_CUDA_CHECK(cudaCtxResetPersistingL2Cache());
#endif
}

} // namespace hf
