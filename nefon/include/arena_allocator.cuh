#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <optional>
#include "w5_vram_trim.hpp"
#include <stdexcept>
#include <string>
#include <vector>

#define HF_CUDA_CHECK(call)                                                      \
    do {                                                                         \
        cudaError_t _err = (call);                                               \
        if (_err != cudaSuccess) {                                               \
            throw std::runtime_error(std::string("CUDA error at ") + __FILE__ +  \
                                     ":" + std::to_string(__LINE__) + " (" +     \
                                     #call + "): " + cudaGetErrorString(_err));  \
        }                                                                        \
    } while (0)

namespace hf {

inline constexpr size_t align_up(size_t val, size_t alignment = 256) {
    return (val + alignment - 1) & ~(alignment - 1);
}

// Single contiguous static GPU VRAM arena (zero runtime cudaMalloc after init).
// Supports sub-arena partitioning and sm_86 4.5 MiB L2 persistence window pinning.
class StaticGpuArena {
public:
    struct AllocationExhausted : std::runtime_error { using std::runtime_error::runtime_error; };
    StaticGpuArena() = default;
    ~StaticGpuArena();

    StaticGpuArena(const StaticGpuArena&) = delete;
    StaticGpuArena& operator=(const StaticGpuArena&) = delete;

    // Allocates `total_bytes` (or auto-caps to free_vram - driver_headroom_bytes).
    void init(int device_id, size_t target_bytes, size_t driver_headroom_bytes = 320ULL << 20, bool segmented = false);
    void release();

    // Bump-allocate a 256-byte aligned slice from the static arena.
    void* alloc(size_t bytes, const char* tag = "anon", size_t alignment = 256);

    template <typename T>
    T* alloc_typed(size_t count, const char* tag = "typed", size_t alignment = 256) {
        return static_cast<T*>(alloc(count * sizeof(T), tag, alignment));
    }

    // Claims ALL remaining bytes in the arena (used for Dedicated QSA KV Cache Pool).
    void* alloc_remaining(size_t* out_bytes, const char* tag = "qsa_kv_pool", size_t alignment = 256);

    // Freeze arena: any further alloc() throws to guarantee zero runtime allocation.
    void freeze() { frozen_ = true; }

    // Configure sm_86 persisting L2 window (up to 4.5 MiB on RTX 3090).
    void enable_l2_persistence(size_t window_bytes = (45ULL << 20) / 10);
    void pin_l2_buffer(cudaStream_t stream, void* ptr, size_t bytes, float hit_ratio = 1.0f);
    void reset_l2_policy(cudaStream_t stream);

    void* base() const { return base_; }
    size_t capacity() const;
    size_t physical_capacity() const { return segmented_ ? physical_ : capacity_; }
    struct Availability {
        size_t safe_free_bytes = 0;
        size_t fresh_segment_budget_bytes = 0;
        size_t largest_owned_tail_bytes = 0;
        size_t reserve_bytes = 0;
    };
    size_t largest_available(Availability* receipt = nullptr) const;
    size_t used() const { return offset_; }
    size_t remaining() const { return capacity() - offset_; }
    int device_id() const { return device_id_; }
    size_t max_l2_persist_bytes() const { return max_l2_persist_bytes_; }

private:
    size_t safe_free(size_t* effective_reserve = nullptr) const;
    struct Block { void* ptr; size_t size; size_t used; };
    std::string vram_sysfs_;
    mutable bool vram_warning_printed_ = false;
    bool use_global_vram_ = false;
    std::vector<Block> blocks_;
    size_t physical_ = 0;
    size_t headroom_ = 0;
    bool segmented_ = false;
    int device_id_ = 0;
    void* base_ = nullptr;
    size_t capacity_ = 0;
    size_t offset_ = 0;
    size_t max_l2_persist_bytes_ = 0;
    bool frozen_ = false;
};

// Simple linear bump allocator over a pre-allocated scratch partition (reset per step, zero cudaMalloc).
// Bounds apply only while the owning engine is executing on this host thread.
class ScopedScratchRange {
public:
    ScopedScratchRange(void* base,size_t bytes,size_t* peak=nullptr,const w5_trim::WorkOwnership* owner=nullptr)
        : previous_(current_) {
        const auto addr=reinterpret_cast<uintptr_t>(base);
        if (!base && current_.owner)
            throw std::runtime_error("W5 diagnostic scope cannot hide registered work");
        if (base && !owner) owner=current_.owner;
        if (owner) {
            owner->require(addr,bytes);
            if (current_.owner && owner!=current_.owner)
                throw std::runtime_error("W5 diagnostic child changed ownership registry");
            if (current_.owner && (!contains(base) || bytes>current_.bytes-(addr-current_.base)))
                throw std::runtime_error("W5 diagnostic span escaped its active child");
            if (!peak) peak=current_.peak;
        }
        current_={addr,base?bytes:0,peak,owner};
    }
    ~ScopedScratchRange() { current_ = previous_; }
    ScopedScratchRange(const ScopedScratchRange&)=delete;
    ScopedScratchRange& operator=(const ScopedScratchRange&)=delete;
    static bool checked() {return current_.owner!=nullptr;}
    static std::optional<ScopedScratchRange> covered_child(void* base,size_t bytes) {
        if (!checked()) return std::nullopt;
        return std::optional<ScopedScratchRange>(std::in_place,base,bytes);
    }
    static size_t limit(void* base, size_t capacity) {
        const auto address = reinterpret_cast<uintptr_t>(base);
        if (current_.owner) {
            current_.owner->require(address,1);
            if (!contains(base) || address-current_.base==current_.bytes)
                throw std::runtime_error("W5 diagnostic scratch base escaped its active child");
        }
        if (current_.bytes && address >= current_.base && address - current_.base <= current_.bytes) {
            const size_t remaining = current_.bytes - (address - current_.base);
            return capacity < remaining ? capacity : remaining;
        }
        return capacity;
    }
    static bool contains(void* base) {
        const auto address = reinterpret_cast<uintptr_t>(base);
        return current_.bytes && address >= current_.base && address - current_.base <= current_.bytes;
    }
    static void observe(void* base,size_t end) {
        const auto addr=reinterpret_cast<uintptr_t>(base);
        if (current_.owner) current_.owner->require(addr,end);
        if (!contains(base)) {
            if (current_.owner) throw std::runtime_error("W5 diagnostic access escaped its active child");
            return;
        }
        if (!current_.owner && !current_.peak) return;
        if (end>current_.bytes-(addr-current_.base))
            throw std::runtime_error("W5 scratch span exceeds active partition");
        const size_t off=addr-(current_.owner?current_.owner->work.begin:current_.base);
        if (current_.peak && off+end>*current_.peak) *current_.peak=off+end;
    }
private:
    struct Range {uintptr_t base; size_t bytes; size_t* peak; const w5_trim::WorkOwnership* owner;};
    inline static thread_local Range current_ = {0,0,nullptr,nullptr};
    Range previous_;
};

class ScratchBumpAllocator {
public:
    ScratchBumpAllocator() = default;
    ScratchBumpAllocator(void* base, size_t capacity) : base_(static_cast<uint8_t*>(base)), capacity_(ScopedScratchRange::limit(base, capacity)) {}

    void init(void* base, size_t capacity) {
        base_ = static_cast<uint8_t*>(base);
        capacity_ = ScopedScratchRange::limit(base, capacity);
        offset_ = 0;
        high_water_ = 0;
    }

    void reset() { offset_ = 0; }

    void* alloc(size_t bytes, size_t alignment = 256) {
        size_t aligned_off = align_up(offset_, alignment);
        size_t next = aligned_off + bytes;
        if (next > capacity_) {
            throw std::runtime_error("ScratchBumpAllocator overflow: need " + std::to_string(next) +
                                     " bytes, capacity " + std::to_string(capacity_));
        }
        ScopedScratchRange::observe(base_,next);
        offset_ = next;
        if (offset_ > high_water_) high_water_ = offset_;
        return base_ + aligned_off;
    }

    template <typename T>
    T* alloc_typed(size_t count, size_t alignment = 256) {
        return static_cast<T*>(alloc(count * sizeof(T), alignment));
    }

    size_t used() const { return offset_; }
    size_t high_water() const { return high_water_; }
    size_t capacity() const { return capacity_; }

private:
    uint8_t* base_ = nullptr;
    size_t capacity_ = 0;
    size_t offset_ = 0;
    size_t high_water_ = 0;
};

} // namespace hf
