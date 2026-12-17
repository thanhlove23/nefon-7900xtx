#pragma once

#include <cuda_runtime.h>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "hyperfold_config.hpp"
#include "kernel_contract.cuh"
#include "prefix_hash.hpp"
#include "prefix_disk_spill.hpp"

namespace hf {

struct Tier2ColdKvPool;

// Pure C++20 BLAKE3-128 rolling prefix hash over 2,048-token blocks
Hash128 blake3_128_chain(const Hash128& parent, const int64_t* tokens, int count);

// 24 GiB 2MB-HugePage Host DRAM Prefix Imprint Ring Cache
// Stores deduplicated 2,048-token QSA KV chunks (22.5 MiB each) + 61.56 MiB recurrent
// state imprints (30x GDN FP32 + 30x GDN conv + 1x PLE conv + 10x QSA idx_raw).
// Restores a 64K-token prefix in <= 35 ms via overlapped contiguous PCIe Gen4 DMA + GPU scatter!
class PrefixRingCache {
public:
    static constexpr int BLOCK_TOKENS = 2048; // 8 QSA pages of 256 tokens
    static constexpr int BLOCK_PAGES  = BLOCK_TOKENS / QsaPagedKvCache::PAGE_SIZE; // 8
    static constexpr int BLOCK_IDX_BLKS = BLOCK_TOKENS / ModelConfig::QSA_IDX_COMPRESS; // 512

    // Per-2048-token QSA KV packed blob across all 10 layers:
    //   K_int8:   10 * 2048 * 2 * 256 * 1 = 10,485,760 B
    //   V_int8:   10 * 2048 * 2 * 256 * 1 = 10,485,760 B
    //   K_scale:  10 * 2048 * 2 * 8   * 2 =    655,360 B
    //   V_scale:  10 * 2048 * 2 * 8   * 2 =    655,360 B
    //   idx_pool: 10 *  512 * 128     * 2 =  1,310,720 B
    //   Total                             = 23,592,960 B = 22.50 MiB exactly!
    static constexpr size_t KV_CHUNK_K_BYTES   = 10ULL * BLOCK_TOKENS * 2 * 256;
    static constexpr size_t KV_CHUNK_SC_BYTES  = 10ULL * BLOCK_TOKENS * 2 * 8 * sizeof(half);
    static constexpr size_t KV_CHUNK_IDX_BYTES = 10ULL * BLOCK_IDX_BLKS * 128 * sizeof(half);
    static constexpr size_t MAIN_KV_CHUNK_BYTES= 2 * KV_CHUNK_K_BYTES + 2 * KV_CHUNK_SC_BYTES + KV_CHUNK_IDX_BYTES; // 23,592,960 B (22.50 MiB)

    // Per-2048-token 1-layer MTP QSA KV packed blob (+2.25 MiB per chunk):
    static constexpr size_t MTP_CHUNK_K_BYTES  = 1ULL * BLOCK_TOKENS * 2 * 256;
    static constexpr size_t MTP_CHUNK_SC_BYTES = 1ULL * BLOCK_TOKENS * 2 * 8 * sizeof(half);
    static constexpr size_t MTP_CHUNK_IDX_BYTES= 1ULL * BLOCK_IDX_BLKS * 128 * sizeof(half);
    static constexpr size_t MTP_CHUNK_BYTES    = 2 * MTP_CHUNK_K_BYTES + 2 * MTP_CHUNK_SC_BYTES + MTP_CHUNK_IDX_BYTES; // 2,359,296 B (2.25 MiB)
    static constexpr size_t KVARN_SINK_BYTES   = 20ULL * 128 * 2 * 256 * sizeof(half);
    static constexpr size_t KV_CHUNK_BYTES     = MAIN_KV_CHUNK_BYTES + MTP_CHUNK_BYTES; // 25,952,256 B (24.75 MiB)

    // Recurrent imprint blob at a 2048-token boundary:
    static constexpr size_t STATE_GDN_BYTES          = ModelConfig::NUM_GDN_LAYERS * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS * sizeof(float);
    static constexpr size_t STATE_GDN_CONV_BYTES     = ModelConfig::NUM_GDN_LAYERS * DualSlotRecurrentState::GDN_LAYER_CONV_HALFS * sizeof(half);
    static constexpr size_t STATE_PLE_CONV_BYTES     = DualSlotRecurrentState::PLE_CONV_HALFS * sizeof(half);
    static constexpr size_t STATE_IDX_RAW_BYTES      = ModelConfig::NUM_QSA_LAYERS * 4 * ModelConfig::QSA_IDX_HEAD_DIM * sizeof(half);
    static constexpr size_t STATE_MTP_IDX_RAW_BYTES  = 4ULL * ModelConfig::QSA_IDX_HEAD_DIM * sizeof(half);
    static constexpr size_t STATE_PREV_STREAMS_BYTES = static_cast<size_t>(ModelConfig::HC_FLAT_DIM) * sizeof(float);
    static constexpr size_t STATE_TOTAL_BYTES        = STATE_GDN_BYTES + STATE_GDN_CONV_BYTES + STATE_PLE_CONV_BYTES +
                                                       STATE_IDX_RAW_BYTES + STATE_MTP_IDX_RAW_BYTES + STATE_PREV_STREAMS_BYTES;

    PrefixRingCache() = default;
    ~PrefixRingCache() = default;

    // Initialize ring pools inside the pre-allocated HugePage region (`host_dma.prefix_ring_ptr()`).
    // `kv_pct` defaults to 67 (2/3 KV / 1/3 state); raise to 85 for 200K+ multi-user workloads.
    void init(void* hugepage_base, size_t total_bytes, int kv_pct = 67,
              int kvarn_tile_bytes = 0, bool enable_mtp = true, bool exact_only = false);
    size_t kv_slot_bytes() const { return kv_slot_bytes_; }
    bool init_disk_spill(const std::string& spill_dir, size_t max_bytes, uint32_t kv_layout_tag = 0);
    void spill_all_live_to_disk();
    void flush_disk_spill();
    void clear(bool clear_disk = false);

    // Engine must invalidate before overwriting a known physical prefix. Preserving
    // across a logical reset is permitted only immediately before an exact restore.
    void invalidate_vram_tracking(int keep_tokens = 0);
    void preserve_vram_for_restore(int valid_tokens);
    // Fixture-only: -1 delegates each switch to the environment; defaults are legacy.
    void set_restore_modes_for_test(int async_dma, int vram_skip) {
        async_dma_override_ = async_dma;
        vram_skip_override_ = vram_skip;
    }
    int last_restore_skipped_chunks() const { return restore_skipped_.load(std::memory_order_relaxed); }
    int last_restore_copied_chunks() const { return restore_copied_.load(std::memory_order_relaxed); }
    double last_restore_ms() const { return restore_us_.load(std::memory_order_relaxed) / 1000.0; }

    bool enabled() const { return enabled_; }
    int num_kv_slots() const { return num_kv_slots_; }
    int num_state_slots() const { return num_state_slots_; }
    size_t num_entries() const { return entries_.size(); }
    int live_kv_slots() const;
    int live_state_slots() const;
    int pinned_kv_slots() const;
    int pinned_state_slots() const;

    PrefixDiskSpill& disk_spill() { return spill_; }
    const PrefixDiskSpill& disk_spill() const { return spill_; }

    // Pin a boundary (both its KV chunk and state slot, if live) so routine eviction
    // does not drop system/tools prefixes or PHOTON front anchors (capped at <=20% KV / <=25% state).
    void pin_boundary(const Hash128& boundary_hash);

    // Guard an in-progress multi-chunk capture (e.g. a 200K-300K cold prefill) so the
    // request never self-evicts its own earlier chunks before finishing; older protected
    // users are evicted (and spilled to L3 NVMe) instead.
    void begin_capture_session() const { capture_guard_epoch_ = ++access_epoch_; }
    void end_capture_session() const { capture_guard_epoch_ = 0; }

    // Most exact tiles a leaf can remember (legacy fallback when kv_has_exact_mask == false).
    static constexpr int MAX_LEAF_TILES = 256;

    // What a restored leaf knows about the prefix it was written for.
    struct LeafInfo {
        // Token range that a Post-L2 PHOTON prefill left compressed in front of this
        // leaf [comp_start, comp_end). Both 0 when an exact prefill wrote the leaf.
        int comp_start = 0;
        int comp_end   = 0;
        // 48-token tiles of that range the cold prefill made exact in front of the leaf
        // (tile t starts at comp_start + 48 * t), ascending and unique.
        int n_tiles = 0;
        int tiles[MAX_LEAF_TILES];
        // True when the per-chunk 64-byte exact_mask + write-back KV chunks already hold
        // all exact refined spans for [comp_start, comp_end) (no replay_spans needed!).
        bool kv_has_exact_mask = false;
    };

    void attach_tier2_kv(Tier2ColdKvPool* t2) { tier2_kv_ = t2; }
    void attach_mtp_kv(QsaPagedKvCache* mtp_kv, float* d_prev_streams,const int* origin = nullptr) {
        mtp_kv_ = mtp_kv;
        d_prev_streams_ = d_prev_streams;
        mtp_origin_ = origin;
    }

    // Exact KVarN sub-block snapshots; never reserve or restore non-existent MTP tail data.
    struct TailMatch {
        int slot = -1;
        int full_len = 0;
        uint64_t stamp = 0;
        Hash128 suffix{};
    };
    bool has_tail_slots() const { return !tail_slots_.empty(); }
    uint64_t tail_hits() const { return tail_hits_.load(std::memory_order_relaxed); }
    uint64_t tail_captures() const { return tail_captures_.load(std::memory_order_relaxed); }
    int tail_slots() const { return static_cast<int>(tail_slots_.size()); }
    double last_tail_restore_ms() const { return tail_restore_us_.load(std::memory_order_relaxed) / 1000.0; }
    TailMatch lookup_tail(const int64_t* tokens, int total_len, int aligned_len, const Hash128& base) const;
    void capture_tail(const Hash128& base, int aligned_len, int full_len, const int64_t* tail_tokens,
                      const DualSlotRecurrentState& state, const QsaPagedKvCache& kv,
                      void* scratch, cudaStream_t stream);
    bool restore_tail(const TailMatch& match, const Hash128& base, DualSlotRecurrentState& state,
                      QsaPagedKvCache& kv, void* scratch, cudaStream_t stream) const;

    // Remember the exact tiles in front of a leaf (ascending, clamped to MAX_LEAF_TILES).
    // No-op for an unknown leaf.
    void attach_tiles(const Hash128& leaf_hash, const std::vector<int>& sorted_tiles);

    // Mark a leaf as having its exact spans written back directly into the chain's KV chunks.
    void mark_leaf_exact_mask_live(const Hash128& leaf_hash);

    // Write back a single dirty 2,048-token KV chunk (after PHOTON-DSA / LazyPHOTON span refresh)
    // and union its 512-bit (64-byte) block exactness mask into the cached chunk (L2 + L3).
    bool update_kv_chunk_exact(
        const Hash128& chunk_hash,
        int prefix_len,
        const QsaPagedKvCache& kv,
        const uint8_t* chunk_exact_blk_mask_512,
        void* gpu_scratch,
        cudaStream_t stream_compute
    );

    // Hash of the first `n_blocks` 2,048-token blocks of `tokens`: the key of that boundary.
    static Hash128 chain_hash(const int64_t* tokens, int n_blocks);

    int lookup_longest_prefix(
        const int64_t* tokens,
        int total_len,
        Hash128& out_hash,
        const std::vector<Hash128>* block_extra_hash = nullptr
    ) const;

    // Restore matched prefix (`out_hash`) from Host HugePages (or L3 NVMe spillover) -> GPU VRAM.
    // Returns restored prefix length in tokens (0 if entry was invalidated).
    // `out_info` receives the leaf's compressed range when the restore succeeds.
    // `out_exact_blk_mask` (if non-null) receives the stitched 1-byte-per-4-tok-block mask [0..restored/4).
    int restore_prefix(
        const Hash128& target_hash,
        DualSlotRecurrentState& state,
        QsaPagedKvCache& kv,
        void* gpu_scratch,
        cudaStream_t stream_dma,
        cudaStream_t stream_compute,
        LeafInfo* out_info = nullptr,
        std::vector<uint8_t>* out_exact_blk_mask = nullptr
    ) const;

    // Read a leaf's compressed range and tile list without restoring. False for an
    // unknown leaf; `out` is untouched then.
    bool leaf_info(const Hash128& leaf_hash, LeafInfo& out) const;

    // Copy the 30-layer FP32 GDN state (60 MiB) of the imprint at `leaf_hash` to
    // `dst_gpu`. Checks L2 first, then promotes from L3 disk spill if present.
    bool copy_gdn_state(const Hash128& leaf_hash, void* dst_gpu, cudaStream_t stream) const;

    // Capture a newly completed 2,048-token boundary `[prefix_len - 2048 .. prefix_len - 1]`
    // into the HugePage ring (packs the 22.5 MiB KV chunk + 61.56 MiB recurrent state via async D2H).
    void capture_boundary(
        const Hash128& parent_hash,
        const Hash128& boundary_hash,
        int prefix_len,
        const DualSlotRecurrentState& state,
        const QsaPagedKvCache& kv,
        void* gpu_scratch,
        cudaStream_t stream_compute,
        int comp_start = 0,
        int comp_end = 0,
        bool pin = false,
        bool supersede_parent_state = false,
        const uint8_t* chunk_exact_blk_mask_512 = nullptr
    );

    // Capture ONLY the 22.5 MiB QSA KV chunk at `[prefix_len - 2048 .. prefix_len - 1]`
    // (no state_slot consumed; used for intermediate PHOTON chunks before a full boundary leaf).
    void capture_kv_only_boundary(
        const Hash128& parent_hash,
        const Hash128& boundary_hash,
        int prefix_len,
        const QsaPagedKvCache& kv,
        void* gpu_scratch,
        cudaStream_t stream_compute,
        bool pin = false,
        const uint8_t* chunk_exact_blk_mask_512 = nullptr
    );

private:
    struct ImprintEntry {
        Hash128 hash{};
        Hash128 parent_hash{};
        int prefix_len = 0;
        int state_slot = -1;
        uint64_t state_gen = 0;
        int kv_slot = -1;
        uint64_t kv_gen = 0;
        int comp_start = 0; // compressed range in front of this leaf (0 / 0 = exact prefill)
        int comp_end   = 0;
        int n_tiles    = 0; // exact tiles of that range (see LeafInfo)
        int tiles[MAX_LEAF_TILES] = {};
        bool kv_has_exact_mask = false;
        bool has_mtp_kv = false;
        int64_t ple_last_ids[2] = {ModelConfig::PLE_EOS_TOKEN_ID, ModelConfig::PLE_EOS_TOKEN_ID};
    };

    int alloc_kv_slot_locked(const Hash128* skip_hashes = nullptr, size_t skip_count = 0) const;
    int alloc_state_slot_locked(const Hash128& preferred_parent, bool supersede_parent) const;
    void spill_kv_slot_if_protected(int slot) const;
    void spill_state_slot_if_protected(int slot) const;
    bool kv_slot_live(const ImprintEntry& e) const;
    bool state_slot_live(const ImprintEntry& e) const;
    static void pack_exact_mask_512(const uint8_t* bytes_512, uint64_t out_mask[8]);
    static void unpack_exact_mask_512(const uint64_t in_mask[8], uint8_t* out_bytes_512);

    struct TailSlot {
        Hash128 base, suffix, chain_version;
        uint64_t base_kv_gen = 0, base_state_gen = 0, stamp = 0, last_used = 0;
        int aligned_len = 0, full_len = 0;
        int64_t ple_ids[2] = {};
    };
    static constexpr size_t TAIL_STATE_BYTES =
        STATE_GDN_BYTES + STATE_GDN_CONV_BYTES + STATE_PLE_CONV_BYTES + STATE_IDX_RAW_BYTES;
    bool tail_base_matches(const TailSlot& slot) const;
    bool tail_chain_version(const Hash128& base, int aligned_len, Hash128& version, bool require_resident) const;
    uint8_t* tail_pool_ = nullptr;
    size_t tail_slot_bytes_ = 0;
    mutable uint64_t tail_epoch_ = 0;
    mutable std::vector<TailSlot> tail_slots_;
    mutable Hash128 restored_tail_base_{};
    mutable const QsaPagedKvCache* restored_tail_kv_ = nullptr;
    mutable std::atomic<uint64_t> tail_hits_{0}, tail_captures_{0}, tail_restore_us_{0};

    struct ResidentChunk {
        Hash128 hash;
        uint64_t generation; // matches the very snapshot that sourced the physical bytes
    };
    bool resident_skip_enabled() const;
    bool track_resident(const QsaPagedKvCache& kv) const;
    bool resident_owner_matches(const QsaPagedKvCache& kv) const;
    void bind_resident_owner(const QsaPagedKvCache& kv) const;
    void note_resident_capture(const ImprintEntry& e, const QsaPagedKvCache& kv) const;
    mutable const void* resident_k_ptr_ = nullptr;
    mutable const void* resident_idx_ptr_ = nullptr;
    mutable std::vector<ResidentChunk> resident_chunks_;
    mutable int resident_preserved_ = 0;
    mutable std::atomic<int> restore_skipped_{0}, restore_copied_{0};
    mutable std::atomic<uint64_t> restore_us_{0};
    int async_dma_override_ = -1;
    int vram_skip_override_ = -1;

    size_t main_chunk_bytes_ = MAIN_KV_CHUNK_BYTES;
    size_t kv_slot_bytes_ = KV_CHUNK_BYTES;
    int kvarn_tile_bytes_ = 0;
    bool mtp_enabled_ = true;
    bool enabled_ = false;
    bool exact_only_ = false;
    uint8_t* kv_pool_base_ = nullptr;
    uint8_t* state_pool_base_ = nullptr;
    int num_kv_slots_ = 0;
    int num_state_slots_ = 0;

    mutable uint64_t gen_counter_ = 1;
    mutable uint64_t access_epoch_ = 1;
    mutable uint64_t capture_guard_epoch_ = 0;

    mutable std::vector<uint64_t> kv_slot_gen_;
    mutable std::vector<Hash128>  kv_slot_owner_;
    mutable std::vector<uint64_t> kv_slot_epoch_;
    mutable std::vector<uint32_t> kv_slot_hits_;
    mutable std::vector<uint8_t>  kv_slot_pinned_;
    mutable std::vector<uint8_t>  kv_slot_has_exact_mask_;
    mutable std::vector<uint8_t>  kv_slot_has_mtp_;
    mutable std::vector<uint64_t> kv_slot_exact_mask_; // [num_kv_slots_ * 8]

    mutable std::vector<uint64_t> state_slot_gen_;
    mutable std::vector<Hash128>  state_slot_owner_;
    mutable std::vector<uint64_t> state_slot_epoch_;
    mutable std::vector<uint32_t> state_slot_hits_;
    mutable std::vector<uint8_t>  state_slot_pinned_;

    mutable std::unordered_map<Hash128, ImprintEntry, Hash128Hasher> entries_;
    mutable PrefixDiskSpill spill_;
    Tier2ColdKvPool* tier2_kv_ = nullptr;
    QsaPagedKvCache* mtp_kv_ = nullptr;
    float* d_prev_streams_ = nullptr;
    const int* mtp_origin_ = nullptr;
};

// Pack / unpack the 2,048-token QSA KV chunk starting at `tok_start` (multiple of BLOCK_TOKENS) to / from a
// contiguous GPU staging buffer of PrefixRingCache::KV_CHUNK_BYTES (all 10 layers, K/V int8 + scales + idx pool).
void kv_chunk_pack(const QsaPagedKvCache& kv, int tok_start, uint8_t* d_dst, cudaStream_t stream, const Tier2ColdKvPool* tier2 = nullptr);
void kv_chunk_unpack(QsaPagedKvCache& kv, int tok_start, const uint8_t* d_src, cudaStream_t stream, const Tier2ColdKvPool* tier2 = nullptr);

} // namespace hf
