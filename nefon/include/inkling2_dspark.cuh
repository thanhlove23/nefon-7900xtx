#pragma once

#include "inkling2_engine.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <string>

namespace hf {
namespace inkling2 {

// Co-trained 3-layer Block-8 DSpark neural drafter for Inkling-2-Mini.
// Loads dspark-Inkling-2-Mini-Q8_0.gguf into the engine's StaticGpuArena,
// ingests target hidden-state taps [5, 23, 41, 48], and drafts 7 tokens in parallel.
class DSparkDrafter {
public:
    DSparkDrafter() = default;
    ~DSparkDrafter() = default;

    DSparkDrafter(const DSparkDrafter&) = delete;
    DSparkDrafter& operator=(const DSparkDrafter&) = delete;

    void init(const std::string& gguf_path, Inkling2Engine& engine, int max_seq_len);
    void reset();

    // Ingest target taps [4, M, 2304] FP32 at absolute positions [p0 .. p0 + M - 1].
    void ingest_taps(float* const taps[4], int p0, int M);

    // Draft 7 continuation tokens starting after `anchor_tok` at position `anchor_pos`.
    // Writes 7 token IDs to `out_draft[0..6]` and returns 7.
    int draft_block8(int32_t anchor_tok, int anchor_pos, int32_t out_draft[7]);

    bool is_ready() const { return ready_; }

private:
    struct LayerWeights {
        bool is_swa = true;
        int cache_slots = 1024;
        float* dflare_norm     = nullptr; // [H]
        float* attn_norm       = nullptr; // [H]
        float* ffn_norm        = nullptr; // [H]
        float* q_norm          = nullptr; // [D]
        float* k_norm          = nullptr; // [D]
        float* k_ctx_norm      = nullptr; // [D]
        __nv_bfloat16* wq      = nullptr; // [H_q*D, H]
        __nv_bfloat16* wk      = nullptr; // [H_kv*D, H]
        __nv_bfloat16* wv      = nullptr; // [H_kv*D, H]
        __nv_bfloat16* wo      = nullptr; // [H, H_q*D]
        __nv_bfloat16* wk_ctx  = nullptr; // [H_kv*D, H]
        __nv_bfloat16* wv_ctx  = nullptr; // [H_kv*D, H]
        __nv_bfloat16* w_gate  = nullptr; // [inter, H]
        __nv_bfloat16* w_up    = nullptr; // [inter, H]
        __nv_bfloat16* w_down  = nullptr; // [H, inter]
        __nv_bfloat16* k_cache = nullptr; // [cache_slots, H_kv, D]
        __nv_bfloat16* v_cache = nullptr; // [cache_slots, H_kv, D]
    };

    void gemm_bf16(const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C, int M, int N, int K);
    void gemm_bf16_to_f32(const __nv_bfloat16* A, const __nv_bfloat16* B, float* C, int M, int N, int K);

    static constexpr int B = 8;
    static constexpr int NUM_LAYERS = 3;
    static constexpr int H = 2304;
    static constexpr int H_Q = 24;
    static constexpr int H_KV = 8;
    static constexpr int D = 128;
    static constexpr int INTER = 9216;
    static constexpr int MARKOV_RANK = 256;
    static constexpr int K_CAND = 256;
    static constexpr int FRNN_CAP = 256;

    bool ready_ = false;
    Inkling2Engine* engine_ = nullptr;
    float rope_theta_ = 1000000.0f;
    int swa_window_ = 1024;
    int vocab_unpadded_ = 200058;
    int max_chunk_ = 256;

    float* d_fuse_w_           = nullptr; // [4, 4]
    float* d_mask_embd_        = nullptr; // [H]
    float* d_output_norm_      = nullptr; // [H]
    float* d_dspark_norm_      = nullptr; // [H]
    __nv_bfloat16* d_markov_w1_= nullptr; // [vocab_padded, 256]
    __nv_bfloat16* d_joint_w_  = nullptr; // [768, 5120]
    float* d_joint_b_          = nullptr; // [768]
    __nv_bfloat16* d_hout_w_   = nullptr; // [2304, 256]
    float* d_hout_b_           = nullptr; // [2304]

    LayerWeights layers_[NUM_LAYERS];

    // Context ring for Markov f_rnn [FRNN_CAP, H] FP32
    float* d_f_rnn_            = nullptr;

    // Scratch buffers
    __nv_bfloat16* d_ctx_bf16_ = nullptr; // [max_chunk, H]
    __nv_bfloat16* d_kc_tmp_   = nullptr; // [max_chunk, H_KV * D]
    __nv_bfloat16* d_vc_tmp_   = nullptr; // [max_chunk, H_KV * D]

    int32_t* d_anchor_id_      = nullptr; // [1]
    float* d_cur_              = nullptr; // [B, H] FP32
    __nv_bfloat16* d_h_        = nullptr; // [B, H] BF16
    __nv_bfloat16* d_q_        = nullptr; // [B, H_Q * D]
    __nv_bfloat16* d_k_        = nullptr; // [B, H_KV * D]
    __nv_bfloat16* d_v_        = nullptr; // [B, H_KV * D]
    __nv_bfloat16* d_attn_out_ = nullptr; // [B, H_Q * D]
    __nv_bfloat16* d_proj_     = nullptr; // [B, H]
    __nv_bfloat16* d_gate_     = nullptr; // [B, INTER]
    __nv_bfloat16* d_up_       = nullptr; // [B, INTER]

    float* d_base_logits_      = nullptr; // [7, vocab_unpadded]
    int32_t* d_cand_ids_       = nullptr; // [7, K_CAND]
    float* d_cand_base_        = nullptr; // [7, K_CAND]

    // Markov RNN scratch
    float* d_rnn_state_        = nullptr; // [256]
    __nv_bfloat16* d_rnn_joint_= nullptr; // [5120]
    float* d_rnn_proj_         = nullptr; // [768]
    __nv_bfloat16* d_rnn_lat_  = nullptr; // [256]
    float* d_corr_             = nullptr; // [H]
    float* d_cand_scores_      = nullptr; // [K_CAND]
    int32_t* d_draft_out_      = nullptr; // [7]
};

} // namespace inkling2
} // namespace hf
