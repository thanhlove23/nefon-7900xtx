#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "engine.hpp"
#include "tokenizer.hpp"
#include "chat_encoder.hpp"
#include "vision_tower.hpp"

namespace hf {

struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = 8902;
    std::string model_id = "qwen4-35b-a3b-heretic-exl3-4bpw";
    int default_max_tokens = 4096;
    int cap_max_tokens = 131072;
    int max_context_override = 0; // 0 = use engine_.total_context_capacity()
    std::string prefill_profile = "legacy";
    int prefill_chunk = 1024;
    std::string model_dir;                 // model weights dir; enables the vision tower
    bool vision_enabled = true;            // --no-vision disables multimodal tower
    int vision_max_attachments = 16;       // --vision-max-attachments
    bool vision_allow_http = false;        // --vision-allow-http
    bool vision_allow_local_files = false; // --vision-allow-local-files
    int64_t vision_max_pixels = 589824;    // --vision-max-pixels
    int64_t vision_min_pixels = 65536;     // --vision-min-pixels
    int vision_video_side = 448;           // --vision-video-side
    double vision_video_fps = 2.0;         // --vision-video-fps
};

// 100% Standalone C++20 OpenAI-Compatible HTTP/1.1 + SSE Server (zero Python at runtime).
// Exposes:
//   GET  /health
//   GET  /v1/models
//   POST /v1/chat/completions  (streaming SSE & non-streaming, reasoning_content, tool_calls, timings)
class OpenAiHttpServer {
public:
    OpenAiHttpServer(HyperFoldEngine& engine,
                     const Qwen4Tokenizer& tokenizer,
                     const ServerConfig& cfg);

    // Blocking listen loop (handles SIGINT/SIGTERM cleanly).
    void run();
    void stop();

private:
    int64_t sample_token_from_logits(
        const std::vector<float>& logits,
        float temperature,
        float top_p,
        int top_k,
        uint64_t& rng_state) const;

    bool prepare_visuals(const nlohmann::json& messages,
                         nlohmann::json& out_messages,
                         std::vector<float>& out_rows,
                         std::vector<VisualGrid>& out_grids) const;

    void apply_visual_override(const std::vector<int64_t>& prompt_ids,
                               const std::vector<float>& visual_rows,
                               const std::vector<VisualGrid>& grids) const;

    HyperFoldEngine& engine_;
    const Qwen4Tokenizer& tok_;
    Qwen4ChatEncoder chat_;
    ServerConfig cfg_;
    std::unique_ptr<VisionTower> vision_;
    std::mutex gen_mtx_;
    std::atomic<uint64_t> req_count_{0};
    std::atomic<uint64_t> err_count_{0};
    std::atomic<bool> busy_{false};
    void* svr_ptr_ = nullptr;

    // Cumulative telemetry for the bar widget; /health reads these from another thread.
    // Rates are stored x100 as integers (no atomic<double>); widget divides by 100.
    std::atomic<uint64_t> tel_done_{0}, tel_out_tokens_{0}, tel_decode_us_{0}, tel_prefill_us_{0},
        tel_prompt_read_{0}, tel_accepted_{0}, tel_spec_steps_{0}, tel_m1_steps_{0};
    std::atomic<uint64_t> tel_last_dec_x100_{0}, tel_last_pre_x100_{0}, tel_last_acc_x100_{0};

    void record_telemetry(size_t prompt_tokens, size_t restored, size_t out_tokens,
                          double prefill_ms, double decode_ms,
                          int spec_steps, int accepted, int m1_steps);
};

} // namespace hf
