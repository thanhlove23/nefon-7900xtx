#include "inkling2_engine.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <json.hpp>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        g_fail++;
    } else {
        std::printf("[PASS] %s\n", msg);
    }
}

uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

struct SafetensorsWriter {
    nlohmann::json header = nlohmann::json::object();
    std::vector<uint8_t> data;

    void add_raw(const std::string& name, const std::string& dtype,
                 const std::vector<int64_t>& shape, const void* bytes, size_t nbytes) {
        // 8-byte align
        while (data.size() & 7u) data.push_back(0);
        size_t start = data.size();
        const auto* p = static_cast<const uint8_t*>(bytes);
        data.insert(data.end(), p, p + nbytes);
        header[name] = {
            {"dtype", dtype},
            {"shape", shape},
            {"data_offsets", {start, data.size()}}
        };
    }

    void add_bf16(const std::string& name, const std::vector<int64_t>& shape, float val = 0.05f) {
        size_t n = 1;
        for (auto d : shape) n *= size_t(d);
        std::vector<uint16_t> buf(n);
        for (size_t i = 0; i < n; ++i) buf[i] = f32_to_bf16(val * std::sin(0.13f * float(i + 1)));
        add_raw(name, "BF16", shape, buf.data(), n * 2);
    }

    void add_f32(const std::string& name, const std::vector<int64_t>& shape, float val = 0.05f) {
        size_t n = 1;
        for (auto d : shape) n *= size_t(d);
        std::vector<float> buf(n);
        for (size_t i = 0; i < n; ++i) buf[i] = val * std::cos(0.17f * float(i + 1));
        add_raw(name, "F32", shape, buf.data(), n * 4);
    }

    void add_scalar_f32(const std::string& name, float val) {
        add_raw(name, "F32", {}, &val, 4);
    }

    void add_u8(const std::string& name, const std::vector<int64_t>& shape, uint8_t fill) {
        size_t n = 1;
        for (auto d : shape) n *= size_t(d);
        std::vector<uint8_t> buf(n, fill);
        add_raw(name, "U8", shape, buf.data(), n);
    }

    void write(const std::string& path) {
        std::string hdr_str = header.dump();
        while (hdr_str.size() & 7u) hdr_str.push_back(' ');
        uint64_t hdr_len = hdr_str.size();
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(&hdr_len), 8);
        f.write(hdr_str.data(), hdr_str.size());
        f.write(reinterpret_cast<const char*>(data.data()), data.size());
    }
};

// Build a miniature 6-layer Inkling-2-Loop model:
//   physical layers 0..5 (global at layer 5 -> (l % 6) == 5)
//   loop core [2..4) with 3 passes -> 2 prelude + 3*2 core + 2 epilogue = 10 logical layers
//   layers 0..4 NVFP4, layer 5 MXFP8 (tests both quant formats + SWA + Global + MessageGates!)
void create_synthetic_model(const std::string& dir) {
    namespace fs = std::filesystem;
    fs::create_directories(dir);

    const int H = 128;
    const int H_q = 3;
    const int H_kv = 1;
    const int D = 128;
    const int d_rel = 16;
    const int rel_extent = 16;
    const int swa = 16;
    const int n_layers = 6;
    const int loop_start = 2;
    const int loop_end = 4;
    const int loop_passes = 3;
    const int gate_rank = 16;
    const int E = 4;
    const int top_k = 2;
    const int inter = 64;
    const int vocab = 64;
    const int unpadded_vocab = 60;

    nlohmann::json cfg = {
        {"architectures", {"Inkling2LoopForConditionalGeneration"}},
        {"model_type", "inkling2_loop"},
        {"text_config", {
            {"hidden_size", H},
            {"num_hidden_layers", n_layers},
            {"num_attention_heads", H_q},
            {"num_key_value_heads", H_kv},
            {"head_dim", D},
            {"vocab_size", vocab},
            {"unpadded_vocab_size", unpadded_vocab},
            {"rms_norm_eps", 1e-6},
            {"sliding_window_size", swa},
            {"global_attn_every_n_layers", 6},
            {"d_rel", d_rel},
            {"rel_extent", rel_extent},
            {"sconv_kernel_size", 4},
            {"qk_l2_clip_threshold", 22.627416997969522},
            {"rel_l2_clip_threshold", 8.0},
            {"log_scaling_alpha", 0.1},
            {"log_scaling_n_floor", 8192},
            {"n_layers_per_attn_res_block", 2},
            {"n_routed_experts", E},
            {"num_experts_per_tok", top_k},
            {"intermediate_size", inter},
            {"route_scale", 8.0},
            {"mlp_gate_softcap", 4.0},
            {"mlp_up_softcap", 25.0},
            {"final_logit_softcapping", 30.0},
            {"local_layer_ids", {0, 1, 2, 3, 4}},
            {"loop_config", {
                {"core_start", loop_start},
                {"core_end", loop_end},
                {"num_passes", loop_passes},
                {"gate_rank", gate_rank}
            }}
        }}
    };
    {
        std::ofstream cf(dir + "/config.json");
        cf << cfg.dump(2);
    }

    SafetensorsWriter sw;
    sw.add_bf16("model.llm.embed.weight", {vocab, H}, 0.1f);
    sw.add_bf16("model.llm.embed_norm.weight", {H}, 1.0f);
    sw.add_f32("model.llm.attn_res.output_query", {H}, 0.05f);
    sw.add_bf16("model.llm.norm.weight", {H}, 1.0f);
    sw.add_bf16("model.llm.unembed.weight", {unpadded_vocab, H}, 0.1f);

    const int n_loop = loop_end - loop_start;
    sw.add_f32("model.llm.middle_cycle_cross_pass_queries", {n_loop, 2, H}, 0.05f);
    sw.add_f32("model.llm.middle_cycle_cross_pass_kv_queries", {n_loop, 2, H}, 0.05f);

    for (int l = 0; l < n_layers; ++l) {
        const bool is_global = (l % 6) == 5;
        const bool is_loop = (l >= loop_start && l < loop_end);
        const bool is_mxfp8 = (l == n_layers - 1);
        const std::string lp = "model.llm.layers." + std::to_string(l);

        if (l > 0) {
            if (is_global) sw.add_f32("model.llm.attn_res.attn_queries." + std::to_string(l), {3, H}, 0.05f);
            else           sw.add_f32("model.llm.attn_res.attn_queries." + std::to_string(l), {H}, 0.05f);
        }
        sw.add_f32("model.llm.attn_res.mlp_queries." + std::to_string(l), {H}, 0.05f);

        if (is_global) {
            sw.add_bf16(lp + ".q_input_norm.weight", {H}, 1.0f);
            sw.add_bf16(lp + ".k_input_norm.weight", {H}, 1.0f);
            sw.add_bf16(lp + ".v_input_norm.weight", {H}, 1.0f);
        } else {
            sw.add_bf16(lp + ".attn_norm.weight", {H}, 1.0f);
        }
        sw.add_bf16(lp + ".mlp_norm.weight", {H}, 1.0f);

        sw.add_bf16(lp + ".attn.wq_du.weight", {H_q * D, H}, 0.05f);
        sw.add_bf16(lp + ".attn.wk_dv.weight", {H_kv * D, H}, 0.05f);
        sw.add_bf16(lp + ".attn.wv_dv.weight", {H_kv * D, H}, 0.05f);
        sw.add_bf16(lp + ".attn.wo_ud.weight", {H, H_q * D}, 0.05f);
        sw.add_bf16(lp + ".attn.gate_attn.weight", {H_q * D, H}, 0.05f);
        sw.add_bf16(lp + ".attn.attn_sink_proj.weight", {H_q, H}, 0.05f);
        sw.add_bf16(lp + ".attn.wr_du.weight", {H_q * d_rel, H}, 0.05f);
        sw.add_bf16(lp + ".attn.rel_logits_proj.proj", {d_rel, rel_extent}, 0.05f);
        sw.add_bf16(lp + ".attn.q_l2_clip.scale", {H_q, D}, 1.0f);
        sw.add_bf16(lp + ".attn.rel_l2_clip.scale", {H_q, d_rel}, 1.0f);

        if (is_global) {
            sw.add_bf16(lp + ".attn.k_sconv.static_w", {4, H_kv * D}, 0.1f);
            sw.add_bf16(lp + ".attn.k_sconv.weight_proj", {H_kv * 4, H}, 0.05f);
            sw.add_bf16(lp + ".attn.v_sconv.static_w", {4, H_kv * D}, 0.1f);
            sw.add_bf16(lp + ".attn.v_sconv.weight_proj", {H_kv * 4, H}, 0.05f);
        } else {
            sw.add_bf16(lp + ".attn.k_sconv.weight", {H_kv * D, 4}, 0.1f);
            sw.add_bf16(lp + ".attn.v_sconv.weight", {H_kv * D, 4}, 0.1f);
        }
        sw.add_bf16(lp + ".attn_sconv.weight", {H, 4}, 0.1f);
        sw.add_bf16(lp + ".mlp_sconv.weight", {H, 4}, 0.1f);

        if (is_loop) {
            for (const char* tag : {"attn", "k", "v", "mlp"}) {
                const std::string cp = lp + ".controllers." + tag;
                sw.add_bf16(cp + ".down_weight", {gate_rank, 2 * H}, 0.05f);
                sw.add_bf16(cp + ".forget_weight", {H, gate_rank}, 0.05f);
                sw.add_bf16(cp + ".gain_weight", {H, gate_rank}, 0.05f);
            }
        }

        sw.add_bf16(lp + ".mlp.gate.weight", {E, H}, 0.05f);
        sw.add_f32(lp + ".mlp.gate.bias", {E}, 0.01f);

        const std::string ep = lp + ".mlp.experts";
        if (!is_mxfp8) {
            sw.add_u8(ep + ".w13_weight", {E, 2 * inter, H / 2}, 0x21);
            sw.add_u8(ep + ".w13_weight_scale", {E, 2 * inter, H / 16}, 0x38); // 1.0
            sw.add_f32(ep + ".w13_weight_amax", {E}, 2.0f);
            sw.add_scalar_f32(ep + ".w13_weight_outer_scale_denominator", 64.0f);

            sw.add_u8(ep + ".w2_weight", {E, H, inter / 2}, 0x12);
            sw.add_u8(ep + ".w2_weight_scale", {E, H, inter / 16}, 0x38);
            sw.add_f32(ep + ".w2_weight_amax", {E}, 2.0f);
            sw.add_scalar_f32(ep + ".w2_weight_outer_scale_denominator", 64.0f);
        } else {
            sw.add_u8(ep + ".w13_weight", {E, 2 * inter, H}, 0x38); // 1.0 E4M3FN
            sw.add_u8(ep + ".w13_weight_scale", {E, (2 * inter) / 32, H / 32}, 124); // 0.125 UE8M0
            sw.add_u8(ep + ".w2_weight", {E, H, inter}, 0x30); // 0.5 E4M3FN
            sw.add_u8(ep + ".w2_weight_scale", {E, H / 32, inter / 32}, 124);
        }
    }

    sw.write(dir + "/model-00001-of-00001.safetensors");
}

} // namespace

int main() {
    namespace fs = std::filesystem;
    const std::string dir = "/tmp/nefon_test_inkling2_synth";
    fs::remove_all(dir);
    create_synthetic_model(dir);

    check(hf::detect_model_arch(dir) == hf::ModelArch::Inkling2_Loop,
          "detect_model_arch identifies Inkling2LoopForConditionalGeneration");

    hf::inkling2::Inkling2Engine engine;
    hf::inkling2::Inkling2EngineOptions opts;
    opts.max_seq_len = 64;
    opts.max_chunk_tokens = 8;
    opts.vram_budget_bytes = 256ULL << 20; // 256 MiB for tiny synth model
    engine.init(dir, opts);

    // Prefill 5 tokens + decode 2 tokens
    std::vector<int32_t> prompt = {1, 5, 12, 23, 7};
    std::vector<float> logits1(engine.vocab_size()), logits2(engine.vocab_size());
    engine.forward(prompt.data(), int(prompt.size()), logits1.data());
    check(engine.seq_len() == 5, "seq_len is 5 after 5-token prefill");

    bool all_finite = true;
    bool all_bounded = true;
    for (float v : logits1) {
        if (!std::isfinite(v)) all_finite = false;
        if (std::fabs(v) > 30.001f) all_bounded = false;
    }
    check(all_finite && all_bounded, "Prefill logits finite and within [-30, +30] softcap");

    int32_t tok1 = engine.forward_greedy(&prompt[0], 1);
    int32_t tok2 = engine.forward_greedy(&tok1, 1);
    check(engine.seq_len() == 7 && tok1 >= 0 && tok1 < engine.vocab_size() && tok2 >= 0 && tok2 < engine.vocab_size(),
          "Decode steps advance seq_len and produce valid token IDs");

    // Determinism across reset_cache()
    engine.reset_cache();
    engine.forward(prompt.data(), int(prompt.size()), logits2.data());
    float max_diff = 0.0f;
    for (size_t i = 0; i < logits1.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(logits1[i] - logits2[i]));
    }
    check(max_diff < 1e-5f, "Logits are deterministic across reset_cache()");

    // Speculative verify + partial rollback parity test:
    //   Path A: prefill(5) -> verify({3, 9, 14, 21}, K=4) -> commit_verify(2) -> forward({11}, 1)
    //   Path B: prefill(5) -> forward({3}, 1) -> forward({9}, 1) -> forward({11}, 1)
    {
        const int V = engine.vocab_size();
        std::vector<int32_t> draft = {3, 9, 14, 21};
        int32_t next_tok = 11;
        std::vector<float> ver_logits(4 * V), after_rollback(V), ref_logits(V);

        engine.reset_cache();
        engine.forward(prompt.data(), int(prompt.size()), nullptr);
        engine.forward_verify(draft.data(), 4, ver_logits.data());
        engine.commit_verify(2);
        check(engine.seq_len() == 7, "commit_verify(2) rewinds seq_len from 9 to 7");
        engine.forward(&next_tok, 1, after_rollback.data());

        engine.reset_cache();
        engine.forward(prompt.data(), int(prompt.size()), nullptr);
        engine.forward(&draft[0], 1, nullptr);
        engine.forward(&draft[1], 1, nullptr);
        engine.forward(&next_tok, 1, ref_logits.data());

        float rb_diff = 0.0f;
        for (int i = 0; i < V; ++i) {
            rb_diff = std::max(rb_diff, std::fabs(after_rollback[i] - ref_logits[i]));
        }
        check(rb_diff < 5e-2f, "Speculative verify + partial conv/KV rollback matches sequential decode");
    }

    engine.release();
    fs::remove_all(dir);
    return g_fail ? 1 : 0;
}
