// Model-backed regression: pass MODEL_DIR [PHOTON_ADAPTER]. Requires a GPU and MTP weights.
#include "engine.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

using namespace hf;

static void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
static std::vector<float> streams(HyperFoldEngine& e) {
    std::vector<float> out(ModelConfig::HC_FLAT_DIM);
    check(cudaDeviceSynchronize() == cudaSuccess, "stream synchronization failed");
    check(cudaMemcpy(out.data(), e.last_pre_collapse_streams_gpu(), out.size() * sizeof(float),
                     cudaMemcpyDeviceToHost) == cudaSuccess, "stream copy failed");
    return out;
}
int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s MODEL_DIR [PHOTON_ADAPTER]\n", argv[0]); return 2; }
    try {
        EngineRuntimeConfig cfg{};
        cfg.vram_arena_mib = 23329;
        cfg.kv_cache_mode = "kvarn-k4v2";
        cfg.load_mtp = true;
        cfg.ngram_draft = false;
        cfg.alloc_prefix_ring = false;
        cfg.session_resume = true;
        cfg.mtp_kv_cap = QsaPagedKvCache::PAGE_SIZE;
        // PHOTON uses up to 8160/8 coarse tokens in its aligned 48-token mode.
        cfg.max_prefill_chunk = 1024;
        if (argc > 2) { cfg.load_photon = true; cfg.photon_path = argv[2]; cfg.photon_threshold = 2048; cfg.photon_front_exact = 64; }
        // Prevent an inherited smaller chunk from undersizing PHOTON coarse buffers.
        setenv("HF_PREFILL_CHUNK", "1024", 1);
        HyperFoldEngine e;
        e.init(argv[1], cfg);
        std::vector<int64_t> t(4096);
        for (size_t i = 0; i < t.size(); ++i) t[i] = 100 + (i * 73) % 3000;
        e.forward_tokens(t.data(), 5, false);
        e.forward_tokens(t.data() + 5, 1, true);
        check(e.last_forward_used_m1_graph(), "M=1 graph path was not executed");
        const auto graph = streams(e);
        e.reset_state();
        e.forward_tokens(t.data(), 5, false);
        e.forward_tokens(t.data() + 5, 1, false);
        check(!e.last_forward_used_m1_graph(), "eager comparison used M=1 graph");
        const auto eager = streams(e);
        float worst = 0;
        for (size_t i = 0; i < graph.size(); ++i) {
            check(std::isfinite(graph[i]) && std::isfinite(eager[i]), "non-finite M=1 stream");
            worst = std::max(worst, std::abs(graph[i] - eager[i]));
        }
        check(std::isfinite(worst) && worst < 0.1f, "M=1 graph did not preserve backbone streams");
        SamplingParams greedy{};
        greedy.temperature = 0.0f;
        auto result = e.decode_step_speculative(t[6], 3, greedy, 0);
        check(result.num_emitted >= 1 && result.num_emitted <= 4, "MTP draft after M=1 failed");
        e.reset_state();
        const int cap = QsaPagedKvCache::PAGE_SIZE;
        e.forward_tokens(t.data(), cap - 1, true);
        check(e.mtp_remaining_slots() == 2, "MTP KV did not approach its page capacity");
        e.forward_tokens(t.data() + cap - 1, 2, true);
        check(e.mtp_remaining_slots() == cap, "full MTP KV did not advertise rollover");
        result = e.decode_step_speculative(t[cap + 1], 3, greedy, 1);
        check(result.num_emitted >= 1, "MTP draft after capacity rollover failed");
        check(e.mtp_remaining_slots() == cap - result.num_emitted,
              "MTP KV was not restarted before drafting");
        e.reset_state();
        e.prefill_with_prefix_cache(t.data(), 50, true, false, true);
        int restored = e.prefill_with_prefix_cache(t.data(), 55, true, false, true);
        check(restored > 0, "session checkpoint was not resumed");
        result = e.decode_step_speculative(t[55], 3, greedy, 2);
        check(result.num_emitted >= 1, "MTP draft after resume failed");
        if (argc > 2) {
            e.reset_state();
            e.prefill_photon_post_l2(t.data(), static_cast<int>(t.size()), true);
            // The tail can end exactly at a page boundary. Advance until the
            // compact cache has at least one materialized KV entry.
            for (int i = 0; i < 4 && e.mtp_remaining_slots() == cfg.mtp_kv_cap; ++i)
                e.forward_tokens(t.data() + i, 1, true);
            check(e.mtp_remaining_slots() < cfg.mtp_kv_cap, "PHOTON exact tail did not rebuild MTP KV");
            result = e.decode_step_speculative(t[4], 3, greedy, 3);
            check(result.num_emitted >= 1, "MTP draft after PHOTON failed");
        }
        std::puts("MTP transition checks passed");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "MTP transition failure: %s\n", ex.what()); return 1;
    }
}
