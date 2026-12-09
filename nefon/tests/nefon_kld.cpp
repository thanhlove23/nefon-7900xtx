#include "engine.hpp"
#include "hyperfold_config.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>
#include <cuda_runtime.h>

using namespace hf;

struct KldStats {
    double sum_nll = 0.0;
    double sum_nll2 = 0.0;
    double sum_nll_base = 0.0;
    double sum_kld = 0.0;
    double sum_kld2 = 0.0;
    size_t n_same_top = 0;
    size_t count = 0;
};

static double eval_pos_kld(
    int n_vocab,
    const float* logits,
    const uint16_t* base_log_prob,
    int tok,
    KldStats& st
) {
    float max_logit = logits[0];
    int imax = 0;
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > max_logit) {
            max_logit = logits[i];
            imax = i;
        }
    }
    double sum_exp = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        sum_exp += std::exp(static_cast<double>(logits[i] - max_logit));
    }
    const float log_sum_exp = static_cast<float>(std::log(sum_exp));
    const float* d = reinterpret_cast<const float*>(base_log_prob);
    const float scale = d[0];
    const float min_log_prob = d[1];
    base_log_prob += 4;

    const float nll = max_logit + log_sum_exp - logits[tok];
    st.sum_nll  += nll;
    st.sum_nll2 += static_cast<double>(nll) * nll;

    const float nll_base = -(scale * base_log_prob[tok] + min_log_prob);
    st.sum_nll_base += nll_base;

    const float lse_shift = max_logit + log_sum_exp;
    double sum = 0.0;
    int imax_base = -1;
    float p_log_base_max = 0.0f;
    for (int i = 0; i < n_vocab; ++i) {
        const float p_log_base = scale * base_log_prob[i] + min_log_prob;
        if (i == 0 || p_log_base > p_log_base_max) {
            p_log_base_max = p_log_base;
            imax_base = i;
        }
        if (p_log_base > -16.0f) {
            const float p_base = std::exp(p_log_base);
            sum += static_cast<double>(p_base) * (p_log_base - logits[i] + lse_shift);
        }
    }
    st.sum_kld  += sum;
    st.sum_kld2 += sum * sum;
    ++st.count;
    if (imax == imax_base) ++st.n_same_top;
    return sum;
}

int main(int argc, char** argv) {
    std::string model_dir;
    std::string kld_file;
    std::string lora_path;
    int max_chunks = 0;
    size_t arena_mib = 21504;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
            return argv[++i];
        };
        if (a == "--model" || a == "-m") model_dir = next();
        else if (a == "--kld") kld_file = next();
        else if (a == "--lm-head-lora") lora_path = next();
        else if (a == "--chunks") max_chunks = std::stoi(next());
        else if (a == "--vram-arena-mib") arena_mib = static_cast<size_t>(std::stoull(next()));
    }
    if (model_dir.empty() || kld_file.empty()) {
        std::fprintf(stderr, "Usage: nefon-kld --model <dir> --kld <ref.kld> [--lm-head-lora <dir>] [--chunks N]\n");
        return 1;
    }

    std::ifstream in(kld_file, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "Failed to open %s\n", kld_file.c_str());
        return 1;
    }
    char magic[9] = {};
    in.read(magic, 8);
    if (std::strncmp(magic, "_logits_", 8) != 0) {
        std::fprintf(stderr, "Invalid .kld header in %s\n", kld_file.c_str());
        return 1;
    }
    uint32_t n_ctx = 0;
    int32_t n_vocab = 0, n_chunk = 0;
    in.read(reinterpret_cast<char*>(&n_ctx), sizeof(n_ctx));
    in.read(reinterpret_cast<char*>(&n_vocab), sizeof(n_vocab));
    in.read(reinterpret_cast<char*>(&n_chunk), sizeof(n_chunk));
    std::vector<int32_t> tokens(static_cast<size_t>(n_ctx) * n_chunk);
    in.read(reinterpret_cast<char*>(tokens.data()), tokens.size() * sizeof(int32_t));
    if (!in) {
        std::fprintf(stderr, "Failed to read tokens from %s\n", kld_file.c_str());
        return 1;
    }
    if (max_chunks > 0 && max_chunks < n_chunk) n_chunk = max_chunks;

    const int first = static_cast<int>(n_ctx) / 2;
    const int n_eval = static_cast<int>(n_ctx) - 1 - first;
    const int nv = 2 * ((n_vocab + 1) / 2) + 4;
    std::fprintf(stderr, "[KLD] Ref=%s | n_ctx=%u n_vocab=%d chunks=%d eval_per_chunk=%d\n",
                 kld_file.c_str(), n_ctx, n_vocab, n_chunk, n_eval);

    EngineRuntimeConfig ecfg{};
    ecfg.vram_arena_mib = arena_mib;
    ecfg.alloc_prefix_ring = false;
    ecfg.alloc_tier2_cold_kv = false;
    ecfg.load_mtp = false;
    ecfg.lm_head_lora_path = lora_path;

    HyperFoldEngine engine;
    engine.init(model_dir, ecfg);

    std::vector<uint16_t> base_lp(static_cast<size_t>(n_eval) * nv);
    std::vector<float> h_logits(static_cast<size_t>(8) * n_vocab);
    std::vector<float> all_klds;
    all_klds.reserve(static_cast<size_t>(n_eval) * n_chunk);
    KldStats total_st{};

    const int n_threads = std::min(16, std::max(1, static_cast<int>(std::thread::hardware_concurrency())));
    auto t_start = std::chrono::steady_clock::now();

    for (int c = 0; c < n_chunk; ++c) {
        in.read(reinterpret_cast<char*>(base_lp.data()), base_lp.size() * sizeof(uint16_t));
        if (!in) {
            std::fprintf(stderr, "EOF reading chunk %d\n", c);
            break;
        }

        engine.reset_state();
        std::vector<int64_t> ctoks(n_ctx);
        for (uint32_t i = 0; i < n_ctx; ++i) {
            ctoks[i] = static_cast<int64_t>(tokens[static_cast<size_t>(c) * n_ctx + i]);
        }

        // Prefill first half (0 .. first-1)
        engine.forward_tokens(ctoks.data(), first, /*compute_logits=*/false);

        // Evaluate second half (first .. n_ctx-2) in batches of 8 via verify graph + 0ns commit!
        std::vector<float> chunk_klds(n_eval, 0.0f);
        std::vector<KldStats> t_stats(n_threads);

        for (int off = 0; off < n_eval; off += 4) {
            const int mb = std::min(4, n_eval - off);
            const float* d_log = engine.forward_verify_speculative(ctoks.data() + first + off, mb);
            (void)cudaMemcpyAsync(h_logits.data(), d_log, static_cast<size_t>(mb) * n_vocab * sizeof(float),
                                  cudaMemcpyDeviceToHost, engine.compute_stream());
            (void)cudaStreamSynchronize(engine.compute_stream());
            engine.commit_speculative(ctoks.data() + first + off, mb, mb);

            std::vector<std::thread> ths;
            ths.reserve(mb);
            for (int b = 0; b < mb; ++b) {
                ths.emplace_back([&, b]() {
                    const int j = off + b;
                    const int next_tok = static_cast<int>(ctoks[first + j + 1]);
                    const float* lptr = h_logits.data() + static_cast<size_t>(b) * n_vocab;
                    if (c == 0 && j < 5) {
                        int im = 0; float mv = lptr[0];
                        for (int i = 1; i < n_vocab; ++i) if (lptr[i] > mv) { mv = lptr[i]; im = i; }
                        const uint16_t* bp = base_lp.data() + static_cast<size_t>(j) * nv;
                        const float* d = reinterpret_cast<const float*>(bp);
                        const uint16_t* bq = bp + 4;
                        int imb = 0; uint16_t mvb = bq[0];
                        for (int i = 1; i < n_vocab; ++i) if (bq[i] > mvb) { mvb = bq[i]; imb = i; }
                        std::fprintf(stderr, "  [DBG j=%d] in_tok=%lld next_tok=%d | nefon_top=%d (val=%.2f, next_val=%.2f) | bf16_top=%d (lp=%.3f, next_lp=%.3f)\n",
                                     j, (long long)ctoks[first + j], next_tok, im, mv, lptr[next_tok],
                                     imb, d[0]*mvb + d[1], d[0]*bq[next_tok] + d[1]);
                    }
                    double k = eval_pos_kld(
                        n_vocab,
                        lptr,
                        base_lp.data() + static_cast<size_t>(j) * nv,
                        next_tok,
                        t_stats[b % n_threads]);
                    chunk_klds[j] = static_cast<float>(k);
                });
            }
            for (auto& th : ths) th.join();
        }

        for (const auto& s : t_stats) {
            total_st.sum_nll += s.sum_nll;
            total_st.sum_nll2 += s.sum_nll2;
            total_st.sum_nll_base += s.sum_nll_base;
            total_st.sum_kld += s.sum_kld;
            total_st.sum_kld2 += s.sum_kld2;
            total_st.n_same_top += s.n_same_top;
            total_st.count += s.count;
        }
        all_klds.insert(all_klds.end(), chunk_klds.begin(), chunk_klds.end());

        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        std::fprintf(stderr, "[Chunk %2d/%2d] mean_kld=%.6f same_top=%.3f%% ppl=%.4f (base=%.4f) [%.1fs]\n",
                     c + 1, n_chunk,
                     total_st.sum_kld / total_st.count,
                     100.0 * total_st.n_same_top / total_st.count,
                     std::exp(total_st.sum_nll / total_st.count),
                     std::exp(total_st.sum_nll_base / total_st.count),
                     elapsed);
    }

    std::sort(all_klds.begin(), all_klds.end());
    auto pct = [&](double p) -> float {
        size_t idx = std::min(all_klds.size() - 1, static_cast<size_t>(p * all_klds.size()));
        return all_klds[idx];
    };
    const double mean_kld = total_st.sum_kld / total_st.count;
    const double ppl = std::exp(total_st.sum_nll / total_st.count);
    const double base_ppl = std::exp(total_st.sum_nll_base / total_st.count);
    const double same_top = 100.0 * total_st.n_same_top / total_st.count;
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

    std::printf("\n=== NEFON KLD RESULT (vs %s) ===\n", kld_file.c_str());
    std::printf("Tokens evaluated : %zu (%d chunks x %d)\n", total_st.count, n_chunk, n_eval);
    std::printf("Elapsed          : %.2f s\n", elapsed);
    std::printf("Base PPL (BF16)  : %.6f\n", base_ppl);
    std::printf("Model PPL        : %.6f (Delta PPL = %+.6f)\n", ppl, ppl - base_ppl);
    std::printf("Mean KLD         : %.6f\n", mean_kld);
    std::printf("Median KLD       : %.6f\n", pct(0.50));
    std::printf("P95 KLD          : %.6f\n", pct(0.95));
    std::printf("P99 KLD          : %.6f\n", pct(0.99));
    std::printf("Max KLD          : %.6f\n", all_klds.back());
    std::printf("Same top-1       : %.3f%%\n", same_top);
    return 0;
}
