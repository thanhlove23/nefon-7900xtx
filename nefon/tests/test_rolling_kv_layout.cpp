#include "kernel_contract.cuh"

#include <cstdio>

int main() {
    using hf::rolling_kv_compaction_batch_count;

    hf::EngineRuntimeConfig cfg;
    if (cfg.rolling_kv_tail_tokens != 65536 ||
        cfg.rolling_kv_tail_tokens != hf::EngineRuntimeConfig::DEFAULT_ROLLING_KV_TAIL_TOKENS) {
        std::fprintf(stderr, "rolling KV layout: unexpected default exact tail %d\n", cfg.rolling_kv_tail_tokens);
        return 1;
    }
    cfg.rolling_kv_tail_tokens = 32768;

    struct Case {
        int exact_tokens;
        int physical_tokens;
        int append_tokens;
        int max_physical_tokens;
        int exact_tail_tokens;
        int batch_tokens;
        int expected_batches;
    };

    // A small 32-token tail exercises exact-tail and capacity boundaries without model KV allocation.
    constexpr int batch = hf::QsaPagedKvCache::ROLLING_COMPACT_BATCH;
    const Case cases[] = {
        {32, 32, 7, 64, 32, 8, 0},
        {39, 39, 1, 64, 32, 8, 1},
        {32, 32, 8, 64, 32, 8, 1},
        // Capacity pressure can require more batches than the tail-boundary trigger.
        {39, 39, 16, 40, 32, 8, 3},
        {cfg.rolling_kv_tail_tokens + batch - 1, cfg.rolling_kv_tail_tokens + batch - 1, 1,
         cfg.rolling_kv_tail_tokens + 2 * batch, cfg.rolling_kv_tail_tokens, batch, 1},
    };
    for (const auto& c : cases) {
        const int actual = rolling_kv_compaction_batch_count(
            c.exact_tokens, c.physical_tokens, c.append_tokens,
            c.max_physical_tokens, c.exact_tail_tokens, c.batch_tokens);
        if (actual != c.expected_batches) {
            std::fprintf(stderr, "rolling KV layout: expected %d batches, got %d\n",
                         c.expected_batches, actual);
            return 1;
        }
    }
    return 0;
}
