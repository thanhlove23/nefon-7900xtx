#pragma once
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace hf::w4_feature_receipt {
enum Counter { PromptSeedRows, AcceptedRefreshRows, DraftTop1Steps, SharedAuxLayers };
inline std::array<std::atomic<uint64_t>,4> values{};
inline bool enabled() {
    static const bool option=[] {
        const char* s=std::getenv("NEFON_W4_FEATURE_COUNTERS");
        return s && s[0]=='1' && s[1]=='\0';
    }();
    return option;
}
inline void add(Counter c,uint64_t amount=1) {
    if (amount != 0 && enabled()) values[c].fetch_add(amount,std::memory_order_relaxed);
}
inline uint64_t read(Counter c) {return values[c].load(std::memory_order_relaxed);}
} // namespace hf::w4_feature_receipt
