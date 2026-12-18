#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <stdexcept>
#include <string_view>

namespace hf::w5_trim {
inline bool flag(const char* s) {
    if (!s || std::string_view(s)=="0") return false;
    if (std::string_view(s)=="1") return true;
    throw std::invalid_argument("W5 trim flags accept only 0 or 1");
}
struct Options {
    bool lazy=false, rotor=false, tape=false, probe=false;
    bool any() const {return lazy || rotor || tape || probe;}
};
// A small INT8 cache can fit even where full-context INT8 cannot. Keep
// the same upper bound and require an exact logical capacity on both sides.
constexpr bool linked_capacity(int context, int main, int mtp) {
    return context >= 256 && context <= 262144 && main == context && mtp == context;
}
constexpr bool exact_entry(int start,int end,bool mask) {return start==0 && end==0 && !mask;}
constexpr bool same_rotor_stream(bool shared,std::uintptr_t owner,std::uintptr_t stream) {
    return !shared || (owner && owner==stream);
}
struct ByteRange {
    std::uintptr_t begin=0;
    std::size_t bytes=0;
    constexpr bool valid() const {return begin && bytes && bytes<=std::numeric_limits<std::uintptr_t>::max()-begin;}
    constexpr bool covers(std::uintptr_t a,std::size_t n) const {
        return a>=begin && a-begin<=bytes && n<=bytes-(a-begin);
    }
    constexpr bool owns(std::uintptr_t a) const {return covers(a,1);}
};
struct WorkOwnership {
    ByteRange arena,work,low_guard,replay,high_guard;
    constexpr bool valid() const {
        return arena.valid() && work.valid() && low_guard.valid() && replay.valid() && high_guard.valid() &&
            arena.covers(work.begin,work.bytes) && arena.covers(high_guard.begin,high_guard.bytes) &&
            work.begin+work.bytes==low_guard.begin && low_guard.begin+low_guard.bytes==replay.begin &&
            replay.begin+replay.bytes==high_guard.begin && high_guard.begin+high_guard.bytes==arena.begin+arena.bytes;
    }
    const char* label(std::uintptr_t a) const {
        if (work.owns(a)) return "work span past its end";
        if (replay.owns(a)) return "replay";
        if (low_guard.owns(a) || high_guard.owns(a)) return "canary";
        if (arena.owns(a)) return "fixed";
        return "unregistered-external";
    }
    void require(std::uintptr_t a,std::size_t n) const {
        if (!work.owns(a) || !work.covers(a,n))
            throw std::runtime_error(std::string("W5 diagnostic scratch ownership: ")+label(a));
    }
};
constexpr std::size_t guard_each=2048;
constexpr std::size_t mtp_diag_single_work=68ull<<20;
constexpr std::size_t mtp_diag_single_parent=72ull<<20;
struct ScratchSplit {std::size_t work,tape_begin,end;};
constexpr ScratchSplit split_scratch(std::size_t capacity,std::size_t fixed,std::size_t tape) {
    if ((capacity|fixed|tape)&255 || capacity<2*guard_each || fixed>capacity-2*guard_each ||
        tape>capacity-fixed-2*guard_each || capacity-fixed-2*guard_each-tape<(384ull<<20))
        throw std::invalid_argument("W5 replay cannot preserve 384 MiB work and aligned guards");
    const auto work=capacity-fixed-2*guard_each-tape;
    return {work,fixed+work+guard_each,capacity};
}
}
