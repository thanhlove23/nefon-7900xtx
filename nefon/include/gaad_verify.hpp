#pragma once

#include <cstdint>

namespace hf {

// Emitted tokens are shifted one place relative to verify_tokens:
// verify = [old pending, draft0, ...], emitted = [draft0, ..., bonus/correction].
// Keep the first boundary as the NEW pending token. Commit only the inputs
// preceding it, always passing the original M to the recurrent/QSA replay.
struct SpeculativeStops {
    int64_t stop_token = -1;  // </think> while a forced call is waiting
    int64_t im_end = -1;
    int64_t eot = -1;
    int64_t tool_end = -1;    // single-tool SSE cap
    int max_emitted = 0;     // zero leaves the old engine path unbounded
    int* verified = nullptr;  // optional synchronous host receipt before stop truncation

    template<class Result>
    void truncate_before_commit(Result& r) const {
        if (verified) *verified = r.num_accepted_drafts;
        if (max_emitted > 0 && r.num_emitted > max_emitted) {
            r.num_emitted = max_emitted;
            r.num_accepted_drafts = max_emitted - 1;
        }
        if (stop_token < 0 && im_end < 0 && eot < 0 && tool_end < 0) return;
        for (int i = 0; i < r.num_emitted; ++i) {
            const int64_t id = r.emitted_tokens[i];
            if (id >= 0 && (id == stop_token || id == im_end || id == eot || id == tool_end)) {
                r.num_emitted = i + 1;
                r.num_accepted_drafts = i;
                return;
            }
        }
    }
};

} // namespace hf
