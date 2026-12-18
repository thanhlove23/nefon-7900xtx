#pragma once

#include "gaad_lite_drafter.hpp"
#include "gaad_verify.hpp"
#include "server_helpers.hpp"

#include <cstdio>

namespace hf {

// The ordinary and forced-budget exits from reasoning share this one-shot state.
struct ToolChoiceForce {
    bool waiting_close = false;
    bool triggered = false;
    int64_t close_id = 0;
    std::vector<int64_t> tokens;

    static ToolChoiceForce make(bool start_in_think,
                                const std::vector<int64_t>& forced_ids,
                                const Qwen4Tokenizer& tok) {
        ToolChoiceForce f;
        if (start_in_think && !forced_ids.empty()) {
            f.waiting_close = true;
            f.close_id = tok.think_close_id();
            f.tokens = forced_ids;
        }
        return f;
    }

    bool active() const { return waiting_close; }
    bool due() const { return triggered; }
    int64_t stop_token() const { return waiting_close ? close_id : -1; }

    void observe(int64_t tok_id) {
        if (waiting_close && tok_id == close_id) {
            waiting_close = false;
            triggered = true;
        }
    }

    const std::vector<int64_t>* consume_for_think_close() {
        if (!waiting_close) return nullptr;
        waiting_close = false;
        triggered = false;
        return &tokens;
    }

    template <class Engine, class Params, class Emit>
    bool inject(Engine& eng, int64_t& pending, const Params& sp, uint64_t& step_ctr,
                int max_ctx, Emit&& emit, int output_left = -1) {
        triggered = false;
        if (tokens.empty()) return true;
        std::vector<int64_t> seq;
        seq.reserve(tokens.size() + 1);
        seq.push_back(pending);
        // A request may end partway through the forced prefix. In that case
        // the last visible token must still be pending, just as in verify.
        if (output_left == 0) return false;
        const bool cut = output_left > 0 && output_left <= static_cast<int>(tokens.size());
        const int feed = cut ? output_left - 1 : static_cast<int>(tokens.size());
        seq.insert(seq.end(), tokens.begin(), tokens.begin() + feed);
        if (eng.seq_len() + static_cast<int>(seq.size()) + 1 > max_ctx) return true;
        eng.forward_tokens(seq.data(), static_cast<int>(seq.size()), true);
        const int count = cut ? output_left : feed;
        for (int i = 0; i < count; ++i) {
            pending = tokens[i];
            if (!emit(pending)) return false;
        }
        if (cut) return false;
        pending = eng.sample_token_gpu(sp, step_ctr++);
        return emit(pending);
    }
};

// Request-local glue shared by both protocols and both stream modes.
// Only text returned as content by ThinkSplit can trigger an XML proposal.
class GaaDRequest {
public:
    template<class Tokenizer>
    static GaaDRequest make(const Tokenizer& tok, const nlohmann::json& tools,
                            const ToolChoiceSpec& choice, bool has_string_stops,
                            bool single_tool_stream, std::string_view prefix,
                            bool enabled = gaad_lite_enabled()) {
        GaaDRequest req;
        // A user stop string can straddle tokens. Keep the old route in that case.
        if (!enabled || has_string_stops || choice.mode == ToolChoiceMode::None ||
            !tools.is_array() || tools.empty()) return req;
        auto defs = GaaDLiteDrafter::extract_tools(tools);
        if (defs.empty()) return req;
        if (single_tool_stream) {
            req.stops_.tool_end = tok.special_token_id("</tool_call>");
            if (req.stops_.tool_end < 0) return req;
        }
        req.stops_.im_end = tok.im_end_id();
        req.stops_.eot = tok.eot_token_id();
        req.limit_ = GaaDLiteDrafter::draft_limit(std::getenv("NEFON_GAAD_MAX_K"));
        if (req.limit_ == 0) return req;
        req.drafter_ = GaaDLiteDrafter(std::move(defs), [&tok](const std::string& text) {
            const auto ids = tok.tokenize_segment(text, true);
            return std::vector<int>(ids.begin(), ids.end());
        }, choice.mode == ToolChoiceMode::Named ? choice.function_name : "");
        req.feed(prefix);
        return req;
    }

    bool enabled() const { return limit_ > 0; }

    void feed(std::string_view content) {
        if (!enabled() || content.empty()) return;
        // Avoid keeping a second full transcript in streaming requests.
        static constexpr std::string_view open = "<tool_call>";
        constexpr size_t max_tail = 8192;
        tail_.append(content);
        if (tail_.ends_with("</tool_call>")) {
            tail_.clear();
            return;
        }
        if (tail_.size() > max_tail) tail_.erase(0, tail_.size() - max_tail);
        if (!tail_.starts_with(open)) {
            const size_t pos = tail_.find(open);
            if (pos != std::string::npos) tail_.erase(0, pos);
            else if (tail_.size() >= open.size()) tail_.erase(0, tail_.size() - open.size() + 1);
        }
    }

    // native_room is W3's speculative_room(max_ctx, pending). A point-mass
    // external proposal consumes target rows, even with no native MTP slots.
    template<class Engine, class Think, class Params, class Result>
    bool try_step(Engine& eng, int64_t pending, int max_ctx, int native_room,
                  int output_left, const Think& think, const ToolChoiceForce& force,
                  const AdaptiveSpecController& spec, const Params& sp,
                  uint64_t& step_ctr, Result& result) {
        xml_step_ = false;
        const int pos = eng.seq_len();
        SpeculativeStops stops;
        int verified = -1;
        if (enabled()) {
            stops = stops_;
            static const bool tracing = gaad_lite_env_enabled(std::getenv("NEFON_GAAD_TRACE"));
            if (tracing) stops.verified = &verified;
            stops.stop_token = force.stop_token();
            if (think.in_think && think.limit > 0)
                output_left = std::min(output_left, think.limit - think.used);
            if (output_left < 2) return false; // leave the final token to M=1
            stops.max_emitted = output_left;
            native_room = std::min(native_room, output_left - 1);
            if (!think.in_think && !force.active() && tail_.starts_with("<tool_call>")) {
                const int k = std::min({max_ctx - pos - 1, output_left - 1, limit_});
                const auto draft = drafter_.draft(tail_, k, pos);
                if (!draft.empty()) {
                    const int n = static_cast<int>(draft.size());
                    result = eng.decode_step_speculative_external(pending, draft.data(), n, sp,
                                                                  step_ctr++, stops);
                    result.actual_lookup_k = 0; // XML is independent of n-gram lookup
                    xml_step_ = true;
                    drafter_.observe(pos, result.num_accepted_drafts);
                    if (tracing) trace("xml", pos, n, verified, result, eng.seq_len() - pos);
                    return true;
                }
            }
        } else if (force.active()) {
            return false;
        }
        if (native_room < 1 || (!spec.use_spec && !eng.has_ngram_lookup_match(pending)))
            return false;
        const int k = std::min(spec.cur_k, native_room);
        result = eng.decode_step_speculative(pending, k, sp, step_ctr++, stops);
        if (stops.verified && force.active())
            trace("think", pos, result.actual_native_mtp_k, verified, result, eng.seq_len() - pos);
        return true;
    }

    // Do not train the native K3 latency/acceptance controller on XML proposals.
    void observe(AdaptiveSpecController& spec, int accepted, int emitted,
                 double step_ms, bool overhead) const {
        if (xml_step_) {
            ++spec.total_spec_steps;
            spec.total_accepted += accepted;
        } else {
            spec.observe_spec(accepted, emitted, step_ms, overhead);
        }
    }

private:
    template<class Result>
    static void trace(const char* kind, int pos, int k, int verified, const Result& r, int advanced) {
        std::fprintf(stderr, "[gaad] %s pos=%d K=%d verified=%d accepted=%d emitted=%d advanced=%d\n",
                     kind, pos, k, verified, r.num_accepted_drafts, r.num_emitted, advanced);
    }

    GaaDLiteDrafter drafter_;
    SpeculativeStops stops_;
    int limit_ = 0;
    bool xml_step_ = false;
    std::string tail_;
};

} // namespace hf
