#pragma once

#include "constrained_grammar.hpp"
#include "server_helpers.hpp"
#include <cstdlib>
#include <stdexcept>

namespace hf {
// Qwen4 adaptation of catonooka/nefon #76. Only constrained requests copy logits to the host.
class ConstrainedDecoding {
    ConstrainedGrammar::Ptr grammar_;
    std::vector<float> logits_;
    bool mtp_ = false;

public:
    void configure(const Qwen4Tokenizer& tok, const nlohmann::json& body,
                   const nlohmann::json& tools, const ToolChoiceSpec& choice, ChatEncodeOptions& opts) {
        if (!constrained_grammar_enabled()) return;
        const auto rf = ResponseFormatSpec::parse(body);
        if (rf.active() && choice.forces_tool())
            throw std::runtime_error("response_format cannot be combined with a forced tool call");
        if (!rf.active() && !(tool_grammar_enabled() && choice.forces_tool())) return;

        auto index = GrammarVocabIndex::from_tokenizer(tok);
        if (rf.kind == ResponseFormatSpec::Kind::JsonObject) {
            grammar_ = ConstrainedGrammar::json_object(index);
        } else if (rf.kind == ResponseFormatSpec::Kind::JsonSchema) {
            grammar_ = ConstrainedGrammar::json_schema(index, rf.schema);
        } else {
            ConstrainedGrammar::Options xml;
            xml.require_tool_call = true;
            if (choice.mode == ToolChoiceMode::Named) xml.forced_tool = choice.function_name;
            grammar_ = ConstrainedGrammar::xml_tool_calls(index, tools, xml);
            // The server appends this prefix to the prompt, not to the sampled token stream.
            if (!grammar_->accept_text(choice.forced_prefix()))
                throw std::runtime_error("invalid forced tool prefix");
        }
        // Start directly in the answer; injected reasoning tokens would bypass the mask.
        const char* mtp = std::getenv("NEFON_CONSTRAINED_MTP");
        mtp_ = mtp && std::string_view(mtp) == "1" && !body.contains("stop") && !body.contains("stop_sequences");
        opts.enable_thinking = false;
        opts.reasoning_effort = "off";
    }

    bool active() const { return bool(grammar_); }

    // A legal global argmax is also the masked argmax. On a later mismatch
    // leave the last legal token pending; only row zero needs a host fallback.
    int filter_greedy(auto& engine, const auto& sp, uint64_t step, int64_t* ids, int count) {
        for (int i = 0; i < count; ++i) {
            const auto id = ids[i];
            const auto* mask = grammar_->mask();
            if (id < 0 || id >= grammar_->vocab().vocab_size || !(mask[id >> 5] & (1u << (id & 31)))) {
                if (i) return i;
                ids[0] = sample_next(engine, sp, step);
                return 1;
            }
            if (!grammar_->accept_token(id)) throw std::runtime_error("grammar rejected verified token");
            if (grammar_->finished()) return i + 1;
        }
        return count;
    }

    bool try_step(auto& gaad, auto& engine, int64_t pending, int max_ctx, int room, int left,
                  const auto& think, const auto& force, const auto& spec, const auto& sp,
                  uint64_t& step, auto& result) {
        if (!active()) return gaad.try_step(engine, pending, max_ctx, room, left, think, force, spec, sp, step, result);
        if (!mtp_ || sp.temperature != 0.f || !spec.use_spec || !engine.has_mtp() ||
            engine.has_dflash2() || engine.has_dfly2() || think.in_think || force.active() || left < 2) return false;
        const int k = std::min({spec.cur_k, room, left - 1});
        if (k < 1) return false;
        const auto current = step++;
        result = engine.decode_step_speculative_mtp(pending, k, sp, current, {},
            [&](int64_t* ids, int n) { return filter_greedy(engine, sp, current, ids, n); });
        return true;
    }

    template<class Engine, class Params>
    int64_t sample_next(Engine& engine, const Params& sp, uint64_t step) {
        if (!grammar_) return engine.sample_token_gpu(sp, step);
        const auto* mask = grammar_->mask();
        const auto& vocab = grammar_->vocab();
        const int eos = vocab.eos_token;
        const bool can_stop = eos >= 0 && eos < vocab.vocab_size && (mask[eos >> 5] & (1u << (eos & 31)));
        int64_t token = -1;
        const int forced = grammar_->forced_token_of(mask, token);
        if (forced < 0) {
            if (!can_stop) throw std::runtime_error("grammar has no valid continuation");
            token = eos;
        } else if (!forced || can_stop) {
            engine.copy_last_logits_to_host(logits_);
            if (logits_.size() != static_cast<size_t>(vocab.vocab_size))
                throw std::runtime_error("grammar vocabulary and logits differ");
            uint64_t rng = sp.seed ^ (step * 0x9E3779B97F4A7C15ull);
            token = sample_masked_token(logits_.data(), vocab.vocab_size, mask,
                                        sp.temperature, sp.top_p, sp.top_k, rng);
        }
        if (!grammar_->accept_token(token)) throw std::runtime_error("grammar rejected sampled token");
        return token;
    }
};
} // namespace hf
