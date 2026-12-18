#pragma once

// Adapted from catonooka/nefon #49. Draft only XML structure for the
// external target verifier. A draft never authorizes or executes a tool.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "json.hpp"

namespace hf {

// The local performance and safe profiles stay unchanged unless explicitly enabled.
inline bool gaad_lite_env_enabled(const char* value) {
    return value && std::string_view(value) == "1";
}

// Cached process-wide toggle (read NEFON_GAAD_LITE once).
inline bool gaad_lite_enabled() {
    static const bool enabled = gaad_lite_env_enabled(std::getenv("NEFON_GAAD_LITE"));
    return enabled;
}

// Tool definition as extracted from the request's tools schema.
struct GaaDToolDef {
    std::string name;
    std::vector<std::string> params; // declaration / required order
};

class GaaDLiteDrafter {
public:
    using EncodeFn = std::function<std::vector<int>(const std::string&)>;

    // M = pending + K. Before #60, stay within the hot graph range M <= 6.
    static constexpr int kMaxDraftTokens = 5;
    static constexpr int kDefaultDraftTokens = 5;

    // Test sweeps can request a smaller K. Reject malformed or unsupported widths.
    static int draft_limit(const char* value) {
        if (!value) return kDefaultDraftTokens;
        for (int k = 1; k <= kMaxDraftTokens; ++k) {
            if (std::to_string(k) == value) return k;
        }
        return 0;
    }

    GaaDLiteDrafter() = default;

    GaaDLiteDrafter(std::vector<GaaDToolDef> tools,
                    EncodeFn encode,
                    std::string forced_tool_name = {},
                    bool enabled = true)
        : tools_(std::move(tools)),
          encode_(std::move(encode)),
          forced_tool_name_(std::move(forced_tool_name)),
          enabled_(enabled) {}

    // Extract tool names and ordered parameter names from OpenAI
    // ({type:function,function:{name,parameters}}) or Anthropic
    // ({name,input_schema}) tool schemas.
    //
    // nlohmann::json stores object keys sorted, so the preserved `required`
    // array order is used first ("declaration/required order"); remaining
    // optional properties follow in schema iteration order.
    static std::vector<GaaDToolDef> extract_tools(const nlohmann::json& tools) {
        std::vector<GaaDToolDef> out;
        if (!tools.is_array()) return out;
        for (const auto& tool : tools) {
            if (!tool.is_object()) continue;
            const nlohmann::json* fn = &tool;
            if (tool.contains("function") && tool["function"].is_object()) fn = &tool["function"];

            GaaDToolDef def;
            if (fn->contains("name") && (*fn)["name"].is_string()) {
                def.name = (*fn)["name"].get<std::string>();
            }
            if (def.name.empty()) continue;

            const nlohmann::json* schema = nullptr;
            if (fn->contains("parameters") && (*fn)["parameters"].is_object()) {
                schema = &(*fn)["parameters"];
            } else if (fn->contains("input_schema") && (*fn)["input_schema"].is_object()) {
                schema = &(*fn)["input_schema"];
            }
            if (schema) {
                auto add_unique = [&](const std::string& name) {
                    if (name.empty()) return;
                    if (std::find(def.params.begin(), def.params.end(), name) == def.params.end()) {
                        def.params.push_back(name);
                    }
                };
                if (schema->contains("required") && (*schema)["required"].is_array()) {
                    for (const auto& r : (*schema)["required"]) {
                        if (r.is_string()) add_unique(r.get<std::string>());
                    }
                }
                if (schema->contains("properties") && (*schema)["properties"].is_object()) {
                    const auto& props = (*schema)["properties"];
                    for (auto it = props.begin(); it != props.end(); ++it) add_unique(it.key());
                }
            }
            auto safe_name = [](const std::string& key) {
                return key.size() <= 256 && key.find_first_of("<>\r\n") == std::string::npos;
            };
            if (!safe_name(def.name) || !std::all_of(def.params.begin(), def.params.end(), safe_name))
                return {};
            for (const auto& prior : out) if (prior.name == def.name) return {};
            out.push_back(std::move(def));
        }
        return out;
    }

    bool enabled() const { return enabled_; }
    void set_enabled(bool v) { enabled_ = v; }

    // Deterministic structural suffix to append to the emitted content tail
    // (text after </think> / non-think mode), or empty when ambiguous.
    std::string draft_text(std::string_view tail) const {
        if (!enabled_) return {};
        return candidate(tail).suffix;
    }

    // Tokenized structural draft, capped to [1..max_draft] tokens and
    // kMaxDraftTokens. `seq_len` is the engine's committed position before the
    // child speculative step (used for rejection cooldown).
    std::vector<int64_t> draft(std::string_view tail, int max_draft, int64_t seq_len = 0) {
        if (!enabled_ || max_draft <= 0 || !encode_) return {};
        if (cooldown_active_ && seq_len == cooldown_seq_len_ && tail == cooldown_tail_) {
            return {};
        }
        const Candidate cand = candidate(tail);
        if (cand.suffix.empty()) return {};
        std::vector<int> ids = encode_suffix(cand.suffix, cand.anchor);
        if (ids.empty()) return {};

        const size_t limit = static_cast<size_t>(
            std::min({max_draft, kMaxDraftTokens, static_cast<int>(ids.size())}));
        if (limit == 0) return {};
        if (ids.size() > limit) ids.resize(limit);

        last_seq_len_ = seq_len;
        last_tail_ = std::string(tail);
        return std::vector<int64_t>(ids.begin(), ids.end());
    }

    // Feed back a speculative step result. A rejected draft (0 accepted) arms
    // a cooldown at the same (seq_len, tail) so the exact rejected suffix is
    // not re-drafted in a loop; any acceptance clears it.
    void observe(int64_t seq_len, int accepted_drafts) {
        if (accepted_drafts <= 0) {
            cooldown_active_ = true;
            cooldown_seq_len_ = seq_len;
            cooldown_tail_ = (last_seq_len_ == seq_len) ? last_tail_ : std::string{};
        } else {
            cooldown_active_ = false;
            cooldown_seq_len_ = 0;
            cooldown_tail_.clear();
        }
    }

private:
    struct Candidate {
        std::string suffix; // text to append after tail
        std::string anchor; // structural text immediately before suffix (BPE check)
    };

    const GaaDToolDef* find_tool(std::string_view name) const {
        for (const auto& t : tools_) {
            if (t.name == name) return &t;
        }
        return nullptr;
    }

    // Resolve a unique tool name from its emitted prefix.
    // Empty prefix is only unambiguous when forced or when there is one tool.
    const GaaDToolDef* tool_for_prefix(std::string_view prefix) const {
        if (prefix.empty()) {
            if (!forced_tool_name_.empty()) return find_tool(forced_tool_name_);
            if (tools_.size() == 1) return &tools_[0];
            return nullptr;
        }
        if (!forced_tool_name_.empty()) {
            const GaaDToolDef* forced = find_tool(forced_tool_name_);
            if (forced && forced->name.size() >= prefix.size() &&
                std::string_view(forced->name).substr(0, prefix.size()) == prefix) {
                return forced;
            }
            return nullptr;
        }
        const GaaDToolDef* matched = nullptr;
        for (const auto& t : tools_) {
            if (t.name.size() >= prefix.size() &&
                std::string_view(t.name).substr(0, prefix.size()) == prefix) {
                if (matched) return nullptr; // ambiguous across tools
                matched = &t;
            }
        }
        return matched;
    }

    static std::string first_step(const GaaDToolDef& tool) {
        if (tool.params.empty()) return "</function>\n</tool_call>";
        return "<parameter=" + tool.params[0] + ">\n";
    }

    static bool matches_prefix(const std::vector<std::string>& emitted,
                               const std::vector<std::string>& declared) {
        if (emitted.size() > declared.size()) return false;
        for (size_t i = 0; i < emitted.size(); ++i) {
            if (emitted[i] != declared[i]) return false;
        }
        return true;
    }

    static std::string after_params(const GaaDToolDef& tool,
                                    const std::vector<std::string>& emitted,
                                    bool leading_newline) {
        if (!matches_prefix(emitted, tool.params)) return {};
        std::string suffix;
        if (emitted.size() >= tool.params.size()) {
            suffix = "</function>\n</tool_call>";
        } else {
            suffix = "<parameter=" + tool.params[emitted.size()] + ">\n";
        }
        if (leading_newline) suffix.insert(suffix.begin(), '\n');
        return suffix;
    }

    // Try canonical boundary slice first; if the encoder merges across the
    // anchor/suffix boundary, fall back to encoding the exact suffix alone.
    // Target verify (Leviathan / greedy argmax) is lossless either way, so a
    // mismatched BPE token is cleanly rejected by the engine, never committed.
    std::vector<int> encode_suffix(const std::string& suffix, const std::string& anchor) const {
        if (!encode_) return {};
        std::vector<int> alone = encode_(suffix);
        if (alone.empty() || anchor.empty()) return alone;
        std::vector<int> pre = encode_(anchor);
        if (pre.empty()) return alone;
        std::string combined;
        combined.reserve(anchor.size() + suffix.size());
        combined += anchor;
        combined += suffix;
        std::vector<int> full = encode_(combined);
        if (full.size() > pre.size() &&
            std::equal(pre.begin(), pre.end(), full.begin())) {
            return std::vector<int>(full.begin() + static_cast<std::ptrdiff_t>(pre.size()), full.end());
        }
        return alone;
    }

    Candidate candidate(std::string_view tail) const {
        static constexpr std::string_view OPEN = "<tool_call>";
        static constexpr std::string_view CLOSE = "</tool_call>";
        static constexpr std::string_view FN = "<function=";
        static constexpr std::string_view PARAM = "<parameter=";
        static constexpr std::string_view PCLOSE = "</parameter>";

        const size_t open_pos = tail.rfind(OPEN);
        if (open_pos == std::string_view::npos) return {};
        if (tail.find(CLOSE, open_pos) != std::string_view::npos) return {};
        // Do not complete an XML example nested inside a string argument.
        if (open_pos > 0) {
            const auto prev = tail.rfind(OPEN, open_pos - 1);
            if (prev != std::string_view::npos && tail.find(CLOSE, prev) >= open_pos) return {};
        }

        const std::string_view block = tail.substr(open_pos + OPEN.size());
        if (block.empty()) {
            const GaaDToolDef* tool = tool_for_prefix("");
            if (!tool) return {};
            return {"\n" + std::string(FN) + tool->name + ">\n" + first_step(*tool), std::string(OPEN)};
        }

        const bool had_newline = block.front() == '\n';
        const std::string_view body = had_newline ? block.substr(1) : block;
        const std::string open_anchor = std::string(OPEN) + (had_newline ? "\n" : "");
        if (body.empty()) {
            const GaaDToolDef* tool = tool_for_prefix("");
            if (!tool) return {};
            return {std::string(FN) + tool->name + ">\n" + first_step(*tool), open_anchor};
        }

        // Partial `<function=` tag, e.g. tail ends at `<`, `<func`, `<function`.
        if (body.size() < FN.size()) {
            if (FN.substr(0, body.size()) != body) return {};
            const GaaDToolDef* tool = tool_for_prefix("");
            if (!tool) return {};
            return {std::string(FN.substr(body.size())) + tool->name + ">\n" + first_step(*tool),
                    std::string(body)};
        }
        if (body.substr(0, FN.size()) != FN) return {};

        const std::string_view rest = body.substr(FN.size());
        const size_t gt = rest.find('>');
        if (gt == std::string_view::npos) {
            const std::string_view partial = rest;
            const GaaDToolDef* tool = tool_for_prefix(partial);
            if (!tool) return {};
            return {tool->name.substr(partial.size()) + ">\n" + first_step(*tool),
                    std::string(body)};
        }

        const std::string_view name = rest.substr(0, gt);
        if (name.empty() || (!forced_tool_name_.empty() && name != forced_tool_name_)) return {};
        const GaaDToolDef* tool = find_tool(name);
        if (!tool) return {};
        const std::string_view after = rest.substr(gt + 1);
        if (after.empty()) {
            return {"\n" + first_step(*tool), std::string(body)};
        }
        if (after.front() != '\n') return {};
        if (after.size() == 1) {
            return {first_step(*tool), std::string(body)};
        }

        // Never guess freeform parameter values: only jump after a closed
        // `</parameter>` (with optional trailing newline already emitted).
        const bool ends_pclose =
            tail.size() >= PCLOSE.size() &&
            tail.substr(tail.size() - PCLOSE.size()) == PCLOSE;
        const bool ends_pclose_nl =
            tail.size() > PCLOSE.size() && tail.back() == '\n' &&
            tail.substr(tail.size() - PCLOSE.size() - 1, PCLOSE.size()) == PCLOSE;
        if (!ends_pclose && !ends_pclose_nl) return {};

        std::vector<std::string> emitted;
        size_t cur = 1; // skip header newline in `after`
        while (cur < after.size()) {
            if (after.compare(cur, 11, "</function>") == 0) return {};
            if (after.compare(cur, PARAM.size(), PARAM) != 0) return {};
            const size_t pgt = after.find('>', cur + PARAM.size());
            if (pgt == std::string_view::npos) return {};
            const std::string_view pname =
                after.substr(cur + PARAM.size(), pgt - (cur + PARAM.size()));
            if (pname.empty()) return {};
            if (pgt + 1 >= after.size() || after[pgt + 1] != '\n') return {};
            emitted.emplace_back(pname);
            const size_t pclose = after.find(PCLOSE, pgt + 2);
            if (pclose == std::string_view::npos) return {};
            const size_t after_close = pclose + PCLOSE.size();
            if (after_close == after.size()) {
                std::string suffix = after_params(*tool, emitted, /*leading_newline=*/true);
                if (suffix.empty()) return {};
                return {std::move(suffix), std::string(PCLOSE)};
            }
            if (after[after_close] != '\n') return {};
            if (after_close + 1 == after.size()) {
                std::string suffix = after_params(*tool, emitted, /*leading_newline=*/false);
                if (suffix.empty()) return {};
                return {std::move(suffix), std::string(PCLOSE) + "\n"};
            }
            cur = after_close + 1;
        }
        return {};
    }

    std::vector<GaaDToolDef> tools_;
    EncodeFn encode_;
    std::string forced_tool_name_;
    bool enabled_ = true;

    bool cooldown_active_ = false;
    int64_t cooldown_seq_len_ = 0;
    std::string cooldown_tail_;
    int64_t last_seq_len_ = 0;
    std::string last_tail_;
};

} // namespace hf
