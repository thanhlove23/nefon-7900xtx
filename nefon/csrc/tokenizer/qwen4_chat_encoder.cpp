#include "chat_encoder.hpp"

#include <algorithm>
#include <cctype>
#include <stdexcept>

namespace hf {

namespace {

static std::string lstrip_ws(std::string s) {
    size_t i = 0;
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    return s.substr(i);
}

static std::string rstrip_ws(std::string s) {
    size_t e = s.size();
    while (e > 0 && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\n' || s[e - 1] == '\r')) --e;
    return s.substr(0, e);
}

static std::string strip_ws(std::string s) {
    return rstrip_ws(lstrip_ws(std::move(s)));
}

static std::string json_to_text(const nlohmann::json& v) {
    if (v.is_null()) return "";
    if (v.is_string()) return v.get<std::string>();
    if (v.is_array()) {
        std::string acc;
        for (const auto& part : v) {
            if (part.is_string()) acc += part.get<std::string>();
            else if (part.is_object() && part.contains("text") && part["text"].is_string()) {
                acc += part["text"].get<std::string>();
            } else if (part.is_object()) {
                const std::string t = part.value("type", "");
                if (t == "image" || t == "image_url") {
                    acc += "<|vision_start|><|image_pad|><|vision_end|>";
                } else if (t == "video" || t == "video_url") {
                    acc += "<|vision_start|><|video_pad|><|vision_end|>";
                } else if (t == "audio" || t == "audio_url") {
                    acc += "<|audio_start|><|audio_pad|><|audio_end|>";
                }
            }
        }
        return acc;
    }
    return v.dump();
}

template <typename SpFn, typename DtFn>
static void emit_multimodal_placeholder(const std::string& ph, SpFn&& sp, DtFn&& dt) {
    static constexpr const char* kVisionTokens[] = {
        "<|vision_start|>", "<|vision_end|>",
        "<|image_pad|>", "<|video_pad|>",
        "<|audio_start|>", "<|audio_pad|>", "<|audio_end|>"
    };
    size_t pos = 0;
    while (pos < ph.size()) {
        size_t best_pos = std::string::npos;
        size_t best_len = 0;
        for (const char* tok : kVisionTokens) {
            size_t found = ph.find(tok, pos);
            if (found != std::string::npos && (best_pos == std::string::npos || found < best_pos)) {
                best_pos = found;
                best_len = std::char_traits<char>::length(tok);
            }
        }
        if (best_pos == std::string::npos) {
            dt(ph.substr(pos));
            break;
        }
        if (best_pos > pos) {
            dt(ph.substr(pos, best_pos - pos));
        }
        sp(ph.substr(best_pos, best_len));
        pos = best_pos + best_len;
    }
}

} // namespace

std::string Qwen4ChatEncoder::normalize_thinking_controls(
    std::optional<bool> enable_thinking,
    const std::string& reasoning_effort
) {
    // Normalize OpenAI/omp aliases -> exact Qwen4 levels (off/low/high/xhigh)
    std::string re = reasoning_effort;
    if (re == "none")    re = "off";
    if (re == "minimal") re = "low";
    if (re == "medium")  re = "high";
    if (re == "max")     re = "xhigh";

    if (!re.empty() && re != "off" && re != "low" && re != "high" && re != "xhigh") {
        throw std::runtime_error("Unsupported reasoning_effort: " + re);
    }

    if (!enable_thinking.has_value()) {
        return re.empty() ? "high" : re;
    }
    if (*enable_thinking == false) {
        return "off";
    }
    // enable_thinking == true
    if (re == "off") {
        return "off";
    }
    return re.empty() ? "high" : re;
}

std::vector<EncodeSegment> Qwen4ChatEncoder::encode_segments(
    const nlohmann::json& messages,
    const nlohmann::json& tools,
    const ChatEncodeOptions& opts
) const {
    const std::string eff = normalize_thinking_controls(opts.enable_thinking, opts.reasoning_effort);

    nlohmann::json msgs = nlohmann::json::array();
    // Prepend Qwen4 reasoning effort system instruction (matches encoding_qwen4.py exactly!)
    msgs.push_back({{"role", "system"}, {"content", "Reasoning effort is set to " + eff + "."}});

    for (const auto& m : messages) {
        nlohmann::json mc = m;
        if (mc.value("role", "") == "developer") mc["role"] = "system";
        if (!mc.contains("reasoning_content") && mc.contains("reasoning")) {
            mc["reasoning_content"] = mc["reasoning"];
        }
        msgs.push_back(std::move(mc));
    }

    if (!opts.preserve_thinking) {
        int last_user = -1;
        for (int i = static_cast<int>(msgs.size()) - 1; i >= 0; --i) {
            if (msgs[i].value("role", "") == "user") { last_user = i; break; }
        }
        for (int i = 0; i < last_user; ++i) {
            if (msgs[i].value("role", "") == "assistant") {
                msgs[i]["reasoning_content"] = "";
            }
        }
    }

    const bool has_tools = tools.is_array() && !tools.empty();
    int tools_target = has_tools ? 0 : -1;

    std::vector<EncodeSegment> segs;
    auto sp = [&](const std::string& t) { segs.push_back({t, true}); };
    auto dt = [&](const std::string& t) { if (!t.empty()) segs.push_back({t, false}); };

    for (size_t i = 0; i < msgs.size(); ++i) {
        const auto& m = msgs[i];
        const std::string role = m.value("role", "");
        const std::string content = m.contains("content") ? json_to_text(m["content"]) : "";

        if (role == "system") {
            sp("<|im_start|>system\n");
            dt(content);
            if (static_cast<int>(i) == tools_target) {
                if (!content.empty()) sp("\n\n");
                sp("# Tools\n\n"
                   "You may call one or more functions to assist with the user query.\n\n"
                   "You are provided with function signatures within <tools></tools> XML tags:\n"
                   "<tools>\n");
                for (const auto& t : tools) {
                    dt(t.dump());
                    sp("\n");
                }
                sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n");
                dt("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
                sp("</tool_call>");
            }
            sp("<|im_end|>\n");
        } else if (role == "user") {
            sp("<|im_start|>user\n");
            if (m.contains("content") && m["content"].is_array()) {
                std::string text;
                auto flush = [&]() {
                    if (!text.empty()) {
                        dt(text);
                        text.clear();
                    }
                };
                for (const auto& part : m["content"]) {
                    if (part.is_string()) {
                        text += part.get<std::string>();
                    } else if (part.is_object()) {
                        const std::string t = part.value("type", "");
                        if (t == "nefon_visual_placeholder" && part.contains("text") && part["text"].is_string()) {
                            flush();
                            emit_multimodal_placeholder(part["text"].get<std::string>(), sp, dt);
                        } else if (part.contains("text") && part["text"].is_string()) {
                            text += part["text"].get<std::string>();
                        } else if (t == "image" || t == "image_url") {
                            flush();
                            sp("<|vision_start|><|image_pad|><|vision_end|>");
                        } else if (t == "video" || t == "video_url") {
                            flush();
                            sp("<|vision_start|><|video_pad|><|vision_end|>");
                        } else if (t == "audio" || t == "audio_url") {
                            flush();
                            sp("<|audio_start|><|audio_pad|><|audio_end|>");
                        }
                    }
                }
                flush();
            } else {
                dt(content);
            }
            sp("<|im_end|>\n");
        } else if (role == "tool") {
            sp("<|im_start|>tool\n");
            dt(content);
            sp("\n<|im_end|>\n");
        } else if (role == "assistant") {
            sp("<|im_start|>assistant\n");
            std::string rc = m.contains("reasoning_content") ? strip_ws(json_to_text(m["reasoning_content"])) : "";
            sp("<think>");
            dt(rc);
            sp("</think>");
            dt(strip_ws(content));
            if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                for (const auto& tc : m["tool_calls"]) {
                    std::string fn_name;
                    nlohmann::json args;
                    if (tc.contains("function") && tc["function"].is_object()) {
                        fn_name = tc["function"].value("name", "");
                        args = tc["function"].value("arguments", nlohmann::json::object());
                    } else {
                        fn_name = tc.value("name", "");
                        args = tc.value("arguments", nlohmann::json::object());
                    }
                    if (args.is_string()) {
                        std::string as = strip_ws(args.get<std::string>());
                        if (as.empty()) {
                            args = nlohmann::json::object();
                        } else {
                            try {
                                args = nlohmann::json::parse(as);
                            } catch (...) {
                                args = nlohmann::json::object();
                            }
                        }
                    }
                    std::string body = "<function=" + fn_name + ">\n";
                    if (args.is_object()) {
                        for (auto it = args.begin(); it != args.end(); ++it) {
                            body += "<parameter=" + it.key() + ">\n";
                            body += it.value().is_string() ? it.value().get<std::string>() : it.value().dump();
                            body += "\n</parameter>\n";
                        }
                    }
                    body += "</function>\n";
                    sp("<tool_call>\n");
                    dt(body);
                    sp("</tool_call>");
                }
            }
            sp("<|im_end|>\n");
        }
    }

    if (opts.add_generation_prompt) {
        sp("<|im_start|>assistant\n<think>");
        if (eff == "off") {
            sp("</think>");
        }
    }

    return segs;
}

std::vector<int64_t> Qwen4ChatEncoder::render_tokens(
    const nlohmann::json& messages,
    const nlohmann::json& tools,
    const ChatEncodeOptions& opts
) const {
    auto segs = encode_segments(messages, tools, opts);
    std::vector<int64_t> ids;
    for (const auto& seg : segs) {
        auto piece = tok_.tokenize_segment(seg.text, seg.allow_special);
        ids.insert(ids.end(), piece.begin(), piece.end());
    }
    return ids;
}

static std::string infer_schema_type(const nlohmann::json& schema) {
    if (!schema.is_object()) return "";
    if (schema.contains("type")) {
        const auto& t = schema["type"];
        if (t.is_string()) {
            std::string s = t.get<std::string>();
            std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            return s;
        }
        if (t.is_array()) {
            for (const auto& item : t) {
                if (item.is_string() && item.get<std::string>() != "null") {
                    std::string s = item.get<std::string>();
                    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                    return s;
                }
            }
            return "null";
        }
    }
    for (const char* uk : {"anyOf", "oneOf"}) {
        if (schema.contains(uk) && schema[uk].is_array()) {
            for (const auto& choice : schema[uk]) {
                std::string k = infer_schema_type(choice);
                if (!k.empty() && k != "null") return k;
            }
        }
    }
    if (schema.contains("properties")) return "object";
    if (schema.contains("items")) return "array";
    return "";
}

static nlohmann::json find_tool_parameters(const nlohmann::json& tools, const std::string& fn_name) {
    if (!tools.is_array()) return nlohmann::json::object();
    for (const auto& tool : tools) {
        if (!tool.is_object()) continue;
        const nlohmann::json* fn = nullptr;
        if (tool.contains("function") && tool["function"].is_object()) fn = &tool["function"];
        else fn = &tool;
        if (fn->value("name", "") == fn_name) {
            if (fn->contains("parameters") && (*fn)["parameters"].is_object()) return (*fn)["parameters"];
            return nlohmann::json::object();
        }
    }
    return nlohmann::json::object();
}

static bool has_exact_required(const nlohmann::json& schema, const char* first, const char* second) {
    if (!schema.is_object() || !schema.contains("required") || !schema["required"].is_array() ||
        schema["required"].size() != 2) return false;
    bool has_first = false, has_second = false;
    for (const auto& key : schema["required"]) {
        if (!key.is_string()) return false;
        const std::string name = key.get<std::string>();
        has_first |= name == first;
        has_second |= name == second;
    }
    return has_first && has_second;
}

static bool has_exact_properties(const nlohmann::json& schema, const char* first, const char* second) {
    if (!schema.is_object() || !schema.contains("properties") || !schema["properties"].is_object() ||
        schema["properties"].size() != 2) return false;
    return schema["properties"].contains(first) && schema["properties"].contains(second);
}

static bool is_edit_tool_schema(const nlohmann::json& parameters) {
    if (!has_exact_properties(parameters, "path", "edits") ||
        !has_exact_required(parameters, "path", "edits")) return false;
    const auto& props = parameters["properties"];
    const auto& edits = props["edits"];
    if (infer_schema_type(props["path"]) != "string" || infer_schema_type(edits) != "array" ||
        !edits.is_object() || !edits.contains("items") || !edits["items"].is_object()) return false;
    const auto& item = edits["items"];
    if (infer_schema_type(item) != "object" || !has_exact_properties(item, "oldText", "newText") ||
        !has_exact_required(item, "oldText", "newText")) return false;
    const auto& item_props = item["properties"];
    return infer_schema_type(item_props["oldText"]) == "string" &&
           infer_schema_type(item_props["newText"]) == "string";
}

static bool normalize_edit_arguments(nlohmann::json& args) {
    if (!args.is_object()) return false;
    nlohmann::json normalized = args;
    if (args.size() == 3 && args.contains("path") && args["path"].is_string() && !args.contains("edits")) {
        const bool snake = args.contains("old_text") && args.contains("new_text");
        const bool camel = args.contains("oldText") && args.contains("newText");
        if (snake != camel) {
            const char* old_key = snake ? "old_text" : "oldText";
            const char* new_key = snake ? "new_text" : "newText";
            if (args[old_key].is_string() && args[new_key].is_string()) {
                normalized = {
                    {"path", args["path"]},
                    {"edits", nlohmann::json::array({{
                        {"oldText", args[old_key]}, {"newText", args[new_key]}
                    }})}
                };
                args = std::move(normalized);
                return true;
            }
        }
        return false;
    }

    if (args.size() != 2 || !args.contains("path") || !args["path"].is_string() ||
        !args.contains("edits") || !args["edits"].is_array()) return false;
    bool changed = false;
    for (auto& item : normalized["edits"]) {
        if (!item.is_object() || item.size() != 2) return false;
        const bool camel = item.contains("oldText") && item.contains("newText");
        const bool snake = item.contains("old_text") && item.contains("new_text");
        if (camel == snake) return false;
        const char* old_key = snake ? "old_text" : "oldText";
        const char* new_key = snake ? "new_text" : "newText";
        if (!item[old_key].is_string() || !item[new_key].is_string()) return false;
        if (snake) {
            item = {{"oldText", item[old_key]}, {"newText", item[new_key]}};
            changed = true;
        }
    }
    if (changed) args = std::move(normalized);
    return changed;
}

static const nlohmann::json* edit_alias_schema(const nlohmann::json& parameters, const std::string& name) {
    const auto& props = parameters["properties"];
    const auto& item_props = props["edits"]["items"]["properties"];
    if (name == "old_text" || name == "oldText") return &item_props["oldText"];
    if (name == "new_text" || name == "newText") return &item_props["newText"];
    return nullptr;
}

// Unquote a JSON string literal; anything else comes back unchanged.
static std::string unquote_json_string(const std::string& s) {
    if (s.size() < 2 || s.front() != '"' || s.back() != '"') return s;
    try {
        const nlohmann::json value = nlohmann::json::parse(s);
        if (value.is_string()) return value.get<std::string>();
    } catch (...) {
    }
    return s;
}

static bool boolean_from_text(const std::string& raw, bool& out) {
    std::string text = strip_ws(unquote_json_string(raw));
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (text == "true" || text == "yes" || text == "1") { out = true; return true; }
    if (text == "false" || text == "no" || text == "0") { out = false; return true; }
    return false;
}

static nlohmann::json decode_tool_param_value(const std::string& raw, const nlohmann::json& prop_schema) {
    const std::string kind = infer_schema_type(prop_schema);
    if (kind == "string") return raw;
    if (kind == "boolean") {
        bool value = false;
        if (boolean_from_text(raw, value)) return nlohmann::json(value);
    }
    try {
        const std::string text = (kind == "integer" || kind == "number") ? unquote_json_string(raw) : raw;
        nlohmann::json val = nlohmann::json::parse(text);
        if (kind == "integer") {
            if (val.is_number_integer()) return val;
            if (val.is_number_float()) {
                double d = val.get<double>();
                if (d == static_cast<double>(static_cast<int64_t>(d))) return static_cast<int64_t>(d);
            }
            return raw;
        }
        if (kind == "number")  return val.is_number() ? val : nlohmann::json(raw);
        if (kind == "boolean") return val.is_boolean() ? val : nlohmann::json(raw);
        if (kind == "object")  return val.is_object() ? val : nlohmann::json(raw);
        if (kind == "array")   return val.is_array() ? val : nlohmann::json(raw);
        if (kind == "null")    return val.is_null() ? val : nlohmann::json(raw);
        return val;
    } catch (...) {
        return raw;
    }
}

void Qwen4ChatEncoder::parse_tool_calls(
    const std::string& content_raw,
    std::string& out_clean_content,
    nlohmann::json& out_tool_calls,
    const nlohmann::json& tools,
    const std::string& id_prefix
) {
    out_tool_calls = nlohmann::json::array();
    out_clean_content.clear();

    const std::string OPEN = "<tool_call>";
    const std::string CLOSE = "</tool_call>";
    size_t pos = 0;
    int call_idx = 0;

    while (pos < content_raw.size()) {
        size_t o = content_raw.find(OPEN, pos);
        if (o == std::string::npos) {
            out_clean_content += content_raw.substr(pos);
            break;
        }
        out_clean_content += content_raw.substr(pos, o - pos);
        size_t c = content_raw.find(CLOSE, o + OPEN.size());
        if (c == std::string::npos) {
            out_clean_content += content_raw.substr(o);
            break;
        }

        std::string block = content_raw.substr(o + OPEN.size(), c - (o + OPEN.size()));
        // Normalize CRLF -> LF for robust tag matching
        block.erase(std::remove(block.begin(), block.end(), '\r'), block.end());

        size_t fn_pos = block.find("<function=");
        size_t fn_end = (fn_pos != std::string::npos) ? block.find('>', fn_pos + 10) : std::string::npos;
        if (fn_pos != std::string::npos && fn_end != std::string::npos) {
            std::string fn_name = strip_ws(block.substr(fn_pos + 10, fn_end - (fn_pos + 10)));
            nlohmann::json parameters = find_tool_parameters(tools, fn_name);
            nlohmann::json props = parameters.contains("properties") && parameters["properties"].is_object()
                ? parameters["properties"] : nlohmann::json::object();
            const bool edit_schema = fn_name == "edit" && is_edit_tool_schema(parameters);
            nlohmann::json args = nlohmann::json::object();
            size_t fn_close = block.find("</function>", fn_end + 1);
            std::string body = (fn_close != std::string::npos)
                ? block.substr(fn_end + 1, fn_close - (fn_end + 1))
                : block.substr(fn_end + 1);

            size_t p = 0;
            while (true) {
                size_t ps = body.find("<parameter=", p);
                if (ps == std::string::npos) break;
                size_t pe = body.find('>', ps + 11);
                if (pe == std::string::npos) break;
                std::string pname = strip_ws(body.substr(ps + 11, pe - (ps + 11)));
                size_t pc = body.find("</parameter>", pe + 1);
                if (pc == std::string::npos) break;
                std::string pval = body.substr(pe + 1, pc - (pe + 1));
                // Strip single leading/trailing newline from XML wrapper
                if (!pval.empty() && pval.front() == '\n') pval.erase(0, 1);
                if (!pval.empty() && pval.back() == '\n') pval.pop_back();
                nlohmann::json prop_schema =
                    (props.is_object() && props.contains(pname)) ? props[pname] : nlohmann::json();
                if (edit_schema) {
                    if (const auto* alias_schema = edit_alias_schema(parameters, pname)) prop_schema = *alias_schema;
                }
                args[pname] = decode_tool_param_value(pval, prop_schema);
                p = pc + 12;
            }
            if (edit_schema) normalize_edit_arguments(args);
            if (!fn_name.empty()) {
                out_tool_calls.push_back({
                    {"id", id_prefix + std::to_string(++call_idx)},
                    {"type", "function"},
                    {"function", {
                        {"name", fn_name},
                        {"arguments", args.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace)}
                    }}
                });
            }
        } else {
            // Fallback: JSON-encoded tool call inside <tool_call>{"name":..., "arguments":...}</tool_call>
            std::string trimmed = strip_ws(block);
            if (!trimmed.empty() && trimmed.front() == '{') {
                try {
                    auto j = nlohmann::json::parse(trimmed);
                    if (j.is_object() && j.contains("name") && j["name"].is_string()) {
                        std::string fn_name = strip_ws(j["name"].get<std::string>());
                        nlohmann::json args = j.contains("arguments") ? j["arguments"] : nlohmann::json::object();
                        const nlohmann::json parameters = find_tool_parameters(tools, fn_name);
                        const bool edit_schema = fn_name == "edit" && is_edit_tool_schema(parameters);
                        std::string args_str = args.is_string()
                            ? args.get<std::string>()
                            : args.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
                        if (edit_schema) {
                            if (args.is_object()) {
                                if (normalize_edit_arguments(args)) {
                                    args_str = args.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
                                }
                            } else if (args.is_string()) {
                                try {
                                    nlohmann::json parsed_args = nlohmann::json::parse(args_str);
                                    if (normalize_edit_arguments(parsed_args)) {
                                        args_str = parsed_args.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
                                    }
                                } catch (...) {}
                            }
                        }
                        if (!fn_name.empty()) {
                            out_tool_calls.push_back({
                                {"id", id_prefix + std::to_string(++call_idx)},
                                {"type", "function"},
                                {"function", {
                                    {"name", fn_name},
                                    {"arguments", args_str}
                                }}
                            });
                        }
                    }
                } catch (...) {}
            }
        }
        pos = c + CLOSE.size();
    }
    out_clean_content = strip_ws(out_clean_content);
}

// ============================================================================
// ThinkSplit: exact incremental <think>...</think> splitter
// ============================================================================
ThinkSplit::ThinkSplit(bool start_in_think) : in_think_(start_in_think) {
    if (!start_in_think) {
        close_at_ = 0;
    }
}

size_t ThinkSplit::safe_len(const std::string& s) const {
    static const std::string CLOSE = "</think>";
    for (size_t k = CLOSE.size() - 1; k >= 1; --k) {
        if (s.size() >= k && s.compare(s.size() - k, k, CLOSE, 0, k) == 0) {
            return s.size() - k;
        }
    }
    return s.size();
}

std::pair<std::string, std::string> ThinkSplit::feed(const std::string& delta) {
    static const std::string OPEN = "<think>";
    static const std::string CLOSE = "</think>";

    full_ += delta;
    if (close_at_ == std::string::npos) {
        size_t i = full_.find(CLOSE);
        if (i != std::string::npos) close_at_ = i;
    }

    std::string out_r, out_c;
    if (close_at_ == std::string::npos) {
        size_t sl = safe_len(full_);
        if (sl > sent_) {
            out_r = full_.substr(sent_, sl - sent_);
            sent_ = sl;
        }
    } else {
        if (in_think_) {
            if (close_at_ > sent_) out_r = full_.substr(sent_, close_at_ - sent_);
            sent_ = close_at_ + CLOSE.size();
            in_think_ = false;
        }
        if (full_.size() > sent_) {
            out_c = full_.substr(sent_);
            sent_ = full_.size();
        }
    }
    if (out_r.rfind(OPEN, 0) == 0) out_r.erase(0, OPEN.size());
    return {out_r, out_c};
}

std::pair<std::string, std::string> ThinkSplit::finish() {
    static const std::string OPEN = "<think>";
    std::string out_r, out_c;
    if (close_at_ == std::string::npos) {
        if (sent_ < full_.size()) out_r = full_.substr(sent_);
    } else {
        if (sent_ < full_.size()) out_c = full_.substr(sent_);
    }
    sent_ = full_.size();
    if (out_r.rfind(OPEN, 0) == 0) out_r.erase(0, OPEN.size());
    return {out_r, out_c};
}

} // namespace hf
