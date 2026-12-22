#include "constrained_decoding_server.hpp"
#include <iostream>

using namespace hf;
using nlohmann::json;

struct Engine {
    int vocab;
    int64_t target = 0;
    int copies = 0;
    int64_t sample_token_gpu(auto&, uint64_t) { return -1; }
    void copy_last_logits_to_host(std::vector<float>& out) {
        ++copies;
        out.assign(vocab, -10.f);
        out.at(target) = 10.f;
    }
};
struct Params { float temperature = 0, top_p = 1; int top_k = 1; uint64_t seed = 42; };

int main(int argc, char** argv) {
    Qwen4Tokenizer tok;
    if (argc > 1) tok.load(argv[1]);
    else {
        for (int i = 0; i < 256; ++i) tok.decoder_.emplace_back(1, static_cast<char>(i));
        tok.eos_id_ = tok.im_end_id_ = 256;
        tok.vocab_size_ = 257;
        tok.decoder_.emplace_back("<|im_end|>");
        tok.is_special_.resize(257);
        tok.is_special_[256] = true;
    }
    Engine engine{tok.vocab_size()};
    const auto tools = json::parse(R"([{"type":"function","function":{"name":"weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}])");
    const ToolChoiceSpec named{ToolChoiceMode::Named, "weather"};
    auto check = [&](json body, ToolChoiceSpec choice, std::string text) {
        ChatEncodeOptions opts;
        ConstrainedDecoding cg;
        cg.configure(tok, body, tools, choice, opts);
        if (text.empty()) return !cg.active() && !opts.enable_thinking.has_value() && cg.sample_next(engine, Params{}, 0) == -1;
        if (!cg.active() || opts.enable_thinking != false || opts.reasoning_effort != "off") return false;
        std::vector<int64_t> ids;
        if (argc > 1) ids = tok.tokenize_segment(text, false);
        else for (unsigned char c : text) ids.push_back(c);
        ids.push_back(tok.eos_token_id());
        ConstrainedDecoding verified;
        verified.configure(tok, body, tools, choice, opts);
        const int copies = engine.copies;
        auto block = ids;
        block.push_back(ids.front()); // EOS must cut off the trailing draft.
        if (verified.filter_greedy(engine, Params{}, 0, block.data(), block.size()) != int(ids.size()) ||
            engine.copies != copies) return false;
        for (size_t i = 0; i < ids.size(); ++i) {
            engine.target = ids[i];
            auto actual = cg.sample_next(engine, Params{}, i);
            if (actual != ids[i]) {
                std::cerr << text << " step " << i << ": expected " << ids[i] << " got " << actual << '\n';
                return false;
            }
        }
        return true;
    };
    const auto object = json::parse(R"({"response_format":{"type":"json_object"}})");
    const auto schema = json::parse(R"({"response_format":{"type":"json_schema","json_schema":{"name":"result","schema":{"type":"object","properties":{"city":{"enum":["서울","부산"]}},"required":["city"],"additionalProperties":false}}}})");
    if (!check(json::object(), {}, "")) return 1;
    if (!constrained_grammar_enabled()) return !(check(object, {}, "") && check({}, named, ""));
    if (!check(object, {}, R"({"ok":true})")) return 2;
    if (!check(schema, {}, R"({"city":"서울"})")) return 3;
    if (!check(json::object(), named, tool_grammar_enabled() ? "<parameter=city>\n서울\n</parameter>\n</function>\n</tool_call>" : "")) return 4;
    if (tool_grammar_enabled() && !check(json::object(), {ToolChoiceMode::Required, ""},
            "weather>\n<parameter=city>\n서울\n</parameter>\n</function>\n</tool_call>")) return 7;
    try { check(object, named, ""); return 5; } catch (const std::runtime_error&) {}
    ConstrainedDecoding cg;
    ChatEncodeOptions opts;
    cg.configure(tok, object, tools, {}, opts);
    engine.target = tok.eos_token_id();
    if (cg.sample_next(engine, Params{}, 0) == engine.target) return 6;
    if (argc == 1) {
        ConstrainedDecoding partial;
        partial.configure(tok, object, tools, {}, opts);
        int64_t drafts[] = {'{', 256, '}'};
        if (partial.filter_greedy(engine, Params{}, 0, drafts, 3) != 1) return 8;
        engine.target = '}';
        const int before = engine.copies;
        if (partial.filter_greedy(engine, Params{}, 1, drafts + 1, 2) != 1 || drafts[1] != '}' ||
            engine.copies != before + 1) return 9;
        engine.target = 256;
        if (partial.sample_next(engine, Params{}, 2) != 256) return 10;
    }
    std::cout << "constrained server PASS\n";
}
