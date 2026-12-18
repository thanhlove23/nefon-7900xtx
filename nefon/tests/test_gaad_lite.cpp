// Unit tests for GaaD-lite deterministic XML <tool_call> jump-forward drafter (CPU only).
// Exit code: 0 = passed, 1 = failed.
//
// Covers: tool/parameter extraction, exact Qwen4 XML trigger prefixes,
// multi-parameter sequencing, ambiguity suppression, token max-draft cap,
// rejection cooldown, and NEFON_GAAD_LITE=0 / disabled opt-out.

#include "gaad_lite_request.hpp"
#include "json.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace hf;
using nlohmann::json;

namespace {

int g_fail = 0;

void check(bool cond, const char* what) {
    std::printf("  [%s] %s\n", cond ? "ok  " : "FAIL", what);
    if (!cond) ++g_fail;
}

std::vector<int> char_encode(const std::string& s) {
    std::vector<int> out;
    out.reserve(s.size());
    for (unsigned char c : s) out.push_back(1000 + static_cast<int>(c));
    return out;
}

json schema_weather_only() {
    return json::parse(R"([
      {"type":"function","function":{"name":"weather","description":"",
       "parameters":{"type":"object",
         "properties":{"city":{"type":"string"},"days":{"type":"integer"}},
         "required":["city","days"]}}}
    ])");
}

json schema_three_tools() {
    return json::parse(R"([
      {"type":"function","function":{"name":"weather","description":"",
       "parameters":{"type":"object",
         "properties":{"city":{"type":"string"},"days":{"type":"integer"}},
         "required":["city","days"]}}},
      {"type":"function","function":{"name":"no_schema","description":"",
       "parameters":{"type":"object","properties":{}}}},
      {"name":"calc","description":"",
       "input_schema":{"type":"object",
         "properties":{"expr":{"type":"string"},"precision":{"type":"integer"}},
         "required":["expr"]}}
    ])");
}

void test_tool_extraction() {
    std::printf("tool and parameter extraction\n");
    const auto defs = GaaDLiteDrafter::extract_tools(schema_three_tools());
    check(defs.size() == 3, "extracts 3 tool definitions");
    if (defs.size() != 3) return;
    check(defs[0].name == "weather", "extracts OpenAI function name");
    check((defs[0].params == std::vector<std::string>{"city", "days"}),
          "preserves required/parameter order (city -> days)");
    check(defs[1].name == "no_schema" && defs[1].params.empty(),
          "zero-parameter tool has empty parameter list");
    check(defs[2].name == "calc", "extracts Anthropic-style name");
    check((defs[2].params == std::vector<std::string>{"expr", "precision"}),
          "uses required array order first, then remaining properties");
    check(GaaDLiteDrafter::extract_tools(json::object()).empty(),
          "non-array tools schema yields no definitions");
}

void test_xml_prefix_triggers() {
    std::printf("deterministic XML prefix triggers\n");
    GaaDLiteDrafter d(GaaDLiteDrafter::extract_tools(schema_weather_only()), char_encode);

    check(d.draft_text("<tool_call>") ==
              "\n<function=weather>\n<parameter=city>\n",
          "tail <tool_call> drafts newline + function + first parameter");
    check(d.draft_text("<tool_call>\n") ==
              "<function=weather>\n<parameter=city>\n",
          "tail <tool_call>\\n drafts function + first parameter");
    check(d.draft_text("<tool_call>\n<function=") ==
              "weather>\n<parameter=city>\n",
          "tail <tool_call>\\n<function= drafts tool name + first parameter");
    check(d.draft_text("<tool_call>\n<function=wea") ==
              "ther>\n<parameter=city>\n",
          "partial unique tool name completes deterministically");
    check(d.draft_text("<tool_call>\n<function=weather>") ==
              "\n<parameter=city>\n",
          "complete function header without newline drafts first parameter");
    check(d.draft_text("<tool_call>\n<function=weather>\n") ==
              "<parameter=city>\n",
          "complete function header newline drafts first parameter");
    check(d.draft_text("plain prose\n<tool_call>\n<function=weather>\n").size() > 0,
          "prose before the call does not block structural jump-forward");
    check(d.draft_text("plain prose mentioning <tool_call> nowhere yet").empty(),
          "no <tool_call> marker yields no draft");
    check(d.draft_text("<tool_call>\n<function=weather>\n<parameter=city>\n").empty(),
          "never drafts freeform parameter values");
    check(d.draft_text("<tool_call>\n<function=weather>\n<parameter=city>\nHanoi").empty(),
          "never drafts while inside a parameter value");

    // Zero-parameter tool jumps straight to closure.
    const std::vector<GaaDToolDef> zero_tools = {{"no_schema", {}}};
    GaaDLiteDrafter z(zero_tools, char_encode);
    check(z.draft_text("<tool_call>\n<function=no_schema>\n") ==
              "</function>\n</tool_call>",
          "zero-parameter tool drafts </function>\\n</tool_call> after header");
}

void test_multi_parameter_sequencing() {
    std::printf("multi-parameter sequencing\n");
    GaaDLiteDrafter d(GaaDLiteDrafter::extract_tools(schema_weather_only()), char_encode);
    const std::string head = "<tool_call>\n<function=weather>\n";

    check(d.draft_text(head + "<parameter=city>\nHanoi\n</parameter>\n") ==
              "<parameter=days>\n",
          "after first </parameter>\\n drafts next parameter header");
    check(d.draft_text(head + "<parameter=city>\nHanoi\n</parameter>") ==
              "\n<parameter=days>\n",
          "after first </parameter> without newline drafts newline + next parameter");
    check(d.draft_text(head + "<parameter=city>\nHanoi\n</parameter>\n"
                       "<parameter=days>\n3\n</parameter>\n") ==
              "</function>\n</tool_call>",
          "after all declared parameters drafts </function>\\n</tool_call>");
    check(d.draft_text(head + "<parameter=city>\nHanoi\n</parameter>\n"
                       "<parameter=days>\n3\n</parameter>") ==
              "\n</function>\n</tool_call>",
          "closure without trailing newline keeps exact XML newline");
    check(d.draft_text(head + "<parameter=days>\n3\n</parameter>\n").empty(),
          "out-of-order parameter list is ambiguous and produces no draft");
    check(d.draft_text(head + "<parameter=unknown>\n3\n</parameter>\n").empty(),
          "unknown parameter is not predicted");
    check(d.draft_text(head + "<parameter=city>\nHanoi\n</parameter>\n"
                       "<parameter=days>\n3\n</parameter>\n"
                       "</function>\n</tool_call>").empty(),
          "closed </tool_call> yields no further draft");
}

void test_ambiguity_and_forced_tool() {
    std::printf("ambiguity suppression and forced tool\n");
    const auto defs = GaaDLiteDrafter::extract_tools(schema_three_tools());
    GaaDLiteDrafter multi(defs, char_encode);

    check(multi.draft_text("<tool_call>").empty(),
          "multiple tools before name: <tool_call> is ambiguous -> 0 drafts");
    check(multi.draft_text("<tool_call>\n").empty(),
          "multiple tools before name: <tool_call>\\n is ambiguous -> 0 drafts");
    check(multi.draft_text("<tool_call>\n<function=").empty(),
          "multiple tools before name: <function= is ambiguous -> 0 drafts");
    check(multi.draft_text("<tool_call>\n<function=wea") ==
              "ther>\n<parameter=city>\n",
          "unique partial tool name resolves even with multiple tools");
    check(multi.draft_text("<tool_call>\n<function=zzz").empty(),
          "unknown partial tool name yields no draft");
    const std::vector<GaaDToolDef> shared_tools = {{"get_weather", {"city"}},
                                                   {"get_time", {"zone"}}};
    GaaDLiteDrafter shared(shared_tools, char_encode);
    check(shared.draft_text("<tool_call>\n<function=get_").empty(),
          "ambiguous partial tool name yields no draft");
    check(shared.draft_text("<tool_call>\n<function=get_w") ==
              "eather>\n<parameter=city>\n",
          "unique partial across shared-prefix tools resolves");

    GaaDLiteDrafter forced(defs, char_encode, "weather");
    check(forced.draft_text("<tool_call>\n") ==
              "<function=weather>\n<parameter=city>\n",
          "forced_tool_name disambiguates schema prefix");
    check(forced.draft_text("<tool_call>\n<function=") ==
              "weather>\n<parameter=city>\n",
          "forced_tool_name disambiguates partial function tag");
}

void test_token_limit_and_cooldown() {
    std::printf("token cap and rejection cooldown\n");
    GaaDLiteDrafter d(GaaDLiteDrafter::extract_tools(schema_weather_only()), char_encode);
    const std::string tail = "<tool_call>\n<function=weather>\n";

    const std::string full = d.draft_text(tail);
    const auto all = d.draft(tail, 64, 1);
    check(!all.empty(), "tokenizes deterministic suffix");
    check(all.size() == std::min<size_t>(full.size(), GaaDLiteDrafter::kMaxDraftTokens),
          "caps draft length to engine external draft maximum");

    const auto four = d.draft(tail, 4, 2);
    // Explicit expected first 4 chars of "<parameter=city>\n".
    check(four.size() == 4 && four[0] == 1000 + '<' && four[1] == 1000 + 'p' &&
              four[2] == 1000 + 'a' && four[3] == 1000 + 'r',
          "token IDs correspond to the structural suffix prefix");
    check(d.draft(tail, 0, 3).empty(), "max_draft <= 0 produces no draft");

    // Rejection cooldown at the same (seq_len, tail).
    const auto first = d.draft(tail, 8, 100);
    check(!first.empty(), "initial draft at position succeeds");
    d.observe(100, 0);
    check(d.draft(tail, 8, 100).empty(),
          "rejected draft at same seq_len/tail is suppressed by cooldown");
    const auto next_pos = d.draft(tail, 8, 101);
    check(!next_pos.empty(), "advancing seq_len clears position cooldown");
    d.observe(101, 1);
    check(!d.draft(tail, 8, 101).empty(),
          "accepted draft clears cooldown at same position");
}

void test_opt_out() {
    std::printf("NEFON_GAAD_LITE opt-out\n");
    check(!gaad_lite_env_enabled(nullptr), "unset NEFON_GAAD_LITE defaults to disabled");
    check(!gaad_lite_env_enabled("") && !gaad_lite_env_enabled("yes"), "invalid values disable GaaD");
    check(gaad_lite_env_enabled("1"), "NEFON_GAAD_LITE=1 enables");
    check(!gaad_lite_env_enabled("0"), "NEFON_GAAD_LITE=0 disables");
    check(gaad_lite_enabled() == gaad_lite_env_enabled(std::getenv("NEFON_GAAD_LITE")),
          "cached process toggle matches parsed environment");

    GaaDLiteDrafter off(GaaDLiteDrafter::extract_tools(schema_weather_only()),
                        char_encode, "", /*enabled=*/false);
    check(off.draft_text("<tool_call>\n").empty(),
          "disabled drafter produces no structural text");
    check(off.draft("<tool_call>\n", 8, 1).empty(),
          "disabled drafter produces no draft tokens");
    off.set_enabled(true);
    check(!off.draft("<tool_call>\n", 8, 1).empty(),
          "re-enabled drafter produces drafts again");
}

void test_xml_and_stream_parsers() {
    const auto tools = schema_three_tools();
    const std::string value = "서울 \"강남\"\\역\n가 & 나 < 다";
    const std::string head = "<tool_call>\n<function=weather>\n<parameter=city>\n";
    const std::string first = head + value + "\n</parameter>\n";
    const std::string call = first + "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
    const std::string both = call + "\n<tool_call>\n<function=no_schema>\n</function>\n</tool_call>";
    GaaDLiteDrafter d(GaaDLiteDrafter::extract_tools(tools), char_encode);
    check(d.draft_text(head + value).empty(), "free-form Korean and escaped text is never guessed");
    check(d.draft_text(first) == "<parameter=days>\n", "resume after Korean argument");
    check(d.draft_text(head + "예시 <tool_call>\n<function=wea").empty(),
          "a nested literal tag inside a value is ambiguous");
    check(d.draft_text(call + "\n<tool_call>\n<function=no_s") ==
          "chema>\n</function>\n</tool_call>", "second distinct function after a complete call");

    std::string clean;
    json parsed;
    parse_tool_calls_if_enabled(both, clean, parsed, tools, "case_");
    const auto args = json{{"city", value}, {"days", 3}};
    check(clean.empty() && parsed.size() == 2 &&
          parsed[0]["function"]["name"] == "weather" &&
          json::parse(parsed[0]["function"]["arguments"].get<std::string>()) == args &&
          parsed[1]["function"]["name"] == "no_schema" &&
          parsed[1]["function"]["arguments"] == "{}",
          "full parser round-trips escaped Korean, integer and two ordered calls");

    auto stream = [&](const std::string& text, int cap, const json& defs) {
        ToolCallStreamParser p(defs, "case_", !defs.empty(), cap);
        Utf8StreamDecoder utf8;
        std::string content;
        json calls = json::array();
        auto text_cb = [&](const std::string& s) { content += s; };
        auto tool_cb = [&](json tc) { tc.erase("index"); calls.push_back(tc); };
        for (char c : text) p.feed(utf8.push(std::string_view(&c, 1)), text_cb, tool_cb);
        p.feed(utf8.flush(), text_cb, tool_cb);
        p.finish(text_cb, tool_cb);
        return std::make_pair(trim_ascii_ws(content), calls);
    };
    check(stream(both, 0, tools) == std::make_pair(clean, parsed),
          "byte-split SSE and full parser agree including tool IDs");
    check(stream(both, 1, tools).second.size() == 1, "SSE single-tool cap");
    for (const std::string& text : {head + value + "\n</param", std::string("오늘 날씨가 맑습니다.")}) {
        parse_tool_calls_if_enabled(text, clean, parsed, tools, "case_");
        check(parsed.empty() && clean == text && stream(text, 0, tools) == std::make_pair(clean, parsed),
              "truncated or plain content remains text in both parsers");
    }
    parse_tool_calls_if_enabled(call, clean, parsed, json::array(), "case_");
    check(parsed.empty() && clean == call && stream(call, 0, json::array()).first == call,
          "no tools means literal markup");
    ThinkSplit split(true);
    auto one = split.feed("생각 중 <tool_call></thi");
    auto two = split.feed("nk>" + call);
    check(one.second.empty() && two.second == call, "reasoning XML never reaches the drafter");

    GaaDLiteDrafter merged({{"weather", {"city"}}}, [](const std::string& s) {
        if (s.starts_with("<tool_call>\n<function")) return std::vector<int>{7};
        return char_encode(s);
    });
    check(merged.draft("<tool_call>", 1) == std::vector<int64_t>{1000 + '\n'},
          "BPE cross-boundary merge falls back to suffix-only tokens");
}

struct CpuResult {
    int num_accepted_drafts = 0;
    int num_emitted = 1;
    int64_t emitted_tokens[16] = {};
    int actual_native_mtp_k = 0;
    int actual_lookup_k = 0;
};

// These are already verified rows. No GPU sampler, KV or model is simulated.
void test_verified_boundaries() {
    bool all_ok = true;
    for (int m : {8, 9, 16}) {
        for (int accepted = 0; accepted < m; ++accepted) {
            // Include full, partial, zero acceptance, a stop as the correction/bonus,
            // and a stop in an unused verifier slot beyond the accepted prefix.
            for (int stop = 0; stop <= m; ++stop) {
                CpuResult r;
                r.num_accepted_drafts = accepted;
                r.num_emitted = accepted + 1;
                std::vector<int64_t> verify{400};
                for (int i = 0; i < m; ++i) {
                    const int64_t token = i == stop ? 42 : 100 + i;
                    if (i + 1 < m) verify.push_back(token);
                    r.emitted_tokens[i] = (i == accepted && i != stop) ? 900 : token;
                }
                int verified = -1;
                SpeculativeStops{42, -1, -1, -1, 0, &verified}.truncate_before_commit(r);
                all_ok &= verified == accepted;
                const int keep = std::min(stop, accepted);
                const auto pending = r.emitted_tokens[r.num_emitted - 1];
                all_ok &= r.num_emitted == keep + 1 && r.num_accepted_drafts == keep &&
                          pending == (stop <= accepted ? 42 : 900) &&
                          std::find(verify.begin(), verify.begin() + r.num_emitted, 42) ==
                              verify.begin() + r.num_emitted;
            }
        }
    }
    check(all_ok, "M=8/9/16 all verified prefixes stop before the first boundary");
    CpuResult r{4, 5, {1, 2, 3, 4, 5}};
    SpeculativeStops{}.truncate_before_commit(r);
    check(r.num_emitted == 5, "no stop keeps all emitted tokens");
    SpeculativeStops{4, 3, 2, 5}.truncate_before_commit(r);
    check(r.num_emitted == 2 && r.num_accepted_drafts == 1, "earliest of think, EOS, EOT and tool cap");
    r = CpuResult{4, 5, {1, 2, 3, 4, 5}};
    SpeculativeStops{-1, -1, -1, 1}.truncate_before_commit(r);
    check(r.num_emitted == 1 && r.num_accepted_drafts == 0, "single tool close remains pending");
    r = CpuResult{4, 5, {1, 2, 3, 4, 5}};
    SpeculativeStops{-1, -1, -1, -1, 3}.truncate_before_commit(r);
    check(r.num_emitted == 3 && r.num_accepted_drafts == 2, "budget never advances beyond output");
}

struct StubTokenizer {
    int64_t special_token_id(std::string_view) const { return 248071; }
    int64_t im_end_id() const { return 248046; }
    int64_t eot_token_id() const { return 248044; }
    auto tokenize_segment(const std::string& s, bool) const { return char_encode(s); }
};

struct StubThink { bool in_think; int limit, used; };

// Test double for the HTTP-to-verifier contract. Return one scripted correction
// and retain exactly the inputs that commit_speculative would receive.
struct RecordingEngine {
    int pos = 17003;
    int external_k = 0;
    int native_k = 0;
    int64_t close = 248069;
    std::vector<int64_t> committed;
    int seq_len() const { return pos; }
    bool has_ngram_lookup_match(int64_t) const { return false; }
    void forward_tokens(const int64_t* ids, int n, bool) {
        committed.insert(committed.end(), ids, ids + n);
        pos += n;
    }
    int64_t sample_token_gpu(float, uint64_t) const { return 67; }
    CpuResult decode_step_speculative(int64_t pending, int k, float, uint64_t, SpeculativeStops s) {
        native_k = k;
        CpuResult r{3, 4, {11, close, 88, 99}, k};
        s.truncate_before_commit(r);
        const int64_t rows[] = {pending, 11, close, 88};
        forward_tokens(rows, r.num_emitted, true);
        return r;
    }
    CpuResult decode_step_speculative_external(int64_t pending, const int64_t* ids, int k, float temp,
                                               uint64_t, SpeculativeStops s) {
        external_k = k;
        CpuResult r;
        r.actual_lookup_k = k;
        r.num_accepted_drafts = temp == 0 ? 0 : std::min(2, k);
        r.num_emitted = r.num_accepted_drafts + 1;
        std::copy_n(ids, r.num_accepted_drafts, r.emitted_tokens);
        r.emitted_tokens[r.num_accepted_drafts] = 71;
        s.truncate_before_commit(r);
        forward_tokens(&pending, 1, true);
        forward_tokens(ids, r.num_accepted_drafts, true);
        return r;
    }
};

void test_request_state() {
    StubTokenizer tok;
    Qwen4Tokenizer ids; // default IDs only, no loads
    const auto tools = schema_weather_only();
    const ToolChoiceSpec choice{ToolChoiceMode::Named, "weather"};
    auto make = [&](bool on) { return GaaDRequest::make(tok, tools, choice, false, false, "", on); };
    check(!GaaDRequest::make(tok, tools, choice, true, false, "", true).enabled(),
          "multi-token string stops leave GaaD disabled");
    check(!GaaDRequest::make(tok, tools, {ToolChoiceMode::None, {}}, false, false, "", true).enabled(),
          "tool_choice none leaves the ordinary path intact");
    check(!GaaDRequest::make(tok, json::array(), {}, false, false, "", true).enabled(),
          "empty tools leave GaaD disabled");
    check(GaaDLiteDrafter::draft_limit("0") == 0 && GaaDLiteDrafter::draft_limit("7x") == 0 &&
          GaaDLiteDrafter::draft_limit("16") == 0 && GaaDLiteDrafter::draft_limit("1") == 1 &&
          GaaDLiteDrafter::draft_limit(nullptr) == GaaDLiteDrafter::kDefaultDraftTokens,
          "unsupported K cannot enable long drafts");
    const auto too_wide = std::to_string(GaaDLiteDrafter::kMaxDraftTokens + 1);
    check(GaaDLiteDrafter::draft_limit(too_wide.c_str()) == 0, "reject the first unsupported width");

    const int configured = GaaDLiteDrafter::draft_limit(std::getenv("NEFON_GAAD_MAX_K"));
    check(make(true).enabled() == (configured > 0), "invalid runtime width disables all GaaD steps");
    if (!configured) unsetenv("NEFON_GAAD_MAX_K");  // restore normal cases in this test process

    for (float temp : {0.0f, 0.6f}) {
        AdaptiveSpecController spec;
        spec.init(true, 3, temp);
        spec.cur_k = 3;
        RecordingEngine eng;
        auto force = ToolChoiceForce::make(true, {31, 32}, ids);
        auto req = make(true);
        auto off = make(false);
        uint64_t ctr = 1;
        CpuResult r;
        StubThink think{true, 12, 1};
        check(!off.try_step(eng, 10, 262144, 3, 16, think, force, spec, temp, ctr, r) && ctr == 1,
              "opt-out pauses speculation while waiting for </think>");
        check(req.try_step(eng, 10, 262144, 3, 16, think, force, spec, temp, ctr, r) &&
              eng.native_k == 3 && r.num_emitted == 2 && r.num_accepted_drafts == 1 &&
              eng.committed == std::vector<int64_t>{10, 11},
              "native verify commits only inputs before </think> past 16K");
        for (int i = 0; i < r.num_emitted; ++i) force.observe(r.emitted_tokens[i]);
        int64_t pending = r.emitted_tokens[r.num_emitted - 1];
        std::vector<int64_t> out;
        check(force.due() && force.stop_token() == -1 && pending == eng.close &&
              force.inject(eng, pending, temp, ctr, 262144, [&](int64_t t) { out.push_back(t); return true; }) &&
              !force.due() && eng.committed == std::vector<int64_t>{10, 11, eng.close, 31, 32} &&
              out == std::vector<int64_t>{31, 32, 67} && pending == 67,
              "inject once with closing token pending, not speculative suffix");
        StubThink almost_done{true, 12, 11};
        check(!req.try_step(eng, pending, 262144, 3, 15, almost_done, force, spec, temp, ctr, r),
              "one reasoning token left disables speculation");
        think.in_think = false;
        spec.use_spec = false;
        req.feed("<tool_");
        req.feed("call>\n<function=weather>\n");
        const auto prev = eng.committed.size();
        check(req.try_step(eng, pending, 262144, 0, 16, think, force, spec, temp, ctr, r) &&
              eng.external_k == GaaDLiteDrafter::draft_limit(std::getenv("NEFON_GAAD_MAX_K")) &&
              r.actual_lookup_k == 0 && r.emitted_tokens[r.num_emitted - 1] == 71 &&
              eng.committed.size() == prev + r.num_emitted && eng.committed.back() != 71,
              "XML uses target room with zero native slots, correction stays pending");
        const int k_before = spec.cur_k;
        req.observe(spec, r.num_accepted_drafts, r.num_emitted, 30.0, false);
        check(spec.cur_k == k_before && !spec.use_spec && spec.total_spec_steps == 1,
              "XML does not retune native K3");
        check(!req.try_step(eng, 71, 262144, 0, 1, think, force, spec, temp, ctr, r) &&
              !req.try_step(eng, 71, eng.seq_len() + 1, 0, 15, think, force, spec, temp, ctr, r),
              "last output token and last context slot stay single-step");
        auto next = make(true);
        next.feed("새로운 요청입니다.");
        check(!next.try_step(eng, 71, 262144, 0, 15, think, force, spec, temp, ctr, r),
              "next request has no retained XML or forced suffix");
        auto cut = ToolChoiceForce::make(true, {31, 32, 33}, ids);
        cut.observe(eng.close);
        pending = eng.close;
        const int before_cut = eng.seq_len();
        check(!cut.inject(eng, pending, temp, ctr, 262144, [](int64_t) { return true; }, 2) &&
              eng.seq_len() == before_cut + 2 && eng.committed.back() == 31 && pending == 32,
              "output cutoff inside forced prefix cannot commit hidden suffix");
        auto budget = ToolChoiceForce::make(true, {31}, ids);
        check(budget.consume_for_think_close() && !budget.active() && !budget.due() &&
              budget.consume_for_think_close() == nullptr, "budget close consumes the prefix once");
    }
}

} // namespace

int main() {
    std::printf("== gaad lite drafter ==\n");
    test_tool_extraction();
    test_xml_prefix_triggers();
    test_multi_parameter_sequencing();
    test_ambiguity_and_forced_tool();
    test_token_limit_and_cooldown();
    test_opt_out();
    test_xml_and_stream_parsers();
    test_verified_boundaries();
    test_request_state();
    std::printf("== gaad lite drafter: %s (%d failed) ==\n",
                g_fail ? "FAILED" : "passed", g_fail);
    return g_fail ? 1 : 0;
}
