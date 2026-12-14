#pragma once

#include <cstdint>
#include <json.hpp>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

struct pcre2_real_code_8;
typedef struct pcre2_real_code_8 pcre2_code_8;

namespace hf {
namespace inkling2 {

struct ParsedInkling2Response {
    std::string reasoning_content;
    std::string content;
    nlohmann::json tool_calls = nlohmann::json::array();
};

// Format OpenAI-style messages + optional tools + reasoning_effort using the exact
// thinkingmachines/Inkling-2-Mini chat_template.jinja contract.
std::string format_inkling2_chat_prompt(
    const nlohmann::json& messages,
    const nlohmann::json& tools = nlohmann::json(),
    const std::string& reasoning_effort = "high");

// Parse raw generated assistant text (up to <|content_model_end_sampling|>) into
// reasoning_content, content, and OpenAI-format tool_calls.
ParsedInkling2Response parse_inkling2_response(std::string_view raw_text);

// Pure C++20 BPE tokenizer for Inkling-2-Mini (loads Hugging Face tokenizer.json).
class Inkling2Tokenizer {
public:
    Inkling2Tokenizer() = default;
    ~Inkling2Tokenizer();

    Inkling2Tokenizer(const Inkling2Tokenizer&) = delete;
    Inkling2Tokenizer& operator=(const Inkling2Tokenizer&) = delete;

    void load(const std::string& model_dir);

    std::vector<int32_t> encode(std::string_view text, bool allow_special = true) const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special_tokens = false) const;
    std::string decode_one(int32_t id, bool skip_special_tokens = false) const;

    int32_t eos_token_id() const { return eos_id_; }
    bool is_stop_token(int32_t id) const { return id == eos_id_ || id == eot_id_; }
    int vocab_size() const { return int(id_to_piece_.size()); }

private:
    void bpe_encode_bytes(std::string_view bytes, std::vector<int32_t>& out) const;

    std::vector<std::string> id_to_piece_;
    std::vector<bool> is_special_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::unordered_map<std::string, int32_t> merge_ranks_; // "pieceA\0pieceB" -> rank
    std::vector<std::pair<std::string, int32_t>> specials_; // sorted longest-first
    pcre2_code_8* regex_ = nullptr;
    bool byte_level_ = true;

    int32_t eos_id_ = 200006; // <|content_model_end_sampling|>
    int32_t eot_id_ = 200006;
};

} // namespace inkling2
} // namespace hf
