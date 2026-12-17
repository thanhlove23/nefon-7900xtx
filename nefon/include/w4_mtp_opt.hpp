#pragma once

namespace hf {
enum class MtpCacheWork { Full, PromptSeed, AcceptedRefresh };

namespace w4_mtp {
constexpr bool enabled(const char* value) {
    return value && value[0] == '1' && value[1] == '\0';
}
constexpr bool omit_attention(MtpCacheWork work, int rows) {
    return (work == MtpCacheWork::PromptSeed && rows >= 16 && rows <= 128) ||
           (work == MtpCacheWork::AcceptedRefresh && rows >= 1 && rows <= 3);
}
} // namespace w4_mtp
} // namespace hf
