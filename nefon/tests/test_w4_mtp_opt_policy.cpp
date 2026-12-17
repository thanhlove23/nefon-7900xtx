#include "w4_mtp_opt.hpp"

using hf::MtpCacheWork;
using hf::w4_mtp::enabled;
using hf::w4_mtp::omit_attention;

static_assert(!enabled(nullptr) && !enabled("") && !enabled("0") && !enabled("true"));
static_assert(enabled("1") && !enabled("10"));
static_assert(!omit_attention(MtpCacheWork::Full,128));
static_assert(!omit_attention(MtpCacheWork::PromptSeed,15));
static_assert(omit_attention(MtpCacheWork::PromptSeed,16));
static_assert(omit_attention(MtpCacheWork::PromptSeed,128));
static_assert(!omit_attention(MtpCacheWork::PromptSeed,129));
static_assert(!omit_attention(MtpCacheWork::AcceptedRefresh,0));
static_assert(omit_attention(MtpCacheWork::AcceptedRefresh,1));
static_assert(omit_attention(MtpCacheWork::AcceptedRefresh,3));
static_assert(!omit_attention(MtpCacheWork::AcceptedRefresh,4));

int main() {}
