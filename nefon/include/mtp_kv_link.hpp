#pragma once

#include "arena_sizing.hpp"
#include <algorithm>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace hf::mtp_link {
enum class Format { Int8, K4V2, K4V4 };
constexpr int page_tokens=256, tile_tokens=128, prefix_tokens=2048;
constexpr size_t idx_row_bytes=128*2, kv_row_pair_bytes=2*2*256*2; // K+V, 2 heads, FP16
constexpr size_t raw_index_tape=2*4*idx_row_bytes+16*idx_row_bytes;
constexpr size_t rotated_sink=128*kv_row_pair_bytes, rotated_tail=256*kv_row_pair_bytes;
constexpr size_t rotor=16*2*128*256*sizeof(float); // private, unchanged stock KVarN sized workspace

struct Layout {
    bool body_lazy_metadata=true;
    bool mtp_private_rotor=true;
};
constexpr size_t lazy_blocks=655360;
constexpr size_t body_lazy_bytes=lazy_blocks*(1+4)+256;
constexpr bool packed(Format f) {return f!=Format::Int8;}
constexpr const char* name(Format f) {
    return f==Format::K4V2 ? "kvarn-k4v2" : f==Format::K4V4 ? "kvarn-k4v4" : "int8";
}
constexpr Format resolve_explicit(std::string_view option) {
    if (option=="int8") return Format::Int8;
    if (option=="kvarn-k4v2") return Format::K4V2;
    if (option=="kvarn-k4v4") return Format::K4V4;
    throw std::invalid_argument("--mtp-kv-cache must be auto, int8, kvarn-k4v4, or kvarn-k4v2");
}
constexpr size_t tile_bytes(Format f) {
    return !packed(f) ? 0 : 128*(128+(f==Format::K4V2?64:128))+3*256*2+3*128*2;
}
constexpr size_t mtp_page(Format f) {
    return (packed(f)?4*tile_bytes(f):page_tokens*(2*512+2*16*2))+64*idx_row_bytes;
}
constexpr size_t mtp_fixed(Format f,Layout l={}) {return raw_index_tape+(packed(f)?rotated_sink+rotated_tail+(l.mtp_private_rotor?rotor:0):0);}
constexpr size_t mtp_bytes(Format f,size_t p,Layout l={}) {return mtp_fixed(f,l)+mtp_page(f)*p;}
constexpr size_t body_fixed(Format f,Layout l={}) {
    return 10*raw_index_tape+(l.body_lazy_metadata?body_lazy_bytes:0)+4096+(packed(f)?10*(rotated_sink+rotated_tail)+rotor:0);
}
constexpr size_t body_page(Format f) {return 10*mtp_page(f);}
constexpr size_t body_bytes(Format f,size_t p,Layout l={}) {return body_fixed(f,l)+body_page(f)*p;}
constexpr size_t joint_bytes(Format b,Format m,size_t p,Layout l={}) {return body_bytes(b,p,l)+mtp_bytes(m,p,l);}

struct Plan {
    size_t pages;
    int storage_tokens,resident_tokens,total_tokens;
    size_t main_bytes,mtp_bytes,total_bytes;
    Layout layout;
};
struct Choice {
    Format format;
    Plan allocation;
    int requested_resident;
    const char* reason;
};

// Input is the single allocator estimate after fixed buffers, with safety reserve already removed.
// No old MTP allocation is added back. Both address spaces use the same padded page count.
inline Plan plan(Format body,Format mtp,int request,int explicit_resident,int cold,size_t available,Layout layout={}) {
    if(request<=0 || request>std::numeric_limits<int>::max()-page_tokens || explicit_resident<0 || cold<0)
        throw std::invalid_argument("invalid joint KV capacity request");
    if (!layout.mtp_private_rotor && (!packed(body) || !packed(mtp)))
        throw std::invalid_argument("shared rotor requires packed body and MTP");
    const int requested_resident=explicit_resident?std::min(request,explicit_resident):request;
    const size_t wanted=(size_t(requested_resident)+page_tokens-1)/page_tokens;
    const size_t pages=arena_fit_pages(available,joint_bytes(body,mtp,0,layout),body_page(body)+mtp_page(mtp),wanted);
    if (!pages) throw std::runtime_error("not enough VRAM for one joint main/MTP KV page");
    const int storage=static_cast<int>(pages*page_tokens);
    const int resident=std::min(storage,requested_resident);
    return {pages,storage,resident,static_cast<int>(std::min<int64_t>(request,int64_t(resident)+cold)),
            body_bytes(body,pages,layout),mtp_bytes(mtp,pages,layout),joint_bytes(body,mtp,pages,layout),layout};
}

// Retry consumes a fresh protected budget; the allocator caller permits one retry
// only for a typed allocation failure with unchanged ownership. Never upgrade on retry.
inline Choice choose(std::string_view mode,Format body,int request,int explicit_resident,int cold,
                     size_t available,std::optional<Format> previous_oom={},Layout layout={}) {
    if(request<=0 || request>std::numeric_limits<int>::max()-page_tokens || explicit_resident<0 || cold<0)
        throw std::invalid_argument("invalid joint KV capacity request");
    const int want=explicit_resident?std::min(request,explicit_resident):request;
    if(mode!="auto") {
        if(previous_oom) throw std::invalid_argument("explicit MTP KV cannot retry in another format");
        const auto f=resolve_explicit(mode);
        return {f,plan(body,f,request,explicit_resident,cold,available,layout),want,"explicit_format"};
    }
    if(previous_oom && !packed(*previous_oom)) throw std::invalid_argument("invalid packed auto retry");
    const auto want_pages=(size_t(want)+page_tokens-1)/page_tokens;
    if(!previous_oom && joint_bytes(body,Format::K4V4,want_pages,layout)<=available)
        return {Format::K4V4,plan(body,Format::K4V4,request,explicit_resident,cold,available,layout),want,"k4v4_fits_requested"};
    const auto p=plan(body,Format::K4V2,request,explicit_resident,cold,available,layout);
    const bool reduced=p.resident_tokens!=want;
    const char* reason=!previous_oom ? (reduced?"k4v2_capacity_reduced":"k4v4_budget_insufficient") :
        *previous_oom==Format::K4V4 ? (reduced?"k4v4_allocation_oom_k4v2_reduced":"k4v4_allocation_oom") :
                                    (reduced?"k4v2_retry_capacity_reduced":"k4v2_allocation_retry");
    return {Format::K4V2,p,want,reason};
}

struct PrefixSpan { int first_tile,tile_count,first_index,index_count,open_tile,open_rows;bool sink; };
inline PrefixSpan prefix_span(int prefix) {
    if(prefix<prefix_tokens || prefix%prefix_tokens) throw std::invalid_argument("MTP prefix needs a 2048-token boundary");
    const int c=prefix/prefix_tokens-1;
    const int last=prefix-1; // MTP's logical length is one behind the trunk.
    const int first_tile=c?16*c-1:1, first_index=c?512*c-1:0;
    return {first_tile,last/128-first_tile,first_index,last/4-first_index,last/128,last%128,c==0};
}
// Fixed wire offsets inside the pre-existing 2.25 MiB MTP part of a RAM slot.
constexpr size_t prefix_index_off(Format f) {return 16*2*tile_bytes(f);}
constexpr size_t prefix_sink_off(Format f) {return prefix_index_off(f)+512*idx_row_bytes;}
constexpr size_t prefix_tail_off(Format f) {return prefix_sink_off(f)+rotated_sink;}
constexpr size_t packed_prefix_bytes(Format f) {return prefix_tail_off(f)+rotated_sink;}
} // namespace hf::mtp_link
