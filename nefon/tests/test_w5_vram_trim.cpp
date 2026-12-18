#include "mtp_kv_link.hpp"
#include "w5_vram_trim.hpp"
#include <cassert>
#include <cstdio>

using F=hf::mtp_link::Format;
namespace kv=hf::mtp_link;
namespace w=hf::w5_trim;
int main() {
    constexpr int n=262144;
    constexpr size_t p=1024;
    static_assert(kv::body_lazy_bytes==3277056);
    static_assert(w::linked_capacity(262144,262144,262144));
    static_assert(w::linked_capacity(131072,131072,131072));
    static_assert(!w::linked_capacity(262145,262145,262145));
    static_assert(!w::linked_capacity(255,255,255));
    static_assert(!w::linked_capacity(262144,131072,262144));
    static_assert(!w::linked_capacity(262144,262144,0));
    for (F body : {F::Int8,F::K4V2,F::K4V4}) for (F f : {F::Int8,F::K4V2,F::K4V4}) {
        for (int cap : {256,131072,150001,262144}) {
            const size_t pages=(cap+kv::page_tokens-1)/kv::page_tokens;
            const auto original=kv::joint_bytes(body,f,pages);
            for (bool lazy:{false,true}) for (bool share:{false,true}) {
                if (share && (!kv::packed(body) || !kv::packed(f))) continue;
                const kv::Layout layout{!lazy,!share};
                const size_t bytes=kv::joint_bytes(body,f,pages,layout);
                assert(original-bytes==size_t(lazy)*3277056u+size_t(share)*4194304u);
                const auto c=kv::choose(kv::name(f),body,cap,cap,0,bytes,{},layout);
                assert(c.allocation.pages==pages && c.allocation.layout.body_lazy_metadata==!lazy);
                assert(c.allocation.resident_tokens==cap && c.allocation.total_tokens==cap);
                assert(c.allocation.layout.mtp_private_rotor==!share);
                assert(c.allocation.main_bytes+c.allocation.mtp_bytes==bytes);
                if (pages>1) assert(kv::choose(kv::name(f),body,cap,cap,0,bytes-1,{},layout).allocation.pages==pages-1);
            }
        }
    }
    const kv::Layout l{false,false};
    const auto v4=kv::joint_bytes(F::K4V2,F::K4V4,p,l);
    assert(kv::choose("auto",F::K4V2,n,n,0,v4,{},l).format==F::K4V4);
    auto retry=kv::choose("auto",F::K4V2,n,n,0,v4,F::K4V4,l);
    assert(retry.format==F::K4V2 && retry.allocation.pages==p && !retry.allocation.layout.mtp_private_rotor);
    for (auto pair : {std::pair{F::Int8,F::K4V2},std::pair{F::K4V2,F::Int8}}) {
        try { (void)kv::plan(pair.first,pair.second,n,n,0,v4,l); assert(false); } catch(const std::invalid_argument&) {}
    }
    constexpr size_t base=162485504;
    constexpr auto s=w::split_scratch(560u<<20,base,20045824);
    static_assert(s.work==404667136 && s.tape_begin==base+s.work+w::guard_each && s.end==560u<<20);
    try { (void)w::split_scratch(560u<<20,base,20045824+(2u<<20)); assert(false); } catch(const std::invalid_argument&) {}
    try { (void)w::split_scratch(560u<<20,base+1,20045824); assert(false); } catch(const std::invalid_argument&) {}
    assert(w::exact_entry(0,0,false) && !w::exact_entry(0,128,true) && !w::exact_entry(0,0,true));
    assert(w::same_rotor_stream(true,300,300) && !w::same_rotor_stream(true,300,301) &&
           !w::same_rotor_stream(true,0,0) && w::same_rotor_stream(false,0,301));
    assert(!w::flag(nullptr) && !w::flag("0") && w::flag("1"));
    try { (void)w::flag("typo"); assert(false); } catch(const std::invalid_argument&) {}
    std::puts("PASS W5 strict planner/layout/shape, old OFF, retry, prefix and rotor stream gates");
}
