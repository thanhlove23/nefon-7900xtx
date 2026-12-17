#include "mtp_kv_link.hpp"
#include <cassert>
using namespace hf::mtp_link;

int main() {
    constexpr size_t MiB=1u<<20; // live device margin is separate from the joint KV capacity.
    static_assert(body_fixed(Format::K4V2)==15401216);
    static_assert(body_page(Format::K4V2)==1239040);
    static_assert(mtp_fixed(Format::K4V2)==4986880);
    static_assert(mtp_page(Format::K4V2)==123904);
    static_assert(mtp_bytes(Format::Int8,1024)==301996032);
    static_assert(mtp_bytes(Format::K4V2,1024)==131864576);
    static_assert(joint_bytes(Format::K4V2,Format::K4V2,1024)==1416042752);
    assert(resolve_explicit("int8")==Format::Int8);
    assert(resolve_explicit("kvarn-k4v2")==Format::K4V2);
    assert(resolve_explicit("kvarn-k4v4")==Format::K4V4);
    try { (void)resolve_explicit("fp8"); assert(false); } catch(const std::invalid_argument&) {}
    try { (void)resolve_explicit("auto"); assert(false); } catch(const std::invalid_argument&) {}
    for (const auto body:{Format::Int8,Format::K4V4,Format::K4V2}) for(const int logical:{200000,262144}) {
        const auto p=(size_t(logical)+255)/256;
        const auto n4=joint_bytes(body,Format::K4V4,p),n2=joint_bytes(body,Format::K4V2,p);
        auto c=choose("auto",body,logical,0,0,n4);
        assert(c.format==Format::K4V4 && c.allocation.pages==p && c.allocation.resident_tokens==logical);
        c=choose("auto",body,logical,0,0,n4-1);
        assert(c.format==Format::K4V2 && c.allocation.storage_tokens==int(p)*256 && c.allocation.resident_tokens==logical);
        c=choose("auto",body,logical,0,0,n2);
        assert(c.format==Format::K4V2 && c.allocation.resident_tokens==logical);
        c=choose("auto",body,logical,0,0,n2-1);
        assert(c.format==Format::K4V2 && c.allocation.pages==p-1 && c.allocation.resident_tokens==int(p-1)*256);
        c=choose("auto",body,logical,0,0,n4,Format::K4V4);
        assert(c.format==Format::K4V2 && c.allocation.resident_tokens==logical && std::string_view(c.reason)=="k4v4_allocation_oom");
        c=choose("auto",body,logical,0,0,n2-1,Format::K4V2);
        assert(c.format==Format::K4V2 && c.allocation.pages==p-1 && std::string_view(c.reason)=="k4v2_retry_capacity_reduced");
        c=choose("kvarn-k4v4",body,logical,0,0,n2);
        assert(c.format==Format::K4V4 && c.allocation.resident_tokens<logical);
        c=choose("int8",body,logical,0,0,n4);
        assert(c.format==Format::Int8);
    }
    try { (void)choose("int8",Format::K4V2,262144,0,0,1000000000,Format::Int8); assert(false); }
        catch(const std::invalid_argument&) {}
    for(auto fmt:{Format::Int8,Format::K4V2,Format::K4V4}) {
        const auto x=plan(Format::K4V2,fmt,200000,0,0,2100*MiB);
        assert(x.pages==782 && x.storage_tokens==200192 && x.resident_tokens==200000 && x.total_tokens==200000);
        const auto y=plan(Format::K4V2,fmt,262144,0,0,joint_bytes(Format::K4V2,fmt,1024));
        assert(y.pages==1024 && y.resident_tokens==262144 && y.total_tokens==262144);
        const auto z=plan(Format::K4V2,fmt,262144,0,0,joint_bytes(Format::K4V2,fmt,1024)-1);
        assert(z.pages==1023 && z.resident_tokens==261888 && z.total_tokens==261888);
    }
    const auto tier=plan(Format::Int8,Format::Int8,262144,131072,131072,3800*MiB);
    assert(tier.resident_tokens==131072 && tier.storage_tokens==131072 && tier.total_tokens==262144);
    try { (void)plan(Format::K4V2,Format::K4V2,262144,0,0,10*MiB); assert(false); }
    catch(const std::runtime_error&) {}
    assert(prefix_span(2048).first_tile==1 && prefix_span(2048).tile_count==14);
    assert(prefix_span(4096).first_tile==15 && prefix_span(4096).tile_count==16 &&
           prefix_span(4096).first_index==511 && prefix_span(4096).index_count==512 &&
           prefix_span(4096).open_rows==127);
    static_assert(packed_prefix_bytes(Format::K4V2)<2359296);
    static_assert(packed_prefix_bytes(Format::K4V4)<2359296);
}
