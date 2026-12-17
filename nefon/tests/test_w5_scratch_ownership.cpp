// Strict checked spans, CPU only. No GPU calls in this executable.
#include "arena_allocator.cuh"
#include <cassert>
#include <string_view>
using hf::ScopedScratchRange;
int main() {
    char a[1024]{}, unrelated[24]{};
    auto at=[&](size_t offset) {return reinterpret_cast<uintptr_t>(a+offset);};
    const hf::w5_trim::WorkOwnership owner{{at(0),1024},{at(64),768},{at(832),32},{at(864),128},{at(992),32}};
    assert(owner.valid());
    size_t peak=0;
    {
        ScopedScratchRange outer(a+64,768,&peak,&owner);
        auto fails=[&](void* p,std::string_view classification) {
            try { (void)hf::ScratchBumpAllocator(p,64); assert(false); }
            catch(const std::runtime_error& e) {assert(std::string_view(e.what()).find(classification)!=std::string_view::npos);}
        };
        fails(a+832,"canary");
        fails(a+864,"replay");
        fails(a+992,"canary");
        fails(a+32,"fixed");
        fails(unrelated,"unregistered-external");
        {
            auto child=ScopedScratchRange::covered_child(a+128,128);
            assert(child);
            hf::ScratchBumpAllocator bump(a+176,999);
            assert(bump.capacity()==80);
            (void)bump.alloc(80,1); // tracked as 192 from root, not 128 from child
            assert(peak==192);
            fails(a+256,"active child");
            try { ScopedScratchRange::observe(a+240,17); assert(false); } catch(const std::runtime_error&) {}
        }
        assert(hf::ScratchBumpAllocator(a+256,999).capacity()==576);
        try { (void)ScopedScratchRange::covered_child(a+768,65); assert(false); }
        catch(const std::runtime_error&) {}
        try { ScopedScratchRange::observe(a+800,33); assert(false); } catch(const std::runtime_error&) {}
        try { (void)ScopedScratchRange::covered_child(a+864,1); assert(false); }
        catch(const std::runtime_error&) {}
    }
    assert(hf::ScratchBumpAllocator(unrelated,24).capacity()==24); // default behavior unchanged
    assert(!ScopedScratchRange::covered_child(unrelated,24));
}
