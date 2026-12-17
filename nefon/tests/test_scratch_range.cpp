#include "arena_allocator.cuh"
#include <cstdlib>
#include <stdexcept>

static void check(bool value) { if (!value) std::abort(); }

int main() {
    char storage[128];
    size_t peak=0;
    hf::ScratchBumpAllocator unrestricted(storage, sizeof(storage));
    check(unrestricted.capacity() == sizeof(storage));
    {
        hf::ScopedScratchRange range(storage, 64, &peak);
        hf::ScratchBumpAllocator bounded(storage + 16, 128);
        check(bounded.capacity() == 48);
        hf::ScopedScratchRange::observe(storage+2, 4);
        check(peak==6);
        bounded.alloc(40, 1);
        check(peak==56); // includes the nested base offset
        bounded.alloc(8, 1);
        check(peak==64);
        bool raw_oob=false;
        try { hf::ScopedScratchRange::observe(storage+63,2); } catch (const std::runtime_error&) { raw_oob=true; }
        check(raw_oob && peak==64);
        bool overflow = false;
        try { bounded.alloc(1, 1); } catch (const std::runtime_error&) { overflow = true; }
        check(overflow);
        {
            hf::ScopedScratchRange disabled(nullptr, 0);
            check(hf::ScratchBumpAllocator(storage, 128).capacity() == 128);
            hf::ScopedScratchRange::observe(storage,128);
            check(peak==64);
        }
        check(hf::ScratchBumpAllocator(storage, 128).capacity() == 64);
    }
    check(hf::ScratchBumpAllocator(storage, 128).capacity() == 128);
}
