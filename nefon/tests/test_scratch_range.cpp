#include "arena_allocator.cuh"
#include <cstdlib>
#include <stdexcept>

static void check(bool value) { if (!value) std::abort(); }

int main() {
    char storage[128];
    hf::ScratchBumpAllocator unrestricted(storage, sizeof(storage));
    check(unrestricted.capacity() == sizeof(storage));
    {
        hf::ScopedScratchRange range(storage, 64);
        hf::ScratchBumpAllocator bounded(storage + 16, 128);
        check(bounded.capacity() == 48);
        bounded.alloc(48, 1);
        bool overflow = false;
        try { bounded.alloc(1, 1); } catch (const std::runtime_error&) { overflow = true; }
        check(overflow);
        {
            hf::ScopedScratchRange disabled(nullptr, 0);
            check(hf::ScratchBumpAllocator(storage, 128).capacity() == 128);
        }
        check(hf::ScratchBumpAllocator(storage, 128).capacity() == 64);
    }
    check(hf::ScratchBumpAllocator(storage, 128).capacity() == 128);
}
