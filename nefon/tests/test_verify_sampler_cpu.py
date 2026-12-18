"""Run the actual 248k verifier's host allocations, without a device or HIP runtime.

From the repo root: python3 -B nefon/tests/test_verify_sampler_cpu.py
Requires matching clang++ and lli. The allocator header uses the HIP type shim.
"""
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def host_allocations():
    # Stop each branch before its first launch. Keep the production constants,
    # temperature comparison, allocator capacity, types and allocation order.
    src = (ROOT / "csrc/spec_decode/sampler_248k.cu").read_text()
    cand = next(line for line in src.splitlines() if line.startswith("static constexpr int SAMPLER_MAX_CAND "))
    body = src.split("void launch_speculative_verify_248k(", 1)[1].split(") {", 1)[1]
    greedy, rest = body.split("sampler_argmax_s1_kernel<<<", 1)
    sampled = rest.split("return;", 1)[1].split("const float inv_temp", 1)[0]
    finish = "return {sb.high_water(), sb.capacity()};"
    signature = "std::pair<size_t, size_t> measure(void* d_scratch, int K, SamplingParams params) {"
    return "\n".join([cand, signature, greedy, finish, sampled, finish, "}"])


TEST = r"""
#include "arena_allocator.cuh"
#include "sampler_248k.cuh"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <utility>
using namespace hf;
// HOST_ALLOCATIONS
int main() try {
    alignas(256) static unsigned char work[33u << 20];
    auto run = [](int k, float temp, size_t span) {
        size_t peak = 0;
        ScopedScratchRange scope(work, span, &peak);
        SamplingParams p;
        p.temperature = temp;
        const auto [bytes, capacity] = measure(work, k, p);
        assert(capacity == (span < (32u << 20) ? span : (32u << 20)));
        assert(peak == bytes);
        return bytes;
    };
    constexpr size_t old_limit = 16u << 20;
    constexpr size_t full = 17427456;
    assert(run(15, 0.6f, sizeof work) == full);
    for (int k = 1; k <= 15; ++k) {
        const size_t b = k + 1;
        for (float t : {0.f, 1e-5f})
            assert(run(k, t, old_limit) == b * (128 * 8 + 8));
        for (float t : {std::nextafter(1e-5f, 1.f), 0.001f, 0.6f}) {
            const size_t expected = 993280 + 4 * 256 + b * (993280 + 2 * 4096 * 4 + 2 * 128 * 4);
            assert(run(k, t, sizeof work) == expected);
            if (k < 15) assert(run(k, t, old_limit) == expected);
        }
    }
    // The logical cap must never override a smaller physical work partition.
    for (size_t bound : {old_limit, full - 1}) {
        bool overflow = false;
        try { run(15, 0.6f, bound); }
        catch (const std::runtime_error& ex) {
            overflow = std::string(ex.what()).find("overflow: need 17427456 bytes") != std::string::npos;
        }
        assert(overflow);
    }
    assert(run(15, 0.6f, full) == full);
    assert(run(3, 0.6f, sizeof work) == 5102592);
    std::puts("PASS verify scratch K=1..15, greedy/sampled, scoped bounds and reuse");
} catch (const std::exception& ex) {
    std::fprintf(stderr, "FAIL %s\n", ex.what());
    return 1;
}
"""


if __name__ == "__main__":
    code = TEST.replace("// HOST_ALLOCATIONS", host_allocations())
    rocm = Path(os.environ.get("ROCM_PATH", "/opt/rocm"))
    ir = subprocess.run([
        "clang++", "-std=c++20", "-O1", "-D__HIP_PLATFORM_AMD__=1",
        "-I", ROOT / "include/hip_compat", "-I", ROOT / "include", "-I", rocm / "include",
        "-S", "-emit-llvm", "-x", "c++", "-", "-o", "-",
    ], input=code.encode(), stdout=subprocess.PIPE, check=True).stdout
    raise SystemExit(subprocess.run(["lli"], input=ir).returncode)
