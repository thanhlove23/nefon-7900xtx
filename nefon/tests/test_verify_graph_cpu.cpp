// Standalone CPU test. Use the HIP type shim, never link libamdhip64 or nefon_core.
#include "runtime/verify_graph.cuh"
#include <cassert>
#include <cstdio>

namespace vg = hf::verify_graph;

namespace {
struct State { int committed = 0, working = 1; };
struct Runtime {
    size_t free = 128u << 20;
    hipError_t info = hipSuccess, begin = hipSuccess, end = hipSuccess;
    hipError_t instantiate = hipSuccess, launch = hipSuccess, last = hipSuccess;
    hipError_t release = hipSuccess, evict = hipSuccess;
    int queries = 0, captures = 0, releases = 0, launches = 0, evictions = 0, clears = 0;
    bool recording = false;
    hipError_t result(hipError_t code) {
        if (code != hipSuccess) last = code;
        return code;
    }
} rt;
const auto graph = reinterpret_cast<hipGraph_t>(&rt.captures);
const auto exec = reinterpret_cast<hipGraphExec_t>(&rt.launches);
} // namespace

const char* hipGetErrorString(hipError_t) { return "mock HIP failure"; }
hipError_t hipGetLastError() {
    ++rt.clears;
    return std::exchange(rt.last, hipSuccess);
}
hipError_t hipMemGetInfo(size_t* free, size_t* total) {
    ++rt.queries;
    *free = rt.free;
    *total = 24ull << 30;
    return rt.result(rt.info);
}
hipError_t hipStreamBeginCapture(hipStream_t, hipStreamCaptureMode) {
    assert(!rt.recording);
    rt.recording = rt.begin == hipSuccess;
    return rt.result(rt.begin);
}
hipError_t hipStreamEndCapture(hipStream_t, hipGraph_t* out) {
    assert(rt.recording);
    rt.recording = false;
    *out = rt.end == hipSuccess ? graph : nullptr;
    return rt.result(rt.end);
}
hipError_t hipGraphInstantiate(hipGraphExec_t* out, hipGraph_t g, hipGraphNode_t*, char*, size_t) {
    assert(g == graph && !rt.recording);
    ++rt.captures;
    if (rt.instantiate == hipSuccess) *out = exec;
    return rt.result(rt.instantiate);
}
hipError_t hipGraphDestroy(hipGraph_t g) {
    assert(g == graph && rt.last != hipErrorOutOfMemory);
    ++rt.releases;
    return rt.result(rt.release);
}
hipError_t hipGraphLaunch(hipGraphExec_t e, hipStream_t) {
    assert(e == exec && !rt.recording && rt.last == hipSuccess);
    ++rt.launches;
    return rt.result(rt.launch);
}
hipError_t hipGraphExecDestroy(hipGraphExec_t e) {
    assert(e == exec && rt.last != hipErrorOutOfMemory);
    ++rt.evictions;
    return rt.result(rt.evict);
}

int main() {
    for (int m = 1; m <= 16; ++m) {
        assert(vg::eligible(m, 0) == (m <= 6));
        assert(vg::eligible(m, 2 << 8) == (m <= 6)); // high byte alone isn't Branch B
        if (m >= 7) assert(vg::eligible(m, (2 << 8) | 5));
    }
    State state;
    hipGraphExec_t cached = nullptr;
    int eager = 0;
    auto request = [&] {
        vg::capture(cached, nullptr, state, 1, [&] {
            assert(rt.recording && state.committed == 1 && state.working == 0);
        });
        assert(!rt.recording && state.committed == 0 && state.working == 1);
        return vg::launch_or_eager(cached, nullptr, [&] {
            assert(!cached && rt.last == hipSuccess && !rt.recording);
            ++eager;
        });
    };

    rt.free = (128u << 20) - 1;
    assert(!request() && !cached && eager == 1 && !rt.captures && !rt.launches);
    ++rt.free;
    assert(request() && cached && rt.captures == 1 && rt.releases == 1 && rt.launches == 1);
    rt.free = 0;
    assert(request() && rt.queries == 2 && rt.captures == 1 && rt.launches == 2);
    rt.launch = hipErrorOutOfMemory; // launch OOM on a cache hit
    assert(!request() && !cached && rt.evictions == 1 && eager == 2 && rt.clears == 1);
    assert(!request() && eager == 3 && rt.evictions == 1);
    rt.launch = hipSuccess;
    rt.free = 128u << 20;
    assert(request() && rt.captures == 2 && rt.launches == 4);

    for (auto step : {&Runtime::info, &Runtime::begin, &Runtime::end,
                      &Runtime::instantiate, &Runtime::launch}) {
        rt = {};
        cached = nullptr;
        eager = 0;
        rt.*step = hipErrorOutOfMemory;
        assert(!request() && !cached && eager == 1 && rt.clears == 1);
        assert(rt.releases == rt.captures);
        assert(rt.evictions == (step == &Runtime::launch ? 1 : 0));
        rt.*step = hipSuccess; // immediate next request with the same state and key
        assert(request() && cached && eager == 1 && rt.last == hipSuccess);

        rt = {};
        cached = nullptr;
        eager = 0;
        rt.*step = hipErrorInvalidValue;
        bool failed = false;
        try { request(); } catch (const std::runtime_error&) { failed = true; }
        assert(failed && !eager && !rt.clears && !rt.recording);
        assert(state.committed == 0 && state.working == 1 && rt.releases == rt.captures);
    }

    rt = {};
    cached = nullptr;
    bool failed = false;
    try {
        vg::capture(cached, nullptr, state, 1, [] { throw std::runtime_error("record"); });
    } catch (const std::runtime_error&) { failed = true; }
    assert(failed && !cached && !rt.recording && rt.releases == 1);
    assert(state.committed == 0 && state.working == 1 && request());

    for (bool on_launch : {false, true}) {
        rt = {};
        cached = nullptr;
        eager = 0;
        if (on_launch) {
            rt.launch = hipErrorOutOfMemory;
            rt.evict = hipErrorInvalidValue;
        } else {
            rt.release = hipErrorInvalidValue;
        }
        failed = false;
        try { request(); } catch (const std::runtime_error&) { failed = true; }
        assert(failed && !cached && !eager && rt.evictions == 1);
    }
    std::puts("PASS verify graph widths, 128 MiB boundary, OOM, retry, slot and error handling");
}
