#pragma once

#include "arena_allocator.cuh"
#include <utility>

namespace hf::verify_graph {

inline constexpr int max_linear_m = 6;
inline constexpr size_t min_free_bytes = 128ULL << 20;

constexpr bool eligible(int m, int branch_b_idx) {
    return m <= max_linear_m || (branch_b_idx & 0xff) != 0;
}

// Clear an allocation failure before calling any cleanup API. Propagate other
// errors, including a different pending error, after releasing the resource.
inline cudaError_t consume_oom(cudaError_t status) {
    if (status != cudaErrorMemoryAllocation) return status;
    const auto last = cudaGetLastError();
    return last == cudaSuccess ? status : last;
}

inline bool succeeded(cudaError_t status) {
    const auto error = consume_oom(status);
    if (error == cudaErrorMemoryAllocation) return false;
    HF_CUDA_CHECK(error);
    return true;
}

// Shared by startup and lazy capture. Publish only a fully instantiated exec.
template<class State, class Record>
void capture(cudaGraphExec_t& cached, cudaStream_t stream, State& state, int slot, Record record) {
    if (cached) return;
    size_t free_bytes = 0, total_bytes = 0;
    if (!succeeded(cudaMemGetInfo(&free_bytes, &total_bytes)) || free_bytes < min_free_bytes) return;
    if (!succeeded(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed))) return;

    cudaGraph_t graph = nullptr;
    struct RestoreSlots {
        State& state;
        int committed, working;
        ~RestoreSlots() {
            state.committed = committed;
            state.working = working;
        }
    } restore{state, state.committed, state.working};
    state.committed = slot;
    state.working = 1 - slot;
    try {
        record();
    } catch (...) {
        // Preserve the original exception and leave capture mode before unwinding.
        if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph)
            (void)cudaGraphDestroy(graph);
        throw;
    }
    if (!succeeded(cudaStreamEndCapture(stream, &graph))) return;
    cudaGraphExec_t exec = nullptr;
    const auto status = consume_oom(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    const auto release = cudaGraphDestroy(graph);
    if (release != cudaSuccess && status == cudaSuccess) (void)cudaGraphExecDestroy(exec);
    HF_CUDA_CHECK(release);
    if (status == cudaErrorMemoryAllocation) return;
    HF_CUDA_CHECK(status);
    cached = exec;
}

// The caller stages the same verify packet for graph and eager execution.
template<class Eager>
bool launch_or_eager(cudaGraphExec_t& cached, cudaStream_t stream, Eager eager) {
    if (cached) {
        const auto status = cudaGraphLaunch(cached, stream);
        if (status == cudaSuccess) return true;
        if (status != cudaErrorMemoryAllocation) HF_CUDA_CHECK(status);
        const auto error = consume_oom(status);
        HF_CUDA_CHECK(cudaGraphExecDestroy(std::exchange(cached, nullptr)));
        if (error != cudaErrorMemoryAllocation) HF_CUDA_CHECK(error);
    }
    eager();
    return false;
}

} // namespace hf::verify_graph
