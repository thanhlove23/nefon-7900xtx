#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <cstddef>
#include <cstdint>

// Core types
using cudaError_t      = hipError_t;
using cudaStream_t     = hipStream_t;
using cudaEvent_t      = hipEvent_t;
using cudaGraph_t      = hipGraph_t;
using cudaGraphExec_t  = hipGraphExec_t;
using cudaDeviceProp   = hipDeviceProp_t;

// Status & flags
#define cudaSuccess                         hipSuccess
#define cudaMemcpyHostToDevice              hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost              hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice            hipMemcpyDeviceToDevice
#define cudaStreamNonBlocking               hipStreamNonBlocking
#define cudaEventDisableTiming              hipEventDisableTiming
#define cudaHostAllocDefault                hipHostMallocDefault
#define cudaHostRegisterMapped              hipHostRegisterMapped
#define cudaHostRegisterDefault             hipHostRegisterDefault
#ifndef hipHostRegisterReadOnly
#define cudaHostRegisterReadOnly            0u
#else
#define cudaHostRegisterReadOnly            hipHostRegisterReadOnly
#endif
#define cudaStreamCaptureModeRelaxed        hipStreamCaptureModeRelaxed
#define cudaStreamCaptureModeGlobal         hipStreamCaptureModeGlobal
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize

// Runtime API mappings
#define cudaGetErrorString                  hipGetErrorString
#define cudaSetDevice                       hipSetDevice
#define cudaGetDeviceProperties             hipGetDeviceProperties
#define cudaDeviceGetStreamPriorityRange    hipDeviceGetStreamPriorityRange
#define cudaMalloc                          hipMalloc
#define cudaFree                            hipFree
#define cudaHostAlloc                       hipHostMalloc
#define cudaFreeHost                        hipHostFree
#define cudaHostRegister                    hipHostRegister
#define cudaHostUnregister                  hipHostUnregister
#define cudaHostGetDevicePointer            hipHostGetDevicePointer
#define cudaMemGetInfo                      hipMemGetInfo
#define cudaMemcpy                          hipMemcpy
#define cudaMemcpyAsync                     hipMemcpyAsync
#define cudaMemset                          hipMemset
#define cudaMemsetAsync                     hipMemsetAsync
#define cudaPeekAtLastError                 hipPeekAtLastError
#define cudaStreamCreateWithFlags           hipStreamCreateWithFlags
#define cudaStreamCreateWithPriority        hipStreamCreateWithPriority
#define cudaStreamDestroy                   hipStreamDestroy
#define cudaStreamSynchronize               hipStreamSynchronize
#define cudaStreamWaitEvent                 hipStreamWaitEvent
#define cudaStreamBeginCapture              hipStreamBeginCapture
#define cudaStreamEndCapture                hipStreamEndCapture
#define cudaEventCreate                     hipEventCreate
#define cudaEventCreateWithFlags            hipEventCreateWithFlags
#define cudaEventDestroy                    hipEventDestroy
#define cudaEventRecord                     hipEventRecord
#define cudaEventSynchronize                hipEventSynchronize
#define cudaEventElapsedTime                hipEventElapsedTime
#define cudaGraphDestroy                    hipGraphDestroy
#define cudaGraphExecDestroy                hipGraphExecDestroy
#define cudaGraphLaunch                     hipGraphLaunch

// Overloaded cudaGraphInstantiate to accept both CUDA 12+ 3-arg and legacy 5-arg forms
inline hipError_t cudaGraphInstantiate(hipGraphExec_t* pGraphExec, hipGraph_t graph,
                                       unsigned long long flags = 0) {
    (void)flags;
    return hipGraphInstantiate(pGraphExec, graph, nullptr, nullptr, 0);
}
inline hipError_t cudaGraphInstantiate(hipGraphExec_t* pGraphExec, hipGraph_t graph,
                                       hipGraphNode_t* pErrorNode, char* pLogBuffer,
                                       size_t bufferSize) {
    return hipGraphInstantiate(pGraphExec, graph, pErrorNode, pLogBuffer, bufferSize);
}

// Function attributes: RDNA3 has fixed 64 KiB LDS per workgroup; treat carveout as no-op
enum cudaFuncAttributeCompatExtra {
    cudaFuncAttributePreferredSharedMemoryCarveout = 0x7FFF0001
};

template <typename T>
inline hipError_t cudaFuncSetAttribute(T* func, hipFuncAttribute attr, int value) {
    return hipFuncSetAttribute(reinterpret_cast<const void*>(func), attr, value);
}

template <typename T>
inline hipError_t cudaFuncSetAttribute(T* func, cudaFuncAttributeCompatExtra attr, int value) {
    (void)func;
    (void)attr;
    (void)value;
    return hipSuccess;
}

// Ampere L2 persistence hints: no-op shims on ROCm
enum cudaLimitCompat {
    cudaLimitPersistingL2CacheSize = 0x7FFF0002
};

inline hipError_t cudaDeviceSetLimit(cudaLimitCompat limit, size_t value) {
    (void)limit;
    (void)value;
    return hipSuccess;
}

inline hipError_t cudaCtxResetPersistingL2Cache() {
    return hipSuccess;
}

enum cudaAccessProperty {
    cudaAccessPropertyNormal     = 0,
    cudaAccessPropertyStreaming  = 1,
    cudaAccessPropertyPersisting = 2
};

struct cudaAccessPolicyWindow {
    void* base_ptr = nullptr;
    size_t num_bytes = 0;
    float hitRatio = 0.0f;
    cudaAccessProperty hitProp = cudaAccessPropertyNormal;
    cudaAccessProperty missProp = cudaAccessPropertyNormal;
};

struct cudaStreamAttrValue {
    cudaAccessPolicyWindow accessPolicyWindow;
};

enum cudaStreamAttrID {
    cudaStreamAttributeAccessPolicyWindow = 1
};

inline hipError_t cudaStreamSetAttribute(hipStream_t stream, cudaStreamAttrID attr,
                                         const cudaStreamAttrValue* value) {
    (void)stream;
    (void)attr;
    (void)value;
    return hipSuccess;
}

// Prevent HIP's `#define __noinline__` macro from breaking GCC 16 <format> [[__gnu__::__noinline__]]
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__noinline__)
#undef __noinline__
#endif

// HIP warp *_sync intrinsics require a 64-bit mask (uint64_t), even on Wave32 (gfx1100)
#if defined(__HIPCC__)
#define __shfl_sync(mask, ...)      (__shfl_sync)(static_cast<uint64_t>(mask), __VA_ARGS__)
#define __shfl_up_sync(mask, ...)   (__shfl_up_sync)(static_cast<uint64_t>(mask), __VA_ARGS__)
#define __shfl_down_sync(mask, ...) (__shfl_down_sync)(static_cast<uint64_t>(mask), __VA_ARGS__)
#define __shfl_xor_sync(mask, ...)  (__shfl_xor_sync)(static_cast<uint64_t>(mask), __VA_ARGS__)
#define __ballot_sync(mask, pred)   (__ballot_sync)(static_cast<uint64_t>(mask), (pred))
#define __any_sync(mask, pred)      (__any_sync)(static_cast<uint64_t>(mask), (pred))
#define __all_sync(mask, pred)      (__all_sync)(static_cast<uint64_t>(mask), (pred))
#define __syncwarp(...)             (__syncwarp)(static_cast<uint64_t>(__VA_ARGS__ + 0ULL))

// CUDA __dp4a signed 4x int8 dot product -> RDNA3 v_dot4_i32_i8
__device__ __forceinline__ int __dp4a(int a, int b, int c) {
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    return __builtin_amdgcn_sdot4(a, b, c, false);
#endif
#else
    return c;
#endif
}

__device__ __forceinline__ uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) {
    return static_cast<uint32_t>(__dp4a(static_cast<int>(a), static_cast<int>(b), static_cast<int>(c)));
}
#endif
