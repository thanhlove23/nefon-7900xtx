#pragma once

#include <hipblas/hipblas.h>

using cublasHandle_t = hipblasHandle_t;
using cublasStatus_t = hipblasStatus_t;

#define CUBLAS_STATUS_SUCCESS           HIPBLAS_STATUS_SUCCESS
#define CUBLAS_OP_N                     HIPBLAS_OP_N
#define CUBLAS_OP_T                     HIPBLAS_OP_T
#define CUDA_R_16F                      HIP_R_16F
#define CUDA_R_32F                      HIP_R_32F
#define CUBLAS_COMPUTE_16F              HIPBLAS_COMPUTE_16F
#define CUBLAS_COMPUTE_32F              HIPBLAS_COMPUTE_32F
// RDNA3 has no TF32 tensor core mode; map to FP32 compute
#define CUBLAS_COMPUTE_32F_FAST_TF32    HIPBLAS_COMPUTE_32F
#define CUBLAS_GEMM_DEFAULT_TENSOR_OP   HIPBLAS_GEMM_DEFAULT

#define cublasCreate                    hipblasCreate
#define cublasDestroy                   hipblasDestroy
#define cublasSetStream                 hipblasSetStream
#define cublasSetWorkspace              hipblasSetWorkspace
#define cublasGemmEx                    hipblasGemmEx
#define cublasGemmStridedBatchedEx      hipblasGemmStridedBatchedEx
