cmake_minimum_required(VERSION 3.24)

option(NEFON_USE_HIP "Build Nefon with AMD ROCm/HIP instead of NVIDIA CUDA" ON)

if(NEFON_USE_HIP)
    if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
        set(CMAKE_HIP_ARCHITECTURES gfx1100)
    endif()
    project(nefon LANGUAGES C CXX HIP)
else()
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 86)
    endif()
    project(nefon LANGUAGES C CXX CUDA)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)
find_package(OpenMP REQUIRED)

# PCRE2 discovery (works with or without pkg-config)
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
    pkg_check_modules(PCRE2 QUIET libpcre2-8)
endif()
if(NOT PCRE2_FOUND)
    find_path(PCRE2_INCLUDE_DIRS NAMES pcre2.h)
    find_library(PCRE2_LIBRARIES NAMES pcre2-8)
    if(NOT PCRE2_INCLUDE_DIRS OR NOT PCRE2_LIBRARIES)
        message(FATAL_ERROR "libpcre2-8 (pcre2.h and libpcre2-8) not found")
    endif()
endif()

set(NEFON_GPU_SOURCES
    csrc/runtime/arena_allocator.cu
    csrc/runtime/host_hugepage_dma.cu
    csrc/runtime/model_weights.cu
    csrc/runtime/prefix_ring_cache.cu
    csrc/runtime/engine.cu
    csrc/exl3_sm86/moe_trellis_verify.cu
    csrc/exl3_sm86/gemm_trellis_prefill.cu
    csrc/exl3_sm86/fused_hc_rmsnorm_wht128.cu
    csrc/attention/ple_engram.cu
    csrc/attention/gated_deltanet_verify.cu
    csrc/attention/qsa_paged_int8.cu
    csrc/attention/tier2_cold_kv.cu
    csrc/photon/post_l2_chunker.cu
    csrc/spec_decode/sampler_248k.cu
    csrc/spec_decode/mtp_drafter.cu
    csrc/spec_decode/dfly2_graph_runner.cu
)

set(NEFON_CPU_SOURCES
    csrc/runtime/safetensors_loader.cpp
    csrc/tokenizer/qwen4_tokenizer.cpp
    csrc/tokenizer/qwen4_chat_encoder.cpp
    csrc/multimodal/video_ingest.cpp
    csrc/multimodal/vision_tower.cpp
    csrc/server/http_server.cpp
)

set(NEFON_CORE_SOURCES ${NEFON_GPU_SOURCES} ${NEFON_CPU_SOURCES})

if(NEFON_USE_HIP)
    set(CMAKE_HIP_STANDARD 20)
    set(CMAKE_HIP_STANDARD_REQUIRED ON)

    list(APPEND CMAKE_PREFIX_PATH /opt/rocm /opt/rocm/lib/cmake)
    find_package(hip REQUIRED)
    find_package(hipblas REQUIRED)

    set_source_files_properties(${NEFON_GPU_SOURCES} PROPERTIES LANGUAGE HIP)

    add_compile_options(
        "$<$<COMPILE_LANGUAGE:CXX>:-O3;-march=native;-Wall;-Wextra;-Wno-unused-parameter>"
        "$<$<COMPILE_LANGUAGE:HIP>:-O3;-std=c++20;-Wno-unused-parameter;-Wno-unused-function;-Wno-sign-compare>"
    )

    set(NEFON_INCLUDE_DIRS
        ${CMAKE_CURRENT_SOURCE_DIR}/include/hip_compat
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/csrc
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party
        ${PCRE2_INCLUDE_DIRS}
    )

    add_library(nefon_core STATIC ${NEFON_CORE_SOURCES})
    target_include_directories(nefon_core PUBLIC ${NEFON_INCLUDE_DIRS})
    target_compile_definitions(nefon_core PUBLIC __HIP_PLATFORM_AMD__=1 NEFON_ROCM=1 NEFON_USE_HIP=1)
    if("${CMAKE_HIP_ARCHITECTURES}" STREQUAL "gfx1100")
        target_compile_definitions(nefon_core PUBLIC NEFON_HIP_WMMA_GFX11=1)
    endif()
    target_link_libraries(nefon_core PUBLIC
        hip::host
        roc::hipblas
        ${PCRE2_LIBRARIES}
        Threads::Threads
        OpenMP::OpenMP_CXX
    )
else()
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)

    find_package(CUDAToolkit REQUIRED)

    add_compile_options(
        "$<$<COMPILE_LANGUAGE:CXX>:-O3;-march=native;-Wall;-Wextra;-Wno-unused-parameter>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo;--expt-relaxed-constexpr;-Xcompiler=-Wall,-Wno-unused-parameter>"
    )

    set(NEFON_INCLUDE_DIRS
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/csrc
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party
        ${PCRE2_INCLUDE_DIRS}
    )

    set_source_files_properties(
        csrc/exl3_sm86/moe_trellis_verify.cu
        PROPERTIES COMPILE_OPTIONS "--maxrregcount=128"
    )

    add_library(nefon_core STATIC ${NEFON_CORE_SOURCES})
    target_include_directories(nefon_core PUBLIC ${NEFON_INCLUDE_DIRS})
    target_link_libraries(nefon_core PUBLIC
        CUDA::cudart
        CUDA::cuda_driver
        CUDA::cublas
        ${PCRE2_LIBRARIES}
        Threads::Threads
        OpenMP::OpenMP_CXX
    )
endif()

add_executable(nefon-serve csrc/server/main_serve.cpp)
target_link_libraries(nefon-serve PRIVATE nefon_core)

include(CTest)
if(BUILD_TESTING)
    add_executable(test_utf8_stream tests/test_utf8_stream.cpp)
    target_link_libraries(test_utf8_stream PRIVATE nefon_core)
    add_test(NAME utf8_stream COMMAND test_utf8_stream)

    add_executable(test_tool_call_params tests/test_tool_call_params.cpp)
    target_link_libraries(test_tool_call_params PRIVATE nefon_core)
    add_test(NAME tool_call_params COMMAND test_tool_call_params)

    add_executable(test_rolling_kv_layout tests/test_rolling_kv_layout.cpp)
    target_link_libraries(test_rolling_kv_layout PRIVATE nefon_core)
    add_test(NAME rolling_kv_layout COMMAND test_rolling_kv_layout)

    # Multimodal vision tests (CPU + optional model weights)
    add_executable(test_video_ingest tests/test_video_ingest.cpp)
    target_link_libraries(test_video_ingest PRIVATE nefon_core)
    add_test(NAME video_ingest COMMAND test_video_ingest)

    add_executable(test_vision_tower_weights tests/test_vision_tower_weights.cpp)
    target_link_libraries(test_vision_tower_weights PRIVATE nefon_core)
    add_test(NAME vision_tower_weights COMMAND test_vision_tower_weights)

    add_executable(test_multimodal_encoder tests/test_multimodal_encoder.cpp)
    target_link_libraries(test_multimodal_encoder PRIVATE nefon_core)
    add_test(NAME multimodal_encoder COMMAND test_multimodal_encoder)

    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_FOUND)
        add_test(NAME no_fork_or_shell
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_no_fork_or_shell.py
                         ${CMAKE_CURRENT_SOURCE_DIR}/csrc ${CMAKE_CURRENT_SOURCE_DIR}/include)
    endif()

    add_executable(test_exl3_moe_unpack tests/test_exl3_moe_unpack.cu)
    target_include_directories(test_exl3_moe_unpack PRIVATE ${NEFON_INCLUDE_DIRS})
    if(NEFON_USE_HIP)
        set_source_files_properties(tests/test_exl3_moe_unpack.cu PROPERTIES LANGUAGE HIP)
        target_compile_definitions(test_exl3_moe_unpack PRIVATE __HIP_PLATFORM_AMD__=1)
        target_link_libraries(test_exl3_moe_unpack PRIVATE hip::host)
    else()
        target_link_libraries(test_exl3_moe_unpack PRIVATE CUDA::cudart)
    endif()
    add_test(NAME exl3_moe_unpack COMMAND test_exl3_moe_unpack)
    set_tests_properties(exl3_moe_unpack PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(test_photon_rolling_kv tests/test_photon_rolling_kv.cu)
    target_include_directories(test_photon_rolling_kv PRIVATE ${NEFON_INCLUDE_DIRS})
    if(NEFON_USE_HIP)
        set_source_files_properties(tests/test_photon_rolling_kv.cu PROPERTIES LANGUAGE HIP)
    endif()
    target_link_libraries(test_photon_rolling_kv PRIVATE nefon_core)
    add_test(NAME photon_rolling_kv COMMAND test_photon_rolling_kv)
    set_tests_properties(photon_rolling_kv PROPERTIES SKIP_RETURN_CODE 77)

    if(NEFON_USE_HIP)
        target_compile_definitions(nefon_core PRIVATE NEFON_QSA_SELECTOR_TEST=1)
        add_executable(test_qsa_top512_selector tests/test_qsa_top512_selector.cpp)
        target_link_libraries(test_qsa_top512_selector PRIVATE nefon_core)
        add_test(NAME qsa_top512_selector COMMAND test_qsa_top512_selector)
        set_tests_properties(qsa_top512_selector PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endif()
