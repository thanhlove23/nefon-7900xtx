cmake_minimum_required(VERSION 3.24)
option(NEFON_USE_HIP "Build Nefon with AMD ROCm/HIP backend instead of CUDA" OFF)
option(NEFON_MCG "Build for EXL3 MCG codebook models" OFF)

if(NEFON_USE_HIP)
    if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
        set(CMAKE_HIP_ARCHITECTURES "gfx1150" CACHE STRING "AMD HIP target architectures")
    endif()
    project(nefon VERSION 0.5.7 LANGUAGES C CXX HIP)
else()
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 86)
    endif()
    project(nefon VERSION 0.5.7 LANGUAGES C CXX CUDA)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)
find_package(OpenMP REQUIRED)
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
    pkg_check_modules(PCRE2 QUIET libpcre2-8)
    pkg_check_modules(LIBCURL libcurl)
endif()
if(NOT PCRE2_FOUND)
    find_path(PCRE2_INCLUDE_DIRS NAMES pcre2.h)
    find_library(PCRE2_LIBRARIES NAMES pcre2-8)
    if(NOT PCRE2_INCLUDE_DIRS OR NOT PCRE2_LIBRARIES)
        message(FATAL_ERROR "libpcre2-8 (pcre2.h and libpcre2-8) not found")
    endif()
endif()

if(NEFON_USE_HIP)
    set(CMAKE_HIP_STANDARD 20)
    set(CMAKE_HIP_STANDARD_REQUIRED ON)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
    find_package(hip CONFIG REQUIRED)
    find_package(hipblas CONFIG REQUIRED)

    set(NEFON_HIP_COMPAT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include/hip_compat")
    add_compile_options(
        "$<$<COMPILE_LANGUAGE:CXX>:-O3;-march=native;-Wall;-Wextra;-Wno-unused-parameter>"
        "$<$<COMPILE_LANGUAGE:HIP>:-O3;-gline-tables-only;-Wno-unused-parameter;-Wno-unused-function>"
    )
else()
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    find_package(CUDAToolkit REQUIRED)

    add_compile_options(
        "$<$<COMPILE_LANGUAGE:CXX>:-O3;-march=native;-Wall;-Wextra;-Wno-unused-parameter>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo;--expt-relaxed-constexpr;-Xcompiler=-Wall,-Wno-unused-parameter>"
    )
endif()

set(NEFON_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
    ${PCRE2_INCLUDE_DIRS}
)

set(NEFON_GPU_SOURCES
    csrc/runtime/arena_allocator.cu
    csrc/runtime/host_hugepage_dma.cu
    csrc/runtime/model_weights.cu
    csrc/runtime/prefix_ring_cache.cu
    csrc/runtime/engine.cu
    csrc/runtime/qwen4_dflash2.cu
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
    csrc/spec_decode/shortlist_top1_mac.cu
    csrc/spec_decode/dfly2_graph_runner.cu
)

set(NEFON_HOST_SOURCES
    csrc/runtime/safetensors_loader.cpp
    csrc/runtime/prefix_disk_spill.cpp
    csrc/tokenizer/qwen4_tokenizer.cpp
    csrc/tokenizer/qwen4_chat_encoder.cpp
      csrc/multimodal/video_ingest.cpp
      csrc/multimodal/vision_tower.cpp
    csrc/server/http_server.cpp
    csrc/spec_decode/constrained_grammar.cpp
)

set(NEFON_CORE_SOURCES ${NEFON_GPU_SOURCES} ${NEFON_HOST_SOURCES})

if(NEFON_USE_HIP)
    set_source_files_properties(${NEFON_GPU_SOURCES} PROPERTIES LANGUAGE HIP)
else()
    set_source_files_properties(
        csrc/exl3_sm86/moe_trellis_verify.cu
        PROPERTIES COMPILE_OPTIONS "--maxrregcount=128"
    )
endif()

add_library(nefon_core STATIC ${NEFON_CORE_SOURCES})
target_compile_definitions(nefon_core PUBLIC NEFON_VERSION="${PROJECT_VERSION}")
if(NEFON_MCG)
    target_compile_definitions(nefon_core PUBLIC NEFON_MCG=1)
endif()
if(LIBCURL_FOUND)
    target_compile_definitions(nefon_core PUBLIC NEFON_HAS_CURL=1)
    target_include_directories(nefon_core PUBLIC ${LIBCURL_INCLUDE_DIRS})
    target_link_libraries(nefon_core PUBLIC ${LIBCURL_LIBRARIES})
endif()
if(NEFON_USE_HIP)
    target_include_directories(nefon_core BEFORE PUBLIC ${NEFON_HIP_COMPAT_DIR})
    target_include_directories(nefon_core PUBLIC ${NEFON_INCLUDE_DIRS})
    target_compile_definitions(nefon_core PUBLIC NEFON_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
    if(CMAKE_HIP_ARCHITECTURES MATCHES "gfx12")
        target_compile_definitions(nefon_core PUBLIC NEFON_HIP_WMMA_GFX12=1)
    elseif(CMAKE_HIP_ARCHITECTURES MATCHES "gfx11")
        target_compile_definitions(nefon_core PUBLIC NEFON_HIP_WMMA_GFX11=1)
    endif()
    if(CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1100")
        target_compile_definitions(nefon_core PUBLIC NEFON_HIP_WMMA_GFX1100=1)
    endif()
    target_compile_options(nefon_core PUBLIC
        "$<$<COMPILE_LANGUAGE:CXX>:-include;${NEFON_HIP_COMPAT_DIR}/cuda_runtime.h>"
        "$<$<COMPILE_LANGUAGE:HIP>:-include;${NEFON_HIP_COMPAT_DIR}/cuda_runtime.h>"
    )
    target_link_libraries(nefon_core PUBLIC
        hip::host
        roc::hipblas
        ${PCRE2_LIBRARIES}
        Threads::Threads
      OpenMP::OpenMP_CXX
    )
else()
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

# ---------------------------------------------------------------------------
# Tests. `ctest` in the build dir runs every test that needs no model weights.
#   NEFON_TEST_MODEL_DIR: when set, the model-backed tests are registered as well
#   (they also need the PHOTON / DFly2 adapters, see the test file headers).
#   tests/test_photon_prefix_e2e.py is a client for a running nefon-serve and is run
#   by hand: python3 tests/test_photon_prefix_e2e.py --url http://127.0.0.1:8902
# ---------------------------------------------------------------------------
include(CTest)
set(NEFON_TEST_MODEL_DIR "" CACHE PATH
    "Qwen4-35B-A3B EXL3 model directory; when set, model-backed tests are registered in ctest")
if(BUILD_TESTING)
    if(NEFON_USE_HIP)
        set_source_files_properties(
            tests/test_tier2_hot_tier.cu
            tests/test_prefix_ring_cache.cu tests/test_photon_prefix_capture.cu
            tests/test_mtp_transitions.cu
            PROPERTIES LANGUAGE HIP)
    endif()
    add_executable(test_scratch_range tests/test_scratch_range.cpp)
    target_link_libraries(test_scratch_range PRIVATE nefon_core)
    add_test(NAME scratch_range COMMAND test_scratch_range)
    add_executable(test_w5_vram_trim tests/test_w5_vram_trim.cpp)
    target_include_directories(test_w5_vram_trim PRIVATE include)
    target_compile_options(test_w5_vram_trim PRIVATE -UNDEBUG)
    add_test(NAME w5_vram_trim COMMAND test_w5_vram_trim)
    add_executable(test_w5_scratch_ownership tests/test_w5_scratch_ownership.cpp)
    target_link_libraries(test_w5_scratch_ownership PRIVATE nefon_core)
    target_compile_options(test_w5_scratch_ownership PRIVATE -UNDEBUG)
    add_test(NAME w5_scratch_ownership COMMAND test_w5_scratch_ownership)
    add_executable(test_arena_sizing tests/test_arena_sizing.cpp)
    target_include_directories(test_arena_sizing PRIVATE include)
    add_test(NAME arena_sizing COMMAND test_arena_sizing)
    add_executable(test_safetensors_pread tests/test_safetensors_pread.cpp)
    target_include_directories(test_safetensors_pread PRIVATE include)
    add_test(NAME safetensors_pread COMMAND test_safetensors_pread)
    if(NEFON_MCG AND NEFON_USE_HIP)
        set_source_files_properties(tests/test_mcg_codebook.cu PROPERTIES LANGUAGE HIP)
        add_executable(test_mcg_codebook tests/test_mcg_codebook.cu)
        target_include_directories(test_mcg_codebook PRIVATE csrc)
        target_link_libraries(test_mcg_codebook PRIVATE nefon_core)
        add_test(NAME mcg_codebook COMMAND test_mcg_codebook)
    endif()
    add_executable(test_mac_prefill_shared_aux_cpu tests/test_mac_prefill_shared_aux_cpu.cpp)
    target_include_directories(test_mac_prefill_shared_aux_cpu PRIVATE include)
    add_test(NAME mac_prefill_shared_aux_cpu COMMAND test_mac_prefill_shared_aux_cpu)
    add_executable(test_mixed_widths tests/test_mixed_widths.cpp)
    target_include_directories(test_mixed_widths PRIVATE include)
    add_test(NAME mixed_widths COMMAND test_mixed_widths)

    add_executable(test_poly_constrained_grammar tests/test_poly_constrained_grammar.cpp)
    target_link_libraries(test_poly_constrained_grammar PRIVATE nefon_core)
    add_test(NAME poly_constrained_grammar COMMAND test_poly_constrained_grammar)

    add_executable(test_constrained_server tests/test_constrained_server.cpp)
    target_link_libraries(test_constrained_server PRIVATE nefon_core)
    add_test(NAME constrained_server COMMAND test_constrained_server)
    set_tests_properties(constrained_server PROPERTIES ENVIRONMENT "NEFON_CONSTRAINED_GRAMMAR=1;NEFON_TOOL_GRAMMAR=1")

    add_executable(test_shutdown_watcher tests/test_shutdown_watcher.cpp)
    target_include_directories(test_shutdown_watcher PRIVATE include)
    target_link_libraries(test_shutdown_watcher PRIVATE Threads::Threads)
    add_test(NAME shutdown_watcher COMMAND test_shutdown_watcher)

    # Streaming UTF-8 decoder (CPU).
    add_executable(test_utf8_stream tests/test_utf8_stream.cpp)
    target_link_libraries(test_utf8_stream PRIVATE nefon_core)
    add_test(NAME utf8_stream COMMAND test_utf8_stream)

    add_executable(test_prefix_hash_chain tests/test_prefix_hash_chain.cpp)
    target_link_libraries(test_prefix_hash_chain PRIVATE nefon_core)
    add_test(NAME prefix_hash_chain COMMAND test_prefix_hash_chain)

    # Tool-call parameter decoding (CPU).
    add_executable(test_tool_call_params tests/test_tool_call_params.cpp)
    target_link_libraries(test_tool_call_params PRIVATE nefon_core)
    add_test(NAME tool_call_params COMMAND test_tool_call_params)

    # The GaaD contract and real Qwen XML parsers run without nefon_core or weights.
    add_executable(test_gaad_lite tests/test_gaad_lite.cpp
        csrc/tokenizer/qwen4_chat_encoder.cpp csrc/tokenizer/qwen4_tokenizer.cpp)
    target_include_directories(test_gaad_lite PRIVATE ${NEFON_INCLUDE_DIRS})
    target_link_libraries(test_gaad_lite PRIVATE ${PCRE2_LIBRARIES})
    add_test(NAME gaad_lite COMMAND test_gaad_lite)
    if(NEFON_USE_HIP)
        add_executable(test_verify_graph_cpu tests/test_verify_graph_cpu.cpp)
        target_include_directories(test_verify_graph_cpu PRIVATE
            ${NEFON_HIP_COMPAT_DIR} ${NEFON_INCLUDE_DIRS} ${hip_INCLUDE_DIRS})
        target_compile_definitions(test_verify_graph_cpu PRIVATE __HIP_PLATFORM_AMD__=1)
        target_compile_options(test_verify_graph_cpu PRIVATE -UNDEBUG)
        add_test(NAME verify_graph_cpu COMMAND test_verify_graph_cpu)
    endif()

    add_executable(test_prefix_disk_spill tests/test_prefix_disk_spill.cpp)
    target_link_libraries(test_prefix_disk_spill PRIVATE nefon_core)
    add_test(NAME prefix_disk_spill COMMAND test_prefix_disk_spill)

    # Video/image ingestion: source policy, sniffing, base64, token planning, placeholders (CPU).
    add_executable(test_video_ingest tests/test_video_ingest.cpp)
    target_link_libraries(test_video_ingest PRIVATE nefon_core)
    add_test(NAME video_ingest COMMAND test_video_ingest)

    # Vision tower: real weights, embed shape + finiteness (CPU ViT; needs a CUDA
    # context for the safetensors pinned staging buffer). Skips without a model.
    add_executable(test_vision_tower_weights tests/test_vision_tower_weights.cpp)
    target_link_libraries(test_vision_tower_weights PRIVATE nefon_core)
    add_test(NAME vision_tower_weights COMMAND test_vision_tower_weights)

    # Chat encoder: text-only parity + multimodal placeholder / injection contracts (CPU).
    add_executable(test_multimodal_encoder tests/test_multimodal_encoder.cpp)
    target_link_libraries(test_multimodal_encoder PRIVATE nefon_core)
    add_test(NAME multimodal_encoder COMMAND test_multimodal_encoder)

    # HTTP server helper contracts (CPU).
    add_executable(test_server_helpers tests/test_server_helpers.cpp)
    target_link_libraries(test_server_helpers PRIVATE nefon_core)
    add_test(NAME server_helpers COMMAND test_server_helpers)

    # Source guard: no popen()/system()/fork() in server code (shell injection /
    # fork() -> ENOMEM after cudaHostRegister of hugepage arenas).
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_FOUND)
        if(NEFON_USE_HIP AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
            add_test(NAME launcher_0428 COMMAND ${Python3_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_0428_config.py)
        endif()
        add_test(NAME no_fork_or_shell
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_no_fork_or_shell.py
                         ${CMAKE_CURRENT_SOURCE_DIR}/csrc ${CMAKE_CURRENT_SOURCE_DIR}/include)
    endif()

    add_executable(test_tier2_hot_tier tests/test_tier2_hot_tier.cu)
    target_link_libraries(test_tier2_hot_tier PRIVATE nefon_core)
    add_test(NAME tier2_hot_tier COMMAND test_tier2_hot_tier)
    set_tests_properties(tier2_hot_tier PROPERTIES LABELS "gpu")

    add_executable(test_prefix_ring_cache tests/test_prefix_ring_cache.cu)
    target_link_libraries(test_prefix_ring_cache PRIVATE nefon_core)
    add_test(NAME prefix_ring_cache COMMAND test_prefix_ring_cache)
    set_tests_properties(prefix_ring_cache PROPERTIES LABELS "gpu")

    # CPU-only sweep over the PHOTON prefix layout guards (front anchor, split, leaf).
    add_executable(test_photon_prefix_layout tests/test_photon_prefix_layout.cpp)
    target_include_directories(test_photon_prefix_layout PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME photon_prefix_layout COMMAND test_photon_prefix_layout)

    # CPU-only: how a client's thinking budget combines with the server default.
    add_executable(test_think_budget tests/test_think_budget.cpp)
    target_include_directories(test_think_budget PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME think_budget COMMAND test_think_budget)

    if(NEFON_USE_HIP)
        set_source_files_properties(tests/test_kvarn_kv.cu PROPERTIES LANGUAGE HIP)
    endif()
    add_executable(test_kvarn_kv tests/test_kvarn_kv.cu)
    target_link_libraries(test_kvarn_kv PRIVATE nefon_core)
    add_test(NAME kvarn_kv COMMAND test_kvarn_kv)
    set_tests_properties(kvarn_kv PROPERTIES LABELS "gpu")
    if(NEFON_USE_HIP AND CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1100")
        set_source_files_properties(tests/test_qsa_kvarn_four.cu PROPERTIES LANGUAGE HIP)
        add_executable(test_qsa_kvarn_four tests/test_qsa_kvarn_four.cu)
        target_link_libraries(test_qsa_kvarn_four PRIVATE nefon_core)
        add_test(NAME qsa_kvarn_four COMMAND test_qsa_kvarn_four)
        set_tests_properties(qsa_kvarn_four PROPERTIES LABELS gpu)
    endif()
    if(NEFON_USE_HIP AND CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1100")
        set_source_files_properties(tests/test_hip_fused_parity.cu PROPERTIES LANGUAGE HIP)
        add_executable(test_hip_fused_parity tests/test_hip_fused_parity.cu)
        target_link_libraries(test_hip_fused_parity PRIVATE nefon_core)
        add_test(NAME hip_fused_parity COMMAND test_hip_fused_parity)
        set_tests_properties(hip_fused_parity PROPERTIES LABELS gpu)
        set_source_files_properties(tests/test_hip_qsa_parity.cu PROPERTIES LANGUAGE HIP)
        add_executable(test_hip_qsa_parity tests/test_hip_qsa_parity.cu)
        target_link_libraries(test_hip_qsa_parity PRIVATE nefon_core)
        add_test(NAME hip_qsa_parity COMMAND test_hip_qsa_parity)
        set_tests_properties(hip_qsa_parity PROPERTIES LABELS gpu)
    endif()

    # A test may only use API that this checkout has. The flags are detected from the
    # headers so the same test files build before and after the change that added
    # the API; checks for a missing feature report SKIP instead of failing.
    file(READ "${CMAKE_CURRENT_SOURCE_DIR}/include/prefix_ring_cache.cuh" _nefon_prefix_ring_cuh)
    if(_nefon_prefix_ring_cuh MATCHES "capture_kv_only_boundary")
        target_compile_definitions(test_prefix_ring_cache PRIVATE NEFON_HAS_KV_ONLY_CAPTURE=1)
    endif()
    if(_nefon_prefix_ring_cuh MATCHES "LeafInfo")
        target_compile_definitions(test_prefix_ring_cache PRIVATE NEFON_HAS_LEAF_INFO=1)
    endif()

    # Model-backed MTP regression: invoke manually with MODEL_DIR [PHOTON_ADAPTER].
    add_executable(test_mtp_transitions tests/test_mtp_transitions.cu)
    target_link_libraries(test_mtp_transitions PRIVATE nefon_core)

    add_executable(test_photon_prefix_capture tests/test_photon_prefix_capture.cu)
    target_link_libraries(test_photon_prefix_capture PRIVATE nefon_core)
    file(READ "${CMAKE_CURRENT_SOURCE_DIR}/include/hyperfold_config.hpp" _nefon_hyperfold_config_hpp)
    if(_nefon_hyperfold_config_hpp MATCHES "prefix_ring_gib")
        target_compile_definitions(test_photon_prefix_capture PRIVATE NEFON_HAS_PREFIX_RING_GIB=1)
    endif()
    if(_nefon_hyperfold_config_hpp MATCHES "photon_front_exact")
        target_compile_definitions(test_photon_prefix_capture PRIVATE NEFON_HAS_PHOTON_FRONT=1)
    endif()
    if(NEFON_TEST_MODEL_DIR)
        add_test(NAME photon_prefix_capture COMMAND test_photon_prefix_capture ${NEFON_TEST_MODEL_DIR})
        set_tests_properties(photon_prefix_capture PROPERTIES LABELS "gpu;model" TIMEOUT 1800)
    endif()
endif()

option(NEFON_BUILD_TESTS "Build Nefon GPU primitive parity tests" OFF)
if(NEFON_BUILD_TESTS)
    if(NEFON_USE_HIP)
        set_source_files_properties(tests/test_hip_primitives.cu PROPERTIES LANGUAGE HIP)
    endif()
    add_executable(nefon-test-primitives tests/test_hip_primitives.cu)
    target_link_libraries(nefon-test-primitives PRIVATE nefon_core)
    add_test(NAME hip_primitives COMMAND nefon-test-primitives)
    set_tests_properties(hip_primitives PROPERTIES LABELS "gpu")
endif()
