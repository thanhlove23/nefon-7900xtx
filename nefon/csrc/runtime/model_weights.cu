#include "exl3_width_contract.hpp"
#include "model_weights.cuh"
#include "kernel_contract.cuh"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace hf {

namespace {

inline float bf16_bits_to_float(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

// Convert FP16 or BF16 safetensor to FP32 on GPU with optional +bias (e.g., +1.0 for zero-init norms)
const float* load_norm_f32(const SafetensorsLoader& loader, StaticGpuArena& arena,
                           const std::string& key, float add_bias, cudaStream_t stream) {
    const auto& info = loader.get_info(key);
    size_t numel;
    if (!float_tensor_size(info.shape, info.dtype, info.nbytes, numel))
        throw std::runtime_error("Invalid float tensor size or dtype for " + key);

    std::vector<float> tmp(numel);
    const void* raw = loader.raw_ptr(key);
    if (info.dtype == "F16") {
        const half* p = static_cast<const half*>(raw);
        for (size_t i = 0; i < numel; ++i) tmp[i] = __half2float(p[i]) + add_bias;
    } else if (info.dtype == "BF16") {
        const uint16_t* p = static_cast<const uint16_t*>(raw);
        for (size_t i = 0; i < numel; ++i) tmp[i] = bf16_bits_to_float(p[i]) + add_bias;
    } else if (info.dtype == "F32") {
        const float* p = static_cast<const float*>(raw);
        for (size_t i = 0; i < numel; ++i) tmp[i] = p[i] + add_bias;
    } else {
        throw std::runtime_error("Unsupported norm dtype '" + info.dtype + "' for " + key);
    }

    float* d_ptr = arena.alloc_typed<float>(numel, key.c_str());
    HF_CUDA_CHECK(cudaMemcpyAsync(d_ptr, tmp.data(), numel * sizeof(float), cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    return d_ptr;
}

// Convert FP16 or BF16 safetensor to FP16 on GPU with optional +bias
const half* load_f16(const SafetensorsLoader& loader, StaticGpuArena& arena,
                     const std::string& key, float add_bias, cudaStream_t stream) {
    const auto& info = loader.get_info(key);
    size_t numel;
    if (!float_tensor_size(info.shape, info.dtype, info.nbytes, numel))
        throw std::runtime_error("Invalid float tensor size or dtype for " + key);

    half* d_ptr = arena.alloc_typed<half>(numel, key.c_str());
    if (info.dtype == "F16" && add_bias == 0.0f) {
        loader.copy_to_gpu(key, d_ptr, numel * sizeof(half), stream);
        return d_ptr;
    }

    std::vector<half> tmp(numel);
    const void* raw = loader.raw_ptr(key);
    if (info.dtype == "F16") {
        const half* p = static_cast<const half*>(raw);
        for (size_t i = 0; i < numel; ++i) tmp[i] = __float2half(__half2float(p[i]) + add_bias);
    } else if (info.dtype == "BF16") {
        const uint16_t* p = static_cast<const uint16_t*>(raw);
        for (size_t i = 0; i < numel; ++i) tmp[i] = __float2half(bf16_bits_to_float(p[i]) + add_bias);
    } else if (info.dtype == "F32") {
        const float* p = static_cast<const float*>(raw);
        for (size_t i = 0; i < numel; ++i) tmp[i] = __float2half(p[i] + add_bias);
    } else {
        throw std::runtime_error("Unsupported f16 dtype '" + info.dtype + "' for " + key);
    }

    HF_CUDA_CHECK(cudaMemcpyAsync(d_ptr, tmp.data(), numel * sizeof(half), cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    return d_ptr;
}

void require_codebook(const SafetensorsLoader& loader, const std::string& prefix) {
    const bool mcg = loader.has_tensor(prefix + ".mcg");
    const bool mul1 = loader.has_tensor(prefix + ".mul1");
#if defined(NEFON_MCG)
    if (!exl3_codebook_matches(mcg, mul1, true)) throw std::runtime_error("Expected MCG marker for " + prefix + "; use the MUL1 build for MACaQ");
#else
    if (!exl3_codebook_matches(mcg, mul1, false)) throw std::runtime_error("Expected MUL1 marker for " + prefix + "; use the MCG build for Mia");
#endif
}

Exl3Linear load_exl3_linear(const SafetensorsLoader& loader, StaticGpuArena& arena,
                            const std::string& prefix, int in_f, int out_f, cudaStream_t stream) {
    Exl3Linear w{};
    w.in_features = in_f;
    w.out_features = out_f;

    require_codebook(loader, prefix);
    w.is_mcg = loader.has_tensor(prefix + ".mcg");
    const std::string tkey = prefix + ".trellis";
    const auto& tinfo = loader.get_info(tkey);
    w.bits = exl3_trellis_bits(tinfo.shape, tinfo.nbytes, in_f, out_f);
    if (!w.bits) {
        throw std::runtime_error("Unexpected EXL3 trellis shape for " + tkey);
    }

    uint16_t* d_trellis = arena.alloc_typed<uint16_t>(tinfo.nbytes / 2, tkey.c_str());
    loader.copy_to_gpu(tkey, d_trellis, tinfo.nbytes, stream);
    w.trellis = d_trellis;

    w.suh = load_f16(loader, arena, prefix + ".suh", 0.0f, stream);
    w.svh = load_f16(loader, arena, prefix + ".svh", 0.0f, stream);
    return w;
}

// Quantize a 2D FP16/BF16/F32 safetensor to symmetric group-wise INT8 + FP32 scales on GPU (~0.02s total!).
void load_i8_grouped_gpu(const SafetensorsLoader& loader, StaticGpuArena& arena,
                         const std::string& key, int num_groups, int group_size,
                         half* d_stage_f16,
                         const int8_t*& out_i8, const float*& out_scale, cudaStream_t stream) {
    const auto& info = loader.get_info(key);
    const size_t expected = static_cast<size_t>(num_groups) * static_cast<size_t>(group_size);
    size_t numel;
    if (!float_tensor_size(info.shape, info.dtype, info.nbytes, numel) || numel != expected)
        throw std::runtime_error("Invalid float tensor size or dtype for " + key);
    if (info.dtype == "F16") {
        loader.copy_to_gpu(key, d_stage_f16, numel * sizeof(half), stream);
    } else {
        std::vector<half> tmp(numel);
        const void* raw = loader.raw_ptr(key);
        if (info.dtype == "BF16") {
            const uint16_t* p = static_cast<const uint16_t*>(raw);
            for (size_t i = 0; i < numel; ++i) tmp[i] = __float2half(bf16_bits_to_float(p[i]));
        } else if (info.dtype == "F32") {
            const float* p = static_cast<const float*>(raw);
            for (size_t i = 0; i < numel; ++i) tmp[i] = __float2half(p[i]);
        } else {
            throw std::runtime_error("Unsupported dtype '" + info.dtype + "' for INT8 grouped " + key);
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(d_stage_f16, tmp.data(), numel * sizeof(half), cudaMemcpyHostToDevice, stream));
    }

    int8_t* d_q  = arena.alloc_typed<int8_t>(numel, (key + ".i8").c_str());
    float*  d_sc = arena.alloc_typed<float>(num_groups, (key + ".i8_scale").c_str());
    launch_quantize_hc_f16_to_i8(d_stage_f16, d_q, d_sc, num_groups, group_size, stream);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    out_i8    = d_q;
    out_scale = d_sc;
}

__global__ void fill_identity_chunk_f16_kernel(half* eye, int k0, int chunk, int in_f) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(chunk) * in_f;
    if (idx >= total) return;
    int r = static_cast<int>(idx / in_f);
    int c = static_cast<int>(idx - static_cast<size_t>(r) * in_f);
    eye[idx] = (c == k0 + r) ? __float2half(1.0f) : __float2half(0.0f);
}

__global__ void transpose_chunk_to_out_in_f16_kernel(
    const half* __restrict__ y_chunk, // [chunk, out_f]
    half* __restrict__ w_out_in,      // [out_f, in_f]
    int k0, int chunk, int in_f, int out_f
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(chunk) * out_f;
    if (idx >= total) return;
    int r = static_cast<int>(idx / out_f);
    int n = static_cast<int>(idx - static_cast<size_t>(r) * out_f);
    w_out_in[static_cast<size_t>(n) * in_f + (k0 + r)] = y_chunk[idx];
}

// Load a linear weight as FP16 [out_f, in_f]; if stored as EXL3 (.trellis), reconstruct once on GPU.
const half* load_f16_or_exl3(const SafetensorsLoader& loader, StaticGpuArena& arena,
                             const std::string& prefix, int in_f, int out_f, cudaStream_t stream) {
    if (loader.has_tensor(prefix + ".weight")) {
        if (loader.get_info(prefix + ".weight").shape != std::vector<int64_t>{out_f, in_f})
            throw std::runtime_error("Unexpected native linear shape for " + prefix);
        return load_f16(loader, arena, prefix + ".weight", 0.0f, stream);
    }
    require_codebook(loader, prefix);
    const std::string tkey = prefix + ".trellis";
    const auto& tinfo = loader.get_info(tkey);
    if (!exl3_trellis_bits(tinfo.shape, tinfo.nbytes, in_f, out_f)) {
        throw std::runtime_error("Unexpected EXL3 trellis shape for " + tkey);
    }
    Exl3Linear w{};
    w.in_features  = in_f;
    w.out_features = out_f;
    w.bits         = static_cast<int>(tinfo.shape[2] / 16);
    w.is_mcg       = loader.has_tensor(prefix + ".mcg");

    uint16_t* d_trellis = nullptr;
    half *d_suh = nullptr, *d_svh = nullptr, *d_eye = nullptr, *d_y = nullptr;
    void* d_scratch = nullptr;
    constexpr int CHUNK = 256;
    const int max_chunk = std::min(CHUNK, in_f);

    struct TemporaryBuffers {
        void* ptr[6]{};
        int count = 0;
        ~TemporaryBuffers() { for (int i = 0; i < count; ++i) if (ptr[i]) (void)cudaFree(ptr[i]); }
        void release() {
            for (int i = 0; i < count; ++i) {
                void* p = ptr[i]; ptr[i] = nullptr;
                HF_CUDA_CHECK(cudaFree(p));
            }
        }
    } temporary;
    auto alloc = [&](auto** ptr, size_t bytes) {
        HF_CUDA_CHECK(cudaMalloc(ptr, bytes));
        temporary.ptr[temporary.count++] = *ptr;
    };
    alloc(&d_trellis, tinfo.nbytes);
    alloc(&d_suh, static_cast<size_t>(in_f) * sizeof(half));
    alloc(&d_svh, static_cast<size_t>(out_f) * sizeof(half));
    alloc(&d_eye, static_cast<size_t>(max_chunk) * in_f * sizeof(half));
    alloc(&d_y, static_cast<size_t>(max_chunk) * out_f * sizeof(half));
    alloc(&d_scratch, 64ULL << 20);

    loader.copy_to_gpu(tkey, d_trellis, tinfo.nbytes, stream);
    loader.copy_to_gpu(prefix + ".suh", d_suh, static_cast<size_t>(in_f) * sizeof(half), stream);
    loader.copy_to_gpu(prefix + ".svh", d_svh, static_cast<size_t>(out_f) * sizeof(half), stream);
    w.trellis = d_trellis;
    w.suh = d_suh;
    w.svh = d_svh;

    half* d_dst = arena.alloc_typed<half>(static_cast<size_t>(out_f) * in_f, (prefix + ".dequant_f16").c_str());
    for (int k0 = 0; k0 < in_f; k0 += CHUNK) {
        int ch = std::min(CHUNK, in_f - k0);
        size_t eye_n = static_cast<size_t>(ch) * in_f;
        fill_identity_chunk_f16_kernel<<<(eye_n + 255) / 256, 256, 0, stream>>>(d_eye, k0, ch, in_f);
        launch_exl3_linear_prefill(d_eye, d_scratch, w, nullptr, d_y, ch, stream);
        size_t y_n = static_cast<size_t>(ch) * out_f;
        transpose_chunk_to_out_in_f16_kernel<<<(y_n + 255) / 256, 256, 0, stream>>>(
            d_y, d_dst, k0, ch, in_f, out_f);
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));

    temporary.release();
    return d_dst;
}

GatedResidualWeights load_gated_residual(const SafetensorsLoader& loader, StaticGpuArena& arena,
                                         const std::string& prefix, bool has_inject,
                                         half* d_hc_stage_f16, cudaStream_t stream) {
    static const bool use_hc_fp16 = (std::getenv("HF_HC_FP16") != nullptr && std::atoi(std::getenv("HF_HC_FP16")) != 0);
    GatedResidualWeights gr{};
    gr.has_inject = has_inject;
    gr.hc_norm_plus1 = load_f16(loader, arena, prefix + ".hc_norm.weight", 1.0f, stream);
    if (!loader.has_tensor(prefix + ".input_mix_weight_down.trellis")) {
        if (loader.get_info(prefix + ".input_mix_weight_down.weight").shape != std::vector<int64_t>{ModelConfig::HC_RANK, ModelConfig::HC_FLAT_DIM} ||
            loader.get_info(prefix + ".input_mix_weight_up.weight").shape != std::vector<int64_t>{ModelConfig::HC_FLAT_DIM, ModelConfig::HC_RANK})
            throw std::runtime_error("Unexpected native HC linear shape for " + prefix);
    }
    if (loader.has_tensor(prefix + ".input_mix_weight_down.trellis")) {
        gr.down = load_f16_or_exl3(loader, arena, prefix + ".input_mix_weight_down", ModelConfig::HC_FLAT_DIM, ModelConfig::HC_RANK, stream);
        gr.up = load_f16_or_exl3(loader, arena, prefix + ".input_mix_weight_up", ModelConfig::HC_RANK, ModelConfig::HC_FLAT_DIM, stream);
    } else if (use_hc_fp16 || d_hc_stage_f16 == nullptr) {
        gr.down = load_f16(loader, arena, prefix + ".input_mix_weight_down.weight", 0.0f, stream);
        gr.up   = load_f16(loader, arena, prefix + ".input_mix_weight_up.weight", 0.0f, stream);
    } else {
        // down [256, 8192]: 4 scales per row (1 per 2048-element stream); up [8192, 256]: 1 scale per 256-elem row.
        load_i8_grouped_gpu(loader, arena, prefix + ".input_mix_weight_down.weight",
                            ModelConfig::HC_RANK * ModelConfig::HC_MULT, ModelConfig::HIDDEN_SIZE,
                            d_hc_stage_f16, gr.down_i8, gr.down_scale, stream);
        load_i8_grouped_gpu(loader, arena, prefix + ".input_mix_weight_up.weight",
                            ModelConfig::HC_FLAT_DIM, ModelConfig::HC_RANK,
                            d_hc_stage_f16, gr.up_i8, gr.up_scale, stream);
    }
    if (has_inject) {
        gr.inject = load_f16(loader, arena, prefix + ".block_inject_weight.weight", 0.0f, stream);
    }
    return gr;
}

void load_moe_block(const SafetensorsLoader& loader, StaticGpuArena& arena,
                    const std::string& prefix, MoEWeights& moe, cudaStream_t stream) {
    moe.router_gate = load_f16(loader, arena, prefix + ".gate.weight", 0.0f, stream);
    moe.shared_expert_gate = load_f16(loader, arena, prefix + ".shared_expert_gate.weight", 0.0f, stream);
    moe.shared_gate = load_exl3_linear(loader, arena, prefix + ".shared_expert.gate_proj",
                                       ModelConfig::HIDDEN_SIZE, ModelConfig::SHARED_INTERMEDIATE, stream);
    moe.shared_up   = load_exl3_linear(loader, arena, prefix + ".shared_expert.up_proj",
                                       ModelConfig::HIDDEN_SIZE, ModelConfig::SHARED_INTERMEDIATE, stream);
    moe.shared_down = load_exl3_linear(loader, arena, prefix + ".shared_expert.down_proj",
                                       ModelConfig::SHARED_INTERMEDIATE, ModelConfig::HIDDEN_SIZE, stream);

    // require_codebook checks every routed and shared projection against this build.
    moe.is_mcg = moe.shared_gate.is_mcg;
    constexpr int E = ModelConfig::NUM_EXPERTS;
    constexpr size_t H  = ModelConfig::HIDDEN_SIZE;              // 2048
    constexpr size_t I  = ModelConfig::MOE_INTERMEDIATE;         // 512

#if defined(NEFON_MCG)
    constexpr bool allow_three = true;
#else
    constexpr bool allow_three = false;
#endif
    auto detect_family = [&](const char* proj, size_t in_f, size_t out_f, int& bits, size_t& stride) {
        const std::string ep0 = prefix + ".experts.0." + proj + ".trellis";
        const auto& info0 = loader.get_info(ep0);
        bits = exl3_trellis_bits(info0.shape, info0.nbytes, in_f, out_f, allow_three);
        if (!bits) {
            throw std::runtime_error("Unexpected routed EXL3 trellis shape or width for " + ep0);
        }
        stride = static_cast<size_t>(info0.nbytes / sizeof(uint16_t));
    };
    detect_family("gate_proj", H, I, moe.gate_bits, moe.gate_trellis_stride);
    detect_family("up_proj",   H, I, moe.up_bits,   moe.up_trellis_stride);
    detect_family("down_proj", I, H, moe.down_bits, moe.down_trellis_stride);
    if (moe.gate_bits != moe.up_bits) {
        throw std::runtime_error("Routed gate and up EXL3 widths differ for " + prefix);
    }

    uint16_t* g_tr = arena.alloc_typed<uint16_t>(E * moe.gate_trellis_stride, "moe.gate.trellis");
    half* g_su     = arena.alloc_typed<half>(E * H, "moe.gate.suh");
    half* g_sv     = arena.alloc_typed<half>(E * I, "moe.gate.svh");

    uint16_t* u_tr = arena.alloc_typed<uint16_t>(E * moe.up_trellis_stride, "moe.up.trellis");
    half* u_su     = arena.alloc_typed<half>(E * H, "moe.up.suh");
    half* u_sv     = arena.alloc_typed<half>(E * I, "moe.up.svh");

    uint16_t* d_tr = arena.alloc_typed<uint16_t>(E * moe.down_trellis_stride, "moe.down.trellis");
    half* d_su     = arena.alloc_typed<half>(E * I, "moe.down.suh");
    half* d_sv     = arena.alloc_typed<half>(E * H, "moe.down.svh");

    auto load_family = [&](const char* proj, size_t ts, uint16_t* d_t, half* d_s1, half* d_s2, size_t s1_dim, size_t s2_dim) {
        std::vector<uint16_t> h_tr(E * ts);
        std::vector<half> hb1(E * s1_dim);
        std::vector<half> hb2(E * s2_dim);
        for (int e = 0; e < E; ++e) {
            std::string ep = prefix + ".experts." + std::to_string(e) + "." + proj;
            require_codebook(loader, ep);
            const auto& info = loader.get_info(ep + ".trellis");
            if (!exl3_trellis_bits(info.shape, info.nbytes, s1_dim, s2_dim, allow_three) ||
                info.nbytes != ts * sizeof(uint16_t)) {
                throw std::runtime_error("Inconsistent routed EXL3 trellis shape or width for " + ep);
            }
            loader.copy_to_host(ep + ".trellis", h_tr.data() + static_cast<size_t>(e) * ts, ts * 2);
            loader.copy_to_host(ep + ".suh", hb1.data() + static_cast<size_t>(e) * s1_dim, s1_dim * 2);
            loader.copy_to_host(ep + ".svh", hb2.data() + static_cast<size_t>(e) * s2_dim, s2_dim * 2);
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(d_t, h_tr.data(), E * ts * 2, cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_s1, hb1.data(), E * s1_dim * 2, cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_s2, hb2.data(), E * s2_dim * 2, cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    };

    load_family("gate_proj", moe.gate_trellis_stride, g_tr, g_su, g_sv, H, I);
    load_family("up_proj",   moe.up_trellis_stride,   u_tr, u_su, u_sv, H, I);
    load_family("down_proj", moe.down_trellis_stride, d_tr, d_su, d_sv, I, H);

    moe.gate_trellis = g_tr; moe.gate_suh = g_su; moe.gate_svh = g_sv;
    moe.up_trellis   = u_tr; moe.up_suh   = u_su; moe.up_svh   = u_sv;
    moe.down_trellis = d_tr; moe.down_suh = d_su; moe.down_svh = d_sv;
}

void load_qsa_block(const SafetensorsLoader& loader, StaticGpuArena& arena,
                    const std::string& prefix, QSAWeights& qsa, cudaStream_t stream) {
    qsa.q_proj = load_exl3_linear(loader, arena, prefix + ".q_proj", ModelConfig::HIDDEN_SIZE, ModelConfig::QSA_Q_OUT_DIM, stream);
    qsa.k_proj = load_exl3_linear(loader, arena, prefix + ".k_proj", ModelConfig::HIDDEN_SIZE, ModelConfig::QSA_KV_OUT_DIM, stream);
    qsa.v_proj = load_exl3_linear(loader, arena, prefix + ".v_proj", ModelConfig::HIDDEN_SIZE, ModelConfig::QSA_KV_OUT_DIM, stream);
    qsa.o_proj = load_exl3_linear(loader, arena, prefix + ".o_proj", ModelConfig::QSA_O_IN_DIM, ModelConfig::HIDDEN_SIZE, stream);
    const std::string idx_prefix = prefix + ".indexer.index_qk_proj";
    qsa.index_qk_proj_f16 = nullptr;
    qsa.index_qk_proj = Exl3Linear{};
    if (loader.has_tensor(idx_prefix + ".weight")) {
        qsa.index_qk_proj_f16 = load_f16(loader, arena, idx_prefix + ".weight", 0.0f, stream);
    } else {
        qsa.index_qk_proj = load_exl3_linear(loader, arena, idx_prefix,
                                             ModelConfig::HIDDEN_SIZE, ModelConfig::QSA_IDX_OUT_DIM, stream);
    }
    qsa.q_norm_p1     = load_norm_f32(loader, arena, prefix + ".q_norm.weight", 1.0f, stream);
    qsa.k_norm_p1     = load_norm_f32(loader, arena, prefix + ".k_norm.weight", 1.0f, stream);
    qsa.idx_q_norm_p1 = load_norm_f32(loader, arena, prefix + ".indexer.q_layernorm.weight", 1.0f, stream);
    qsa.idx_k_norm_p1 = load_norm_f32(loader, arena, prefix + ".indexer.k_layernorm.weight", 1.0f, stream);
}

void load_gdn_block(const SafetensorsLoader& loader, StaticGpuArena& arena,
                    const std::string& prefix, GDNWeights& gdn, cudaStream_t stream) {
    gdn.in_proj_qkv = load_exl3_linear(loader, arena, prefix + ".in_proj_qkv", ModelConfig::HIDDEN_SIZE, ModelConfig::GDN_QKV_DIM, stream);
    gdn.in_proj_z   = load_exl3_linear(loader, arena, prefix + ".in_proj_z",   ModelConfig::HIDDEN_SIZE, ModelConfig::GDN_V_DIM, stream);
    gdn.out_proj    = load_exl3_linear(loader, arena, prefix + ".out_proj",    ModelConfig::GDN_V_DIM,   ModelConfig::HIDDEN_SIZE, stream);
    gdn.in_proj_a   = load_f16(loader, arena, prefix + ".in_proj_a.weight", 0.0f, stream);
    gdn.in_proj_b   = load_f16(loader, arena, prefix + ".in_proj_b.weight", 0.0f, stream);
    gdn.a_log       = load_norm_f32(loader, arena, prefix + ".A_log", 0.0f, stream);
    gdn.dt_bias     = load_norm_f32(loader, arena, prefix + ".dt_bias", 0.0f, stream);
    gdn.conv1d      = load_f16(loader, arena, prefix + ".conv1d.weight", 0.0f, stream);
    gdn.norm        = load_norm_f32(loader, arena, prefix + ".norm.weight", 0.0f, stream); // NO +1 bias!
}

} // namespace

void Qwen4ModelWeights::load(const std::string& model_dir,
                             StaticGpuArena& arena,
                             HostHugePageDma& host_dma,
                             bool load_mtp,
                             cudaStream_t stream,
                             const std::string& ple_dir) {
    auto t0 = std::chrono::steady_clock::now();
    SafetensorsLoader loader;
    loader.open_directory(model_dir);
    require_codebook(loader, "lm_head");

    const size_t start_off = arena.used();

    // 1. Host DRAM HugePages: embed_tokens (BF16) + 128 EXL3-4bpw ngram shards + metadata
    loader.copy_to_host("model.language_model.embed_tokens.weight",
                        host_dma.embed_table_ptr(),
                        static_cast<size_t>(ModelConfig::VOCAB_SIZE) * ModelConfig::HIDDEN_SIZE * 2);

    const std::string ple_emb_pfx = "model.language_model.layers.1.ple.ple_embedding.";
    const std::string ng_pfx      = ple_emb_pfx + "ngram_embedding.";
    SafetensorsLoader ext_ple_loader;
    const SafetensorsLoader* ple_src = &loader;
    if (!ple_dir.empty()) {
        ext_ple_loader.open_directory(ple_dir);
        ple_src = &ext_ple_loader;
    }
    int64_t offs[ModelConfig::PLE_NUM_HEADS]{};
    int64_t szs[ModelConfig::PLE_NUM_HEADS]{};
    int64_t mults[ModelConfig::PLE_NGRAM_SIZE]{};
    auto copy_meta = [&](const std::string& a, const std::string& b, void* dst, size_t nbytes) {
        if (ple_src->has_tensor(a)) ple_src->copy_to_host(a, dst, nbytes);
        else if (ple_src->has_tensor(b)) ple_src->copy_to_host(b, dst, nbytes);
        else if (loader.has_tensor(a)) loader.copy_to_host(a, dst, nbytes);
        else loader.copy_to_host(b, dst, nbytes);
    };
    copy_meta(ng_pfx + "head_offsets",      ple_emb_pfx + "ngram_heads_offsets",     offs,  sizeof(offs));
    copy_meta(ng_pfx + "head_vocab_sizes",  ple_emb_pfx + "ngram_heads_vocab_sizes", szs,   sizeof(szs));
    copy_meta(ng_pfx + "layer_multipliers", ple_emb_pfx + "layer_multipliers",       mults, sizeof(mults));
    host_dma.set_ngram_metadata(offs, szs, mults);
    const bool is_bf16 = ple_src->has_tensor(ng_pfx + "shard_0.weight");
    bool is_k8 = false;
    if (!is_bf16) {
        const auto& sh0 = ple_src->get_info(ng_pfx + "shard_0.trellis");
        is_k8 = (sh0.shape.size() == 2 && sh0.shape[1] == ModelConfig::PLE_K8_ROW_WORDS);
    }
    const int ple_fmt = is_bf16 ? 1 : (is_k8 ? 3 : 0);
    ple.is_bf16 = is_bf16;
    ple.is_k8   = is_k8;
    host_dma.set_ngram_format(ple_fmt);
    if (host_dma.uses_mmap_ngram()) {
        auto locs = ple_src->get_ngram_shard_locations();
        std::vector<HostHugePageDma::NgramMmapShardDesc> descs;
        descs.reserve(locs.size());
        for (auto& l : locs) {
            descs.push_back({std::move(l.path), l.file_offset, l.nbytes});
        }
        host_dma.mount_mmap_ngram_shards(descs);
    } else {
        host_dma.ensure_ngram_table(ple_fmt);
        ple_src->load_ngram_shards_to_host(host_dma.ngram_table_ptr(), host_dma.ngram_table_bytes());
    }

    // 2. GPU PLE weights (layers.1.ple)
    const std::string ple_pfx = "model.language_model.layers.1.ple";
    ple.key_proj      = load_f16_or_exl3(loader, arena, ple_pfx + ".key_proj", ModelConfig::PLE_EMBED_DIM, ModelConfig::HC_FLAT_DIM, stream);
    ple.value_proj    = load_f16_or_exl3(loader, arena, ple_pfx + ".value_proj", ModelConfig::PLE_EMBED_DIM, ModelConfig::HIDDEN_SIZE, stream);
    ple.norm_key_p1   = load_norm_f32(loader, arena, ple_pfx + ".norm_key.weight", 1.0f, stream);
    ple.norm_query_p1 = load_norm_f32(loader, arena, ple_pfx + ".norm_query.weight", 1.0f, stream);
    ple.norm_conv_p1  = load_norm_f32(loader, arena, ple_pfx + ".norm_conv.weight", 1.0f, stream);
    ple.conv1d        = load_f16(loader, arena, ple_pfx + ".conv1d.weight", 0.0f, stream);
    ple.head_bias     = is_bf16 ? nullptr : load_f16(*ple_src, arena, ng_pfx + "head_bias", 0.0f, stream);

    // Temporary 4 MiB GPU staging buffer for fast GPU INT8 HC quantization (freed right after loading).
    half* d_hc_stage = nullptr;
    const bool use_hc_fp16 = (std::getenv("HF_HC_FP16") != nullptr && std::atoi(std::getenv("HF_HC_FP16")) != 0);
    if (!use_hc_fp16) {
        HF_CUDA_CHECK(cudaMalloc(&d_hc_stage, size_t(ModelConfig::HC_RANK) * ModelConfig::HC_FLAT_DIM * sizeof(half)));
    }

    // 3. 40 Backbone Layers (30x GDN + 10x QSA + 40x MoE + 80x GatedResidual)
    for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
        auto& lw = layers[l];
        lw.layer_idx = l;
        lw.is_qsa = ModelConfig::is_qsa_layer(l);
        const std::string lp = "model.language_model.layers." + std::to_string(l);

        lw.attn_hc = load_gated_residual(loader, arena, lp + ".attn_hyper_connection", true, d_hc_stage, stream);
        lw.mlp_hc  = load_gated_residual(loader, arena, lp + ".mlp_hyper_connection", true, d_hc_stage, stream);

        if (lw.is_qsa) {
            load_qsa_block(loader, arena, lp + ".self_attn", lw.qsa, stream);
        } else {
            load_gdn_block(loader, arena, lp + ".linear_attn", lw.gdn, stream);
        }
        load_moe_block(loader, arena, lp + ".mlp", lw.moe, stream);
    }

    // 4. Final combine-less hyper_connection_mixer + 6-bpw lm_head
    final_mixer = load_gated_residual(loader, arena, "model.language_model.hyper_connection_mixer", false, d_hc_stage, stream);
    lm_head = load_exl3_linear(loader, arena, "lm_head", ModelConfig::HIDDEN_SIZE, ModelConfig::VOCAB_SIZE, stream);

    // 5. Optional Milestone 2 built-in MTP shard (432.2 MiB)
    mtp.loaded = false;
    if (load_mtp && !loader.has_tensor("mtp.fc_hidden.trellis") && !loader.has_tensor("mtp.fc_hidden.weight"))
        throw std::runtime_error("MTP requested but model has no MTP input weights");
    if (load_mtp) {
        mtp.pre_fc_norm_hidden_p1 = load_norm_f32(loader, arena, "mtp.pre_fc_norm_hidden.weight", 1.0f, stream);
        mtp.pre_fc_norm_embed_p1  = load_norm_f32(loader, arena, "mtp.pre_fc_norm_embedding.weight", 1.0f, stream);
        if (loader.has_tensor("mtp.fc_hidden.weight")) {
            const std::vector<int64_t> shape{ModelConfig::HIDDEN_SIZE, ModelConfig::HIDDEN_SIZE};
            if (!loader.has_tensor("mtp.fc_embedding.weight") ||
                loader.get_info("mtp.fc_hidden.weight").shape != shape ||
                loader.get_info("mtp.fc_embedding.weight").shape != shape)
                throw std::runtime_error("MTP native input projections must both have shape [2048, 2048]");
            mtp.fc_hidden_f16 = load_f16(loader, arena, "mtp.fc_hidden.weight", 0.0f, stream);
            mtp.fc_embedding_f16 = load_f16(loader, arena, "mtp.fc_embedding.weight", 0.0f, stream);
        } else {
            mtp.fc_hidden = load_exl3_linear(loader, arena, "mtp.fc_hidden", ModelConfig::HIDDEN_SIZE, ModelConfig::HIDDEN_SIZE, stream);
            mtp.fc_embedding = load_exl3_linear(loader, arena, "mtp.fc_embedding", ModelConfig::HIDDEN_SIZE, ModelConfig::HIDDEN_SIZE, stream);
        }
        mtp.layer0.layer_idx = 0;
        mtp.layer0.is_qsa = true;
        mtp.layer0.attn_hc = load_gated_residual(loader, arena, "mtp.layers.0.attn_hyper_connection", true, d_hc_stage, stream);
        mtp.layer0.mlp_hc  = load_gated_residual(loader, arena, "mtp.layers.0.mlp_hyper_connection", true, d_hc_stage, stream);
        load_qsa_block(loader, arena, "mtp.layers.0.self_attn", mtp.layer0.qsa, stream);
        load_moe_block(loader, arena, "mtp.layers.0.mlp", mtp.layer0.moe, stream);
        mtp.final_mixer = load_gated_residual(loader, arena, "mtp.hyper_connection_mixer", false, d_hc_stage, stream);
        mtp.loaded = true;
    }
    if (d_hc_stage != nullptr) {
        (void)cudaFree(d_hc_stage);
    }

    total_gpu_weight_bytes = arena.used() - start_off;
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
                 "[Weights] Loaded Qwen4-35B-A3B (mtp=%s) into static GPU arena: %.2f MiB in %.2fs\n",
                 mtp.loaded ? "ON" : "OFF",
                 double(total_gpu_weight_bytes) / (1024.0 * 1024.0), secs);
}

} // namespace hf
