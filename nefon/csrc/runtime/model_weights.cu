#include "model_weights.cuh"
#include "kernel_contract.cuh"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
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
    size_t numel = 1;
    for (auto d : info.shape) numel *= static_cast<size_t>(d);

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
    size_t numel = 1;
    for (auto d : info.shape) numel *= static_cast<size_t>(d);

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

Exl3Linear load_exl3_linear(const SafetensorsLoader& loader, StaticGpuArena& arena,
                            const std::string& prefix, int in_f, int out_f, cudaStream_t stream) {
    Exl3Linear w{};
    w.in_features = in_f;
    w.out_features = out_f;

    const std::string tkey = prefix + ".trellis";
    const auto& tinfo = loader.get_info(tkey);
    if (tinfo.shape.size() != 3 || tinfo.shape[0] != in_f / 16 || tinfo.shape[1] != out_f / 16) {
        throw std::runtime_error("Unexpected EXL3 trellis shape for " + tkey);
    }
    w.bits = static_cast<int>(tinfo.shape[2] / 16);
    w.is_mcg = loader.has_tensor(prefix + ".mcg");

    uint16_t* d_trellis = arena.alloc_typed<uint16_t>(tinfo.nbytes / 2, tkey.c_str());
    loader.copy_to_gpu(tkey, d_trellis, tinfo.nbytes, stream);
    w.trellis = d_trellis;

    w.suh = load_f16(loader, arena, prefix + ".suh", 0.0f, stream);
    w.svh = load_f16(loader, arena, prefix + ".svh", 0.0f, stream);
    return w;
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
        return load_f16(loader, arena, prefix + ".weight", 0.0f, stream);
    }
    const std::string tkey = prefix + ".trellis";
    const auto& tinfo = loader.get_info(tkey);
    if (tinfo.shape.size() != 3 || tinfo.shape[0] != in_f / 16 || tinfo.shape[1] != out_f / 16) {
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

    HF_CUDA_CHECK(cudaMalloc(&d_trellis, tinfo.nbytes));
    HF_CUDA_CHECK(cudaMalloc(&d_suh, static_cast<size_t>(in_f) * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_svh, static_cast<size_t>(out_f) * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_eye, static_cast<size_t>(max_chunk) * in_f * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_y,   static_cast<size_t>(max_chunk) * out_f * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_scratch, 64ULL << 20));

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

    HF_CUDA_CHECK(cudaFree(d_scratch));
    HF_CUDA_CHECK(cudaFree(d_y));
    HF_CUDA_CHECK(cudaFree(d_eye));
    HF_CUDA_CHECK(cudaFree(d_svh));
    HF_CUDA_CHECK(cudaFree(d_suh));
    HF_CUDA_CHECK(cudaFree(d_trellis));
    return d_dst;
}

GatedResidualWeights load_gated_residual(const SafetensorsLoader& loader, StaticGpuArena& arena,
                                         const std::string& prefix, bool has_inject, cudaStream_t stream) {
    GatedResidualWeights gr{};
    gr.has_inject = has_inject;
    gr.hc_norm_plus1 = load_f16(loader, arena, prefix + ".hc_norm.weight", 1.0f, stream);
    gr.down = load_f16_or_exl3(loader, arena, prefix + ".input_mix_weight_down",
                               ModelConfig::HC_FLAT_DIM, ModelConfig::HC_RANK, stream);
    gr.up   = load_f16_or_exl3(loader, arena, prefix + ".input_mix_weight_up",
                               ModelConfig::HC_RANK, ModelConfig::HC_FLAT_DIM, stream);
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

    constexpr int E = ModelConfig::NUM_EXPERTS;
    constexpr size_t H  = ModelConfig::HIDDEN_SIZE;              // 2048
    constexpr size_t I  = ModelConfig::MOE_INTERMEDIATE;         // 512

    const auto& exp0_info = loader.get_info(prefix + ".experts.0.gate_proj.trellis");
    moe.routed_bits = static_cast<int>(exp0_info.shape[2] / 16); // 4 (backbone) or 3 (MTP)
    const size_t TS = 128ULL * 32ULL * static_cast<size_t>(16 * moe.routed_bits);
    moe.routed_trellis_stride = TS;

    uint16_t* g_tr = arena.alloc_typed<uint16_t>(E * TS, "moe.gate.trellis");
    half* g_su     = arena.alloc_typed<half>(E * H, "moe.gate.suh");
    half* g_sv     = arena.alloc_typed<half>(E * I, "moe.gate.svh");

    uint16_t* u_tr = arena.alloc_typed<uint16_t>(E * TS, "moe.up.trellis");
    half* u_su     = arena.alloc_typed<half>(E * H, "moe.up.suh");
    half* u_sv     = arena.alloc_typed<half>(E * I, "moe.up.svh");

    uint16_t* d_tr = arena.alloc_typed<uint16_t>(E * TS, "moe.down.trellis");
    half* d_su     = arena.alloc_typed<half>(E * I, "moe.down.suh");
    half* d_sv     = arena.alloc_typed<half>(E * H, "moe.down.svh");

    // Batch-copy contiguous host buffer -> single GPU memcpy per tensor family (zero repacking, fast load!)
    std::vector<uint16_t> h_tr(E * TS);
    std::vector<half> h_h(E * H);
    std::vector<half> h_i(E * I);

    auto load_family = [&](const char* proj, uint16_t* d_t, half* d_s1, half* d_s2, size_t s1_dim, size_t s2_dim) {
        std::vector<half> hb1(E * s1_dim);
        std::vector<half> hb2(E * s2_dim);
        for (int e = 0; e < E; ++e) {
            std::string ep = prefix + ".experts." + std::to_string(e) + "." + proj;
            loader.copy_to_host(ep + ".trellis", h_tr.data() + static_cast<size_t>(e) * TS, TS * 2);
            loader.copy_to_host(ep + ".suh", hb1.data() + static_cast<size_t>(e) * s1_dim, s1_dim * 2);
            loader.copy_to_host(ep + ".svh", hb2.data() + static_cast<size_t>(e) * s2_dim, s2_dim * 2);
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(d_t, h_tr.data(), E * TS * 2, cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_s1, hb1.data(), E * s1_dim * 2, cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_s2, hb2.data(), E * s2_dim * 2, cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    };

    load_family("gate_proj", g_tr, g_su, g_sv, H, I);
    load_family("up_proj",   u_tr, u_su, u_sv, H, I);
    load_family("down_proj", d_tr, d_su, d_sv, I, H);

    moe.gate_trellis = g_tr; moe.gate_suh = g_su; moe.gate_svh = g_sv;
    moe.up_trellis   = u_tr; moe.up_suh   = u_su; moe.up_svh   = u_sv;
    moe.down_trellis = d_tr; moe.down_suh = d_su; moe.down_svh = d_sv;
    moe.is_mcg       = loader.has_tensor(prefix + ".experts.0.gate_proj.mcg");
}

void load_qsa_block(const SafetensorsLoader& loader, StaticGpuArena& arena,
                    const std::string& prefix, QSAWeights& qsa, cudaStream_t stream) {
    qsa.q_proj = load_exl3_linear(loader, arena, prefix + ".q_proj", ModelConfig::HIDDEN_SIZE, ModelConfig::QSA_Q_OUT_DIM, stream);
    qsa.k_proj = load_exl3_linear(loader, arena, prefix + ".k_proj", ModelConfig::HIDDEN_SIZE, ModelConfig::QSA_KV_OUT_DIM, stream);
    qsa.v_proj = load_exl3_linear(loader, arena, prefix + ".v_proj", ModelConfig::HIDDEN_SIZE, ModelConfig::QSA_KV_OUT_DIM, stream);
    qsa.o_proj = load_exl3_linear(loader, arena, prefix + ".o_proj", ModelConfig::QSA_O_IN_DIM, ModelConfig::HIDDEN_SIZE, stream);
    qsa.index_qk_proj = load_exl3_linear(loader, arena, prefix + ".indexer.index_qk_proj",
                                         ModelConfig::HIDDEN_SIZE, ModelConfig::QSA_IDX_OUT_DIM, stream);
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
                             cudaStream_t stream) {
    auto t0 = std::chrono::steady_clock::now();
    SafetensorsLoader loader;
    loader.open_directory(model_dir);

    const size_t start_off = arena.used();

    // 1. Host DRAM HugePages: embed_tokens (BF16) + 128 ngram shards (EXL3-4bpw or on-the-fly Q8 from BF16) + metadata
    is_mcg = loader.has_tensor("lm_head.mcg");
    const std::string ple_emb_pfx = "model.language_model.layers.1.ple.ple_embedding.";
    const std::string ng_pfx      = ple_emb_pfx + "ngram_embedding.";
    ple_is_bf16 = loader.has_tensor(ng_pfx + "shard_0.weight");
    const int ple_fmt = ple_is_bf16 ? 2 : 0; // On-the-fly Q8 (19.67 GiB) when source shards are BF16!
    host_dma.ensure_ngram_table(ple_fmt);

    loader.copy_to_host("model.language_model.embed_tokens.weight",
                        host_dma.embed_table_ptr(),
                        static_cast<size_t>(ModelConfig::VOCAB_SIZE) * ModelConfig::HIDDEN_SIZE * 2);

    int64_t offs[ModelConfig::PLE_NUM_HEADS]{};
    int64_t szs[ModelConfig::PLE_NUM_HEADS]{};
    int64_t mults[ModelConfig::PLE_NGRAM_SIZE]{};
    if (loader.has_tensor(ng_pfx + "head_offsets")) {
        loader.copy_to_host(ng_pfx + "head_offsets", offs, sizeof(offs));
        loader.copy_to_host(ng_pfx + "head_vocab_sizes", szs, sizeof(szs));
        loader.copy_to_host(ng_pfx + "layer_multipliers", mults, sizeof(mults));
    } else {
        loader.copy_to_host(ple_emb_pfx + "ngram_heads_offsets", offs, sizeof(offs));
        loader.copy_to_host(ple_emb_pfx + "ngram_heads_vocab_sizes", szs, sizeof(szs));
        loader.copy_to_host(ple_emb_pfx + "layer_multipliers", mults, sizeof(mults));
    }
    host_dma.set_ngram_metadata(offs, szs, mults);
    loader.load_ngram_shards_to_host(host_dma.ngram_table_ptr(), host_dma.ngram_table_bytes(), ple_fmt);

    // 2. GPU PLE weights (layers.1.ple)
    const std::string ple_pfx = "model.language_model.layers.1.ple";
    ple.ple_format    = ple_fmt;
    ple.key_proj      = load_f16_or_exl3(loader, arena, ple_pfx + ".key_proj",
                                         ModelConfig::PLE_EMBED_DIM, ModelConfig::HC_FLAT_DIM, stream);
    ple.value_proj    = load_f16_or_exl3(loader, arena, ple_pfx + ".value_proj",
                                         ModelConfig::PLE_EMBED_DIM, ModelConfig::HIDDEN_SIZE, stream);
    ple.norm_key_p1   = load_norm_f32(loader, arena, ple_pfx + ".norm_key.weight", 1.0f, stream);
    ple.norm_query_p1 = load_norm_f32(loader, arena, ple_pfx + ".norm_query.weight", 1.0f, stream);
    ple.norm_conv_p1  = load_norm_f32(loader, arena, ple_pfx + ".norm_conv.weight", 1.0f, stream);
    ple.conv1d        = load_f16(loader, arena, ple_pfx + ".conv1d.weight", 0.0f, stream);
    ple.head_bias     = (!ple_is_bf16 && loader.has_tensor(ng_pfx + "head_bias"))
                      ? load_f16(loader, arena, ng_pfx + "head_bias", 0.0f, stream)
                      : nullptr;

    // 3. 40 Backbone Layers (30x GDN + 10x QSA + 40x MoE + 80x GatedResidual)
    for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
        auto& lw = layers[l];
        lw.layer_idx = l;
        lw.is_qsa = ModelConfig::is_qsa_layer(l);
        const std::string lp = "model.language_model.layers." + std::to_string(l);

        lw.attn_hc = load_gated_residual(loader, arena, lp + ".attn_hyper_connection", true, stream);
        lw.mlp_hc  = load_gated_residual(loader, arena, lp + ".mlp_hyper_connection", true, stream);

        if (lw.is_qsa) {
            load_qsa_block(loader, arena, lp + ".self_attn", lw.qsa, stream);
        } else {
            load_gdn_block(loader, arena, lp + ".linear_attn", lw.gdn, stream);
        }
        load_moe_block(loader, arena, lp + ".mlp", lw.moe, stream);
    }

    // 4. Final combine-less hyper_connection_mixer + 6-bpw lm_head
    final_mixer = load_gated_residual(loader, arena, "model.language_model.hyper_connection_mixer", false, stream);
    lm_head = load_exl3_linear(loader, arena, "lm_head", ModelConfig::HIDDEN_SIZE, ModelConfig::VOCAB_SIZE, stream);

    // 5. Optional Milestone 2 built-in MTP shard (432.2 MiB or 355 MiB 3bpw)
    mtp.loaded = false;
    if (load_mtp && (loader.has_tensor("mtp.fc_hidden.trellis") || loader.has_tensor("mtp.fc_hidden.weight"))) {
        mtp.pre_fc_norm_hidden_p1 = load_norm_f32(loader, arena, "mtp.pre_fc_norm_hidden.weight", 1.0f, stream);
        mtp.pre_fc_norm_embed_p1  = load_norm_f32(loader, arena, "mtp.pre_fc_norm_embedding.weight", 1.0f, stream);
        if (loader.has_tensor("mtp.fc_hidden.weight")) {
            mtp.fc_hidden_f16    = load_f16(loader, arena, "mtp.fc_hidden.weight", 0.0f, stream);
            mtp.fc_embedding_f16 = load_f16(loader, arena, "mtp.fc_embedding.weight", 0.0f, stream);
        } else {
            mtp.fc_hidden    = load_exl3_linear(loader, arena, "mtp.fc_hidden", ModelConfig::HIDDEN_SIZE, ModelConfig::HIDDEN_SIZE, stream);
            mtp.fc_embedding = load_exl3_linear(loader, arena, "mtp.fc_embedding", ModelConfig::HIDDEN_SIZE, ModelConfig::HIDDEN_SIZE, stream);
        }
        mtp.layer0.layer_idx = 0;
        mtp.layer0.is_qsa = true;
        mtp.layer0.attn_hc = load_gated_residual(loader, arena, "mtp.layers.0.attn_hyper_connection", true, stream);
        mtp.layer0.mlp_hc  = load_gated_residual(loader, arena, "mtp.layers.0.mlp_hyper_connection", true, stream);
        load_qsa_block(loader, arena, "mtp.layers.0.self_attn", mtp.layer0.qsa, stream);
        load_moe_block(loader, arena, "mtp.layers.0.mlp", mtp.layer0.moe, stream);
        mtp.final_mixer = load_gated_residual(loader, arena, "mtp.hyper_connection_mixer", false, stream);
        mtp.loaded = true;
    }

    total_gpu_weight_bytes = arena.used() - start_off;
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
                 "[Weights] Loaded Qwen4-35B-A3B (mtp=%s) into static GPU arena: %.2f MiB in %.2fs\n",
                 mtp.loaded ? "ON" : "OFF",
                 double(total_gpu_weight_bytes) / (1024.0 * 1024.0), secs);
}

void Qwen4ModelWeights::load_lm_head_lora(
    const std::string& lora_path,
    StaticGpuArena& arena,
    cudaStream_t stream
) {
    namespace fs = std::filesystem;
    fs::path p(lora_path);
    fs::path dir = fs::is_directory(p) ? p : p.parent_path();
    if (fs::is_directory(dir / "peft") && !fs::exists(dir / "adapter_model.safetensors")) {
        dir = dir / "peft";
    }
    fs::path st_path = fs::is_regular_file(p) ? p : (dir / "adapter_model.safetensors");
    if (!fs::exists(st_path)) {
        throw std::runtime_error("LoRA safetensors not found at: " + st_path.string());
    }

    // Parse r and lora_alpha from adapter_config.json if present
    float lora_alpha = 0.0f;
    int cfg_r = 0;
    fs::path cfg_path = dir / "adapter_config.json";
    if (fs::exists(cfg_path)) {
        std::ifstream ifs(cfg_path);
        std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        auto extract_num = [&](const std::string& key, double& out) -> bool {
            std::string pat = "\"" + key + "\"";
            auto pos = txt.find(pat);
            if (pos == std::string::npos) return false;
            pos = txt.find(':', pos + pat.size());
            if (pos == std::string::npos) return false;
            ++pos;
            while (pos < txt.size() && (txt[pos] == ' ' || txt[pos] == '\t' || txt[pos] == '\n')) ++pos;
            char* endp = nullptr;
            out = std::strtod(txt.c_str() + pos, &endp);
            return endp != (txt.c_str() + pos);
        };
        double v = 0.0;
        if (extract_num("r", v)) cfg_r = static_cast<int>(v);
        if (extract_num("lora_alpha", v)) lora_alpha = static_cast<float>(v);
    }

    SafetensorsLoader loader;
    loader.open_directory(dir.string());

    std::string key_a, key_b;
    for (const char* cand : {"base_model.model.lm_head.lora_A.weight", "lm_head.lora_A.weight"}) {
        if (loader.has_tensor(cand)) { key_a = cand; break; }
    }
    for (const char* cand : {"base_model.model.lm_head.lora_B.weight", "lm_head.lora_B.weight"}) {
        if (loader.has_tensor(cand)) { key_b = cand; break; }
    }
    if (key_a.empty() || key_b.empty()) {
        throw std::runtime_error("LoRA safetensors missing lm_head.lora_A/B.weight in " + dir.string());
    }

    const auto& ma = loader.get_info(key_a);
    const auto& mb = loader.get_info(key_b);
    if (ma.shape.size() != 2 || mb.shape.size() != 2 ||
        ma.shape[1] != ModelConfig::HIDDEN_SIZE ||
        mb.shape[0] != ModelConfig::VOCAB_SIZE ||
        ma.shape[0] != mb.shape[1]) {
        throw std::runtime_error("Unexpected lm_head LoRA shapes in " + dir.string());
    }
    const int rank = static_cast<int>(ma.shape[0]);
    if (rank <= 0 || rank > 128) {
        throw std::runtime_error("Unsupported lm_head LoRA rank (expected 1..128): " + std::to_string(rank));
    }
    const float scale = (lora_alpha > 0.0f && (cfg_r > 0 ? cfg_r : rank) > 0)
                      ? (lora_alpha / static_cast<float>(cfg_r > 0 ? cfg_r : rank))
                      : 1.0f;

    auto decode_to_f16 = [](const uint8_t* raw, const std::string& dtype, size_t n, std::vector<uint16_t>& out) {
        out.resize(n);
        if (dtype == "BF16") {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(raw);
            for (size_t i = 0; i < n; ++i) {
                uint32_t u = static_cast<uint32_t>(src[i]) << 16;
                float f; std::memcpy(&f, &u, sizeof(f));
                half h = __float2half(f);
                std::memcpy(&out[i], &h, sizeof(uint16_t));
            }
        } else if (dtype == "F16") {
            std::memcpy(out.data(), raw, n * sizeof(uint16_t));
        } else if (dtype == "F32") {
            const float* src = reinterpret_cast<const float*>(raw);
            for (size_t i = 0; i < n; ++i) {
                half h = __float2half(src[i]);
                std::memcpy(&out[i], &h, sizeof(uint16_t));
            }
        } else {
            throw std::runtime_error("Unsupported LoRA dtype: " + dtype);
        }
    };

    const uint8_t* raw_a = reinterpret_cast<const uint8_t*>(loader.raw_ptr(key_a));
    const uint8_t* raw_b = reinterpret_cast<const uint8_t*>(loader.raw_ptr(key_b));

    std::vector<uint16_t> h_a, h_b_row, h_b_t;
    decode_to_f16(raw_a, ma.dtype, static_cast<size_t>(rank) * ModelConfig::HIDDEN_SIZE, h_a);
    decode_to_f16(raw_b, mb.dtype, static_cast<size_t>(ModelConfig::VOCAB_SIZE) * rank, h_b_row);

    // Transpose lora_B [VOCAB, rank] -> [rank, VOCAB] for 100% coalesced GPU reads
    h_b_t.resize(h_b_row.size());
    for (size_t v = 0; v < static_cast<size_t>(ModelConfig::VOCAB_SIZE); ++v) {
        for (int r = 0; r < rank; ++r) {
            h_b_t[static_cast<size_t>(r) * ModelConfig::VOCAB_SIZE + v] = h_b_row[v * rank + r];
        }
    }

    lm_head_lora.rank = rank;
    lm_head_lora.scale = scale;
    lm_head_lora.lora_a_f16   = arena.alloc_typed<half>(h_a.size(), "lm_head_lora_a");
    lm_head_lora.lora_b_t_f16 = arena.alloc_typed<half>(h_b_t.size(), "lm_head_lora_b_t");
    HF_CUDA_CHECK(cudaMemcpyAsync(lm_head_lora.lora_a_f16, h_a.data(),
                                  h_a.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(lm_head_lora.lora_b_t_f16, h_b_t.data(),
                                  h_b_t.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    lm_head_lora.loaded = true;

    const double mib = double((h_a.size() + h_b_t.size()) * sizeof(uint16_t)) / (1024.0 * 1024.0);
    std::fprintf(stderr,
                 "[LoRA] Loaded lm_head LoRA from %s (rank=%d, scale=%.3f, %.2f MiB VRAM)\n",
                 st_path.string().c_str(), rank, scale, mib);
}

} // namespace hf
