# Nefon (`nefon-serve`) — AMD ROCm / RX 7900 XTX (`gfx1100`) Fork

Standalone C++20 / CUDA & **ROCm HIP** inference server for **Qwen4-35B-A3B EXL3** on a single 24 GB+ GPU (zero Python at runtime).

This fork (`nefon-7900xtx`) adds native **AMD ROCm / RDNA3 (`gfx1100`)** support and optimizations on top of [catonooka/nefon](https://github.com/catonooka/nefon), while keeping upstream CUDA builds intact.

Exposes both **OpenAI-compatible** (`/v1/chat/completions`, including `usage.prompt_tokens_details.cached_tokens`) and native **Anthropic Messages** (`/v1/messages`, `/v1/messages/count_tokens`) HTTP/SSE APIs directly from a single binary.

## AMD ROCm / RX 7900 XTX (`gfx1100`) Highlights

- **Non-invasive HIP compatibility layer** (`include/hip_compat/`) — Wave32 64-bit warp-sync wrappers, RDNA3 `__builtin_amdgcn_sudot4` (`__dp4a`), hipBLAS FP32 compute mapping, and `-DNEFON_USE_HIP=ON` CMake support.
- **Native RDNA3 `16×16×16` WMMA Prefill GEMM** — Direct LDS → `wmma_f32_16x16x16_f16` across all prefill kernels (**2.28×** prefill speedup: `960 → 2,185–2,199 tok/s` cold uncached prefill).
- **RDNA3 `v_dot2_f32_f16` Decode + Verify `M <= 4` + Vectorized 8-bpw** — Native `fdot2` for `M=1` and `M<=4` speculative verify, compile-time `M_MODE`/`M_LE_4` template specialization, and 64-bit coalesced `uint2` + `__shfl_sync` 8-bpw tile loads (`lm_head` reaches **791 GB/s = 82.4%** of 7900 XTX HBM peak).
- **Full MTP Speculative Decoding (`--mtp`) + `hipGraph`** — Fused `fdot2` FC GEMV, zero-copy GPU embedding lookup, single-launch `hipGraph` capture for the entire MTP draft loop, and 7900 XTX-calibrated `AdaptiveSpecController`.
- **Extended EXL3 Model Support** — `mcg` (`cb=1`) codebook alongside `mul1`, 8-bpw & 3-bpw kernels, load-time EXL3→FP16 reconstruction for HC/PLE projections, and `tokenizer.json` BPE fallback.
- **On-the-fly Q8 PLE Quantization** — Quantizes the 38.15 GiB BF16 PLE n-gram table to INT8 (`19.67 GiB`, saving **18.5 GiB** host RAM in <5s at load time) so the 24 GiB Prefix Ring prompt cache runs comfortably on 64–96 GiB hosts.
- **Runtime `--lm-head-lora` & High Output Cap** — Supports PEFT `lm_head` LoRAs (e.g. [LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA)) via a transposed coalesced FP16 kernel (~17.7 MiB VRAM, `hipGraph`-safe), plus `--cap-max-tokens` (default `131072`).

### RX 7900 XTX (24 GB, ROCm 10.1 / Clang 24) Benchmarks

Model: [Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB) (`4.24 bpw` avg, `mcg` codebook: 8-bpw attn/`lm_head`/shared, 4-bpw routed MoE, 3-bpw `--mtp`; `--vram-arena-mib 21504`, 219,392 max context, 24 GiB Prefix Ring ON, Q8 PLE):

| Workload | Conditions | Result |
| :--- | :--- | ---: |
| Prefill (cold, uncached) | 42.6K prompt, `enable_thinking=false` | **2,185 – 2,199 tok/s** |
| Prefill (Prefix Ring hit) | 7.8K total (`6,144` cached + `1,693` uncached tail) | **785 ms TTFT** *(effective ~10.0K tok/s)* |
| Decode — Code (LRU Cache) | Short ctx (`42` in / `160` out), `T=0.0`, `thinking=off`, `--mtp` | **152.2 tok/s** (`avg_acc=1.46`, `m1=0`) |
| Decode — Code (Fibonacci) | Short ctx (`40` in / `160` out), `T=0.0`, `thinking=off`, `--mtp` | **139.8 tok/s** (`avg_acc=1.32`, `m1=0`) |
| Decode — Korean summary | Short ctx (`48` in / `160` out), `T=0.0`, `thinking=off`, `--mtp` | **122.8 tok/s** (`avg_acc=0.88`, `m1=20`) |
| Decode — Long context | Live coding session (`45.6K` ctx, `1,435` out), `--mtp` | **105.3 tok/s** (`avg_acc=1.05`) |

*Test environment: AMD Radeon RX 7900 XTX (24 GB, stock), Intel Core i9-14900KF, 94 GiB RAM, ROCm 10.1 / Clang 24, `--mtp --vram-arena-mib 21504` (219,392 max context, 24 GiB Prefix Ring ON, on-the-fly Q8 PLE).*

### Build & Run on AMD RX 7900 XTX (ROCm)

```bash
# 1. Download dedicated Qwen4-35B-A3B EXL3 model
#    Option A: 4.24 bpw mcg + built-in MTP
hf download Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB \
  --local-dir ./models/Qwen4-35B-A3B-EXL3-24GB
#    Option B: 4.75 bpw MACaQ-R mixed 4/5/6/8-bpw mul1 + 5-bpw MTP (great with --photon-rolling-kv)
# hf download janghaneul/Qwen4-35B-A3B-MACaQ-R-EXL3 \
#   --local-dir ./models/Qwen4-35B-A3B-MACaQ-R-EXL3

# 2. Build (gfx1100 default when NEFON_USE_HIP=ON)
ROCM_PATH=/opt/rocm cmake -B build -DCMAKE_BUILD_TYPE=Release -DNEFON_USE_HIP=ON -DNEFON_HIP_ARCH=gfx1100
cmake --build build --target nefon-serve -j$(nproc)

# 3. Run with built-in MTP speculative decoding + 24 GiB Prefix Ring
./build/nefon-serve \
  --model ./models/Qwen4-35B-A3B-EXL3-24GB \
  --model-id Qwen4-35B-A3B-EXL3-24GB \
  --mtp \
  --vram-arena-mib 21504 \
  --host 127.0.0.1 --port 8902
```

---

## Where to Get the Models

1. **Base Model Weights (Required, ~30 GB)** — Qwen4-35B-A3B EXL3 4.0bpw (`mul1` codebook):
   - Hugging Face: [catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw](https://huggingface.co/catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw)
   ```bash
   hf download catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw \
     --local-dir ./models/qwen4-35b-a3b-exl3
   ```

2. **Optional Sidecar Adapters (~230 MiB total)** — Pre-distilled for Qwen4-35B-A3B:
   - Hugging Face: [catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold](https://huggingface.co/catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold)
     - `photon_qwen4_adapter_v3.hfp` (`112.46 MiB`) — **PHOTON v3 (`HFP5`)**: 8× prefill compression (`8.7K–14K tok/s` on 1× RTX 3090)
     - `dfly2_qwen4_130m.hfd` (`116.14 MiB`) — **DFly2**: zero-KV-overhead speculative decoding draft head
   ```bash
   hf download catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold \
     --local-dir ./models/nefon-adapters
   ```
   Both adapters are **optional** and can be enabled independently (`--photon`, `--dfly2`).

## Requirements

- Linux x86_64 with NVIDIA GPU (`>= 24 GiB` VRAM, e.g. RTX 3090 `sm_86`, RTX 4090 `sm_89`, RTX 5090 `sm_120`)
- CUDA Toolkit (`>= 12.4`, tested with CUDA 13.4)
- CMake `>= 3.24` and a C++20 compiler (`g++` or `clang++`)
- `libpcre2-dev` and `pkg-config` (`sudo apt install libpcre2-dev pkg-config`)
- Host RAM: `>= 32 GiB` minimum (`>= 64 GiB` recommended if enabling `--tier2-kv` and prefix ring cache; optional 2 MB Linux HugePages improve host-to-GPU DMA throughput)

## Build

```bash
cd nefon

# RTX 3090 (sm_86 — default)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build -j$(nproc)

# RTX 5090 (sm_120)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build -j$(nproc)
```

This produces `./build/nefon-serve`.

## Quick Start

### Basic launch (single RTX 3090, 24 GB, no adapters)

```bash
CUDA_VISIBLE_DEVICES=0 ./build/nefon-serve \
  --model ./models/qwen4-35b-a3b-exl3 \
  --host 0.0.0.0 \
  --port 8902
```

### Full serving launch (with PHOTON v3 + DFly2 adapters and Tier-2 host KV)

```bash
CUDA_VISIBLE_DEVICES=0 ./build/nefon-serve \
  --model ./models/qwen4-35b-a3b-exl3 \
  --dfly2 ./models/nefon-adapters/dfly2_qwen4_130m.hfd \
  --photon ./models/nefon-adapters/photon_qwen4_adapter_v3.hfp \
  --tier2-kv \
  --host 0.0.0.0 \
  --port 8902
```

### 32 GB GPU (e.g. RTX 5090)

Pass `--vram-arena-mib 30720` to allocate the larger static VRAM arena (use `--no-prefix-ring` on hosts with tighter RAM):

```bash
CUDA_VISIBLE_DEVICES=0 ./build/nefon-serve \
  --model ./models/qwen4-35b-a3b-exl3 \
  --vram-arena-mib 30720 \
  --no-prefix-ring \
  --host 0.0.0.0 \
  --port 8902
```

## CLI Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--model`, `-m <dir>` | *(required)* | Path to the EXL3 model directory (`safetensors`, `tiktoken.model`, `tokenizer_config.json`) |
| `--host <addr>` | `127.0.0.1` | Bind address (`0.0.0.0` for LAN access) |
| `--port <port>` | `8902` | HTTP listen port |
| `--model-id <name>` | `qwen4-35b-a3b-heretic-exl3-4bpw` | Model ID reported by `/v1/models` |
| `--device <id>` | `0` | CUDA device ordinal (within `CUDA_VISIBLE_DEVICES`) |
| `--vram-arena-mib <MiB>` | `24256` | Static GPU memory arena size (`24256` for 24 GB, `30720` for 32 GB) |
| `--dfly2 <path.hfd>` | *(off)* | Optional speculative drafter checkpoint (`.hfd`) |
| `--draft-k <1..5>` | `5` | Max speculative draft length when `--dfly2` is enabled |
| `--photon <path.hfp>` | *(off)* | Optional long-context prefill adapter (`.hfp`) |
| `--photon-mode-b` | *(off)* | Enable compressed KV compaction mode when `--photon` is loaded |
| `--photon-rolling-kv` | *(off)* | Keep the configured recent KV tail exact and compact older committed KV 8:1 in VRAM; with `--photon` this requires `--photon-mode-b` |
| `--rolling-kv-tail <tokens>` | `65536` | Exact rolling KV tail; must be positive, at least the prefill chunk size, and fit the VRAM KV pool with compaction reserve |
| `--photon-threshold <tok>` | `16384` | Uncached token threshold to trigger PHOTON compression |
| `--prefill-profile <profile>` | *(legacy behavior)* | Select `default`, `lossless`, `photon-dsa`, or `photon-dsa-fast`; see below |
| `--photon-dsa` / `--no-photon-dsa` | *(profile or environment)* | Explicitly enable or disable PHOTON-DSA v2 |
| `--photon-dsa-min-tail <tok>` | `12288` under DSA profiles | Exact contiguous tail length (`>= 0`) |
| `--photon-dsa-budget <tiles>` | `108` balanced / `72` fast | Cold-prefill exact-tile budget (`>= 0`) |
| `--photon-dsa-turn-budget <tiles>` | `108` balanced / `72` fast | Warm-turn exact-tile budget (`>= 0`) |
| `--photon-dsa-max-coh <N>` | `3` balanced / `2` fast | Maximum coherent exact segments (`>= 1`) |
| `--photon-comp-bias <float>` | `2.25` balanced / `2.0` fast | QSA trust margin for compressed KV blocks; finite and non-negative |
| `--photon-dsa-debug` | *(off)* | Log PHOTON-DSA selection and warm-turn diagnostics |
| `--mtp` | *(off)* | Enable built-in checkpoint MTP layer for speculative decoding |
| `--lm-head-lora <dir>` | *(off)* | Optional PEFT LoRA targeting `lm_head` (`adapter_model.safetensors`) |
| `--cap-max-tokens <tok>` | `131072` | Server upper clamp for request `max_tokens` |
| `--tier2-kv` | *(off)* | Enable 20 GiB host-DRAM overflow KV cache beyond VRAM capacity |
| `--no-prefix-ring` | *(enabled)* | Disable the 24 GiB host-DRAM prefix cache ring |
| `--vram-kv-cap <tok>` | `0` (auto) | Optional override for the VRAM KV token cap |
| `--max-context <tok>` | `0` (auto) | Optional override for reported/enforced max context length |

Roll-only use of `--photon-rolling-kv` does not load or run the learned `.hfp` adapter. It compacts older exact KV with the Mode B dequantize/mean-pool/requantize primitive in 2,048-token batches and keeps compressed summaries in VRAM. For example, `--photon-rolling-kv --rolling-kv-tail 32768` selects a 32K tail; at committed boundaries the exact tail is approximately the configured length through 2,047 tokens more, while pre-append compaction can temporarily leave fewer exact tokens as the next chunk is written. The host Prefix Ring saves/restores exact snapshots through the greatest 2,048-token boundary at or below the configured tail (a non-aligned tail rounds down for snapshots). This path cannot be combined with `--photon-mode-b`, `--tier2-kv`, or `--dfly2`.

Learned Mode B plus rolling KV uses all three flags, for example `--photon /path/to/adapter.hfp --photon-mode-b --photon-rolling-kv`. It runs the oldest prompt through the learned Post-L2 chunker and keeps at least the configured tail exact; 256-token prefix alignment can retain up to 255 additional exact tokens. Learned prefix lengths align to 256 logical tokens so later rolling compaction preserves Mode B's physical alignment. In this combination the 24 GiB Prefix Ring is disabled; when prefix caching is enabled, one bounded host checkpoint stores the latest learned/rolling state and is reused only for an exact token-prefix match. `--no-prefix-ring` disables that checkpoint too. Mode A, PHOTON-DSA, Tier-2 KV, and DFly2 are incompatible with the learned rolling path.

With `--mtp`, the separate one-layer exact draft cache uses about 18 MiB and holds at most 16,384 tokens; once a draft would exceed that capacity, the request switches to target-only one-token decoding. Target decoding retains original logical positions and speculative rollback behavior.

`/health` reports `rolling_kv_tail_tokens` as the configured target and `kv_exact_tail_tokens` as the currently observed exact tail, alongside `photon_rolling_kv_enabled`, `kv_physical_tokens`, and `kv_compressed_prefix_slots`.

## PHOTON-DSA v2 Profiles (ROCm)

Omitting `--prefill-profile` preserves the existing behavior. `default` uses legacy PHOTON when an adapter is loaded. `lossless` always uses native exact prefill, even when the command supplies an adapter. The experimental `photon-dsa` and `photon-dsa-fast` profiles require a valid `--photon <path.hfp>` adapter in Mode A.

On the RX 7900 XTX, a three-document smoke test at roughly 74K tokens recovered 2 of 9 verbatim lines with `photon-dsa` and 1 of 9 with `photon-dsa-fast`. Legacy PHOTON recovered 0 of 9 and native exact prefill recovered 9 of 9. In a separate 33K multi-turn test, `photon-dsa` passed the tool argument checks and restored 32,768 cached tokens, then recalled 2 of 3 final passkeys versus 3 of 3 for legacy PHOTON.

| Profile | DSA | Tail | Cold / warm tile budgets | Max coherence | QSA bias |
| :--- | :---: | ---: | :---: | ---: | ---: |
| `default` | off | — | — | — | `0` |
| `lossless` | off; PHOTON bypassed | — | — | — | `0` |
| `photon-dsa` | on | `12288` | `108 / 108` | `3` | `2.25` |
| `photon-dsa-fast` | on | `12288` | `72 / 72` | `2` | `2.0` |

DSA profiles set `HF_PHOTON_DSA`, `HF_PHOTON_DSA_MIN_TAIL`, `HF_PHOTON_DSA_BUDGET`, `HF_PHOTON_DSA_TURN_BUDGET`, `HF_PHOTON_DSA_MAX_COH`, and `HF_PHOTON_COMP_BIAS` before engine initialization. The `default` and `lossless` profiles set DSA and bias to `0`. `--photon-dsa-debug` sets `HF_PHOTON_DSA_DEBUG`. Explicit individual CLI flags override a selected profile. With no profile, inherited environment values remain in effect. Any effective DSA setting requires an adapter in Mode A. `--no-photon-dsa` also clears the QSA bias to `0`; an explicit `--photon-comp-bias` overrides that value.

All profiles retain the existing 1024-token prefill scratch setting. Chunk resizing is not exposed because the PHOTON Mode A coarse window has a 1020-token work size and relies on scratch sized for the existing limit. `/health` reports `prefill_profile`, `photon_dsa_enabled`, `prefill_chunk`, `photon_comp_bias`, and `native_backend`.

Example launch and health check:

```bash
./build/nefon-serve \
  --model ./models/qwen4-35b-a3b-exl3 \
  --photon ./models/nefon-adapters/photon_qwen4_adapter_v3.hfp \
  --prefill-profile photon-dsa \
  --host 127.0.0.1 --port 8902
curl -s http://127.0.0.1:8902/health
```

## API Endpoints

- `GET /health` — Server status, VRAM arena usage, active adapters, and context capacity
- `GET /v1/models` — Available model metadata
- `POST /v1/chat/completions` — OpenAI Chat Completions API (streaming SSE and non-streaming, `reasoning_effort` / `enable_thinking`, function `tools`)
- `POST /v1/messages` — Native Anthropic Messages API (streaming SSE `thinking` / `text` / `tool_use` blocks and non-streaming JSON)
- `POST /v1/messages/count_tokens` — Exact token counter for Anthropic Messages requests

### OpenAI example

```bash
curl -s http://127.0.0.1:8902/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b-heretic-exl3-4bpw",
    "messages": [{"role": "user", "content": "Hello!"}],
    "reasoning_effort": "low",
    "max_tokens": 256
  }'
```

### Anthropic Messages / Claude Code example

```bash
curl -s http://127.0.0.1:8902/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b-heretic-exl3-4bpw",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

To point Claude Code directly at `hyperfold-serve` without a proxy, add to `~/.claude/settings.json`:

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:8902",
    "ANTHROPIC_AUTH_TOKEN": "local-hyperfold",
    "ANTHROPIC_MODEL": "qwen4-35b-a3b-heretic-exl3-4bpw"
  }
}
```

## Credits & Acknowledgments

This engine builds on and references the work of the following projects, papers, and authors:

- **[turboderp / ExLlamaV3](https://github.com/turboderp/exllamav3)** — EXL3 trellis quantization format (`mul1` codebook, WHT-128 Hadamard transforms, `suh`/`svh`), Qwen4 PLE EXL3-4bpw n-gram codec specification, and reference parity kernels.
- **Qwen Team (Alibaba Cloud)** — Qwen4-35B-A3B hybrid architecture (GatedDeltaNet, QSA block-sparse attention, GatedResidual hyper-connections, PLE n-gram embeddings, chat template and tokenizer format).
- **Fujitsu / PHOTON Authors** (Yuma Ichikawa, Naoya Takagi, Takumi Nakagawa, Yuzi Kanazawa, Akira Sakai) — *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation*, which inspired the hierarchical long-context prefill adapter path.
- **Tencent Hunyuan AI Infra ([AngelSlim](https://github.com/Tencent/AngelSlim) / AngelSpec) & [z-lab](https://github.com/z-lab/dflash) (DFlash / DFlash2)** — Speculative draft architecture lineage and distillation methodology behind the `.hfd` drafter path.
- **Flash Linear Attention ([fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention))** — Chunk-parallel WY representation and GatedDeltaNet recurrence formulation.
- **Foundational Inference Papers**:
  - Leviathan et al., *Fast Inference from Transformers via Speculative Decoding* ([arXiv:2211.17192](https://arxiv.org/abs/2211.17192)) — exact lossless rejection and residual sampling.
  - Xiao et al., *Efficient Streaming Language Models with Attention Sinks (StreamingLLM)* ([arXiv:2309.17453](https://arxiv.org/abs/2309.17453)) — front attention-sink anchoring.
  - Fu et al., *LazyLLM: Dynamic Token Pruning for Efficient Long Context LLM Inference* ([arXiv:2407.14057](https://arxiv.org/abs/2407.14057)) — on-demand decode-time KV refinement.
  - Dao et al., *FlashDecoding* — split-KV parallel attention reduction.
- **Third-Party Libraries & Standards**:
  - [cpp-httplib](https://github.com/yhirose/cpp-httplib) v0.18.3 by Yuji Hirose (MIT License, vendored in `third_party/httplib.h`)
  - [nlohmann/json](https://github.com/nlohmann/json) v3.11.3 by Niels Lohmann (MIT License, vendored in `third_party/json.hpp`)
  - [BLAKE3](https://github.com/BLAKE3-team/BLAKE3) specification (prefix cache hashing)
  - [PCRE2](https://github.com/PCRE2Project/pcre2) (`libpcre2-8`, linked dynamically for UTF-8 pre-tokenization)
- **Model Weights** — Abliterated EXL3 4.0bpw target build published at [catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw](https://huggingface.co/catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw).

## License

MIT — see root [LICENSE](../LICENSE). Vendored headers in `third_party/` retain their original MIT licenses. No model weights or adapter binaries are included in this repository.
