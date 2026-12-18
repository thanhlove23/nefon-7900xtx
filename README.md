# Nefon — RX 7900 XTX (`v0.4.28`)

**Language**: **English** | [한국어](README.ko.md)

This fork of [catonooka/nefon](https://github.com/catonooka/nefon) targets AMD Radeon RX 7900 XTX (`gfx1100`, 24 GB). It supports [MACaQ-R-EXL3](https://huggingface.co/janghaneul/Qwen4-35B-A3B-MACaQ-R-EXL3) and [Mia AI (Mia-AiLab) EXL3 24GB](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB). The models use different codebooks and need separate builds.

## What's new in v0.4.28

**[All 63 settings](CONFIG.md) · [Adoption decisions and benchmarks](docs/v0.4.28.md#english) · [GitHub release](https://github.com/thanhlove23/nefon-7900xtx/releases/tag/v0.4.28)**

This fork builds on 0.4.17 with short GaaD-lite drafts from [#49](https://github.com/catonooka/nefon/pull/49) and the sampler and HIP graph changes from [#60](https://github.com/catonooka/nefon/pull/60). The model verifies up to five draft tokens of tool-call XML. The sampler scratch limit rises to 32 MiB and verification falls back to eager execution on graph allocation failure.

On a warm 17,360-token Korean prompt requesting one named tool, median end-to-end latency fell from **892 to 778 ms** for greedy decoding and **1,156 to 906 ms** at temperature 0.6, with five runs per condition. Ordinary requests matched 25/25 by token ID. The named tool and arguments matched 10/10. Sampled reasoning may diverge, and the existing second-tool omission remains.

The [decision tables](docs/v0.4.28.md#english) separate five measured exclusions from deferred and inapplicable changes. For example, NanoSpec slowed warm 17K decoding by 22.4%. STATETIER INT8 increased state slots from 44 to 160 but missed a required formatting detail.

## Highlights

- Mia MCG codebook support alongside the MACaQ mul1 build.
- KVarN K4V4 and K4V2 caches, MTP speculative decoding, and prefix cache restoration on gfx1100.
- Automatic VRAM arena sizing, OpenAI chat completions and Anthropic Messages APIs.
- Korean MTP draft candidate tuning and a larger 8 GiB prefix-ring KV slot count.

## Quickstart

Install CMake 3.24 or newer, a C++20 compiler with OpenMP, PCRE2 development headers and library, ROCm HIP and hipBLAS, and the `hf` CLI. Run one of the following from the repository root. Set `MODEL_DIR` to your preferred model location before running the block. Use a fresh shell or reset `MODEL_DIR` when switching models.

| Model | Recommended KV cache | Flag |
|---|---|---|
| Mia AI (Mia-AiLab) | INT8 or K4V4 | `--kv-cache int8` or `--kv-cache kvarn-k4v4` |
| MACaQ | K4V4 or K4V2 | `--kv-cache kvarn-k4v4` or `--kv-cache kvarn-k4v2` |

Actual context capacity depends on available VRAM.

### Mia

The Mia repository lacks `tiktoken.model`; the second download supplies the file verified against Qwen4 BF16 (SHA-256: `0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315`). The BF16 ngram requires approximately 38 GiB of host RAM when loaded; `--mmap-ngram` can reduce resident memory pressure.

```bash
MODEL_DIR="${MODEL_DIR:-./models/Qwen4-35B-A3B-EXL3-24GB}"
hf download Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB --local-dir "$MODEL_DIR"
hf download janghaneul/Qwen4-35B-A3B-MACaQ-R-EXL3 tiktoken.model --local-dir "$MODEL_DIR"
cmake -S nefon -B nefon/build-mia \
  -DNEFON_USE_HIP=ON -DNEFON_MCG=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_BUILD_TYPE=Release
cmake --build nefon/build-mia --target nefon-serve -j"$(nproc)"
export HF_HC_FP16=1 HF_HIP_DUAL_STREAM_MOE=1 NEFON_MTP_KO_MAX_BLKS=448
export NEFON_MTP_SHORTLIST="${NEFON_MTP_SHORTLIST:-auto}"
unset NEFON_KV_CACHE
./nefon/build-mia/nefon-serve \
  --model "$MODEL_DIR" --model-id qwen4-35b-a3b-exl3-24gb \
  --host 127.0.0.1 --port 8080 --max-batch 1 \
  --vram-kv-cap 262144 --max-context 262144 \
  --mtp --draft-k 3 --prefix-ring-gib 8 --prefill-chunk 2048 \
  --kv-cache kvarn-k4v4
```

### MACaQ

```bash
MODEL_DIR="${MODEL_DIR:-./models/Qwen4-35B-A3B-MACaQ-R-EXL3}"
hf download janghaneul/Qwen4-35B-A3B-MACaQ-R-EXL3 --local-dir "$MODEL_DIR"
cmake -S nefon -B nefon/build \
  -DNEFON_USE_HIP=ON -DNEFON_MCG=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_BUILD_TYPE=Release
cmake --build nefon/build --target nefon-serve -j"$(nproc)"
export HF_HC_FP16=1 HF_HIP_DUAL_STREAM_MOE=1 NEFON_MTP_KO_MAX_BLKS=448
export NEFON_MTP_SHORTLIST="${NEFON_MTP_SHORTLIST:-auto}"
unset NEFON_KV_CACHE
./nefon/build/nefon-serve \
  --model "$MODEL_DIR" --model-id qwen4-35b-a3b-macaq-r-exl3 \
  --host 127.0.0.1 --port 8080 --max-batch 1 \
  --vram-kv-cap 262144 --max-context 262144 \
  --mtp --draft-k 3 --prefix-ring-gib 8 --prefill-chunk 2048 \
  --kv-cache kvarn-k4v2
```

Each example uses an automatically sized VRAM arena, an 8 GiB host prefix ring and MTP draft 3. The 262,144-token values are upper bounds, not guaranteed capacity: available VRAM and other allocations determine the actual capacity. Reduce the prefix ring if host memory is limited. K4V4 and K4V2 are lossy; evaluate quality for your workload. `NEFON_KV_CACHE` is unset so an inherited value cannot override the selected mode.

Check `http://127.0.0.1:8080/health` and `/api/stats` after launch. The APIs are available at `/v1/chat/completions` and `/v1/messages`. See [nefon/README.md](nefon/README.md) for engine details.

### nefon-0428

After the MACaQ build above, the launcher requires Linux, Bash, Python 3, `flock` and `ss`. It targets one RX 7900 XTX and uses ROCm at `/opt/rocm` unless you set `ROCM_PATH`. Copy [config.json](config.json) in the repository root and set `model.path` to the absolute model directory.

```bash
cp -n config.json config.local.json
# Edit model.path in config.local.json.
export NEFON_CONFIG="$PWD/config.local.json"
./nefon-0428 --print-profile
./nefon-0428
```

The default port is 8080. The launcher checks for GPU users and requires at least 23,578 MiB of free VRAM for the default GaaD profile. Check the model and RAM requirements for the 262K profile below. Use `./nefon-0428 --gaad off` to disable only GaaD or `./nefon-0428 --preset safe` to disable the four existing performance options as well. Experimental combinations use port 18764.

### MACaQ 262K

To run the v0.4.28 text-only profile directly, build MACaQ as above, set `MODEL_DIR` and use this launch command with port 8080 free. It requires the original BF16 PLE, a RAM prefix ring and enough VRAM for 262,144 tokens in both caches. Startup fails if capacity falls short. Image inputs, MRoPE and disk prefix spill are unsupported in this profile.

On current `main`, the gfx1100 build defaults to `kvarn-k4v2` with native `--mtp`, automatic VRAM sizing and RAM-only prefix caching. Incompatible modes such as `--min-vram`, Tier 2 and persistent prefix storage retain INT8. Use `--mtp-kv-cache int8` to select the previous behavior. The published `v0.4.17` tag defaults to INT8, so the command below explicitly sets both caches to K4V2. Experimental `--mtp-kv-cache auto` prefers K4V4 when it fits, then K4V2. Check `mtp_kv_cache`, `mtp_kv_resident_tokens` and `effective_max_context` at `/health` after startup.

**The 262K command below enables the four existing performance options and short GaaD.** The engine leaves them off when unset. Set each variable to `1` to enable or `0` to disable, then restart the server. For example, change only `NEFON_MAC_PREFILL_SHARED_AUX=0` in the block to disable parallel shared-expert prefill. The block overrides previous shell exports. With all four enabled, one long prompt produced different outputs with and without prefix reuse. A later comparison did not reproduce the difference.

| Environment variable | Effect when enabled | Measured effect |
|---|---|---|
| ① `NEFON_MTP_QSA_SEED_ONLY` | Skip unused attention output when filling the MTP prompt cache. | Long prefill +4.1–4.3% on two prompts (131K) |
| ② `NEFON_MAC_MTP_ACCEPTED_SEED_ONLY` | Skip redundant attention work when refreshing accepted draft positions. | No consistent standalone decode gain (131K) |
| ③ `NEFON_MAC_DRAFT_TOP1_EXACT` | Select the best draft token with the original tie order when no margin is needed. | Decode +5.0% Korean, +2.0% English, +1.5% code (131K, approximate) |
| ④ `NEFON_MAC_PREFILL_SHARED_AUX` | Run shared and routed experts on separate GPU streams during eligible prefill work. | Long prefill +2.47% alone, +2.1% on top of ①②③ (262K) |

#### RX 7900 XTX measurements (four existing options, GaaD off)

For long prompts, start with ① and ④. For Korean generation, try ③ first. Use `1` for the options you choose and `0` for the others. The individual results above come from separate tests and cannot be added together. The table below shows measured combinations. Rates are in tokens/s. Lower time to first token is better.

| Metric | All off | ④ only | ①②③ | All on | All on vs off |
|---|---:|---:|---:|---:|---:|
| Long prefill | 4064.71 | 4165.20 | 4245.18 | 4332.42 | +6.59% |
| Long first token (ms) | 4052.47 | 3957.54 | 3884.24 | 3814.32 | −238.15 ms |
| Korean decode | 206.59 | 207.53 | 214.45 | 212.89 | +3.05% |
| English decode | 208.23 | 208.57 | 209.38 | 208.88 | +0.31% |
| Code decode | 266.62 | 268.53 | 269.60 | 269.47 | +1.07% |
| Long decode | 161.03 | 160.14 | 160.66 | 161.78 | +0.47% |

The pre-release 262K comparison used MACaQ-R EXL3, K4V2 for both caches, adaptive K3, 2,048-token chunks and lookup off. Each configuration ran twice on eight prompts with no prefix hits (64 requests). Capacity was 262,144 tokens. Actual inputs ranged from 141 to 20,801 tokens. Rates use total tokens divided by total time. First-token times are server medians. Output matched across configurations on seven of eight prompts. One long response changed. Small differences may reflect run-to-run variation. The separate 131K test used five prompts twice per setting.

#### Launch with all four options and short GaaD

```bash
(
  unset NEFON_KV_CACHE
  export HF_HC_FP16=1 HF_HIP_DUAL_STREAM_MOE=1 NEFON_MTP_KO_MAX_BLKS=448 NEFON_MTP_SHORTLIST=auto
  export NEFON_HIP_HC_FUSED_EPILOGUE=1 NEFON_HIP_MOE_ROUTER_WHT=1 NEFON_HIP_MOE_ROUTED_FIRST=1
  export NEFON_HIP_HC_RMS4_SINGLEPASS=1 NEFON_HIP_GDN_BYPASS_SCATTER=1 NEFON_HIP_GDN_FUSED_CONV_NORM=1 NEFON_HIP_MTP_FUSED_NORM_WHT=1
  export NEFON_QSA_FUSED_IDX_PF=1 NEFON_QSA_FUSED_INDEXER=1 NEFON_QSA_IDX_REG_F16=1 NEFON_QSA_KVARN_UINT4=1 NEFON_QSA_Q_F16_DIRECT=1
  export NEFON_W5_TRIM_LAZY=1 NEFON_W5_SHARE_MTP_ROTOR=1 NEFON_W5_RELOCATE_REPLAY=1 NEFON_W5_VRAM_CANARIES=0
  export NEFON_MTP_QSA_SEED_ONLY=1
  export NEFON_MAC_MTP_ACCEPTED_SEED_ONLY=1
  export NEFON_MAC_DRAFT_TOP1_EXACT=1
  export NEFON_MAC_PREFILL_SHARED_AUX=1
  export NEFON_GAAD_LITE=1 NEFON_GAAD_MAX_K=5 NEFON_GAAD_TRACE=0
  ./nefon/build/nefon-serve \
    --model "$MODEL_DIR" --model-id qwen4-35b-a3b-macaq-r-exl3 \
    --host 127.0.0.1 --port 8080 --max-batch 1 \
    --kv-cache kvarn-k4v2 --max-context 262144 --vram-kv-cap 262144 \
    --mtp --mtp-kv-cache kvarn-k4v2 --mtp-kv-cap 262144 \
    --draft-k 3 --prefill-chunk 2048 --prefix-ring-gib 8 --no-ngram-draft
)
```

## v0.4.5 measurements

Measured on one RX 7900 XTX with Qwen4-35B-A3B-MACaQ-R-EXL3, MTP `--draft-k 3`, a 23,329 MiB arena, Tier 2 disabled, the prefix ring disabled and KV caps on auto (0). Each row is the median of five post-warmup runs with 5,631 input tokens, 96 generated tokens and zero cached tokens.

| KV cache | Prefill (tok/s) | Decode (tok/s) | Raw GPU KV capacity (tokens) |
|---|---:|---:|---:|
| **K4V2** | **3,794** | **264.2** | 280,576 |
| K4V4 | 3,757 | 262.8 | 221,952 |
| INT8 | 3,778 | 259.9 | 118,784 |

The Quickstart caps the context at 262,144 tokens. The table shows the capacity allocated with automatic sizing. Throughput and capacity vary by workload and hardware.

All 14 CTest tests passed. We checked the server health and generated a chat response with K4V2.

<details>
<summary>Historical v0.4.0-macaq-opt results and configuration</summary>

The following measurements and launch settings describe the earlier v0.4.0 fork and are not v0.4.5 results.

## What This Fork Adds (`v0.4.0-macaq-opt`)

- **Mixed-bit `mul1` EXL3 (4/5/6/8-bit) on AMD HIP (`gfx1100`)**: compile-time bit specialization for routed MoE decode/prefill, zero-shuffle RDNA3 `fdot2` register-reuse kernels for `M=2..4` speculative verify (Routed MoE + Dense EXL3 + coalesced `uint4` Gated Residual), 8-bit multi-output fused `K_GRID=1` WMMA+WHT+svh, dense FP16 QSA indexer, and `M=1` dual-stream decode.
- **Lossless BF16 N-gram PLE & Vision Tower**: native support for standard Qwen4 BF16 PLE shards (in host RAM or via `--mmap-ngram`), F16/F32/BF16 vision tower loading, and `POSIX_FADV_DONTNEED` page-cache cleanup after load.
- **Full-Range MTP Speculative Decoding**:
  - `EXL3-blocks128` 36K shortlist (`NEFON_MTP_SHORTLIST=auto`) + Zero-sync **MTP HIP Graph** + optional Margin Gate (`NEFON_MTP_MARGIN`).
  - **256K MTP KV cache** (`--mtp-kv-cap 262144`, `288 MiB`, replacing upstream's 16K cap).
  - **Prefix Ring `mtp_kv` capture & restore**: preserves exact MTP context (`mtp_kv` + `d_prev_streams_`) across Prefix Ring cache hits so Warm turns keep full MTP decode speed.
- **Configurable Tier-2 Cold KV + Tier-2 Prefix Ring**:
  - `--tier2-kv-gib <N>` (default `4` GiB; `2` GiB adds `+186K` exact Mode-A tokens on top of `131K` VRAM KV = `~317K` total).
  - Prefix Ring captures and restores chunks seamlessly across both VRAM (`0..131K`) and Tier-2 RAM (`131K..317K`).

The historical launch instructions are available in the [v0.4.0-macaq README](https://github.com/thanhlove23/nefon-7900xtx/blob/v0.4.0-macaq/README.md).

## Verified Results (RX 7900 XTX, `Qwen4-35B-A3B-MACaQ-R-EXL3` BF16 PLE)

- **32K BF16 KLD (`32,752` tokens)**: Mean KLD **`0.000991`**, P95 **`0.000488`**, Max **`0.7985`**, Top-1 **`99.737%`**, PPL **`1.06190`** (BF16 `1.06176`, ΔPPL `+0.000138`).
- **Throughput (BF16 PLE in RAM, `RSS 51.35 GiB`, `vision=ON`, `VRAM 131K + Tier-2 2 GiB = 317K`, `T=0.0`)**:

| Workload | Input (Prefix Hit) | Prefill | Decode | MTP (`acc`, `m1`) | E2E |
|---|---:|---:|---:|---|---:|
| Short Math (`thinking=high`, 256 tok) | 66 (`hit=0`) | 85 ms | **238.5 tok/s** | `acc=2.11, m1=0` | 1.15 s |
| Short Code (LRU Cache, 256 tok) | 42 (`hit=0`) | 75 ms | **220.6 tok/s** | `acc=1.93, m1=0` | 1.23 s |
| Short Korean (256 tok) | 61 (`hit=0`) | 78 ms | **149.8 tok/s** | `acc=0.99, m1=40` | 1.78 s |
| 4.2K Cold (128 tok) | 4,221 (`hit=0`) | 1,162 ms (3.63K t/s) | **185.5 tok/s** | `acc=1.91, m1=0` | 1.85 s |
| 4.2K Warm (128 tok) | 4,221 (`hit=4,096`) | **115 ms** | **195.3 tok/s** | `acc=2.10, m1=0` | **0.77 s** |
| 35.4K Cold (128 tok) | 35,412 (`hit=0`) | 11.08 s (3.20K t/s) | **180.7 tok/s** | `acc=2.02, m1=0` | 11.78 s |
| 35.4K Warm (128 tok) | 35,412 (`hit=34,816`) | **272 ms** | **169.1 tok/s** | `acc=1.67, m1=0` | **1.03 s** |
| 67.6K Cold (128 tok) | 67,646 (`hit=0`) | 22.24 s (3.04K t/s) | **131.5 tok/s** | `acc=1.17, m1=0` | 23.21 s |
| 67.6K Warm (94 tok) | 67,646 (`hit=67,584`) | **146 ms** | **133.8 tok/s** | `acc=1.24, m1=0` | **0.85 s** |

</details>

---

# Nefon (Upstream)

*(Formerly `Dspine-senorita`)*

By **catonooka**: [X / Twitter](https://x.com/catonooka) -
[GitHub](https://github.com/catonooka) -
[Hugging Face](https://huggingface.co/catonooka)

This repository contains two separate single-GPU EXL3 serving tracks:

1. **`nefon/`** — Standalone C++20 / CUDA serving engine (`nefon-serve`, zero Python at runtime) for **Qwen4-35B-A3B EXL3 4.0bpw** on a single 24 GB+ GPU (RTX 3090 / 4090 / 5090), with native OpenAI (`/v1/chat/completions`) and Anthropic Messages (`/v1/messages`) APIs, optional **PHOTON v3** 8× prefill compression (`112 MiB`), and optional **DFly2** speculative decoding (`116 MiB`). See [nefon/README.md](nefon/README.md) to build and serve.
2. **`engine/`, `serve/`, `benches/`** — The original Python / [exllamav3](https://github.com/turboderp/exllamav3) v1.6.6 DSpine speculative decoding campaign and server for **Qwen3.8-27B EXL3 4.0bpw-h8** on a single RTX 3090 (documented below).

## Where to Get the Models

### Track 1: Nefon (`nefon/` — Qwen4-35B-A3B EXL3 4.0bpw)

| Component | Required? | Size | Hugging Face Link |
| :--- | :---: | :---: | :--- |
| **Base Model** (Qwen4-35B-A3B EXL3 4.0bpw) | **Required** | ~30 GB | [catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw](https://huggingface.co/catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw) |
| **PHOTON v3 + DFly2 Adapters** (`photon_qwen4_adapter_v3.hfp` + `dfly2_qwen4_130m.hfd`) | Optional | ~230 MiB | [catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold](https://huggingface.co/catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold) |

```bash
# 1. Download base Qwen4-35B-A3B EXL3 4.0bpw weights
hf download catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw \
  --local-dir ./models/qwen4-35b-a3b-exl3

# 2. (Optional) Download PHOTON v3 (8x prefill) + DFly2 (speculative decode) adapters
hf download catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold \
  --local-dir ./models/nefon-adapters
```

### Track 2: Legacy DSpine (`engine/`, `serve/`, `benches/` — Qwen3.8-27B)

- **EXL3 4.0bpw-h8 target quant**: [catonooka/Qwen3.8-27B-Heretic-Abliterated-EXL3-4.0bpw-h8](https://huggingface.co/catonooka/Qwen3.8-27B-Heretic-Abliterated-EXL3-4.0bpw-h8)
- **BF16 source**: [catonooka/Qwen3.8-27B-Heretic-Abliterated](https://huggingface.co/catonooka/Qwen3.8-27B-Heretic-Abliterated)

---

Creative-prose and code decode speed for **Qwen3.8-27B EXL3 4.0bpw-h8 on a single
RTX 3090**, drafted with **DSpine** (Tencent's parallel 5-layer drafter) - a full
measured campaign: dynamic verification, n-gram hybrid drafting, drafter
re-quantization (EXL3 5.0/6.0bpw, fp16 heads), sparse draft heads, and a
verify-pass CUDA-graph attempt, on top of [exllamav3](https://github.com/turboderp/exllamav3) v1.6.6.

Every number in this repo is measured on the same rig, greedy, single stream,
GPU locked at 350 W / 1770 MHz. Run-to-run spread is stated wherever it matters.

## Results (400-token generations, DSpine drafter only)

| Lane | Config | Mean t/s (×3 reps) | Best single |
|---|---|---:|---:|
| Code | static15 or dyn c0.25 | 131-138 | 143.4 |
| Creative prose (thinking on) | static15 + n-gram hybrid 8 | 55-57 | 64.7 |
| Dense floor (no drafting) | - | 42.4 | - |

**Live server, 2026-11-13 (latest: verify graphs + K8V8 cache adopted).**
Thinking on, `--window 8`, 8-bit K/V cache with a 163,840-token context pool,
verify-pass CUDA graphs. All English prompts, greedy, 2-3 reps, warm server.

| Workload | Peak t/s (bias-tuned prompt) | Typical t/s (hard prompt) |
|---|---:|---:|
| Prose | **96.4** | 60+ |
| Code | **147.3** | 110 |
| Structure (strict JSON) | **234.6** | 110 |
| Math (step-by-step) | **224.7** | 125 |

Prefill: the server ingests prompts in 8192-token chunks (2048 before), which is
+10% on the first 4k tokens (1091 -> 1205 t/s) and neutral at long context.
Boot warmup walks every dynamic draft/verify shape with one synthetic
generation, so the first real requests after a restart are warm: fresh-server
English one-shot 60.7 -> 74.1 t/s (+22%) for +2.3s of startup.

Continuous multi-turn chat gains 5-13% over the same build without graphs, code
+11%. K8V8 replaced the fp16 cache at equal VRAM: context grew 90k -> 164k tokens
and every class got faster (+11-14%) because each verify pass reads half the KV
bytes. Correctness is covered by the upstream lossless suite (5/5 with graphs on
and off, including the 8-bit-cache decode consistency case).

Reference, same rig and harness (not the project default): DFlash2-EXL3-5.0bpw
drafter reaches ~75 t/s on prose. DSpine keeps the code lane and is the project's
default lane; both drafters ship as switchable lanes in the server.

**Noise band:** ±15-20% run-to-run at identical config. Kernel nondeterminism flips
near-tie argmaxes, which diverges the greedy trajectory, which changes speculative
acceptance (committed/round swings 5.2-6.7 on code, 2.3-3.0 on prose). Any single-run
number under ~150 t/s code / ~65 t/s prose is inside the band.

**Honest ceiling (campaign close-out):** committed-tokens-per-round is the wall -
6.2 (code) / 2.7 (prose) per 42-46 ms round. 200 t/s code needs 8.5 committed or
sub-30 ms rounds; 120 t/s prose needs 5+ committed, which no drafter we tested
reaches on high-entropy creative text. Details and the remaining levers are in
[REPORT.md](REPORT.md).

## Abliterated target build (2026-11-19)

The target pack is now the **Heretic-abliterated** build (98/100 stock refusals -> 3/100,
KL 1.70, benign quality verified; see the HF cards). Same quant recipe as the stock pack
(bits 4.0, h8, mul1, hessians_reg 0.025, cal 250x2048, mtp_bits 4); conversion 42 min
on 4x3090. Two measured consequences for the drafting lane:

1. **DSpine drafter needs NO retraining.** Acceptance with the stock-pretrained drafter
   did not drop; story_think rose 19.15 -> 26.01% @ndt7, code_think hit 73.0% @ndt7
   (121.6 t/s single-card, 155.2 t/s @ndt15). The retrain gate never triggered.
2. **Control thinking via the chat template only.** The abliterated build is
   thinking-addicted: hard-banning `<think>` in a raw prompt makes it emit `<|im_end|>`
   instantly. Template kwargs are clean at all four levels: xhigh 383 think-words,
   medium 79, low 57, off 0 (zero leakage).

Full matrix and campaign log in [REPORT.md](REPORT.md), Era 2.

## Measured and rejected

Half the value of a campaign is what didn't work:

| Lever | Verdict | Why |
|---|---|---|
| Sparse draft head (32k vocab subset) | ✗ rejected | −10% on code (subset drops good draft tokens), neutral on prose |
| fp16 draft head (5.0bpw-h16) | ✗ rejected | +0.9% code ≈ noise, worse prose acceptance; head precision isn't the bottleneck |
| 6.0bpw drafter body | ✗ rejected | +0-3% code, inside noise band; not worth +0.2 GB |
| Verify-pass CUDA graph (first attempt) | fixed later, now default | capture died with `AcceleratorError`; full root-cause chain in REPORT.md; re-landed and adopted in production |
| Hybrid n-gram + dynamic verify stacked | ✗ rejected | n-gram drafts disagree with confidence truncation → wasted verify width |
| Dynamic verify on code | = wash | matches static15 once repeated (earlier single-rep 163.8 was trajectory luck) |

Accepted levers: dynamic verification (DSpine c0.25 = best confidence, U-shaped sweep),
n-gram hybrid as **static + hyb8 on prose** (+5-8%), EXL3 5.0bpw-h8 drafter quant
(equal acceptance to BF16 at 40% the size), **K8V8 KV cache** (+11-14% and 1.8x context at the same VRAM), **verify-pass CUDA graphs** (chat +5-13%, code +11%).

## Repository layout

```
hyperfold/  Standalone C++20/CUDA server (hyperfold-serve) for Qwen4-35B-A3B EXL3 4.0bpw
            (OpenAI + Anthropic Messages APIs; see nefon/README.md)
engine/     exllamav3 v1.6.6 campaign diff (one patch) + dspine.py / tree_engine.py
benches/    every harness that produced a reported number, + raw result JSONs
serve/      serve_prose.py - OpenAI-compatible server (stdlib only, no deps)
REPORT.md   the deep report: paper vs rig, camp-by-camp ladder, laws, verdicts
RESEARCH.md sourced solutions to the four measured blockers (graphs, draft tail, SPS, trees)
```

## Quick start

```bash
# deps: exllamav3 (patched with engine/0001-*.patch), torch + CUDA, a GPU with 24 GB
# production launch used on the bench rig (graphs + K8V8):
#   systemd-run --user --unit=senorita --collect -p MemoryMax=infinity \
#     -E CUDA_VISIBLE_DEVICES=0 \
#     -E DSPINE_GRAPH=1 -E DSPINE_VERIFY_GRAPH=1 \
#     -E EXL3_GRAPHS=0 -E EXL3_GRAPH_SAFE=1 -E EXL3_BC_ATTN=0 \
#     -E DSPINE_DRAFT_GRAPH=1 -E DSPINE_DRAFT_SAMPLE_GRAPH=1 \
#     bash -c 'python serve/serve_prose.py --port 8900 --window 8 \
#       --kv8 --pool 163840 > server.log 2>&1'
# drop the five -E env vars and the --kv8 --pool flags for the no-graphs fp16 build
python serve/serve_prose.py --port 8900 --window 8 --kv8 --pool 163840

curl -s localhost:8900/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages":[{"role":"user","content":"Write a story about a lighthouse."}],
  "max_tokens": 400
}'
```

Server features (all measured, live):

- Lanes: `dspine` (default, window 15, dynamic verify c0.25), `dspine-bf16`, `dflash2`, `dflash2-bf16` - per-lane context pools sized for 24 GB
- `--kv8` quantizes the target KV cache to 8-bit (faster and 1.8x the context at the same
  VRAM); `--pool N` overrides the context pool; `/v1/models` reports the live pool size
- Vision: `image_url` parts (base64 or http); the vision tower loads on first image and auto-unloads
- Thinking: `reasoning_effort` (xhigh default / medium / low), `enable_thinking`, z.ai-style `thinking: {"type": "disabled"}` - invalid values return the chat template's own 400
- Streaming SSE, per-request draft stats, clean 400/503 on oversize prompts and OOM
- `--window N` sets the drafter window at launch (bw_reps: prose w8, code w15; runtime
  per-request switching is NOT supported - the generator sizes buffers at init)
- Corrupt/truncated images return `400 {"error": "invalid image data at messages[i]"}`
  instead of killing the connection; every lane-internal error surfaces as JSON
  (Bug 8 - this was the root cause of the ECONNRESET retry storms)

Reproduce the benches: each script under `benches/` is standalone (`python benches/spinecamp1.py`),
reads its prompts from the pipeline directory, and writes its result JSON next to
the copies in `benches/results/`.

## Credits

- **[turboderp](https://github.com/turboderp) and the [exllamav3](https://github.com/turboderp/exllamav3) contributors** - the
  EXL3 quantization format (`mul1` codebook, WHT-128 Hadamard transforms) and engine that the Qwen3.8-27B campaign runs on, and whose format specification and reference kernels `hyperfold/` implements natively in CUDA.
- **Qwen Team (Alibaba Cloud)** - Qwen3.8-27B and Qwen4-35B-A3B model architectures.
- **Tencent's DSpine & [AngelSlim](https://github.com/Tencent/AngelSlim) teams** - the DSpine drafter architecture ([paper (arXiv 2609.36173)](https://arxiv.org/abs/2609.36173), [GitHub](https://github.com/Tencent/DSpine), [HF drafter](https://huggingface.co/tencent/Qwen3.8-27B-DSpine-b16)) and AngelSpec / DFly speculative decoding lineage.
- **[z-lab](https://github.com/z-lab/dflash)** - DFlash / DFlash2, used as the comparison lane and block-diffusion drafter inspiration.
- **Fujitsu / PHOTON authors** (Ichikawa et al.), **Flash Linear Attention** ([fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention)), **Leviathan et al.** ([arXiv:2211.17192](https://arxiv.org/abs/2211.17192)), **Xiao et al.** (StreamingLLM, [arXiv:2309.17453](https://arxiv.org/abs/2309.17453)), **Fu et al.** (LazyLLM, [arXiv:2407.14057](https://arxiv.org/abs/2407.14057)), and third-party libraries ([cpp-httplib](https://github.com/yhirose/cpp-httplib), [nlohmann/json](https://github.com/nlohmann/json), [BLAKE3](https://github.com/BLAKE3-team/BLAKE3), [PCRE2](https://github.com/PCRE2Project/pcre2)) — see [nefon/README.md#credits--acknowledgments](nefon/README.md#credits--acknowledgments) for full attribution.
- Target EXL3 quants published at
  [catonooka/Qwen3.8-27B-EXL3-4.0bpw-h8](https://huggingface.co/catonooka/Qwen3.8-27B-EXL3-4.0bpw-h8) and
  [catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw](https://huggingface.co/catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw).

## License

MIT - see [LICENSE](LICENSE). The engine patch in `engine/` modifies exllamav3
(also MIT, © Turboderp); drafter architectures referenced are the property of
their authors. No model weights are included in this repository.
