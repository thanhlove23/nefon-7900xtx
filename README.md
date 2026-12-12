# Nefon — AMD RX 7900 XTX (`gfx1100`) / ROCm Fork

**Language**: **English** | [한국어 (Korean)](README.ko.md)

*(Fork of [catonooka/nefon](https://github.com/catonooka/nefon), originally `Dspine-senorita`)*

Native **AMD ROCm / HIP (`gfx1100`, RDNA3)** port and kernel optimization of `nefon-serve` for running **Qwen4-35B-A3B EXL3** on a single **24 GB RX 7900 XTX** — zero Python at runtime, 219K context, 24 GiB Prefix Ring prompt cache, and MTP speculative decoding.

## RX 7900 XTX (24 GB, ROCm 10.1 / Clang 24) Highlights & Benchmarks

- **Dedicated Models (`Qwen4-35B-A3B EXL3` only)**:
  - [Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB) (`4.24 bpw` avg, `mcg` codebook: 8-bpw attn/`lm_head`/shared, 4-bpw routed MoE, 3-bpw `--mtp`)
  - [janghaneul/Qwen4-35B-A3B-MACaQ-R-EXL3](https://huggingface.co/janghaneul/Qwen4-35B-A3B-MACaQ-R-EXL3) (`4.75 bpw` avg / `4.68` target, `mul1` codebook: mixed 4/5/6/8-bpw, `head_bits: 8`, `mtp_bits: 5` — ideal with `--vram-arena-mib 22528` + Hybrid Rolling KV for **262K** context)
- **RDNA3 Native Optimizations**:
  - Direct LDS → `16×16×16` WMMA prefill GEMM (**2.28×** speedup: `960 → 2,185–2,199 tok/s` cold uncached prefill)
  - `v_dot2_f32_f16` (`fdot2`) for `M=1` decode & `M<=4` speculative verify + compile-time `M_MODE`/`M_LE_4` templates
  - 64-bit coalesced `uint2` + `__shfl_sync` 8-bpw tile loads (`lm_head` **791 GB/s = 82.4%** of 7900 XTX peak HBM)
  - Full MTP draft loop `hipGraph` capture + fused `fdot2` FC GEMV + 7900 XTX-calibrated `AdaptiveSpecController`
  - On-the-fly **Q8 PLE** quantization (`38.15 GiB → 19.67 GiB` host RAM, saving **18.5 GiB** in <5s)
  - Optional runtime **`--lm-head-lora`** support (e.g. [LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA), 17.7 MiB VRAM, coalesced FP16 kernel, `hipGraph`-safe)
  - Optional **`--photon`** (PHOTON v3 Mode A, 112 MiB) verified on ROCm (`137K` cold prefill **9,343 tok/s** in 14.7s, **4.3×** faster) with automatic **Prefix Ring** cache capture for sub-second follow-up turns
  - **PHOTON Mode B Rolling Hybrid KV (`--photon-rolling-kv`, `--rolling-kv-tail`)** — Keeps the recent tail exact (default `65536` tokens) while compacting older committed KV **8:1** into VRAM slots in 2,048-token batches (supports **262K** context on a single 24 GB GPU without `--tier2-kv`). **Note:** enabling rolling hybrid KV disables the 24 GiB Prefix Ring cache (it uses a single last-prompt RAM checkpoint instead); use the standard (non-rolling) KV cache when you need multi-session Prefix Ring caching.
  - **Mixed / MACaQ EXL3 & Tool Schema Normalization** — Supports mixed-precision EXL3 / MACaQ-R weights (`mul1`/`mcg`, `PLE_K8`), RDNA3 WMMA GDN/QSA prefill kernels, opt-in **PHOTON-DSA v2** profiles (`--prefill-profile photon-dsa|photon-dsa-fast|lossless`), and automatic normalization of Pi `edit` tool schema variants (`edits`, `old_text`/`new_text`).
  - **Multimodal Vision (Image + Video, upstream `v0.3.0` + EXL3 ViT)** — Runs the Qwen4 ViT on **CPU via OpenMP** (~0 extra GPU VRAM) with **Interleaved-MRoPE `(t, h, w)`** positions in QSA, `ffmpeg`/`ffprobe` image & 2 fps video ingest (`data:` URIs by default), OpenAI (`image_url`/`video_url`) and Anthropic (`image`/`video`) API support, and automatic CPU dequantization for both dense BF16 (`EXL3-24GB`) and **EXL3 6-bpw (`MACaQ-R-EXL3`)** vision weights. Configurable via `--no-vision`, `--vision-max-pixels`, `--vision-min-pixels`, `--vision-video-fps`, `--vision-video-side`, `--vision-max-attachments`, `--vision-allow-http`, and `--vision-allow-local-files`.
  - OpenAI-standard `usage.prompt_tokens_details.cached_tokens`, `tokenizer.json` BPE fallback, and `cap_max_tokens=131072` (`--cap-max-tokens`)

| Workload | Conditions | Result |
| :--- | :--- | ---: |
| Prefill (cold, uncached) | 42.6K prompt, `enable_thinking=false` | **2,185 – 2,199 tok/s** |
| Prefill (`--photon` Mode A, cold) | 34.8K / 137.4K uncached (needle recall 100%) | **6,562 / 9,343 tok/s** (5.3s / 14.7s) |
| Prefill (Prefix Ring hit) | 17.5K (`16,384` cached + `1,150` tail) | **661 ms TTFT** *(effective 26.5K tok/s)* |
| Decode — Code (LRU Cache) | Short ctx (`42` in / `160` out), `T=0.0`, `thinking=off`, `--mtp` | **152.2 tok/s** (`avg_acc=1.46`, `m1=0`) |
| Decode — Code (Fibonacci) | Short ctx (`40` in / `160` out), `T=0.0`, `thinking=off`, `--mtp` | **139.8 tok/s** (`avg_acc=1.32`, `m1=0`) |
| Decode — Korean summary | Short ctx (`48` in / `160` out), `T=0.0`, `thinking=off`, `--mtp` | **122.8 tok/s** (`avg_acc=0.88`, `m1=20`) |
| Decode — Long context | Live coding session (`45.6K` ctx, `1,435` out), `--mtp` | **105.3 tok/s** (`avg_acc=1.05`) |

*Test environment: AMD Radeon RX 7900 XTX (24 GB, stock), Intel Core i9-14900KF, 94 GiB RAM, ROCm 10.1 / Clang 24, `--mtp --vram-arena-mib 21504` (219,392 max context, 24 GiB Prefix Ring ON, on-the-fly Q8 PLE).*

### Quality Comparison (Official HF BF16 Reference KLD & CRUXEval-O)

**1. KLD / PPL / Top-1 vs Official HF BF16** *(identical 4×512 windows = 2,044 scored tokens, full 248K vocab, `KL(ref || cand)`, BF16 reference PPL `3.657`)*

| Model | Quant / Format | Mean KLD | P95 KLD | PPL | Top-1 Agreement |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Unsloth `UD-Q8_K_XL`** | GGUF Q8 (~36 GB+) | 0.0404 | 0.0881 | 3.667 | 95.89% |
| **`janghaneul/Qwen4-35B-A3B-MACaQ-R-EXL3`** *(new)* | EXL3 4.75 bpw (`mul1`) | **0.0457** | **0.1395** | **3.679** | **95.16%** |
| **`Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB`** *(base)* | EXL3 4.24 bpw (`mcg`) | 0.0546 | 0.1651 | 3.677 | 94.52% |
| **GSQ-RCO `IQ3_XXS`** | GGUF IQ3_XXS | 0.1320 | 0.4970 | 3.525 | 90.46% |

*(32K `bf16_ref_32k.kld` INT8 KV + Q8 PLE check on `Mia-AiLab` 4.24 bpw: Mean KLD `0.001065`, P95 `0.000482`, Top-1 `99.707%`, PPL `1.0622` vs BF16 `1.0618`.)*

**2. CRUXEval-O**
- **`janghaneul/Qwen4-35B-A3B-MACaQ-R-EXL3`** (Hybrid Rolling KV):
  - Non-thinking `T=0.0` (800 items): **63.25%** (506/800)
  - Non-thinking recommended (200 items): **66.50%** (133/200)
  - Thinking recommended (200 items): **95.00%** (190/200)
- **`Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB`** (`--mtp --lm-head-lora`, 200 items):
  - Non-thinking `T=0.0`: **60.50%** (121/200) | Non-thinking rec: **62.00%** (124/200) | Thinking rec: **95.50%** (191/200, 5.85 min)

### Quick Start (AMD RX 7900 XTX / ROCm)

```bash
cd nefon

# 1. Download model (Option A: 4.75 bpw MACaQ-R-EXL3, or Option B: 4.24 bpw EXL3-24GB)
hf download janghaneul/Qwen4-35B-A3B-MACaQ-R-EXL3 --local-dir ./models/Qwen4-35B-A3B-MACaQ-R-EXL3
hf download Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB --local-dir ./models/Qwen4-35B-A3B-EXL3-24GB

# Optional: PHOTON v3 adapter (needed for Hybrid Rolling KV & 8x prefill) + Multilingual LoRA
hf download catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold photon_qwen4_adapter_v3.hfp --local-dir ./models/nefon-adapters
hf download LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA --local-dir ./models/Qwen4-35B-A3B-Multilingual-Fix-LoRA

# 2. Build (gfx1100)
ROCM_PATH=/opt/rocm cmake -B build -DCMAKE_BUILD_TYPE=Release -DNEFON_USE_HIP=ON -DNEFON_HIP_ARCH=gfx1100
cmake --build build --target nefon-serve -j$(nproc)

# 3A. Run — Hybrid Rolling KV (262K ctx / 64K exact tail, single host checkpoint; disables 24 GiB Prefix Ring)
./build/nefon-serve \
  --model ./models/Qwen4-35B-A3B-MACaQ-R-EXL3 \
  --model-id qwen4-35b-a3b-macaq-r-exl3 \
  --mtp \
  --photon ./models/nefon-adapters/photon_qwen4_adapter_v3.hfp \
  --photon-mode-b \
  --photon-rolling-kv \
  --rolling-kv-tail 65536 \
  --vram-arena-mib 22528 \
  --max-context 262144 \
  --host 127.0.0.1 --port 8902

# 3B. Run — Standard KV (24 GiB multi-session Prefix Ring cache)
./build/nefon-serve \
  --model ./models/Qwen4-35B-A3B-EXL3-24GB \
  --model-id Qwen4-35B-A3B-EXL3-24GB \
  --mtp \
  --lm-head-lora ./models/Qwen4-35B-A3B-Multilingual-Fix-LoRA \
  --vram-arena-mib 21504 \
  --host 127.0.0.1 --port 8902
```

Full ROCm & CUDA build/CLI details are in [nefon/README.md](nefon/README.md).

### Hybrid Rolling KV Mode & New CLI Options

The **PHOTON Mode B Rolling Hybrid** path (`--photon <path.hfp> --photon-mode-b --photon-rolling-kv`) combines compressed long-range memory with a full-precision recent window on a single 24 GB GPU:

- **How it works**: Prompts older than the configured exact tail (`--rolling-kv-tail`, default `65536`) are processed by the learned PHOTON Mode B chunker (`8:1` compressed slots). Recent tokens stay exact in VRAM, and as conversation grows past the tail, older exact KV is compacted in `2,048`-token batches into `256`-slot compressed chunks.
- **Incompatible with 24 GiB Prefix Ring**: Enabling rolling hybrid KV disables the 24 GiB Prefix Ring prompt cache; instead, a single bounded host-RAM checkpoint stores the latest compressed KV + model state for exact token-prefix follow-ups (`--no-prefix-ring` disables this checkpoint too). To use the full 24 GiB multi-session Prefix Ring cache, run the standard (non-rolling) KV cache without `--photon-rolling-kv`.
- **Roll-only mode**: Passing `--photon-rolling-kv` *without* `--photon` / `--photon-mode-b` runs exact prefill and compacts older KV 8:1 using the Mode B mean-pool primitive (also incompatible with `--photon-mode-b`, `--tier2-kv`, and `--dfly2`).

| New / Hybrid Flag | Default | Description |
| :--- | :--- | :--- |
| `--photon-rolling-kv` | *(off)* | Enable GPU-only rolling KV (compacts older KV 8:1 in VRAM; requires `--photon-mode-b` when used with `--photon`) |
| `--rolling-kv-tail <tok>` | `65536` | Exact rolling KV tail length in tokens (must be `>= prefill_chunk`) |
| `--photon-threshold <tok>` | `16384` | Uncached token threshold to trigger PHOTON compression |
| `--prefill-profile <name>` | *(legacy)* | `default`, `lossless`, `photon-dsa`, or `photon-dsa-fast` (experimental Mode A DSA profiles) |
| `--lm-head-lora <dir>` | *(off)* | Optional PEFT LoRA targeting `lm_head` (`adapter_model.safetensors`) |
| `--cap-max-tokens <tok>` | `131072` | Server upper clamp for request `max_tokens` |

Example launch for **262K Hybrid Rolling KV** (`--vram-arena-mib 22528`, 64K exact tail, e.g. with [janghaneul/Qwen4-35B-A3B-MACaQ-R-EXL3](https://huggingface.co/janghaneul/Qwen4-35B-A3B-MACaQ-R-EXL3)):

```bash
hf download janghaneul/Qwen4-35B-A3B-MACaQ-R-EXL3 --local-dir ./models/Qwen4-35B-A3B-MACaQ-R-EXL3

./build/nefon-serve \
  --model ./models/Qwen4-35B-A3B-MACaQ-R-EXL3 \
  --model-id qwen4-35b-a3b-macaq-r-exl3 \
  --mtp \
  --photon ./models/nefon-adapters/photon_qwen4_adapter_v3.hfp \
  --photon-mode-b \
  --photon-rolling-kv \
  --rolling-kv-tail 65536 \
  --vram-arena-mib 22528 \
  --max-context 262144 \
  --host 127.0.0.1 --port 8902
```

---

## Upstream Nefon Overview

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
            (OpenAI + Anthropic Messages APIs; see hyperfold/README.md)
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
- **Fujitsu / PHOTON authors** (Ichikawa et al.), **Flash Linear Attention** ([fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention)), **Leviathan et al.** ([arXiv:2211.17192](https://arxiv.org/abs/2211.17192)), **Xiao et al.** (StreamingLLM, [arXiv:2309.17453](https://arxiv.org/abs/2309.17453)), **Fu et al.** (LazyLLM, [arXiv:2407.14057](https://arxiv.org/abs/2407.14057)), and third-party libraries ([cpp-httplib](https://github.com/yhirose/cpp-httplib), [nlohmann/json](https://github.com/nlohmann/json), [BLAKE3](https://github.com/BLAKE3-team/BLAKE3), [PCRE2](https://github.com/PCRE2Project/pcre2)) — see [hyperfold/README.md#credits--acknowledgments](hyperfold/README.md#credits--acknowledgments) for full attribution.
- Target EXL3 quants published at
  [catonooka/Qwen3.8-27B-EXL3-4.0bpw-h8](https://huggingface.co/catonooka/Qwen3.8-27B-EXL3-4.0bpw-h8) and
  [catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw](https://huggingface.co/catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw).

## License

MIT - see [LICENSE](LICENSE). The engine patch in `engine/` modifies exllamav3
(also MIT, © Turboderp); drafter architectures referenced are the property of
their authors. No model weights are included in this repository.
