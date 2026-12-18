# Nefon 0428 configuration guide

**v0.4.28** · RX 7900 XTX · [한국어](CONFIG.ko.md) · [Runtime config.json](config.json)

Run Mia with `./nefon-0428-mia` and MACaQ with `./nefon-0428`. Both launchers use the same `config.json`.

This is an annotated copy of the `config.json` beside the launcher. **Keep `#` comments out of the runtime file.** Use the numbers `1` and `0` for on and off. For sizes, budgets and mode selectors, follow the notes beside each value.

1. Edit the values in the runtime file. Keep every key and avoid duplicate keys within a group.
2. Use the selected launcher with `--print-profile` to check the port, caches, masks and arguments. It does not use the GPU or start the server.
3. If the server is running, stop it and restart with the selected launcher. Command-line overrides apply to that launch only.

## Select a model

| Launcher | Model directory | Default caches and context | Default address |
|---|---|---|---|
| `./nefon-0428-mia` | `mia.path` | K4V2 / K4V2, 262,144 tokens | `127.0.0.1:8080` |
| `./nefon-0428` | `model.path` | K4V2 / K4V2, 262,144 tokens | `127.0.0.1:8080` |

Only the model path, API model ID and codebook build differ. Keep only `path` and `id` in `mia`. Both launchers share `kv_cache`, all performance settings and the same command-line options. The launcher warns and ignores legacy `main_type`, `mtp_type` and `capacity_tokens` keys under `mia`. Rebuild the binary for each model you use after updating.

Use `NEFON_CONFIG` to select another config file. Run one server at a time on the shared GPU. The shared default trim profile is text-only and needs at least 23,578 MiB of free VRAM with GaaD enabled. Loading the BF16 n-gram table into RAM requires about 38 GiB in addition to other allocations.

## Complete config.json

```text
{
  "preset": "performance",          # performance uses the switches below. safe turns off Seed, Refresh, Top-1, shared-expert AUX and GaaD.
  "model": {                        # Select the weights to load and the name clients see.
    "path": "/path/to/models/Qwen4-35B-A3B-MACaQ-R-EXL3",  # Absolute path to the model directory containing config.json, tiktoken.model and compatible weights.
    "id": "qwen4-35b-a3b-macaq-r-exl3"  # Model name for API requests. Renaming it leaves the loaded weights unchanged.
  },
  "mia": {                          # Model path and API name for Mia.
    "path": "/path/to/models/Qwen4-35B-A3B-EXL3-24GB",  # Absolute directory containing the Mia weights and tiktoken.model.
    "id": "qwen4-35b-a3b-exl3-24gb"   # Name the Mia server presents to API clients.
  },
  "server": {                       # Set the listening address, concurrency and per-request output and reasoning limits.
    "host": "127.0.0.1",            # This launcher accepts only 127.0.0.1. Only local clients can connect directly.
    "port": 8080,                   # Shared port for both models, from 1 to 65535. --port overrides it for one launch.
    "device": 0,                    # GPU index. This launcher accepts only device 0 for the local RX 7900 XTX.
    "max_batch": 1,                 # Concurrent request slots, from 1 to 8. Linked MTP requires exactly 1.
    "default_max_tokens": 4096,     # Output limit when the request omits one. Reasoning, the answer and tool calls all count.
    "cap_max_tokens": 32768,        # Ceiling for client requests. Must be at least default_max_tokens.
    "think_budget": -1,             # Reasoning budget in tokens. −1 removes the server budget, 0 uses half the output limit, and a positive value sets a ceiling.
    "think_budget_from_effort": 0   # 1 derives a budget from OpenAI reasoning_effort. The total output limit stays the same.
  },
  "kv_cache": {                     # Attention keys and values in GPU memory. The main model and MTP share a token capacity but can use different formats.
    "main_type": "kvarn-k4v2",      # Main cache format. Choose int8, kvarn-k4v2 or kvarn-k4v4. K4V2 uses 4-bit keys and 2-bit values.
    "mtp_type": "kvarn-k4v2",       # MTP accepts the same formats plus auto. Auto tries K4V4 first, then K4V2 if space is tight.
    "capacity_tokens": 262144,      # Resident tokens per cache, minimum 256. The same count applies to each cache.
    "max_context": 262144,          # Combined input and output limit, minimum 256. The launcher uses the smaller of this and capacity_tokens.
    "upstream_wmma": 0              # 1 skips a local query-rotation optimization in eligible KVarN prefills. It may have no effect with q_f16_direct on.
  },
  "prefix_cache": {                 # System RAM cache for repeated prompt prefixes. Its contents disappear when the server exits.
    "enabled": 1,                   # 1 allows reuse of cached KV and recurrent state. 0 disables the cache and VRAM trim.
    "ram_gib": 8,                   # Total system RAM reserved for this cache in GiB, minimum 1. The current trim mode requires 8.
    "kv_percent": 67,               # KV share from 50 to 92%. 67 means exactly two thirds. Raising it leaves fewer slots for GDN state checkpoints.
    "async_dma": 1,                 # 1 moves state restoration to a separate transfer stream so copies can overlap GPU work.
    "vram_skip": 0,                 # 1 skips copying verified resident main KV. MTP data and recurrent state still need restoration.
    "tail_cache": 0                 # 1 caches a partial final 2,048-token block. Requires prefix caching on, MTP off and KVarN on the main model.
  },
  "vram": {                         # Control GPU memory allocation and buffer reuse. The trim switches depend on the compatibility rules below.
    "arena_mib": 0,                 # GPU memory pool size. 0 selects automatic sizing, positive values specify MiB. KVarN and auto MTP require 0.
    "trim_lazy": 1,                 # 1 omits bookkeeping buffers for lazy blocks that the current exact prefix path does not use.
    "share_mtp_rotor": 1,           # 1 lets the main model and MTP share temporary KVarN rotation storage when both caches use KVarN. INT8 disables sharing.
    "relocate_replay": 1,           # 1 places the state replay buffer inside existing scratch memory. A KVarN main cache requires qsa.q_f16_direct.
    "canaries": 0                   # 1 checks guard regions for memory corruption. Requires active trim. Use 0 for timing because checks synchronize the GPU.
  },
  "mtp": {                          # Multi-token prediction (MTP) drafts several tokens for the main model to verify.
    "enabled": 1,                   # 1 enables MTP. 0 omits MTP cache arguments and turns off Seed, Refresh, Top-1 and VRAM trim.
    "draft_k": 3,                   # Maximum tokens per draft, from 1 to 15. Larger drafts may cost more to verify when many tokens are rejected.
    "shortlist": 1,                 # 1 scores a context-dependent subset of vocabulary blocks during drafting. The main model verifies the result.
    "ko_max_blocks": 448,           # Maximum extra blocks of 128 vocabulary entries for Korean. Range 0–1940. 0 removes this limit.
    "ko_full_vocab": 0,             # 1 bypasses the shortlist for Korean contexts and scores the full vocabulary. This can increase drafting cost.
    "margin": 0,                    # Stop after one draft token if the first shortlist score gap between the top two choices is below this threshold. 0 disables the check.
    "prompt_seed_only": 1,          # 1 builds only KV and index data for eligible prompt groups of 16–128 rows, skipping unused attention output.
    "accepted_refresh": 1,          # 1 refreshes only KV and index data when updating the MTP cache for 1–3 accepted tokens.
    "exact_draft_top1": 1,          # 1 uses a specialized kernel to select the highest-scoring draft token. Requires a shortlist, K≤3 and zero margin.
    "fused_norm_wht": 1             # 1 combines input normalization and the Walsh–Hadamard transform (WHT) on supported MTP paths to reduce intermediate writes.
  },
  "gaad": {                         # Draft predictable XML fragments in tool calls. Ordinary replies do not use this path.
    "enabled": 1,                   # 1 enables verified structural drafts for eligible tool requests. Custom stop strings bypass this path.
    "max_k": 5                      # XML draft limit from 1 to 5 tokens, independent of mtp.draft_k. A limit of 5 allows up to 6 verification rows.
  },
  "ngram": {                        # Prompt lookup and loading the model’s n-gram tables are independent settings.
    "draft": 0,                     # 1 allows repeated token sequences in the prompt to supply candidate continuations.
    "mmap": 0                       # 1 memory-maps the table files read-only. This can reduce reserved RAM at the cost of more disk access.
  },
  "prefill": {                      # Process the input in chunks before generating the first token.
    "chunk_tokens": 2048,           # Process 64–4096 input tokens per chunk. Larger chunks can use more scratch memory. VRAM trim requires 2048.
    "exl3_hip_db": 128,             # EXL3 matrix buffering. 0 uses one buffer. 64 and 128 select row tile sizes for double buffering.
    "exl3_cublas": 0                # Mode for eligible operations. 0 uses native EXL3, 1 uses FP16 inputs with FP32 accumulation, 2 uses FP16 accumulation, 3 uses FP32 accumulation and FP32 WHT.
  },
  "moe": {                          # Control how the mixture of experts (MoE) routes tokens and schedules shared and selected experts.
    "prefill_shared_aux": 1,        # 1 runs the shared expert on an auxiliary stream for eligible groups of 1,024–2,048 rows. Requires a prefill chunk size of 2048.
    "dual_stream": 1,               # 1 allows shared and routed experts to overlap on two streams in supported HIP paths.
    "router_wht": 1,                # 1 combines router computation with the input WHT on eligible verification paths.
    "routed_first": 1,              # 1 queues routed-expert work first when the auxiliary stream and fused router are active.
    "fused_gather": 1,              # 1 gathers expert inputs and rotates them in a single prefill kernel.
    "tile_m": 64                    # Rows per prefill matrix tile. Choose 32 or 64. Request concurrency stays unchanged.
  },
  "qsa": {                          # Select which blocks sparse attention reads and how their keys and values are loaded.
    "fused_idx_pf": 1,              # 1 prefetches the next block while the fused indexer processes the current one. Requires fused_indexer.
    "fused_indexer": 1,             # 1 fuses dot products, ReLU and reduction on eligible AMD prefills to reduce index scoring scratch space.
    "idx_reg_f16": 1,               # 1 uses FP16 registers for block scoring on eligible groups of up to 8 rows.
    "kvarn_uint4": 1,               # 1 uses uint4 vector loads for scales in K4V2 split attention. KV quantization precision stays unchanged.
    "q_f16_direct": 1,              # 1 reads pre-rotated queries directly in FP16. With a KVarN main cache, 0 also disables replay buffer relocation.
    "union8_group": 0,              # 1 groups selected blocks by the subset of the eight queries that use each block.
    "sp8q": 1,                      # 1 groups eight queries to reuse KV blocks on eligible sparse attention paths.
    "vskip_eps": 0                  # 0 keeps all value computations. A positive threshold can skip low-contribution value blocks and change the output.
  },
  "hc": {                           # Control weight precision and kernel execution for mixing residual streams.
    "fp16": 1,                      # 1 stores eligible HC weights in FP16. The model’s overall quantization format stays unchanged.
    "fused_epilogue": 1,            # 1 folds the final down-projection step into the up projection on eligible 3–4-row verification paths.
    "rms4_singlepass": 1            # 1 performs RMS normalization and input injection for four residual streams in one pass to reduce repeated reads.
  },
  "gdn": {                          # Control how Gated DeltaNet prepares inputs and writes recurrent outputs.
    "bypass_scatter": 1,            # 1 skips a separate scatter step when the next operation can consume chunked output directly.
    "fused_conv_norm": 1            # 1 combines convolution and normalization preparation in one kernel to reduce intermediate reads and writes.
  }
}
```

## Common adjustments

### Reasoning length and truncated answers

When the request omits an output limit, the current default is **4,096 tokens**. A request for 65,536 is capped at **32,768 tokens**. Both reasoning and the final response count toward this total. A long prompt may leave less room for generation.

The default `think_budget: -1` leaves the server reasoning budget unset. A positive request value in `thinking_budget` or `thinking.budget_tokens` still applies. When both server and request set limits, the smaller budget wins.

For OpenAI-compatible requests, setting `think_budget_from_effort` to `1` applies the following shares when the client sends no positive reasoning budget. **Raising the effort level leaves the total output limit unchanged.**

| reasoning_effort | Reasoning share | With 4,096 output tokens | With 32,768 output tokens |
|---|---:|---:|---:|
| minimal | 1/8 | 512 | 4,096 |
| low | 1/4 | 1,024 | 8,192 |
| medium | 1/2 | 2,048 | 16,384 |
| high | 3/4 | 3,072 | 24,576 |
| xhigh, max | No effort-based ceiling | Within total | Within total |

When a reasoning budget applies and the output limit exceeds 256, the engine adjusts the budget to leave at least 256 tokens for the answer. For example, a budget of 4,000 within a total of 4,096 becomes 3,840.

### Cache sizing

- **Context length** — Both models use the smaller of `kv_cache.capacity_tokens` and `kv_cache.max_context`.
- **To reuse more of previous prompts**, adjust the total system RAM with `prefix_cache.ram_gib` and the split between KV data and recurrent state with `kv_percent`. The GPU context limit stays unchanged.
- **In the test system’s startup log**, 8 GiB at 67 allocates about 5.33 GiB to KV and 2.67 GiB to state. The actual allocation holds 384 KV chunks of 2,048 tokens each and 44 recurrent checkpoints. Chunks can come from many requests, so their sum does not describe the context limit of one request.

### KV formats and performance options

Set both `kv_cache.main_type` and `kv_cache.mtp_type` to `"kvarn-k4v4"` for K4V4, or to `"int8"` for INT8. Both `--mtp-format` and `--preset k4v4` change only the MTP format.

| Same format for main and MTP | Default performance mask | Default trim mask | GaaD | Both caches at 262,144 tokens |
|---|---|---|---|---|
| K4V2 | 1111 | 111 | ON | 1,343 MiB |
| K4V4 | 1111 | 111 | ON | 1,695 MiB |
| INT8 | 1111 | 101 | ON | 3,168 MiB |

These are engine allocation estimates. Weights and scratch space consume additional memory. For MACaQ with INT8 on a 24 GB card, setting both token limits to 131,072 reduces the cache requirement to about 1,584 MiB. Startup fails if the requested capacity cannot fit. If either cache uses INT8, the launcher clears the second trim bit because there is no pair of rotation buffers to share.

### How profiles affect launch settings

| Condition | Launcher behavior |
|---|---|
| Default performance profile | Uses the masks and GaaD settings above on port 8080. |
| One launch with `--preset safe` | Sets the performance mask to 0000 and disables GaaD. Keeps the trim mask for the selected formats. |
| Any trim prerequisite missing | Trim requires MTP, automatic VRAM sizing, 256–262,144 tokens, a 2,048-token prefill chunk and an 8 GiB RAM cache. Otherwise the launcher clears trim and GaaD. Conflicting explicit masks cause a startup error. |
| `qsa.q_f16_direct=0` | Disables replay relocation and GaaD for KVarN main caches. Has no effect on INT8 main caches. |
| Any performance or applicable trim bit disabled, or canaries enabled | Disables GaaD. |
| Model, preset or cache change | The port stays the same. Startup stops if the port is already in use. |

Performance mask order is `mtp.prompt_seed_only`, `mtp.accepted_refresh`, `mtp.exact_draft_top1`, `moe.prefill_shared_aux`. Trim mask order is `vram.trim_lazy`, `vram.share_mtp_rotor`, `vram.relocate_replay`. Trim mode supports text only.

### Verification and rollback

- `--print-profile` shows requested settings. After startup, check `effective_max_context`, `kv_storage_tokens` and `mtp_kv_resident_tokens` on `/health` for actual allocations. Kernel selection also depends on input size and model format.
- For same-seed reasoning token comparisons, use `./nefon-0428 --gaad off`. GaaD can change the order in which sampling consumes random numbers.
- To restore defaults, stop the server, unset `NEFON_CONFIG` and use the distributed `config.json` with just the model path updated.
