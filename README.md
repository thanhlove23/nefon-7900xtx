# Nefon — RX 7900 XTX (`v0.5.7`)

**Language**: **English** | [한국어](README.ko.md)

This fork of [catonooka/nefon](https://github.com/catonooka/nefon) targets AMD Radeon RX 7900 XTX (`gfx1100`, 24 GB). It supports [MACaQ-R-EXL3](https://huggingface.co/janghaneul/Qwen4-35B-A3B-MACaQ-R-EXL3) and [Mia AI (Mia-AiLab) EXL3 24GB](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB). The models use different codebooks and need separate builds.

## [What's new in v0.5.7](https://github.com/thanhlove23/nefon-7900xtx/releases/tag/v0.5.7)

MACaQ-R with MTP reached **163.26 tokens/s** vs 129.54 with model-provided sampling (+26.0%). At the new settings, enabling MTP improved throughput by **40.32%**. These are [sampling and MTP comparisons](docs/v0.5.7.md), not a version-to-version speedup.

- MACaQ now defaults to `temperature=0.7`, `top_p=0.8`, `top_k=20`. Mia keeps `0.6 / 0.95 / 64`. Explicit request values win. Launcher names are unchanged.
- OpenAI and Anthropic endpoints support `response_format` with `json_object` or a subset of `json_schema`. Validate output independently, especially unsupported constraints and truncated responses. Use `NEFON_TOOL_GRAMMAR=1` for forced XML tool calls or `NEFON_CONSTRAINED_GRAMMAR=0` to disable grammar masking.
- Constrained requests turn off thinking, batching, GaaD and speculative decoding by default. Experimental `NEFON_CONSTRAINED_MTP=1` allows native MTP only at `temperature=0` without custom stops. It has not been GPU-validated.
- Improved UTF-8 response serialization and SIGINT/SIGTERM shutdown handling.

## What's new in v0.4.28

**[Configuration guide](CONFIG.md) · [Adoption decisions and benchmarks](docs/v0.4.28.md#english) · [GitHub release](https://github.com/thanhlove23/nefon-7900xtx/releases/tag/v0.4.28)**

This release includes short GaaD-lite drafts from [#49](https://github.com/catonooka/nefon/pull/49) and the sampler and HIP graph changes from [#60](https://github.com/catonooka/nefon/pull/60). The model verifies up to five draft tokens of tool-call XML. The sampler scratch limit rises to 32 MiB and verification falls back to eager execution on graph allocation failure.

On MACaQ with a warm 17,360-token Korean prompt requesting one named tool, median end-to-end latency fell from **892 to 778 ms** for greedy decoding and **1,156 to 906 ms** at temperature 0.6, with five runs per condition. Ordinary requests matched 25/25 by token ID. The named tool and arguments matched 10/10. Sampled reasoning may diverge, and the existing second-tool omission remains.

The [decision tables](docs/v0.4.28.md#english) separate five measured exclusions from deferred and inapplicable changes. For example, NanoSpec slowed warm 17K decoding by 22.4%. STATETIER INT8 increased state slots from 44 to 160 but missed a required formatting detail.

## Highlights

- Mia MCG codebook support alongside the MACaQ mul1 build.
- KVarN K4V4 and K4V2 caches, MTP speculative decoding, and prefix cache restoration on gfx1100.
- Automatic VRAM arena sizing, OpenAI chat completions and Anthropic Messages APIs.
- MTP draft candidate selection tuned for Korean contexts.

## Quickstart

Run the commands for your chosen model from the repository root. The two build directories can coexist.

- Downloads require the Hugging Face CLI (`hf`).
- Builds require CMake 3.24 or newer, a C++20 compiler with OpenMP, PCRE2 development files, ROCm HIP and hipBLAS.
- The launchers target Linux with one RX 7900 XTX and require Bash, Python 3, `flock` and `ss`.

### Mia

Download the Mia weights and tokenizer, then build with the MCG codebook. The second download fetches only `tiktoken.model` from the MACaQ repository.

```bash
MODEL_DIR="$PWD/models/Qwen4-35B-A3B-EXL3-24GB"
hf download Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB --local-dir "$MODEL_DIR"
hf download janghaneul/Qwen4-35B-A3B-MACaQ-R-EXL3 tiktoken.model --local-dir "$MODEL_DIR"

cmake -S nefon -B nefon/build-mia \
  -DNEFON_USE_HIP=ON -DNEFON_MCG=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_BUILD_TYPE=Release
cmake --build nefon/build-mia --target nefon-serve -j"$(nproc)"
```

### MACaQ

Download the MACaQ weights, which include the tokenizer, then build with the MUL1 codebook.

```bash
MODEL_DIR="$PWD/models/Qwen4-35B-A3B-MACaQ-R-EXL3"
hf download janghaneul/Qwen4-35B-A3B-MACaQ-R-EXL3 --local-dir "$MODEL_DIR"

cmake -S nefon -B nefon/build \
  -DNEFON_USE_HIP=ON -DNEFON_MCG=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_BUILD_TYPE=Release
cmake --build nefon/build --target nefon-serve -j"$(nproc)"
```

<a id="macaq-262k"></a>

## Run with config.json

**[config.json](config.json) · [Annotated configuration guide](CONFIG.md)**

In the repository’s `config.json`, set the path for your model to the **absolute directory** used for the download. In the same shell, `echo "$MODEL_DIR"` shows the last download directory.

| Model | Key to edit | Preview settings | Start server |
|---|---|---|---|
| Mia | `mia.path` | `./nefon-0428-mia --print-profile` | `./nefon-0428-mia` |
| MACaQ | `model.path` | `./nefon-0428 --print-profile` | `./nefon-0428` |

Both launchers share all cache and performance settings. Defaults are `performance`, K4V2 for both main and MTP caches, `opt_mask=1111`, `trim_mask=111` and GaaD on. Both models default to a 262,144-token context and `http://127.0.0.1:8080`. Change `server.port` in `config.json` to set the shared port. Stop the running server before switching models. `--print-profile` displays the effective settings without starting a server. See the [field-by-field guide](CONFIG.md) for cache formats, capacities, ports and performance switches.

## Credits

This fork builds on [catonooka/nefon](https://github.com/catonooka/nefon), the [Qwen](https://github.com/QwenLM) model family and the EXL3 format from [turboderp and the ExLlamaV3 contributors](https://github.com/turboderp/exllamav3). See the [engine credits and acknowledgments](nefon/README.md#credits--acknowledgments) for the research and libraries used.

## License

The code is distributed under the [MIT license](LICENSE). The patch in `engine/` modifies ExLlamaV3 (MIT, © Turboderp). No model weights are included.
