# Nefon — RX 7900 XTX (`v0.4.28`)

**언어**: [English](README.md) | **한국어**

[catonooka/nefon](https://github.com/catonooka/nefon) 포크로 AMD Radeon RX 7900 XTX (`gfx1100`, 24 GB)를 대상으로 합니다. [MACaQ-R-EXL3](https://huggingface.co/janghaneul/Qwen4-35B-A3B-MACaQ-R-EXL3)와 [Mia AI (Mia-AiLab) EXL3 24GB](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB)를 지원합니다. 두 모델은 코드북이 달라 각각 빌드해야 합니다.

## v0.4.28 변경 사항

**[63개 설정 설명서](CONFIG.ko.md) · [채택·기각·보류 근거](docs/v0.4.28.md) · [GitHub 릴리스](https://github.com/thanhlove23/nefon-7900xtx/releases/tag/v0.4.28)**

이 포크는 0.4.17 기반에 [#49](https://github.com/catonooka/nefon/pull/49)의 짧은 GaaD-lite와 [#60](https://github.com/catonooka/nefon/pull/60)의 샘플러·HIP 검증 그래프 수정을 적용했습니다. 본체가 XML 도구 초안을 최대 5토큰까지 검증합니다. 샘플러 작업 공간 상한은 32MiB로 늘었고 그래프 메모리 할당에 실패하면 일반 실행으로 복귀합니다.

한국어 단일 지정 도구를 호출하는 17,360토큰 입력에서 프리픽스를 재사용했을 때 전체 응답 시간 중앙값은 greedy **892 → 778ms**, 온도 0.6 **1,156 → 906ms**였습니다. 조건별 5회 측정했습니다. 일반 요청의 토큰은 25/25, 지정 도구명과 인자는 10/10 일치했습니다. 샘플링 시 내부 추론은 달라질 수 있고 두 번째 도구 호출 누락은 아직 해결되지 않았습니다.

실측으로 제외한 5개 변경과 호환성·검증 부족으로 보류한 변경을 [판정표](docs/v0.4.28.md)에 구분했습니다. 예를 들어 NanoSpec은 17K warm에서 22.4% 느려졌고, STATETIER INT8은 상태 슬롯을 44개에서 160개로 늘렸지만 출력 형식 지시를 놓쳤습니다.

## 주요 개선

- MACaQ mul1 빌드와 별도로 Mia MCG 코드북을 지원합니다.
- gfx1100에서 KVarN K4V4·K4V2 캐시, MTP 추측 디코딩, 프리픽스 캐시 복원을 지원합니다.
- VRAM arena 자동 크기 조절, OpenAI 채팅 및 Anthropic Messages API를 지원합니다.
- 한국어 MTP 후보를 조정하고 8 GiB 프리픽스 링의 KV 슬롯을 늘렸습니다.

## 빠른 시작

CMake 3.24 이상, OpenMP를 지원하는 C++20 컴파일러, PCRE2 개발 헤더와 라이브러리, ROCm HIP과 hipBLAS, `hf` CLI를 설치합니다. 저장소 루트에서 아래 예시 중 하나를 실행하세요. 원하는 모델 경로가 있으면 실행 전에 `MODEL_DIR`을 지정합니다. 모델을 전환할 때는 새 셸을 사용하거나 `MODEL_DIR`을 다시 설정하세요.

| 모델 | 권장 KV 캐시 | 옵션 |
|---|---|---|
| Mia AI (Mia-AiLab) | INT8 또는 K4V4 | `--kv-cache int8` 또는 `--kv-cache kvarn-k4v4` |
| MACaQ | K4V4 또는 K4V2 | `--kv-cache kvarn-k4v4` 또는 `--kv-cache kvarn-k4v2` |

실제 컨텍스트 용량은 가용 VRAM에 따라 달라집니다.

### Mia

Mia 저장소에는 `tiktoken.model`이 없으므로 두 번째 명령으로 Qwen4 BF16과 일치함을 검증한 파일을 받습니다 (SHA-256: `0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315`). BF16 ngram을 메모리에 적재할 때 호스트 RAM 약 38 GiB가 필요하며, `--mmap-ngram`으로 상주 메모리 부담을 줄일 수 있습니다.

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

각 예시는 VRAM arena 자동 크기 조절, 8 GiB 호스트 프리픽스 링과 MTP draft 3을 사용합니다. 262,144토큰은 상한이며 실제 용량은 가용 VRAM과 다른 할당량에 따라 줄어들 수 있습니다. 호스트 메모리가 부족하면 프리픽스 링 크기를 줄이세요. K4V4와 K4V2는 손실 양자화이므로 작업별 품질을 확인하세요. 상속된 값이 선택을 덮어쓰지 않도록 `NEFON_KV_CACHE`를 해제합니다.

실행 후 `http://127.0.0.1:8080/health`와 `/api/stats`에서 상태를 확인하세요. API는 `/v1/chat/completions`와 `/v1/messages`에서 사용할 수 있습니다. 엔진 상세 내용은 [nefon/README.md](nefon/README.md)를 참고하세요.

### nefon-0428

위 MACaQ 빌드 후 Linux에서 Bash, Python 3, `flock`, `ss`를 사용합니다. 단일 RX 7900 XTX와 기본 ROCm 경로 `/opt/rocm`을 기준으로 합니다. 다른 ROCm 설치 경로는 `ROCM_PATH`로 지정합니다. 저장소 루트의 [config.json](config.json)을 복사하고 `model.path`를 실제 모델 폴더의 절대 경로로 지정하세요.

```bash
cp -n config.json config.local.json
# config.local.json에서 model.path를 수정하세요.
export NEFON_CONFIG="$PWD/config.local.json"
./nefon-0428 --print-profile
./nefon-0428
```

기본 포트는 8080입니다. 실행기는 GPU 사용 여부와 여유 VRAM을 확인합니다. 기본 GaaD 프로필은 가용 VRAM 23,578MiB 이상을 요구합니다. 아래 262K 프로필의 모델·RAM 조건도 확인하세요. `./nefon-0428 --gaad off`는 GaaD만 끄고 `./nefon-0428 --preset safe`는 기존 성능 옵션 네 개도 끕니다. 실험 조합은 포트 18764로 전환됩니다.

### MACaQ 262K

v0.4.28의 텍스트 전용 설정을 엔진에 직접 전달하는 예시입니다. 위와 같이 MACaQ를 빌드하고 `MODEL_DIR`을 지정한 뒤 8080 포트가 비어 있을 때 아래 명령으로 실행하세요. 원본 BF16 PLE와 RAM 프리픽스 링이 필요합니다. 본체와 MTP 모두 262,144토큰을 확보하지 못하면 기동을 중단합니다. 이 설정에서는 이미지 입력, MRoPE, 디스크 프리픽스 저장을 지원하지 않습니다.

현재 `main`의 gfx1100 빌드에서 `--mtp`를 켜면 MTP 캐시는 기본적으로 `kvarn-k4v2`를 사용합니다. 자동 VRAM 할당과 RAM 전용 프리픽스가 필요합니다. `--min-vram`, Tier 2, 디스크 저장 등 호환되지 않는 모드에서는 기존 INT8을 유지합니다. 이전 동작을 지정하려면 `--mtp-kv-cache int8`을 사용하세요. 공개 태그 `v0.4.17`의 기본값은 INT8이므로 아래 예제는 형식을 직접 지정합니다. 실험 옵션 `--mtp-kv-cache auto`는 전체 용량을 확보할 수 있으면 K4V4를 우선하고, 부족하면 K4V2를 선택합니다. 기동 후 `/health`에서 `mtp_kv_cache`, `mtp_kv_resident_tokens`, `effective_max_context`를 확인하세요.

**아래 262K 명령은 기존 성능 옵션 네 개와 짧은 GaaD를 켭니다.** 엔진에서 직접 실행하면 기본값은 모두 꺼짐입니다. 각 환경변수에서 `1`은 켜기, `0`은 끄기입니다. 예를 들어 공유 전문가 병렬화만 끄려면 아래에서 `NEFON_MAC_PREFILL_SHARED_AUX=0`으로 바꿔 서버를 다시 시작하세요. 기존 셸에서 먼저 export해도 아래 명령의 값이 우선합니다. 네 옵션을 모두 켠 장문 시험 한 건에서 프리픽스 재사용 여부에 따라 답이 달라졌고, 후속 비교에서는 재현되지 않았습니다.

| 환경변수 | 켰을 때 동작 | 실측 효과 |
|---|---|---|
| ① `NEFON_MTP_QSA_SEED_ONLY` | 프롬프트에서 MTP 캐시를 채울 때 사용하지 않는 어텐션 출력을 생략합니다. | 장문 2건 프리필 약 +4.1~4.3% (131K) |
| ② `NEFON_MAC_MTP_ACCEPTED_SEED_ONLY` | 수락한 초안의 MTP 캐시를 갱신할 때 불필요한 어텐션 연산을 생략합니다. | 단독 디코드 이득이 일관되지 않음 (131K) |
| ③ `NEFON_MAC_DRAFT_TOP1_EXACT` | 점수 차가 필요 없는 초안 탐색에서 동점 처리 순서를 유지하며 1위만 찾습니다. | 디코드 한국어 약 +5.0%, 영어 +2.0%, 코딩 +1.5% (131K) |
| ④ `NEFON_MAC_PREFILL_SHARED_AUX` | 프리필 중 공유 전문가와 라우팅된 전문가를 별도 GPU 스트림에서 병렬로 실행합니다. | 장문 프리필 단독 +2.47%, ①②③에 추가 시 +2.1% (262K) |

#### RX 7900 XTX 성능 비교 (기존 네 옵션, GaaD 미사용)

장문 입력이 많으면 ①과 ④, 한국어 생성이 많으면 ③부터 시험해 보세요. 원하는 옵션은 `1`, 나머지는 `0`으로 설정합니다. 위의 개별 개선율은 서로 다른 시험 결과라 더할 수 없습니다. 아래 표는 조합별 실측값입니다. 속도 단위는 토큰/초이며 첫 토큰 대기 시간은 짧을수록 좋습니다.

| 지표 | 모두 끔 | ④만 | ①②③ | 모두 켬 | 모두 켰을 때 변화 |
|---|---:|---:|---:|---:|---:|
| 장문 프리필 | 4064.71 | 4165.20 | 4245.18 | 4332.42 | +6.59% |
| 장문 첫 토큰 (ms) | 4052.47 | 3957.54 | 3884.24 | 3814.32 | −238.15 ms |
| 한국어 디코드 | 206.59 | 207.53 | 214.45 | 212.89 | +3.05% |
| 영어 디코드 | 208.23 | 208.57 | 209.38 | 208.88 | +0.31% |
| 코딩 디코드 | 266.62 | 268.53 | 269.60 | 269.47 | +1.07% |
| 장문 디코드 | 161.03 | 160.14 | 160.66 | 161.78 | +0.47% |

출시 전 262K 비교에서는 MACaQ-R EXL3, 본체·MTP K4V2, 적응형 K3, 청크 2,048, lookup OFF를 유지했습니다. 8문항을 조합마다 두 번씩, 프리픽스 적중 없이 총 64회 요청했습니다. 262,144는 확보한 용량이며 실제 입력은 141~20,801토큰입니다. 속도는 합산 토큰 수를 합산 시간으로 나눴고, 첫 토큰 시간은 서버 측 중앙값입니다. 8문항 중 7개는 조합 간 출력이 같았고 장문 1개는 달랐습니다. 작은 차이는 반복 편차일 수 있습니다. 별도 131K 단독 시험은 5문항을 설정별로 두 번씩 측정했습니다.

#### 네 옵션과 짧은 GaaD로 실행하기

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

## v0.4.5 실측

RX 7900 XTX 한 장에서 Qwen4-35B-A3B-MACaQ-R-EXL3, MTP `--draft-k 3`, 아레나 23,329 MiB, Tier 2 비활성, 프리픽스 링 비활성, KV 상한 자동(0) 조건으로 측정했습니다. 각 행은 워밍업 후 5회 측정의 중앙값이며 입력 5,631토큰, 생성 96토큰, 캐시 적중 0토큰 조건입니다.

| KV 캐시 | 프리필 (tok/s) | 디코드 (tok/s) | GPU KV 원시 용량 (토큰) |
|---|---:|---:|---:|
| **K4V2** | **3,794** | **264.2** | 280,576 |
| K4V4 | 3,757 | 262.8 | 221,952 |
| INT8 | 3,778 | 259.9 | 118,784 |

빠른 시작에서는 최대 문맥 길이를 262,144토큰으로 제한합니다. 표에는 자동 설정으로 할당한 용량을 표시했습니다. 처리 속도와 용량은 작업과 하드웨어에 따라 달라집니다.

CTest 14개가 모두 통과했습니다. K4V2로 서버 상태와 채팅 응답을 확인했습니다.

<details>
<summary>이전 v0.4.0-macaq-opt 실측과 설정</summary>

아래 수치와 실행 설정은 이전 v0.4.0 포크의 결과이며 v0.4.5 실측이 아닙니다.

## 주요 변경점 (`v0.4.0-macaq-opt`)

- **AMD HIP (`gfx1100`) 혼합 비트 `mul1` EXL3 (4/5/6/8-bit) 최적화**:
  - Routed MoE 디코드·프리필 컴파일 타임 비트 특화 (`4/5/6-bit`), `M=2..4` 검증 전용 제로-셔플 RDNA3 `fdot2` 레지스터 재사용 커널(Routed MoE + Dense EXL3 + 병합 `uint4` Gated Residual), 8-bit 다중 출력 융합 `K_GRID=1` WMMA+WHT+svh, Dense FP16 QSA Indexer, `M=1` 듀얼 스트림 디코드
- **무손실 BF16 N-gram PLE & 비전 타워**:
  - 표준 Qwen4 BF16 PLE 샤드(RAM 상주 또는 `--mmap-ngram` SSD 스트리밍) 네이티브 지원
  - CPU OpenMP 비전 타워(`BF16`/`F16`/`F32`) 로드 지원 + 모델 로딩 직후 `POSIX_FADV_DONTNEED`로 OS 페이지 캐시 자동 정리
- **전 구간 MTP 추론 가속 (`--mtp`)**:
  - `EXL3-blocks128` 36K 쇼트리스트 (`NEFON_MTP_SHORTLIST=auto`) + Zero-sync **MTP HIP Graph** + Margin Gate (`NEFON_MTP_MARGIN`)
  - **256K MTP KV 캐시** (`--mtp-kv-cap 262144`, `288 MiB` — 업스트림 16K 제한 해제)
  - **Prefix Ring `mtp_kv` 저장·복원**: 캐시 히트(Warm) 턴에서도 `mtp_kv`와 `d_prev_streams_`를 정확히 복원해 Cold 턴과 동등 이상의 MTP 디코드 속도 유지
- **설정 가능한 Tier-2 Cold KV + Tier-2 Prefix Ring**:
  - `--tier2-kv-gib <N>` (기본 `4` GiB; `2` GiB 기준 VRAM 131K + Tier-2 `+186K` = **총 ~317K** 무손실 exact KV)
  - Prefix Ring 캐시가 VRAM(`0..131K`)과 Tier-2 RAM(`131K..317K`) 경계를 넘어 전 구간에서 히트되도록 확장 (Rolling KV 미사용)

당시 실행 방법은 [v0.4.0-macaq README](https://github.com/thanhlove23/nefon-7900xtx/blob/v0.4.0-macaq/README.ko.md)에서 확인할 수 있습니다.

## 실측 벤치마크 (RX 7900 XTX, `Qwen4-35B-A3B-MACaQ-R-EXL3` BF16 PLE)

- **32K BF16 KLD (`32,752` 토큰)**: 평균 KLD **`0.000991`**, P95 **`0.000488`**, Max **`0.7985`**, Top-1 **`99.737%`**, PPL **`1.06190`** (BF16 `1.06176`, ΔPPL `+0.000138`)
- **처리 속도** (`BF16 PLE RAM 상주`, `RSS 51.35 GiB`, `vision=ON`, `VRAM 131K + Tier-2 2 GiB = 317K`, `T=0.0`):

| 워크로드 | 입력 (캐시 히트) | 프리필 | 디코드 | MTP (`acc`, `m1`) | E2E |
|---|---:|---:|---:|---|---:|
| Short 수학 (`thinking=high`, 256 tok) | 66 (`hit=0`) | 85 ms | **238.5 tok/s** | `acc=2.11, m1=0` | 1.15 s |
| Short 코드 (LRU Cache, 256 tok) | 42 (`hit=0`) | 75 ms | **220.6 tok/s** | `acc=1.93, m1=0` | 1.23 s |
| Short 한국어 (256 tok) | 61 (`hit=0`) | 78 ms | **149.8 tok/s** | `acc=0.99, m1=40` | 1.78 s |
| 4.2K Cold (128 tok) | 4,221 (`hit=0`) | 1,162 ms (3.63K t/s) | **185.5 tok/s** | `acc=1.91, m1=0` | 1.85 s |
| 4.2K Warm (128 tok) | 4,221 (`hit=4,096`) | **115 ms** | **195.3 tok/s** | `acc=2.10, m1=0` | **0.77 s** |
| 35.4K Cold (128 tok) | 35,412 (`hit=0`) | 11.08 s (3.20K t/s) | **180.7 tok/s** | `acc=2.02, m1=0` | 11.78 s |
| 35.4K Warm (128 tok) | 35,412 (`hit=34,816`) | **272 ms** | **169.1 tok/s** | `acc=1.67, m1=0` | **1.03 s** |
| 67.6K Cold (128 tok) | 67,646 (`hit=0`) | 22.24 s (3.04K t/s) | **131.5 tok/s** | `acc=1.17, m1=0` | 23.21 s |
| 67.6K Warm (94 tok) | 67,646 (`hit=67,584`) | **146 ms** | **133.8 tok/s** | `acc=1.24, m1=0` | **0.85 s** |

*(이전 v0.3.0 기반 코드는 `v0.3.0-legacy` 브랜치에 보관되어 있습니다.)*

</details>

업스트림 DSpine 자료와 제작자, 라이선스 정보는 [영문 README](README.md#nefon-upstream)를 참고하세요.
