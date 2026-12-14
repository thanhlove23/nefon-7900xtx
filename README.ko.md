# Nefon — RX 7900 XTX / MACaQ-R-EXL3 (`v0.4.5-macaq`)

**언어**: [English](README.md) | **한국어**

[catonooka/nefon](https://github.com/catonooka/nefon) 포크로 AMD Radeon RX 7900 XTX (`gfx1100`, 24 GB)와 [Qwen4-35B-A3B-MACaQ-R-EXL3](https://huggingface.co/janghaneul/Qwen4-35B-A3B-MACaQ-R-EXL3)를 지원합니다. [v0.4.5-macaq 릴리스](https://github.com/thanhlove23/nefon-7900xtx/releases/tag/v0.4.5-macaq)와 [변경 내역](https://github.com/thanhlove23/nefon-7900xtx/compare/v0.4.1-macaq...v0.4.5-macaq)을 확인하세요.

## 주요 개선

- KVarN K4V4 및 K4V2 KV 캐시를 지원합니다. gfx1100에서 K4V2와 K4V4 프리필과 디코드를 최적화하고 동일 입력의 양자화 재현성을 개선했습니다.
- MTP 추측 디코딩과 프리픽스 캐시 복원을 지원하며 기존 INT8 Tier 2 경로를 유지합니다.
- OpenAI 채팅 및 Anthropic Messages API에서 스트리밍, 도구 호출, 병렬 호출 제어를 지원합니다. 응답 ID 중복과 생성 중 상태 조회 경합을 수정했습니다.
- Inkling-2-Mini 코드와 빌드 대상을 제거했습니다.

## 빠른 시작

CMake 3.24 이상, OpenMP를 지원하는 C++20 컴파일러, PCRE2 개발 헤더와 라이브러리, ROCm HIP과 hipBLAS, `hf` CLI를 설치합니다. 저장소 루트에서 모델을 받고 빌드합니다. 권장 K4V2 설정에는 Tier 2 옵션을 사용하지 않습니다.

```bash
MODEL_DIR="${MODEL_DIR:-./models/Qwen4-35B-A3B-MACaQ-R-EXL3}"
ADAPTER_DIR="${ADAPTER_DIR:-./models/nefon-adapters}"
hf download janghaneul/Qwen4-35B-A3B-MACaQ-R-EXL3 --local-dir "$MODEL_DIR"
hf download catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold \
  --include photon_qwen4_adapter_v3.hfp --local-dir "$ADAPTER_DIR"

cmake -S nefon -B nefon/build \
  -DNEFON_USE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DCMAKE_BUILD_TYPE=Release
cmake --build nefon/build --target nefon-serve -j$(nproc)

export NEFON_MTP_SHORTLIST="${NEFON_MTP_SHORTLIST:-auto}"
unset NEFON_KV_CACHE
./nefon/build/nefon-serve \
  --model "$MODEL_DIR" \
  --model-id qwen4-35b-a3b-macaq-r-exl3 \
  --host 127.0.0.1 \
  --port 8080 \
  --vram-arena-mib 23329 \
  --vram-kv-cap 262144 \
  --max-context 262144 \
  --mtp \
  --draft-k 3 \
  --photon "$ADAPTER_DIR/photon_qwen4_adapter_v3.hfp" \
  --photon-threshold 65536 \
  --photon-front-exact 32768 \
  --prefix-ring-gib 8 \
  --prefill-chunk 2048 \
  --kv-cache kvarn-k4v2
```

KV 모드를 지정하지 않은 실행 파일의 기본값은 INT8입니다. 이 예시는 권장 모드인 K4V2를 명시하고 상속된 `NEFON_KV_CACHE`가 선택을 덮어쓰지 않도록 해제합니다. K4V4(`--kv-cache kvarn-k4v4`)나 INT8(`--kv-cache int8`)을 사용할 때는 `--vram-kv-cap 0 --max-context 0`으로 두 상한을 0으로 두어 가용 메모리에 맞게 자동 조정하세요. K4V2와 K4V4는 손실 양자화이므로 사용하는 작업에서 품질을 확인하세요. 시스템 메모리가 부족하면 `--mmap-ngram`을 추가하세요.

예시는 선택 사항인 PHOTON v3 어댑터를 사용합니다. 어댑터 없이 실행하려면 다운로드와 세 개의 `--photon` 옵션을 모두 생략하세요. 자세한 내용은 [nefon/README.md](nefon/README.md)를 확인하세요. 아레나와 프리픽스 링에는 GPU 및 시스템 메모리 여유가 필요합니다. 할당할 수 없다면 크기를 줄이세요.

실행 후 서버와 캐시 상태를 확인합니다.

```bash
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/api/stats
```

API는 `/v1/chat/completions`와 `/v1/messages`에서 사용할 수 있습니다. 상태와 캐시 용량은 실제 가용 메모리와 설정에 따라 달라집니다.

## v0.4.5 실측

RX 7900 XTX 한 장에서 Qwen4-35B-A3B-MACaQ-R-EXL3, MTP `--draft-k 3`, 아레나 23,329 MiB, Tier 2 비활성, 프리픽스 링 비활성, KV 상한 자동(0) 조건으로 측정했습니다. 각 행은 워밍업 후 5회 측정의 중앙값이며 입력 5,631토큰, 생성 96토큰, 캐시 적중 0토큰 조건입니다.

| KV 캐시 | 프리필 (tok/s) | 디코드 (tok/s) | GPU KV 원시 용량 (토큰) |
|---|---:|---:|---:|
| **K4V2** · 권장 | **3,794** | **264.2** | 280,576 |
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
