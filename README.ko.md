# Nefon — AMD RX 7900 XTX / MACaQ-R-EXL3 포크 (`v0.4.0-macaq-opt`)

**언어**: [English](README.md) | **한국어 (Korean)**

[catonooka/nefon](https://github.com/catonooka/nefon) (`v0.4.0`) 기반의 **AMD Radeon RX 7900 XTX (`gfx1100`, 24 GB VRAM)** 전용 포크입니다. **[janghaneul/Qwen4-35B-A3B-MACaQ-R-EXL3](https://huggingface.co/janghaneul/Qwen4-35B-A3B-MACaQ-R-EXL3)** (`mul1`, 무손실 BF16 비전 타워 + 무손실 BF16 PLE 포함) 체크포인트를 공식 지원합니다.

## 주요 변경점 (`v0.4.0-macaq-opt`)

- **AMD HIP (`gfx1100`) 혼합 비트 `mul1` EXL3 (4/5/6/8-bit) 최적화**:
  - Routed MoE 디코드·프리필 컴파일 타임 비트 특화 (`4/5/6-bit`), 8-bit 다중 출력 융합 `K_GRID=1` WMMA+WHT+svh, Dense FP16 QSA Indexer, `M=1` 듀얼 스트림 디코드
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

## 빠른 시작 (RX 7900 XTX + ROCm)

```bash
# 1. 모델 다운로드 (MACaQ-R EXL3 본체 + 무손실 BF16 비전 + 무손실 BF16 PLE)
hf download janghaneul/Qwen4-35B-A3B-MACaQ-R-EXL3 \
  --local-dir ./models/Qwen4-35B-A3B-MACaQ-R-EXL3

# 2. 빌드 (gfx1100)
cmake -S nefon -B nefon/build \
  -DNEFON_USE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DCMAKE_BUILD_TYPE=Release
cmake --build nefon/build --target nefon-serve -j$(nproc)

# 3. 서버 실행 (96 GiB+ RAM 권장: BF16 PLE RAM 상주, VRAM KV 131K + Tier-2 2 GiB ≈ 317K, Prefix Ring 8 GiB, 256K MTP KV)
NEFON_MTP_SHORTLIST=auto ./nefon/build/nefon-serve \
  --model ./models/Qwen4-35B-A3B-MACaQ-R-EXL3 \
  --model-id qwen4-35b-a3b-macaq-r-exl3 \
  --host 127.0.0.1 --port 8080 \
  --vram-arena-mib 23328 \
  --mtp --draft-k 3 \
  --tier2-kv --tier2-kv-gib 2 \
  --prefix-ring-gib 8 \
  --prefill-chunk 2048
```

- **64 GiB 이하 시스템 RAM**: `--mmap-ngram` 추가 (프로세스 RSS `~51 GiB → ~13 GiB`, 기동 시간 `~9.5초`)
- **데스크톱 VRAM 여유 확보**: `--prefill-chunk 1024 --vram-arena-mib 23040` (`-288 MiB` 절약, 본체 VRAM KV 131K 유지)

## 실측 벤치마크 (RX 7900 XTX, `Qwen4-35B-A3B-MACaQ-R-EXL3` BF16 PLE)

- **32K BF16 KLD (`32,752` 토큰)**: 평균 KLD **`0.000991`**, P95 **`0.000488`**, Max **`0.7985`**, Top-1 **`99.737%`**, PPL **`1.06190`** (BF16 `1.06176`, ΔPPL `+0.000138`)
- **처리 속도** (`BF16 PLE RAM 상주`, `RSS 51.35 GiB`, `vision=ON`, `VRAM 131K + Tier-2 2 GiB = 317K`, `T=0.0`):

| 워크로드 | 입력 (캐시 히트) | 프리필 | 디코드 | MTP (`acc`, `m1`) | E2E |
|---|---:|---:|---:|---|---:|
| Short-128 | 44 (`hit=0`) | 75 ms | **166.4 tok/s** | `acc=1.50, m1=0` | 1.61 s |
| 4.2K Cold | 4,221 (`hit=0`) | 1,163 ms | **143.6 tok/s** | `acc=1.54, m1=0` | 2.05 s |
| 4.2K Warm | 4,221 (`hit=4,096`) | **115 ms** | **143.9 tok/s** | `acc=1.49, m1=0` | **1.00 s** |
| 42.7K Cold | 42,689 (`hit=0`) | 13.49 s | **141.6 tok/s** | `acc=1.58, m1=0` | 14.40 s |
| 42.7K Warm | 42,689 (`hit=40,960`) | **627 ms** | **156.2 tok/s** | `acc=1.76, m1=0` | **1.44 s** |

*(이전 v0.3.0 기반 코드는 `v0.3.0-legacy` 브랜치에 보관되어 있습니다.)*
