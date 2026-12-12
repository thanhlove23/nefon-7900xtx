# Nefon — AMD RX 7900 XTX (`gfx1100`) / ROCm 포크

**언어**: [English](README.md) | **한국어**

*([catonooka/nefon](https://github.com/catonooka/nefon) 기반 AMD ROCm/HIP 포크 — Linux x86_64 전용)*

단일 **24 GB AMD RX 7900 XTX**에서 **Qwen4-35B-A3B EXL3** 모델을 Python 오버헤드 없이 순수 C++20/HIP 단일 바이너리로 고속 서빙하는 전용 추론 서버입니다. OpenAI (`/v1/chat/completions`)와 Anthropic Messages (`/v1/messages`) API를 동시에 지원합니다.

---

## 핵심 특화 기능

1. **24 GB GPU 한 장에서 기본 204K~218K 컨텍스트 (최대 1M / 하이브리드 262K 확장)**
   - Qwen4 QSA 10개 레이어 전용 **Paged INT8 KV 캐시 + Sparse Block Indexer**를 사용해 남는 VRAM ~2.3 GiB만으로 200K+ 컨텍스트를 확보합니다.
   - **하이브리드 롤링 KV 모드 (`--photon --photon-mode-b --photon-rolling-kv`)**: 최근 대화/코드 구간(`--rolling-kv-tail`, 기본 **65,536 토큰**)은 100% 원본 정밀도로 유지하고, 그보다 오래된 문맥은 VRAM 안에서 **8:1 압축 슬롯**으로 자동 말아 넣어 `--tier2-kv` 없이도 **262K 문맥**을 안정적으로 유지합니다. *(단, 하이브리드 롤링 KV를 켜면 24 GiB Prefix Ring 캐시는 비활성화되며 직전 프롬프트 1건 체크포인트만 사용합니다. Prefix Ring 멀티세션 캐시를 쓰려면 `--photon-rolling-kv` 없이 기존 KV 캐시 모드를 사용하세요.)*
   - 필요 시 `--tier2-kv` (호스트 RAM 20 GiB 스필오버) 또는 `--photon --photon-mode-b` (전체 8× 압축, 최대 1M)도 선택 가능합니다.
2. **멀티세션에서도 안 깨지는 24 GiB `Prefix Ring` 프롬프트 캐시**
   - VRAM을 전혀 쓰지 않고 호스트 2MB HugePage RAM 24 GiB에 **최대 149만 토큰 분량의 QSA KV 청크 + GDN 순환 상태 스냅샷**을 BLAKE3 해시로 보관합니다.
   - `pi`, Claude Code 등 코딩 에이전트에서 여러 탭·서브에이전트를 오가도 캐시가 유지되며, OpenAI 표준 `usage.prompt_tokens_details.cached_tokens`를 반환합니다.
3. **고속 콜드 프리필 + 8× 압축 가속 (`--photon`)**
   - 네이티브 RDNA3 `16×16×16` WMMA 프리필로 캐시 없는 콜드 프리필 **2,185~2,199 tok/s**를 달성합니다.
   - `--photon` (PHOTON v3 Mode A, 112 MiB) 활성화 시 신규 계산 토큰이 `--photon-threshold` (기본 **16,384**) 이상일 때만 자동으로 8× 압축 가속이 켜지며(**137K 콜드 프리필 9,343 tok/s / 14.7초**), 직후 `Prefix Ring`에 자동 저장되어 **2턴부터는 1초 미만 캐시 히트 + 1× 원본 프리필**로 이어집니다.
4. **38 GiB PLE 테이블을 5초 만에 Q8(19.7 GiB)로 자동 압축**
   - Qwen4의 20.5B 파라미터 BF16 PLE 테이블(38.15 GiB)을 기동 시 16스레드로 실시간 Q8 양자화(**19.67 GiB**, RAM **18.5 GiB 절약**)해 호스트 RAM에 상주시키고, 토큰당 2.1 KB만 스트리밍합니다.
5. **내장 MTP 추측 디코딩 (`--mtp`) + 원클릭 `--lm-head-lora`**
   - 248K 전체 다국어 어휘를 쓰는 공식 MTP 드래프트 루프 전체를 `hipGraph` 1회 런치로 실행해 코드(**152 tok/s**)와 한국어(**122 tok/s**) 모두 고속 가속합니다.
   - `lm_head` 타깃 PEFT LoRA([Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA), 17.7 MiB)를 재양자화 없이 `--lm-head-lora` 옵션 한 줄로 런타임 적용합니다.
   - 딥 추론(`xhigh`) 시 32K에서 끊기지 않도록 기본 출력 상한을 **131,072 토큰** (`--cap-max-tokens`)으로 확장했습니다.
6. **MACaQ / 혼합 비트 EXL3 지원 및 Pi 도구 스키마 자동 보정**
   - MACaQ-R 및 혼합 비트 EXL3(`mul1`/`mcg`, `PLE_K8`) 가중치를 지원하며, RDNA3 WMMA 기반 GDN/QSA 프리필 커널과 실험적 **PHOTON-DSA v2** 프로파일(`--prefill-profile`)을 제공합니다.
   - `pi` 코딩 에이전트의 `edit` 도구 호출 시 누락된 `edits` 배열이나 `old_text`/`new_text` 변형 인자를 서버 측에서 안전하게 보정합니다.
7. **멀티모달 비전 지원 (이미지 + 비디오, 업스트림 `v0.3.0` + EXL3 ViT)**
   - Qwen4 ViT를 **CPU OpenMP**로 실행해 **추가 GPU VRAM 점유 없이** 24 GB 단일 GPU에서 이미지·비디오(2 fps, `ffmpeg`/`ffprobe`) 입력을 처리합니다.
   - QSA **Interleaved-MRoPE `(t, h, w)`** 위치 인코딩을 지원하며, OpenAI(`image_url`/`video_url`)와 Anthropic(`image`/`video`) API 모두 호환됩니다.
   - Dense BF16 비전 가중치(`EXL3-24GB`)뿐 아니라 **EXL3 6-bpw 양자화 비전 가중치(`MACaQ-R-EXL3`)**까지 기동 시 CPU에서 자동 디양자화해 로드합니다.

---

## 추천 모델

- **메인 모델 (24 GB 전용 EXL3)**:
  - [Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB)
    - 평균 **4.24 bpw** (`mcg` 코드북): `lm_head`, GDN/QSA 어텐션, `shared_expert` 전부 **8 bpw** 유지 / 라우팅 MoE 4 bpw / MTP 3 bpw
  - [janghaneul/Qwen4-35B-A3B-MACaQ-R-EXL3](https://huggingface.co/janghaneul/Qwen4-35B-A3B-MACaQ-R-EXL3)
    - 평균 **4.75 bpw** (`4.68` 타깃, `mul1` 코드북): 4/5/6/8 bpw 혼합 비트, `head_bits: 8`, `mtp_bits: 5` — `--vram-arena-mib 22528` + **하이브리드 롤링 KV** 조합으로 **262K 문맥** 운용에 최적
- **(선택) 다국어/한국어 보정 LoRA**: [LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) (`r=37`, 17.7 MiB)
- **(선택) PHOTON v3 어댑터**: [catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold](https://huggingface.co/catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold) (`photon_qwen4_adapter_v3.hfp`, 112.5 MiB)

---

## RX 7900 XTX 실측 벤치마크

*환경: AMD Radeon RX 7900 XTX (24 GB, 순정), Intel Core i9-14900KF, 94 GiB RAM, Linux, ROCm 10.1 / Clang 24, `--mtp --vram-arena-mib 21504` (Prefix Ring 24 GiB ON, Q8 PLE)*

### 속도
| 항목 | 측정 조건 | 결과 |
| :--- | :--- | ---: |
| **프리필 (원본 1× 콜드)** | 42.6K uncached, `thinking=off` | **2,185 – 2,199 tok/s** |
| **프리필 (`--photon` Mode A 콜드)** | 34.8K / 137.4K uncached (33% 깊이 바늘 찾기 100%) | **6,562 / 9,343 tok/s** (5.3초 / 14.7초) |
| **프리필 (Prefix Ring 캐시 히트)** | 17.5K (`16,384` 캐시 + `1,150` 신규) | **661 ms TTFT** *(실효 26.5K tok/s)* |
| **디코드 — 코드 (LRU Cache)** | 짧은 ctx (`42` in / `160` out), `T=0`, `thinking=off` | **152.2 tok/s** *(LoRA ON: 148.6)* |
| **디코드 — 코드 (Fibonacci)** | 짧은 ctx (`40` in / `160` out), `T=0`, `thinking=off` | **139.8 tok/s** |
| **디코드 — 한국어 5줄 요약** | 짧은 ctx (`48` in / `160` out), `T=0`, `thinking=off` | **122.8 tok/s** *(LoRA ON: 115.5)* |
| **디코드 — 롱 컨텍스트** | 실사용 `pi` 코딩 세션 (`45.6K` / `137K` ctx) | **105.3 / 55–83 tok/s** |

### 품질 검증 (동일 HF BF16 기준 KLD 비교 & CRUXEval-O)

**1. HF BF16 원본 대비 품질 비교** *(동일 4×512 윈도우 = 2,044토큰, 전체 248K vocab, `KL(ref || cand)`, BF16 기준 PPL `3.657`)*

| 모델 | 양자화 / 포맷 | 평균 KLD | P95 KLD | PPL | Top-1 일치율 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Unsloth `UD-Q8_K_XL`** | GGUF Q8 (~36 GB+) | 0.0404 | 0.0881 | 3.667 | 95.89% |
| **`janghaneul/Qwen4-35B-A3B-MACaQ-R-EXL3`** *(신규)* | EXL3 4.75 bpw (`mul1`) | **0.0457** | **0.1395** | **3.679** | **95.16%** |
| **`Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB`** *(기존)* | EXL3 4.24 bpw (`mcg`) | 0.0546 | 0.1651 | 3.677 | 94.52% |
| **GSQ-RCO `IQ3_XXS`** | GGUF IQ3_XXS | 0.1320 | 0.4970 | 3.525 | 90.46% |

*(참고: `Mia-AiLab` 4.24 bpw의 `bf16_ref_32k.kld` 32,752토큰 INT8 KV + Q8 PLE 기준은 Mean KLD `0.001065`, P95 `0.000482`, Top-1 `99.707%`, PPL `1.0622` vs BF16 `1.0618`)*

**2. CRUXEval-O 벤치마크**
- **`janghaneul/Qwen4-35B-A3B-MACaQ-R-EXL3`** (하이브리드 롤링 KV):
  - 비추론 `T=0.0` (800문항): **63.25%** (506/800)
  - 비추론 권장 (200문항): **66.50%** (133/200)
  - 추론 권장 (200문항): **95.00%** (190/200)
- **`Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB`** (`--mtp --lm-head-lora`):
  - 비추론 `T=0.0` (200문항): **60.50%** (121/200)
  - 비추론 권장 (200문항): **62.00%** (124/200)
  - 추론 권장 (200문항): **95.50%** (191/200, 총 5.85분)

---

## 설치 및 실행 (Linux x86_64 + ROCm)

### 1단계: 저장소 클론 및 모델 다운로드

```bash
git clone https://github.com/thanhlove23/nefon-7900xtx.git
cd nefon-7900xtx/nefon

# 모델 선택 다운로드 (둘 중 하나 또는 둘 다)
# (A) 신규 추천: MACaQ-R-EXL3 (4.75 bpw, 하이브리드 롤링 KV 262K 추천)
hf download janghaneul/Qwen4-35B-A3B-MACaQ-R-EXL3 \
  --local-dir ./models/Qwen4-35B-A3B-MACaQ-R-EXL3

# (B) 기존 24GB 모델: EXL3-24GB (4.24 bpw, 표준 Prefix Ring 218K 추천)
hf download Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB \
  --local-dir ./models/Qwen4-35B-A3B-EXL3-24GB

# (선택) PHOTON v3 어댑터 (하이브리드 롤링 KV 및 8x 프리필 가속에 필요)
hf download catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold \
  photon_qwen4_adapter_v3.hfp \
  --local-dir ./models/nefon-adapters

# (선택) 다국어/한국어 보정 LoRA
hf download LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA \
  --local-dir ./models/Qwen4-35B-A3B-Multilingual-Fix-LoRA
```

### 2단계: 빌드 (RX 7900 XTX / `gfx1100`)

```bash
ROCM_PATH=/opt/rocm cmake -B build -DCMAKE_BUILD_TYPE=Release -DNEFON_USE_HIP=ON -DNEFON_HIP_ARCH=gfx1100
cmake --build build --target nefon-serve -j$(nproc)
```

### 3단계: 실행 (용도별 2가지 모드)

#### A. 하이브리드 롤링 KV 모드 (`MACaQ-R-EXL3` / 262K 문맥 / 64K 원본 Tail)
- 최근 64K 토큰은 원본 정밀도로 유지하고 오래된 KV는 VRAM에서 8:1 압축합니다. (24 GiB Prefix Ring 대신 직전 프롬프트 1건 RAM 체크포인트 사용)

```bash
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

#### B. 표준 모드 (`EXL3-24GB` / 24 GiB Prefix Ring 멀티세션 캐시)
- 여러 대화·에이전트 탭을 오갈 때 24 GiB Prefix Ring 프롬프트 캐시가 필요하면 `--photon-rolling-kv` 없이 실행합니다.

```bash
./build/nefon-serve \
  --model ./models/Qwen4-35B-A3B-EXL3-24GB \
  --model-id Qwen4-35B-A3B-EXL3-24GB \
  --mtp \
  --lm-head-lora ./models/Qwen4-35B-A3B-Multilingual-Fix-LoRA \
  --photon ./models/nefon-adapters/photon_qwen4_adapter_v3.hfp \
  --vram-arena-mib 21504 \
  --host 127.0.0.1 --port 8902
```

---

## 하이브리드 롤링 KV 모드 & 신규 옵션 안내

### 1. 하이브리드 롤링 KV 모드 동작 방식
- **학습 기반 하이브리드 (`--photon <경로> --photon-mode-b --photon-rolling-kv`)**:
  - 오래된 프롬프트는 PHOTON Mode B로 `8:1` 압축해 VRAM에 넣고, 최근 `--rolling-kv-tail` (기본 **65,536 토큰**) 구간은 일반 프리필(원본 정밀도)로 유지합니다.
  - 대화가 길어져 tail 밖으로 밀려난 KV는 `2,048`토큰 단위로 `256`슬롯 압축 청크로 말아 넣습니다.
  - **24 GiB Prefix Ring과 동시 사용 불가**: 하이브리드 롤링 KV를 켜면 **24 GiB Prefix Ring 프롬프트 캐시는 비활성화**됩니다. 대신 **직전 프롬프트 1건의 압축 KV + 모델 상태만 RAM 체크포인트로 보관**해 동일 접두사 후속 요청을 수십 ms 만에 이어서 처리합니다 (`--no-prefix-ring` 시 체크포인트도 비활성화). 멀티세션 Prefix Ring 캐시가 필요할 때는 `--photon-rolling-kv`를 끄고 기존 KV 캐시 모드를 사용하세요.
- **롤링 전용 모드 (`--photon-rolling-kv` 단독 사용, `--photon` 미사용)**:
  - `.hfp` 어댑터 없이 일반 프리필만 수행한 뒤, tail을 넘어간 오래된 KV만 Mode B 평균 풀링으로 8:1 압축합니다 (`--photon-mode-b`/`--tier2-kv`/`--dfly2`와 동시 사용 불가).

### 2. 새로 추가된 주요 CLI 옵션

| 옵션 | 기본값 | 설명 |
| :--- | :--- | :--- |
| `--photon-rolling-kv` | *(꺼짐)* | VRAM 내 롤링 KV 압축 활성화 (오래된 KV를 8:1 압축, `--photon`과 함께 쓰려면 `--photon-mode-b` 필수) |
| `--rolling-kv-tail <tok>` | `65536` | 원본 정밀도로 유지할 최근 KV tail 길이 (prefill chunk 이상이어야 함) |
| `--photon-threshold <tok>` | `16384` | PHOTON 압축을 발동할 최소 신규(미캐시) 토큰 수 |
| `--prefill-profile <이름>` | *(기존 방식)* | `default`, `lossless`, `photon-dsa`, `photon-dsa-fast` 선택 (Mode A 전용 DSA 프로파일) |
| `--lm-head-lora <dir>` | *(꺼짐)* | `lm_head` 타깃 PEFT LoRA 로드 (`adapter_model.safetensors`) |
| `--cap-max-tokens <tok>` | `131072` | 요청 `max_tokens`의 서버 최대 허용 상한 |
| `--no-vision` | *(비전 켜짐)* | 비전 타워 로드 비활성화 (이미지/비디오 요청 시 HTTP 400 반환) |
| `--vision-max-pixels` / `--vision-min-pixels` | `589824` / `65536` | 이미지 리사이즈 픽셀 상한/하한 (작은 글씨 OCR 시 min 상향 가능) |
| `--vision-video-fps` / `--vision-video-side` | `2.0` / `448` | 비디오 샘플링 FPS 및 프레임 긴 변 해상도 |
| `--vision-max-attachments` | `16` | 단일 요청당 허용 이미지/비디오 첨부 개수 상한 |
| `--vision-allow-http` / `--vision-allow-local-files` | *(꺼짐)* | 기본 `data:` URI 외 HTTP(S) URL 또는 로컬 경로 허용 여부 |

### 3. 하이브리드 모드 실행 예시 (262K 문맥 / 64K 원본 Tail — `MACaQ-R-EXL3`)

```bash
hf download janghaneul/Qwen4-35B-A3B-MACaQ-R-EXL3 \
  --local-dir ./models/Qwen4-35B-A3B-MACaQ-R-EXL3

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

## 주의사항 및 제한

- **전용 엔진**: **Qwen4-35B-A3B EXL3 전용**입니다 (텍스트 + 이미지/비디오 멀티모달 지원, 타 모델·레이어 CPU 오프로딩 미지원).
- **하드웨어 요구사항**: **24 GB 이상 GPU 필수**, 호스트 RAM **64 GB 이상 권장** (32 GB RAM 환경에서는 `--no-prefix-ring` 추가).
- **`--photon` 주의점**: 8토큰을 1개로 합치는 **손실 압축**이므로, 100% 무손실 정밀 디버깅이 필요할 때는 `--photon`을 끄거나 `--photon-threshold 32768` 등으로 임계값을 높여 쓰세요.
- **`--tier2-kv` 주의점**: 호스트 RAM 20 GiB를 추가로 점유하며, 200K+ VRAM 한계를 초과해 스필오버가 시작되면 PCIe 대역폭 한계로 디코드 속도가 떨어집니다 (OOM 방지 안전망 용도).

자세한 영문 문서 및 전체 CLI 플래그는 [README.md](README.md)와 [nefon/README.md](nefon/README.md)를 참고하세요.
