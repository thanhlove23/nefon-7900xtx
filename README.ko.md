# Nefon — RX 7900 XTX (`v0.5.7`)

**언어**: [English](README.md) | **한국어**

[catonooka/nefon](https://github.com/catonooka/nefon) 포크로 AMD Radeon RX 7900 XTX (`gfx1100`, 24 GB)를 대상으로 합니다. [MACaQ-R-EXL3](https://huggingface.co/janghaneul/Qwen4-35B-A3B-MACaQ-R-EXL3)와 [Mia AI (Mia-AiLab) EXL3 24GB](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB)를 지원합니다. 두 모델은 코드북이 달라 각각 빌드해야 합니다.

## [v0.5.7 변경 사항](https://github.com/thanhlove23/nefon-7900xtx/releases/tag/v0.5.7)

MACaQ-R에서 MTP를 켜고 모델 제공 설정과 새 서버 기본값을 비교한 결과, 종합 디코딩 속도는 **129.54 → 163.26 tokens/s (+26.0%)**였습니다. 새 설정에서 MTP OFF 대비 ON은 **+40.32%**입니다. [작업별 성능표 및 측정 조건](docs/v0.5.7.md)

Qwen4용 [샘플링 기본값](#샘플링-기본값)과 JSON·도구 호출 문법 제약을 추가하고 UTF-8 응답과 종료 처리를 개선했습니다. 실행기 이름은 `nefon-0428`과 `nefon-0428-mia`를 유지합니다.

## v0.4.28 변경 사항

**[설정 파일 해설](CONFIG.ko.md) · [채택·기각·보류 근거](docs/v0.4.28.md) · [GitHub 릴리스](https://github.com/thanhlove23/nefon-7900xtx/releases/tag/v0.4.28)**

이번 버전은 [#49](https://github.com/catonooka/nefon/pull/49)의 짧은 GaaD-lite와 [#60](https://github.com/catonooka/nefon/pull/60)의 샘플러·HIP 검증 그래프 수정을 적용했습니다. 본체가 XML 도구 초안을 최대 5토큰까지 검증합니다. 샘플러 작업 공간 상한은 32MiB로 늘었고 그래프 메모리 할당에 실패하면 일반 실행으로 복귀합니다.

MACaQ에서 한국어 단일 지정 도구를 호출하는 17,360토큰 입력에서 프리픽스를 재사용했을 때 전체 응답 시간 중앙값은 greedy **892 → 778ms**, 온도 0.6 **1,156 → 906ms**였습니다. 조건별 5회 측정했습니다. 일반 요청의 토큰은 25/25, 지정 도구명과 인자는 10/10 일치했습니다. 샘플링 시 내부 추론은 달라질 수 있고 두 번째 도구 호출 누락은 아직 해결되지 않았습니다.

실측으로 제외한 5개 변경과 호환성·검증 부족으로 보류한 변경을 [판정표](docs/v0.4.28.md)에 구분했습니다. 예를 들어 NanoSpec은 17K warm에서 22.4% 느려졌고, STATETIER INT8은 상태 슬롯을 44개에서 160개로 늘렸지만 출력 형식 지시를 놓쳤습니다.

## 주요 개선

- MACaQ mul1 빌드와 별도로 Mia MCG 코드북을 지원합니다.
- gfx1100에서 KVarN K4V4·K4V2 캐시, MTP 추측 디코딩, 프리픽스 캐시 복원을 지원합니다.
- VRAM arena 자동 크기 조절, OpenAI 채팅 및 Anthropic Messages API를 지원합니다.
- 한국어 문맥에 맞춰 MTP 후보를 선택합니다.

## 샘플링 기본값

OpenAI와 Anthropic API에서 생략한 항목은 `temperature / top_p / top_k` 순으로 MACaQ는 `0.7 / 0.8 / 20`, Mia는 `0.6 / 0.95 / 64`를 사용합니다. 웹 UI에서 비워 둔 항목도 같습니다. 요청에서 직접 지정한 값(예: `temperature=0`)은 우선 적용됩니다.

## 출력 형식 제약 (Qwen4 백포트)

`/v1/chat/completions`와 `/v1/messages`의 일반 응답 및 스트리밍에서 `response_format`을 지정합니다. 예: `{"response_format":{"type":"json_object"}}` 또는 `{"response_format":{"type":"json_schema","json_schema":{"name":"result","schema":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}}}}`.

- `NEFON_TOOL_GRAMMAR=1 ./nefon-0428`은 `tool_choice`로 호출을 강제한 경우에만 XML 문법을 사용합니다. 자동 도구 선택은 그대로입니다. JSON 제약과 강제 도구 호출을 동시에 요청하면 400을 반환합니다.
- 제약 요청은 기본적으로 thinking, MTP, GaaD, 배치를 끕니다. `NEFON_CONSTRAINED_GRAMMAR=0`으로 모든 제약을 끕니다. 환경변수는 Mia에도 동일하게 적용됩니다.
- 실험 옵션 `NEFON_CONSTRAINED_MTP=1`은 `temperature=0`이고 `stop`/`stop_sequences`를 지정하지 않은 제약 요청에서 네이티브 MTP를 허용합니다. GPU 검증 결과 중 문법에 맞는 부분만 사용하며 첫 토큰부터 어긋나면 CPU에서 마스크를 적용해 다시 선택합니다. 출력 한도에 도달하면 JSON이 잘릴 수 있습니다.
- [업스트림 #76](https://github.com/catonooka/nefon/pull/76)의 부분 지원입니다. 중첩은 12단계, 객체별 속성·문자열 enum·도구·도구별 인자는 각각 최대 64개입니다. 문자열 길이는 바이트 기반이며 숫자 범위 등 미지원 조건은 별도 검증하세요. 출력 한도나 stop으로 잘린 응답은 불완전할 수 있습니다.

## 빠른 시작

저장소 루트에서 사용할 모델의 명령만 실행하세요. 두 모델은 서로 다른 빌드 폴더를 사용하므로 함께 설치할 수 있습니다.

- 다운로드에는 Hugging Face CLI(`hf`)가 필요합니다.
- 빌드에는 CMake 3.24 이상, OpenMP를 지원하는 C++20 컴파일러, PCRE2 개발 패키지, ROCm HIP과 hipBLAS가 필요합니다.
- 실행 환경은 Linux, RX 7900 XTX 한 장, Bash, Python 3, `flock`, `ss`입니다.

### Mia

Mia 가중치와 토크나이저를 받은 뒤 MCG 코드북으로 빌드합니다. 두 번째 다운로드는 MACaQ 저장소에서 `tiktoken.model` 한 파일만 가져옵니다.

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

토크나이저가 포함된 MACaQ 가중치를 받은 뒤 MUL1 코드북으로 빌드합니다.

```bash
MODEL_DIR="$PWD/models/Qwen4-35B-A3B-MACaQ-R-EXL3"
hf download janghaneul/Qwen4-35B-A3B-MACaQ-R-EXL3 --local-dir "$MODEL_DIR"

cmake -S nefon -B nefon/build \
  -DNEFON_USE_HIP=ON -DNEFON_MCG=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_BUILD_TYPE=Release
cmake --build nefon/build --target nefon-serve -j"$(nproc)"
```

<a id="macaq-262k"></a>

## config.json으로 실행하기

**[config.json](config.json) · [설정 파일 해설](CONFIG.ko.md)**

저장소 루트의 `config.json`에서 사용할 모델의 경로를 위에서 다운로드한 폴더의 **절대 경로**로 바꾸세요. 같은 셸이라면 `echo "$MODEL_DIR"`로 마지막 다운로드 경로를 확인할 수 있습니다.

| 모델 | 설정할 키 | 적용값 확인 | 서버 시작 |
|---|---|---|---|
| Mia | `mia.path` | `./nefon-0428-mia --print-profile` | `./nefon-0428-mia` |
| MACaQ | `model.path` | `./nefon-0428 --print-profile` | `./nefon-0428` |

두 실행기는 캐시와 모든 성능 옵션을 공유합니다. 기본값은 `performance`, 본체·MTP K4V2, `opt_mask=1111`, `trim_mask=111`, GaaD ON입니다. 기본 문맥 길이는 262,144토큰이며 기본 주소 `http://127.0.0.1:8080`을 사용합니다. 공통 포트는 `config.json`의 `server.port`에서 변경합니다. 모델을 바꿀 때는 실행 중인 서버를 먼저 종료하세요. `--print-profile`은 서버를 띄우지 않고 적용할 설정을 표시합니다. 캐시 종류, 용량, 포트, 성능 옵션은 [항목별 해설](CONFIG.ko.md)에서 확인하세요.

## 기여자 및 라이선스

[catonooka/nefon](https://github.com/catonooka/nefon)을 기반으로 하며 [Qwen](https://github.com/QwenLM) 모델과 [ExLlamaV3](https://github.com/turboderp/exllamav3)의 EXL3 형식을 사용합니다. [기여자와 참고 자료](nefon/README.md#credits--acknowledgments)에서 자세한 내용을 확인할 수 있습니다.

코드는 [MIT 라이선스](LICENSE)로 배포합니다. 모델 가중치는 포함하지 않습니다.
