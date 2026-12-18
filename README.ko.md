# Loyal 6GB on Apple Silicon

[English](README.md) · **한국어**

[![소개 영상: 삼진 Metal 엔진의 동작 원리와 속도 (2분 44초)](media/loyal-6gb-metal-intro.jpg)](media/loyal-6gb-metal-intro.mp4)

▶ [소개 영상 보기 (2분 44초, 영어)](media/loyal-6gb-metal-intro.mp4): 비트 연산으로 삼진 가중치를 디코딩하는 방식과 M1 Max·M4 Pro에서 llama.cpp와 비교한 속도를 설명합니다.

[LoyalAI/loyal-6gb](https://huggingface.co/LoyalAI/loyal-6gb/tree/0508997ee518ecf7372cddf59200c83a694ab27f)를 Apple Silicon에서 실행하는 llama.cpp 포크입니다. Metal 백엔드는 원본 GGUF의 TQ1_0 삼진 가중치를 읽고, 한 토큰씩 생성할 때 비트 연산으로 내적을 계산합니다.

[기준 소스와 최적화 코드 비교](https://github.com/Beomi/loyal-6gb-metal/compare/5d1d395...33d4a04) · [Metal 커널](llama.cpp/ggml/src/ggml-metal/kernels/mul_mv.metal) · [서버](llama.cpp/tools/server) · [M4 Pro 측정 기록](benchmarks/m4-pro.json) · [M1 Max 측정 기록](benchmarks/m1-max.json)

## Metal 엔진 성능

M4 Pro에서 이 포크는 원본 Loyal GGUF로 **초당 33.57토큰**을 생성했습니다. 커뮤니티 Metal 커널 대비 **3.69배 (+269%)**, CPU 폴백을 사용하는 원본 llama.cpp 대비 **4.24배 (+324%)**입니다.

| 기기 · 측정 항목 (토큰/초) | 이 포크 | 커뮤니티 Metal¹ | 원본 llama.cpp · CPU 폴백 |
|---|---:|---:|---:|
| M4 Pro · 디코드 (TG128) | **33.57** | 9.09 | 7.92 |
| M4 Pro · 프롬프트 처리 (PP512) | **126.56** | 122.05 | 46.72 |
| M1 Max · 디코드² | **40.52** (TG128) | 14.68 (최초 커널, 참고용) | 4.59 (폴백) |

¹ M4 Pro에서는 세 빌드 모두 llama.cpp b12886에 Loyal 필수 패치를 적용하고 추측 디코딩 없이 각 항목을 5회 측정했습니다. [커뮤니티 Metal 빌드](benchmarks/m4-pro-community.json)에는 [Balint Kardos의 TQ1_0 패치](https://github.com/ggml-org/llama.cpp/commit/dc9a926adee71938cdde1d440aef54778fc1cd3f)를 추가했습니다. [원본 llama.cpp](benchmarks/llama-cpp-baseline.json)는 Metal에서 지원하지 않는 TQ1_0 연산을 CPU에서 처리합니다.

² M1 Max 행은 측정 조건이 다른 과거 기록입니다. 최초 Metal 커널과 CPU 폴백은 입력 33토큰, 출력 24토큰으로 측정했고, 최초 커널의 정확한 리비전은 확인되지 않았습니다. [이 포크의 수치](benchmarks/m1-max.json)는 열 상태가 정상일 때 TG128을 5회 측정한 평균입니다.

## 빌드와 실행

Apple Silicon Mac에 Xcode Command Line Tools, CMake, Python 3가 필요합니다. 모델을 다운로드하려면 Hugging Face CLI(`hf`)를 설치하세요. 아래 명령은 저장소 최상위에서 실행합니다.

### 1. 엔진 빌드

```sh
./build.sh
python3 validation/check-penalties.py llama.cpp
python3 validation/check-top-k.py llama.cpp
```

[build.sh](build.sh)는 [웹 UI 체크섬](vendor/SHA256SUMS)을 검증하고 Metal, Accelerate, 네이티브 CPU 최적화를 켜서 Release 모드로 빌드합니다. 실행 파일은 `llama.cpp/build/bin/`에 생성됩니다. 샘플러 검사와 CPU 및 Metal의 TQ1_0 검사도 실행합니다.

### 2. 모델 다운로드와 검증

```sh
hf download LoyalAI/loyal-6gb loyal-6gb.gguf --revision "$(cat model/REVISION)" --local-dir model
(cd model && shasum -a 256 -c SHA256SUMS)
```

GGUF 파일 크기는 6.16GB입니다. 실행할 때는 변환한 가중치, KV 캐시, 순환 상태와 임시 버퍼를 위한 메모리가 추가로 필요합니다.

### 3. 로컬 서버 실행

```sh
GGML_METAL_TQ1_POPCOUNT=1 GGML_METAL_TQ1_VERIFY=1 \
  ./llama.cpp/build/bin/llama-server \
  --model model/loyal-6gb.gguf --alias loyal --ctx-size 262144 \
  --gpu-layers 99 --flash-attn on --jinja --reasoning-format deepseek \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 1.5 \
  --ubatch-size 256 --host 127.0.0.1 --port 18080
```

위 명령은 IPv4 루프백에서만 연결을 받습니다. 이미 18080 포트에서 Loyal을 실행 중이라면 서버 시작 단계를 건너뛰세요. 다른 터미널에서 `loyal` 모델에 요청을 보내 볼 수 있습니다.

```sh
curl --noproxy '*' -fsS http://127.0.0.1:18080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"loyal","messages":[{"role":"user","content":"What is 8 times 7?"}],"chat_template_kwargs":{"enable_thinking":false},"max_tokens":64}'
```

위 예시는 짧은 답변을 받기 위해 추론을 끕니다. 추론 예산을 제한하려면 `chat_template_kwargs` 필드를 `"reasoning_budget_tokens": 256`으로 바꾸고 본문을 생성할 여유가 있도록 `max_tokens`를 늘리세요. 서버는 호환되는 상태가 남아 있으면 프롬프트의 공통 앞부분을 재사용합니다.

## Metal 백엔드 동작 원리

### 가중치 압축

삼진 가중치 다섯 개의 조합은 243가지라 1바이트에 담을 수 있습니다. [압축 커널](llama.cpp/ggml/src/ggml-metal/kernels/mul_mv.metal)은 같은 입력 열에서 이웃한 출력 행 다섯 개를 묶고, 256개 열마다 원래 FP16 배율 다섯 개를 보존합니다. 원본 GGUF는 그대로 유지합니다.

### 단일 토큰 디코드

활성값을 대칭 8비트 정수로 변환합니다. 가중치가 0이면 AND로 제외하고, 음수이면 XOR로 부호를 반전합니다. 비트 평면 여덟 개에서 1의 개수를 세어 정수 내적을 계산합니다. 배율 적용과 정규화에는 부동소수점 연산을 사용합니다.

### 후보 검증

단일 토큰 디코드와 여러 후보를 검증하는 경로가 압축된 가중치와 Q3_K 출력 캐시를 공유합니다. 순환 상태 저장, 정규화, 아다마르 변환, 입력 양자화의 일부를 합쳤습니다. 선택적 DFlash2 초안 모델이 제안한 토큰은 Loyal이 검증합니다.

## 엔진 측정 상세

[M4 Pro](benchmarks/m4-pro.json)는 20코어 GPU와 48GiB 통합 메모리, [M1 Max](benchmarks/m1-max.json)는 32코어 GPU와 64GiB 통합 메모리를 갖췄습니다. 두 기기는 따로 측정했고 발열 조건은 동일하게 통제하지 않았습니다.

PP512는 512토큰 프롬프트 처리 속도, TG128은 128토큰 생성 속도입니다. 기본 수치는 5회 평균이며 연속 부하 직후 두 세트는 각각 3회 평균입니다. M1 Max의 40.52토큰/초는 열 상태가 정상일 때 측정했습니다.

아래 배수와 증가율은 M1 Max 원본의 CPU 폴백 기록(디코드 4.59토큰/초, 프롬프트 처리 9.40토큰/초)을 공통 기준으로 계산했습니다. 작업과 기기 차이도 반영된 수치입니다.

| 측정 항목 (토큰/초) | M4 Pro | M1 Max |
|---|---:|---:|
| llama-bench PP512 | 126.56<br>13.46배 (+1,246%) | — |
| llama-bench TG128 | 33.57<br>7.31배 (+631%) | 40.52<br>8.83배 (+783%) |
| 연속 부하 직후 TG128 1 | — | 27.00<br>5.88배 (+488%) |
| 연속 부하 직후 TG128 2 | — | 24.69<br>5.38배 (+438%) |

```sh
GGML_METAL_TQ1_POPCOUNT=1 GGML_METAL_TQ1_VERIFY=1 \
  ./llama.cpp/build/bin/llama-bench -m model/loyal-6gb.gguf -ngl 99 -fa on -t 8 -p 512 -n 128 -r 5
```

### M1 Max 기준 측정값

llama.cpp b12886(`1f1e6cb`)에 [Loyal 필수 패치](model/runtime/llama-cpp-explicit-post.patch)를 적용하고 CPU 스레드 8개, 컨텍스트 262,144토큰으로 실행했습니다. 각 방식으로 한 번씩 요청했고 디코드 속도에서 첫 토큰을 제외했습니다. 최초 TQ1_0 Metal 커널 적용 후 디코드 속도는 Metal 폴백 대비 **3.20배(+220%)**가 됐습니다.

| M1 Max 실행 방식 | 프롬프트 처리 (토큰/초) | 디코드 (토큰/초) | 토큰당 지연 시간 | 전체 소요 시간 |
|---|---:|---:|---:|---:|
| 최적화 전 CPU | 9.19 | 7.53 | 132.73 ms | 6.64초 |
| **최적화 전 Metal (CPU 폴백)** | **9.40** | **4.59** | 217.95 ms | 8.52초 |
| 최초 TQ1_0 Metal 커널 | 55.83 | 14.68 | 68.10 ms | 2.16초 |

### M4 Pro에서 CPU 폴백 대비 성능

M4 Pro에서 [필수 패치만 적용한 빌드](benchmarks/llama-cpp-baseline.json)로 각 작업을 다시 측정했습니다. 아래 배수는 각 작업의 M4 Pro 최적화 전 속도를 기준으로 계산했습니다. 최적화 전 HTTP 요청은 각 1회 실행했습니다. 단위는 토큰/초입니다.

- **PP512** 46.72 → 126.56 (2.71배, +171%)
- **TG128** 7.92 → 33.57 (4.24배, +324%)
- **혼합 작업** 8.08 → 34.42 (4.26배, +326%)
- **짧은 Python 함수** 8.57 → 33.39 (3.89배, +289%)

## DFlash2 추가 측정 결과

DFlash2의 효과는 짧은 Python 함수에서 가장 컸습니다. 혼합 작업에서는 M4 Pro가 34.42에서 39.23토큰/초로 빨라졌고, M1 Max는 29.87에서 27.99토큰/초로 느려졌습니다.

‘끔’과 ‘켬’은 DFlash2 사용 여부입니다. 배수와 증가율은 위와 같이 M1 Max CPU 폴백 기록(4.59토큰/초)을 기준으로 합니다.

| 작업 (토큰/초) | M4 Pro 끔 | M1 Max 끔 | M4 Pro 켬 | M1 Max 켬 |
|---|---:|---:|---:|---:|
| **짧은 Python 함수** | **33.39**<br>7.27배 (+627%) | **28.34**<br>6.17배 (+517%) | **79.69**<br>17.36배 (+1,636%) | **56.71**<br>12.36배 (+1,136%) |
| **혼합 작업 종합 (아래 4개)** | **34.42**<br>7.50배 (+650%) | **29.87**<br>6.51배 (+551%) | **39.23**<br>8.55배 (+755%) | **27.99**<br>6.10배 (+510%) |
| Python 코드와 설명 | 34.89<br>7.60배 (+660%) | 42.00<br>9.15배 (+815%) | 49.84<br>10.86배 (+986%) | 27.72<br>6.04배 (+504%) |
| 수학 문제 풀이 | 34.57<br>7.53배 (+653%) | 26.54<br>5.78배 (+478%) | 50.80<br>11.07배 (+1,007%) | 37.16<br>8.10배 (+710%) |
| 한국어 설명 | 34.76<br>7.57배 (+657%) | 27.75<br>6.05배 (+505%) | 32.48<br>7.08배 (+608%) | 24.90<br>5.42배 (+442%) |
| 영어 설명 | 33.50<br>7.30배 (+630%) | 27.49<br>5.99배 (+499%) | 31.83<br>6.93배 (+593%) | 25.15<br>5.48배 (+448%) |

M4 Pro 자체 CPU 폴백 대비 DFlash2를 켠 속도는 혼합 작업에서 4.85배(+385%), 짧은 Python 함수에서 9.29배(+829%)였습니다.

- **HTTP 측정.** 두 서버 모두 66개 레이어를 전부 GPU에 배치하고 컨텍스트 262,144토큰을 슬롯 4개에 나눠 할당했습니다. 추론을 끄고 한 번에 하나씩 요청했습니다. 각 응답의 첫 토큰을 제외한 총 토큰 수를 서버 디코드 시간의 합으로 나눴습니다. 혼합 작업은 모두 256토큰 제한에 도달했습니다. 짧은 함수 6개는 모드별로 각각 3회 생성했고, M1 Max에서 DFlash2를 끈 경우만 각각 1회 생성했습니다. 코드 정확성과 전체 컨텍스트를 채운 상태의 성능은 검증하지 않았습니다.
- **M4 Pro.** 프롬프트 캐시를 끄고 작업마다 두 모드의 실행 순서를 바꿨습니다. 초안 토큰 채택률은 짧은 함수 94.1%, 혼합 작업 53.4%였습니다(코드 59.8%, 수학 58.2%, 한국어 30.3%, 영어 36.3%). 짧은 함수는 모드별 18건 모두 512토큰 이내에 생성을 마쳤습니다. 프롬프트 처리까지 포함한 총 소요 시간은 DFlash2를 끄면 49.63초, 켜면 27.69초였습니다. 초안 모델을 로드하지 않고 별도로 측정한 혼합 작업 속도는 34.40토큰/초였습니다.
- **M1 Max 추론 테스트.** 별도로 추론을 켠 두 요청은 모두 2,048토큰을 추론에 쓰고 본문 없이 끝났습니다. 추론 예산을 256토큰으로 제한하자 두 요청 모두 답변을 생성했습니다.

## 관련 가이드

- [macOS 배포 가이드 (launchd, Tailscale, DFlash2)](deployment/README.ko.md)
- [Codex CLI와 Claude Code 연동](cli/README.ko.md)

## 출처

- [ggml-org/llama.cpp b12886](https://github.com/ggml-org/llama.cpp/tree/1f1e6cb26a478c772d8d1c1d456f62ecd1a3be6c)의 [MIT 라이선스](llama.cpp/LICENSE)를 유지한 소스 스냅샷입니다. 업스트림 CI 워크플로와 GGUF 어휘 테스트 파일은 제외했습니다. 이 저장소에서 빌드하면 포크의 Git 해시가 표시됩니다.
- 모델 제작사의 [명시적 변환 패치](model/runtime/llama-cpp-explicit-post.patch)는 이미 코드에 반영되어 있습니다. [모델 라이선스](model/LICENSE)와 리비전 및 해시를 보관합니다.
- Metal 작업은 Balint Kardos의 [PR 34953](https://github.com/ggml-org/llama.cpp/pull/34953)과 [dc9a926](https://github.com/ggml-org/llama.cpp/commit/dc9a926adee71938cdde1d440aef54778fc1cd3f)을 바탕으로 로컬 최적화와 검사를 추가했습니다.
- 웹 UI는 [ggml-org/llama-ui](https://huggingface.co/buckets/ggml-org/llama-ui)의 검증된 정적 배포 파일입니다. 선택적 초안 모델은 [z-lab/Qwen3.8-27B-DFlash2-GGUF](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF/tree/2d9571f8ce46e151f61c6499c99dee6079e1d610)에서 받습니다.
