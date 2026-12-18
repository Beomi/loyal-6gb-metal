# Loyal 6GB on Apple Silicon

[English](README.md) · **한국어**

[LoyalAI/loyal-6gb](https://huggingface.co/LoyalAI/loyal-6gb/tree/0508997ee518ecf7372cddf59200c83a694ab27f)를 Apple Silicon에서 실행하는 llama.cpp 포크입니다. Metal 백엔드는 원본 GGUF의 TQ1_0 삼진 가중치를 읽고, 한 토큰씩 생성할 때 비트 연산으로 내적을 계산합니다.

[기준 소스와 최적화 코드 비교](https://github.com/Beomi/loyal-6gb-metal/compare/5d1d395...33d4a04) · [Metal 커널](llama.cpp/ggml/src/ggml-metal/kernels/mul_mv.metal) · [서버](llama.cpp/tools/server) · [M4 Pro 측정 기록](benchmarks/m4-pro.json) · [M1 Max 측정 기록](benchmarks/m1-max.json)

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

## M4 Pro 측정 결과

20코어 GPU와 48GiB 통합 메모리를 갖춘 M4 Pro에서 **DFlash2를 켜면 짧은 Python 함수의 디코드 속도가 33.39토큰/초에서 79.69토큰/초로 2.39배 빨라졌습니다.** 수학 문제와 설명을 포함한 코드 생성도 빨라졌지만, 한국어와 영어로 개념을 설명하는 작업은 모두 느려졌습니다.

| HTTP 작업 | DFlash2 끔 (토큰/초) | DFlash2 켬 (토큰/초) | 초안 토큰 채택률 |
|---|---:|---:|---:|
| 짧은 Python 함수 6개, 각 3회 | 33.39 | **79.69** | 94.1% |
| **혼합 작업 종합 (아래 4개)** | **34.42** | **39.23** | **53.4%** |
| Python 코드와 설명 | 34.89 | 49.84 | 59.8% |
| 수학 문제 풀이 | 34.57 | 50.80 | 58.2% |
| 한국어 설명 | 34.76 | 32.48 | 30.3% |
| 영어 설명 | 33.50 | 31.83 | 36.3% |

같은 서버에 한 번에 하나씩 요청을 보내고, 작업마다 DFlash2를 켜고 끄는 순서를 바꿨습니다. 추론과 프롬프트 캐시를 끄고 컨텍스트 262,144토큰을 슬롯 4개에 나눠 할당했습니다. 속도는 각 응답의 첫 토큰을 제외한 총 토큰 수를 서버 디코드 시간의 합으로 나눠 계산했습니다. 혼합 작업은 모두 256토큰 제한에 도달했고, 짧은 함수는 모두 512토큰 이내에 생성을 마쳤습니다. 프롬프트 처리까지 포함해 짧은 함수 18건을 생성하는 데 DFlash2를 끄면 49.63초, 켜면 27.69초가 걸렸습니다. 생성 코드의 정확성은 검증하지 않았습니다.

초안 모델을 로드하지 않고 별도로 측정한 혼합 작업 속도는 34.40토큰/초였습니다. `llama-bench` 5회 평균은 512토큰 프롬프트 처리에서 **126.56토큰/초**, 128토큰 생성에서 **33.57토큰/초**였습니다. [측정 기록 보기](benchmarks/m4-pro.json)

## M1 Max 측정 결과

32코어 GPU와 64GiB 통합 메모리에서 99개 레이어를 요청해 66개 모두 GPU에 배치했습니다. 컨텍스트는 262,144로 설정했으며 전체 길이를 채우는 시험은 하지 않았습니다. **일반 단일 요청에서 50토큰/초는 달성하지 못했습니다.** 초안 모델을 사용한 짧은 Python 함수 생성은 평균 56.71토큰/초였습니다.

| 조건 | 디코드 토큰/초 |
|---|---:|
| 일반 혼합 4개 과제, 각 256토큰 | 29.87 |
| 같은 혼합 과제, 초안 사용 | 27.99 |
| 짧은 Python 함수 6개를 세 번 생성, 초안 사용 | 56.71 |
| 초안 없는 llama-bench, 열 상태 정상에서 128토큰씩 5회 평균 | 40.52 |
| 연속 부하 직후 llama-bench, 각 3회 평균 | 27.00 / 24.69 |

HTTP 수치는 순차 요청에서 첫 토큰을 제외한 총 토큰 수를 서버 디코드 시간 합계로 나눈 값입니다. 추론을 켠 두 요청은 모두 2,048토큰을 추론에 쓰고 본문 없이 끝났습니다. 추론 예산 256으로 다시 요청했을 때는 두 응답 모두 본문이 나왔습니다. 속도와 답변 품질은 별도로 확인해야 합니다.

```sh
GGML_METAL_TQ1_POPCOUNT=1 GGML_METAL_TQ1_VERIFY=1 \
  ./llama.cpp/build/bin/llama-bench -m model/loyal-6gb.gguf -ngl 99 -fa on -t 8 -p 0 -n 128 -r 5
```

## 관련 가이드

- [macOS 배포 가이드 (launchd, Tailscale, DFlash2)](deployment/README.ko.md)
- [Codex CLI와 Claude Code 연동](cli/README.ko.md)

## 출처

- [ggml-org/llama.cpp b12886](https://github.com/ggml-org/llama.cpp/tree/1f1e6cb26a478c772d8d1c1d456f62ecd1a3be6c)의 [MIT 라이선스](llama.cpp/LICENSE)를 유지한 소스 스냅샷입니다. 업스트림 CI 워크플로와 GGUF 어휘 테스트 파일은 제외했습니다. 이 저장소에서 빌드하면 포크의 Git 해시가 표시됩니다.
- 모델 제작사의 [명시적 변환 패치](model/runtime/llama-cpp-explicit-post.patch)는 이미 코드에 반영되어 있습니다. [모델 라이선스](model/LICENSE)와 리비전 및 해시를 보관합니다.
- Metal 작업은 Balint Kardos의 [PR 34953](https://github.com/ggml-org/llama.cpp/pull/34953)과 [dc9a926](https://github.com/ggml-org/llama.cpp/commit/dc9a926adee71938cdde1d440aef54778fc1cd3f)을 바탕으로 로컬 최적화와 검사를 추가했습니다.
- 웹 UI는 [ggml-org/llama-ui](https://huggingface.co/buckets/ggml-org/llama-ui)의 검증된 정적 배포 파일입니다. 선택적 초안 모델은 [z-lab/Qwen3.8-27B-DFlash2-GGUF](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF/tree/2d9571f8ce46e151f61c6499c99dee6079e1d610)에서 받습니다.
