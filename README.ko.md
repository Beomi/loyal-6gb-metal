# Loyal 6GB on Apple Silicon

[English](README.md) · **한국어**

[Pack-of-Pups 실행 안내](model/pack-of-pups/README.md#한국어)에서 전용 변환기와 비트 연산 MoE 커널 사용법을 확인할 수 있습니다. 아래 벤치마크는 Loyal 6GB 기준입니다.

[Loyal Puli 30B 실행 안내](model/loyal-puli-30b/README.md#한국어)에도 전용 변환기와 Metal popcount 사용법을 정리했습니다. Based on Loyal Puli 30B by [Loyal](https://loyal.ai). GGUF 비트 마스크로 변환했습니다.

https://github.com/user-attachments/assets/601463c0-63a2-4781-80ea-19d5349159f1

2분 44초 분량의 영어 소개 영상입니다. 비트 연산으로 삼진 가중치를 디코딩하는 방식과 M1 Max·M4 Pro에서 llama.cpp와 비교한 속도를 설명합니다 ([MP4](media/loyal-6gb-metal-intro.mp4)).

[LoyalAI/loyal-6gb](https://huggingface.co/LoyalAI/loyal-6gb/tree/0508997ee518ecf7372cddf59200c83a694ab27f)를 Apple Silicon에서 실행하는 llama.cpp 포크입니다. Metal 백엔드는 원본 GGUF의 TQ1_0 삼진 가중치를 읽습니다. 프리필은 삼진 가중치 4개씩 조회하는 방식으로, 한 토큰씩 생성할 때는 비트 연산과 popcount로 내적을 계산할 수 있습니다.

[기준 소스와 최적화 코드 비교](https://github.com/Beomi/loyal-6gb-metal/compare/5d1d395...f34be98) · [Metal 커널](llama.cpp/ggml/src/ggml-metal/kernels/mul_mv.metal) · [서버](llama.cpp/tools/server) · [M4 Pro 측정 기록](benchmarks/m4-pro.json) · [M1 Max 측정 기록](benchmarks/m1-max-nominal.json)

## Metal 엔진 성능

M4 Pro에서 이 포크는 원본 Loyal GGUF로 **초당 33.57토큰**을 생성했습니다. 커뮤니티 Metal 커널 대비 **3.69배 (+269%)**, CPU 폴백을 사용하는 원본 llama.cpp 대비 **4.24배 (+324%)**입니다.

| 기기 · 측정 항목 (토큰/초) | 이 포크 | 커뮤니티 Metal¹ | 원본 llama.cpp · CPU 폴백 |
|---|---:|---:|---:|
| M4 Pro · 디코드 | **33.57**<br>(4.2x) | 9.09<br>(1.1x) | 7.92 |
| M4 Pro · 프롬프트 처리 | **126.56**<br>(2.7x) | 122.05<br>(2.6x) | 46.72 |
| M1 Max · 디코드² | **43.83** | 14.68 | 4.59 |
| M1 Max · 프롬프트 처리² | **241.53** | — | — |

괄호 안은 같은 행의 원본 llama.cpp 대비 속도 배수입니다.

¹ M4 Pro에서는 세 빌드 모두 llama.cpp b12886에 Loyal 필수 패치를 적용하고 추측 디코딩을 껐습니다. 디코드는 TG128, 프롬프트 처리는 PP512로 각각 5회 측정한 평균입니다. [커뮤니티 Metal 빌드](benchmarks/m4-pro-community.json)에는 [Balint Kardos의 TQ1_0 패치](https://github.com/ggml-org/llama.cpp/commit/dc9a926adee71938cdde1d440aef54778fc1cd3f)를 추가했습니다. [원본 llama.cpp](benchmarks/llama-cpp-baseline.json)는 Metal에서 지원하지 않는 TQ1_0 연산을 CPU에서 처리합니다.

² [M1 Max 측정값](benchmarks/m1-max-nominal.json)은 비트 프리필을 켜고 macOS 열 상태가 `nominal`일 때 PP512와 TG128을 각각 새 프로세스에서 5회 측정한 평균입니다. 이전 Metal 커널과 CPU 폴백은 입력 33토큰, 출력 24토큰으로 측정해 조건이 다릅니다.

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
GGML_METAL_TQ1_POPCOUNT=1 GGML_METAL_TQ1_VERIFY=1 GGML_METAL_TQ1_BIT_PREFILL=1 \
  ./llama.cpp/build/bin/llama-server \
  --model model/loyal-6gb.gguf --alias loyal --ctx-size 262144 \
  --gpu-layers 99 --flash-attn on --jinja --reasoning-format deepseek \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 1.5 \
  --ubatch-size 512 --host 127.0.0.1 --port 18080
```

위 명령은 M1 Max에서 측정한 비트 프리필을 켭니다. 조회용 가중치 캐시에 최대 5.51GB를 추가로 사용하며 Q8 반올림에 따라 선택하는 토큰이 달라질 수 있습니다. FP16 프리필을 사용하려면 `GGML_METAL_TQ1_BIT_PREFILL=0`으로 바꾸세요. 한 토큰씩 생성할 때는 계속 popcount를 씁니다.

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

[M4 Pro](benchmarks/m4-pro.json)는 20코어 GPU와 48GiB 통합 메모리, [M1 Max](benchmarks/m1-max.json)는 32코어 GPU와 64GiB 통합 메모리를 갖췄습니다.

PP512는 512토큰 프롬프트 처리 속도, TG128은 빈 캐시에서 시작해 128번 한 토큰씩 처리한 속도입니다. M1 Max의 두 항목은 열 상태가 `nominal`일 때 각각 다섯 프로세스에서 측정한 평균입니다. 연속 부하 직후의 두 행은 정상 상태에서 초당 40.52토큰을 기록한 [이전 빌드의 3회 평균](benchmarks/m1-max.json)입니다.

이전 측정값에 표시한 배수와 증가율은 M1 Max CPU 폴백의 디코드 4.59토큰/초, 프리필 9.40토큰/초를 기준으로 계산했습니다.

| 측정 항목 (토큰/초) | M4 Pro | M1 Max |
|---|---:|---:|
| llama-bench PP512 | 126.56<br>13.46배 (+1,246%) | **241.53** |
| llama-bench TG128 | 33.57<br>7.31배 (+631%) | **43.83** |
| 연속 부하 직후 TG128 1 | — | 27.00<br>5.88배 (+488%) |
| 연속 부하 직후 TG128 2 | — | 24.69<br>5.38배 (+438%) |

M1 Max와 같은 조건으로 측정하려면 아래 두 명령을 각각 새 프로세스에서 5회 실행하세요.

```sh
GGML_METAL_TQ1_POPCOUNT=1 GGML_METAL_TQ1_VERIFY=1 GGML_METAL_TQ1_BIT_PREFILL=1 \
  ./llama.cpp/build/bin/llama-bench -m model/loyal-6gb.gguf -ngl 99 -fa on -t 8 -ub 512 -p 512 -n 0 -r 1
GGML_METAL_TQ1_POPCOUNT=1 GGML_METAL_TQ1_VERIFY=1 GGML_METAL_TQ1_BIT_PREFILL=1 \
  ./llama.cpp/build/bin/llama-bench -m model/loyal-6gb.gguf -ngl 99 -fa on -t 8 -ub 512 -p 0 -n 128 -r 1
```

### M1 Max의 실험용 비트 프리필

32코어 GPU를 갖춘 M1 Max에서 [열 상태가 정상인 5회 측정](benchmarks/m1-max-nominal.json)의 중앙값은 **새 입력 1,024토큰에 4.048초(초당 252.94토큰)**였습니다. 최고 속도는 초당 253.36토큰이었고 마지막 로짓 248,320개가 매번 일치했습니다. 초당 1,000토큰에 도달하려면 1.024초 안에 마쳐야 해서 입력 길이를 1,024토큰에서 더 늘리지 않았습니다.

별도 실험에서는 1,024토큰을 입력한 상태를 유지하며 매번 확률이 가장 높은 토큰을 골라 128토큰을 생성했습니다. 5회 중앙값은 프리필 초당 244.31토큰, 디코드 초당 34.89토큰이었습니다. 첫 디코드 준비와 토큰 선택을 포함한 합산 시간의 중앙값은 7.86초였고 5회 모두 같은 토큰을 생성했습니다.

아래 표는 각 설정을 별도로 새 프로세스 세 개에서 비교한 결과입니다. 마지막 열은 세 번의 실행에서 관측한 GPU 평균 클록의 범위입니다. popcount 방식은 측정 당시 GPU 클록이 낮아서 처리량 차이에 그 영향도 포함됩니다.

| Q8 활성값 처리 방식 | 워밍업 토큰 | 시간 중앙값 | 처리량 중앙값(토큰/초) | GPU 클록(MHz) |
|---|---:|---:|---:|---:|
| 4개씩 조회, 뱅크 분산 | 256 | 4.193초 | **244.21** | 1,274–1,296 |
| 4개씩 조회, 기존 순서 | 256 | 4.394초 | 233.03 | 1,292–1,296 |
| 비트 평면과 popcount | 256 | 12.641초 | 81.01 | 936–966 |
| 4개씩 조회, 뱅크 분산 | 0 | 4.474초 | 228.87 | 1,282–1,296 |
| 4개씩 조회, 기존 순서 | 0 | 4.513초 | 226.88 | 1,296 |
| 가중치를 투영마다 변환 | 256 | 4.484초 | 228.35 | 947–1,296 |

시퀀스 1개, 배치 1,024, 마이크로배치 512를 사용했습니다. 측정용 입력과 다른 토큰으로 워밍업한 뒤 KV 캐시와 순환 상태를 지웁니다. 배치 구성부터 GPU 동기화와 마지막 로짓 조회까지 시간을 쟀습니다. 모델 로딩, 토큰화, 생성 시간은 제외했습니다. 워밍업이 0인 두 행에는 최초 가중치 변환 시간도 포함됩니다.

전체 빌드 전에 같은 Metal 코드를 따로 연결해 새 프로세스 세 개로 확인한 중앙값은 초당 247.61토큰이었습니다. 이전 빌드에서는 GPU 평균 클록 1,296MHz에서 초당 248.57토큰을 기록했습니다. [측정 기록](benchmarks/m1-max-bit-prefill.json)에 각 실행의 시간과 클록, 커널 호출 수, 이전 빌드의 결과를 담았습니다.

#### 프리필 시간 분석

GPU에서 커널별로 시간을 따로 재니 핵심 조회 연산 794회에 3.667초, 나머지 커널에 0.486초가 걸렸습니다. 조회가 전체 커널 시간의 **88.3%**를 차지했습니다. 나머지 커널의 시간이 그대로이고 CPU 비용과 병렬 실행에 따른 시간 중복을 무시하면, 조회를 0.538초 안에 끝내야 목표에 도달합니다. 현재 조회 처리량의 약 6.8배가 필요합니다.

순환 상태는 토큰 순서대로 갱신하고 두 토큰의 출력을 모아서 씁니다. 긴 입력의 인과적 어텐션은 참조할 키가 많은 쿼리부터 시작합니다. GPU가 지원하고 입력이 64토큰 이상이면 순환층의 게이트 처리, 부호를 적용한 하다마드 변환, Q8 포장을 한 커널에서 처리합니다. 이 입력에서 GPU 호출이 94회 줄고 임시 버퍼의 누적 신규 할당량이 24MiB 줄었습니다.

개발 빌드에서 네 번에 걸쳐 같은 레이어끼리 교차 비교했을 때 세 변경으로 합계 약 30ms가 줄었습니다. 전체 프리필 시간의 편차는 그보다 컸습니다. 여덟 쌍 중 다섯 쌍에서 새 경로가 빨랐고, 쌍별 절감 시간 중앙값은 28ms였습니다. 세부 수치는 측정 기록의 `recurrent_prefill` 항목에 있습니다.

#### 비트 조회 방식

삼진 가중치 4개를 7비트 인덱스로 묶습니다. GPU가 비트 이동과 마스크로 인덱스를 꺼내 Q8 활성값의 부호 조합별 합 81개 중 하나를 읽습니다. 부호를 뒤집으면 합도 반대로 바뀌므로 두 채널씩 더한 값 14개로 조회표를 만들 수 있습니다. 32비트 덧셈 한 번에 두 토큰을 누적합니다. 256채널 합이 각 16비트 구간에서 0 이상 65,024 이하가 되도록 일정한 값을 더해 두 토큰 사이에 올림이 생기지 않게 합니다.

81개 합 중 40개를 한 곳에 더 보관해 표를 121칸으로 만듭니다. 가중치를 변환할 때 GPU가 비트 마스크와 popcount로 메모리 뱅크별 동시 읽기 횟수를 셉니다. 한 뱅크에 요청이 몰리면 복사본을 읽도록 주소를 고릅니다. 같은 합을 읽는 스레드들은 한 주소를 공유합니다. 모든 주소가 7비트에 들어가므로 기존의 238MB짜리 별도 변환표를 없앴습니다. 긴 입력에서 스레드 그룹 하나가 쓰는 공유 메모리는 30,976바이트입니다.

| 가중치 설정 | 동작 | 관측한 Metal 할당량 최댓값 |
|---|---|---:|
| 비트 프리필 기본값 | 뱅크별로 분산한 인덱스와 배율 5.51GB를 캐시 | 12.81GB |
| `GGML_METAL_TQ1_LUT_BALANCE=0` | 기존 순서로 5.51GB를 캐시 | 12.81GB |
| `GGML_METAL_TQ1_LUT_CACHE=0` | 투영마다 가중치를 변환 | 7.40GB |

할당량은 컨텍스트 1,024토큰에서 측정했습니다. 512토큰씩 두 번 처리하는 동안 임시 버퍼를 6회 할당했고, 앞선 인코더의 버퍼를 16회 재사용했습니다. 측정 도구는 워밍업 이후의 횟수를 `tq1_scratch`에 기록합니다. 조회용 캐시와 최대 5.06GB의 디코드 마스크가 동시에 메모리에 남을 수 있습니다. `--load-mode none`으로 모델을 읽으면 백엔드가 가중치를 복사해 필요한 시점에 변환합니다. 이 설정들은 KV 캐시 정책에 영향을 주지 않습니다.

새 입력이 4~48토큰이면 256채널별 정수 합을 병렬로 구한 뒤 별도 커널에서 순서대로 더합니다. 2~3토큰이면 디코드 마스크로 같은 블록 합을 구합니다. 마지막 구간이 2토큰 이상인 38가지 분할에서 모두 512토큰씩 두 번 처리한 결과와 최종 로짓이 같았습니다. 마지막 구간이 1토큰일 때는 기존 디코더의 결과와 일치했습니다.

#### 짧은 입력의 어텐션과 체크포인트

서버는 체크포인트를 남기기 위해 1,024토큰을 508·512·4토큰으로 나눠 처리할 수 있습니다. 별도 로컬 서버에 캐시를 재사용하지 않는 HTTP 요청을 6회 연속 보냈을 때 처리량 중앙값은 **초당 207.67토큰**이었습니다.

새 입력이 2~8토큰이고 참조할 키가 64개 이상이면 SIMD 그룹 8개가 쿼리 헤드 두 개를 함께 처리합니다. 각 위치까지의 최댓값은 병렬로 구하고, 값 벡터는 키 순서대로 누적합니다. 1,020토큰 체크포인트를 복원한 뒤 기존 조회표와 새 조회표를 21쌍 비교했습니다. 마지막 네 토큰의 처리 시간 중앙값은 **42.28ms에서 41.38ms**로 줄었습니다. 앞부분을 처리하거나 상태를 복원하는 시간은 제외했습니다. 자세한 내용은 [측정 기록](benchmarks/m1-max-bit-prefill.json)의 `duplicate_slots`에 있습니다.

#### 속도와 정확도 확인

```sh
python3 validation/bench-prefill.py /tmp/loyal-lookup --bits --double --runs 3
python3 validation/bench-prefill.py /tmp/loyal-original --bits --double --no-lut-balance
python3 validation/bench-prefill.py /tmp/loyal-cold --bits --double --warmup 0
python3 validation/bench-prefill.py /tmp/loyal-stream --bits --double --stream-weights
python3 validation/bench-prefill.py /tmp/loyal-planes --bits --double --popcount
python3 validation/bench-prefill.py /tmp/loyal-layouts --compare-layouts
python3 validation/bench-prefill.py /tmp/loyal-compare --compare-bits
python3 validation/bench-prefill.py /tmp/loyal-all --compare-bits --all-positions
python3 validation/bench-bit-server.py /tmp/loyal-http --runs 6
python3 validation/check-state.py llama.cpp --bit-slots
python3 validation/check-state.py llama.cpp --bit-slots --recycle
./validation/validate-metal.sh llama.cpp model/loyal-6gb.gguf
```

매번 새 출력 디렉터리를 지정하세요. `--bits --double --runs 3`은 1,024토큰부터 시작해 시간 중앙값 기준으로 초당 1,000토큰에 도달한 경우에만 입력 길이를 두 배로 늘립니다. 다른 입력을 쓰려면 `--text FILE`을 추가하세요. HTTP 검사는 임시 로컬 포트에 별도의 서버를 띄웁니다. `--compare-layouts`는 두 캐시 배치에서 모든 위치의 로짓을 바이트 단위로 비교하며, 1,024토큰당 약 1GB의 임시 공간을 사용합니다.

`--recycle` 검사는 슬롯 4개를 재사용한 결과와 요청을 개별 처리한 결과를 비교합니다. Qwen3.5 TQ1_0 비트 프리필에서는 빈 공간을 다시 쓰면서 입력 뒷부분이 메모리상 앞쪽에 놓여도 토큰 위치 순으로 KV 행을 읽습니다. 이렇게 하면 어텐션 합산 순서가 일정하게 유지됩니다.

접두사 재사용은 `python3 validation/bench-bit-server.py /tmp/loyal-prefix --runs 2 --check-prefix`로 검사합니다. 새 입력의 속도를 측정한 뒤 동일한 입력을 다시 보내고 마지막 4개 또는 5개 토큰을 바꿔 봅니다. 세 경우 모두 상위 10개 토큰 ID와 로그확률이 전체를 다시 계산한 결과와 일치했습니다. 마이크로배치가 512일 때 마지막 4개를 바꾸면 1,020개, 5개를 바꾸면 508개를 재사용했습니다. 다섯 토큰을 수정했을 때 마이크로배치가 64, 128, 256, 1,024이면 각각 956, 892, 764, 0토큰을 재사용했습니다. 속도는 캐시에서 가져온 토큰이 0개인 최초 측정 요청만 집계합니다. [측정 기록](benchmarks/m1-max-bit-prefill.json)의 `server_prefix_check`에서 설정별 결과를 볼 수 있습니다.

검증 도구는 삼진 투영 400개, 순환 게이트 96개, 어텐션 층 16개, 마지막 어휘 투영이 처리한 위치 수를 확인합니다. 행렬곱 커널이 호출되면 실패합니다. 게이트와 어텐션, Q3_K 어휘 투영은 벡터 단위로 합을 구합니다. 배율 적용과 정규화, 소프트맥스에는 부동소수점 연산을 씁니다. [가중치 전수 검사](validation/check-lut-cache.mm)는 캐시의 인덱스를 삼진수로 복원해 원본 GGUF와 대조합니다. 삼진 가중치 24,326,963,200개와 배율 95,027,200개가 모두 일치했습니다.

모든 블록에서 가중치 256개 중 84개는 0이었고 172개는 +1 또는 −1이었습니다. 배율이 0인 블록은 없었습니다. 커널은 다른 비율의 가중치도 처리합니다. 코드와 한영 문서 입력에서 각각 활성값 4채널을 8토큰씩 묶은 91,914,240개 묶음을 검사했습니다. 값이 모두 0인 묶음은 없었습니다. 측정 기록의 `activation_sparsity`에서 집계 결과를 볼 수 있습니다.

빠른 조회 방식은 디코더와 FP32 합산 순서가 다릅니다. 64토큰마다 뽑은 32개 표본에서는 1순위 토큰이 모두 같았지만 전체 위치를 비교하면 **2,048곳 중 2,032곳(99.22%)**에서 일치했습니다. 코드에서 6곳, 한영 문서에서 10곳이 달라 생성 문장도 달라질 수 있습니다. 이 두 입력만으로 전체 모델 품질을 판단하기는 어렵습니다. `--all-positions`로 1,024토큰을 비교하려면 임시 디스크 공간이 약 1GB 필요합니다.

#### 디코드와 같은 순서로 합산하기

비트 프리필과 함께 `GGML_METAL_TQ1_BIT_ORDERED=1`을 설정하면 32채널씩 구한 합을 디코더와 같은 순서로 더합니다. 이때는 뱅크 분산을 끄고 5.51GB의 조회용 캐시를 사용합니다. 1,024토큰을 1,020개와 4개로 나눈 경우를 포함해 입력 세 개에서 순서 보존 방식과 popcount의 로짓 320,581,120개가 모두 일치했습니다. 슬롯 검사에서는 순환 상태 복원을 켜고 끈 뒤 두 요청을 따로 처리한 결과와 함께 처리한 결과를 대조합니다.

```sh
python3 validation/bench-prefill.py /tmp/loyal-ordered --bits --ordered --double
python3 validation/bench-prefill.py /tmp/loyal-ordered-check --compare-bits --ordered --all-positions
python3 validation/check-state.py llama.cpp --bit-slots --ordered
```

#### 이전 빌드의 동일한 1,024토큰 입력 비교

아래 표는 121칸 조회표를 도입하기 전의 비교입니다. 모든 빌드에 같은 GGUF, 입력 토큰, 측정 코드와 256토큰 워밍업을 사용했습니다. 시퀀스 1개, 배치 1,024, 마이크로배치 512로 각 설정을 새 프로세스에서 3회씩 실행했습니다. 첫 빌드는 GPU 레이어를 99로 설정해도 TQ1_0을 CPU에서 처리합니다. 마지막 세 행은 비트 프리필을 사용했고, 행렬곱 커널이 호출되지 않았음을 실행 기록에서 확인했습니다.

| 엔진 | 시간 중앙값(초) | 토큰/초 | 첫 빌드 대비 |
|---|---:|---:|---:|
| Loyal 필수 패치만 적용(79fe4ff), CPU 폴백 | 35.096 | 29.18 | 1.00× |
| 이전 Metal 엔진(6df3d57), FP16 행렬곱 | 8.395 | 121.98 | 4.18× |
| 비트 평면과 popcount | 9.813 | 104.35 | 3.58× |
| 디코드 합산 순서 보존 | 7.508 | 136.39 | 4.67× |
| 이전 81칸 조회표의 뱅크 분산 | 4.186 | 244.60 | 8.38× |

고속 조회 경로의 처리량은 이전 Metal 엔진의 약 2배였습니다. 실행별 클록 차이도 포함된 결과입니다. GPU가 작업 중일 때의 평균 클록은 고속 조회 세 번 모두 1,296MHz였고, 이전 Metal 엔진은 1,147~1,201MHz였습니다.

필수 패치만 적용한 빌드를 기준으로 1,024토큰 입력 두 개의 모든 위치에서 출력을 대조했습니다. 고속 조회의 1순위 토큰은 코드에서 1,023곳, 한영 문서에서 1,011곳이 같았습니다(2,034/2,048, 99.32%). 다음 토큰 2,046개의 평균 음의 로그우도(자연로그 기준)는 1.62616에서 1.62664로 바뀌었습니다. 이 검사는 속도 측정에서 제외했습니다. [빌드 설정과 실행 순서, 입력별 결과](benchmarks/m1-max-bit-prefill.json)는 `matched_input_comparison` 항목에 있습니다.

#### 조회 병목 측정

[조회만 따로 측정한 시험](validation/bench-bit-tables.mm)에서 51회 중앙값은 **81칸일 때 4.10TB/s, 121칸일 때 4.51TB/s**였습니다(+10.0%). 첫 FFN 게이트 가중치와 미리 채운 표를 사용했습니다. CPU에서 표본 인덱스 8,388,608개의 주소를 독립적으로 계산해 GPU가 고른 주소와 대조했습니다. GPU 내부에서 같은 주소를 반복해서 읽은 양도 포함한 수치입니다.

1,296MHz에서 커널별 실행 시간을 측정한 결과, 조회에 3.604초가 걸려 GPU 실행 시간의 87.3%를 차지했습니다. 1,024토큰당 표에서 읽는 양은 12.32TB입니다. 다른 커널의 실행 시간 합계가 0.522초로 유지된다면 목표 시간 중 조회에 쓸 수 있는 시간은 0.502초입니다. 현재 배치 방식에서는 24.54TB/s가 필요합니다. 이 추정에서는 커널 간 실행 시간 중첩과 호스트 비용을 제외했습니다. 측정 기록에는 90가지 배치 비교도 담았습니다.

`--balance`는 로컬 빌드에서 생성한 Metal 소스를 읽으므로 먼저 `./build.sh`를 실행하세요. 다른 디렉터리에 빌드했다면 GGUF 경로 뒤에 `ggml-metal-embed-mul_mv.metal`의 경로를 추가하세요.

```sh
clang++ -std=c++17 -O3 -fobjc-arc validation/bench-bit-tables.mm -framework Foundation -framework Metal -o bench-bit-tables
./bench-bit-tables --balance 51 model/loyal-6gb.gguf
./bench-bit-tables --sweep 25 model/loyal-6gb.gguf
```

### M1 Max의 4,096토큰 프리필(FP16)

저장소의 소스 코드에서 뽑은 4,096토큰을 매번 빈 캐시에서 시퀀스 하나로 처리했습니다. [측정 도구](validation/bench-prefill.py)는 첫 입력 배치를 구성할 때부터 마지막 로짓을 얻을 때까지 GPU 동기화를 포함해 시간을 잽니다. 모델 로딩, 토큰화, 별도 입력으로 진행한 워밍업, 토큰 생성 시간은 제외했습니다.

| 엔진 | 마이크로배치 | 중앙값(초) | 범위(초) | 토큰/초 |
|---|---:|---:|---:|---:|
| 기존 커널 | 256 | 32.28 | 29.29–37.09 | 126.88 |
| 새 커널 | 256 | 28.47 | 27.11–35.31 | 143.88 |
| 새 커널 | 2,048 | 28.40 | 28.06–34.32 | 144.21 |

마이크로배치를 256으로 고정했을 때 처리량 중앙값이 **13.4%** 높아졌습니다. 각 행은 3회 측정 결과입니다. 실행마다 [GPU 클록](benchmarks/m1-max-pp4096.json)이 달라서 측정값에는 그 영향도 포함됩니다. 9회 모두 마지막 위치의 로짓 248,320개가 바이트 단위로 일치했습니다.

엔진을 빌드하고 모델을 받은 뒤 저장소 루트에서 아래 명령을 실행하세요. 출력 디렉터리는 실행마다 새 경로를 지정합니다.

```sh
python3 validation/bench-prefill.py /tmp/loyal-before --baseline
python3 validation/bench-prefill.py /tmp/loyal-after
cmp /tmp/loyal-before/last.f32 /tmp/loyal-after/last.f32
```

새 커널은 32토큰씩 입력을 묶어 16바이트 단위로 저장합니다. 어텐션에서는 쿼리 32개가 K·V를 공유하고, 순환 상태를 갱신할 때는 네 행이 같은 Q·K를 재사용합니다. `GGML_METAL_TQ1_PREFILL=0`으로 설정하면 디코드 최적화를 유지한 채 이전 프리필 경로를 사용합니다.

측정 명령에 `--double`을 추가하면 4,096토큰을 2초 안에 처리하는지 검사합니다. 통과할 때마다 입력 길이와 제한 시간을 두 배로 늘려 최대 200,000토큰을 100초 안에 처리하는지 확인합니다. 제한 시간을 넘기면 바로 멈춥니다.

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

- **HTTP 측정.** 두 서버 모두 66개 레이어를 전부 GPU에 배치하고 컨텍스트 262,144토큰을 슬롯 4개에 나눠 할당했습니다. 추론을 끄고 한 번에 하나씩 요청했습니다. 각 응답의 첫 토큰을 제외한 총 토큰 수를 서버 디코드 시간의 합으로 나눴습니다. 혼합 작업은 모두 256토큰 제한에 도달했습니다. 짧은 함수 6개는 모드별로 각각 3회 생성했고, M1 Max에서 DFlash2를 끈 경우만 각각 1회 생성했습니다.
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
