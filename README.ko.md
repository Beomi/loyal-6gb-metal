# Loyal 6GB on Apple Silicon

[English](README.md) · **한국어**

[LoyalAI/loyal-6gb](https://huggingface.co/LoyalAI/loyal-6gb/tree/0508997ee518ecf7372cddf59200c83a694ab27f)를 Mac에서 실행하기 위한 llama.cpp 포크입니다. Apple M1 Max에서 검증한 Metal 커널과 서버, launchd 예제, Codex 및 Claude Code용 로컬 연결 도구가 들어 있습니다.

- [기준 소스와 최적화 코드 비교](https://github.com/Beomi/loyal-6gb-metal/compare/5d1d395...33d4a04)
- [Metal 커널](llama.cpp/ggml/src/ggml-metal/kernels/mul_mv.metal) · [서버](llama.cpp/tools/server) · [실행 설정](deployment/com.local.loyal-6gb.plist.in) · [측정 기록](benchmarks/m1-max.json)

## 구현

Metal은 같은 입력 열의 삼진 가중치 다섯 개를 1바이트에 압축하고 256개 열마다 반정밀도 배율 다섯 개를 보존합니다. 단일 토큰 경로에서는 활성값을 대칭 8비트 정수로 변환합니다. 가중치 0은 AND로 제외하고 -1은 XOR로 부호를 바꾼 뒤 비트별 1의 개수를 세어 내적을 계산합니다. 배율 적용과 정규화에는 부동소수점 연산을 사용합니다. 원본 GGUF는 바꾸지 않습니다.

여러 후보를 검증할 때 같은 배열을 재사용합니다. 순환층의 상태 저장, 정규화, 아다마르 변환과 입력 양자화 일부를 합쳤습니다. 출력층은 한 토큰을 계산할 때와 여러 위치를 검증할 때 같은 Q3_K 캐시를 사용합니다. 선택적 DFlash2 초안은 대상 모델이 검증합니다.

## 빌드

macOS에서 Apple Silicon, Xcode Command Line Tools, CMake, Python 3를 사용합니다. 모델을 받으려면 Hugging Face CLI가 필요합니다. 아래 명령은 저장소 최상위에서 실행합니다.

```sh
./build.sh
python3 validation/check-penalties.py llama.cpp
python3 validation/check-top-k.py llama.cpp
python3 validation/check-startup.py
python3 validation/check-draft-start.py
python3 validation/check-cli.py
```

빌드 스크립트가 [고정한 웹 UI 파일](vendor/SHA256SUMS)의 해시를 확인하고 Release 모드에서 Metal, Accelerate, 네이티브 CPU 최적화를 사용합니다. 서버와 벤치마크 도구는 `llama.cpp/build/bin/`에 생성됩니다. 샘플러 검사와 CPU 및 Metal의 TQ1_0 검사도 실행합니다.

### 모델과 로컬 실행

```sh
hf download LoyalAI/loyal-6gb loyal-6gb.gguf --revision "$(cat model/REVISION)" --local-dir model
(cd model && shasum -a 256 -c SHA256SUMS)

GGML_METAL_TQ1_POPCOUNT=1 GGML_METAL_TQ1_VERIFY=1 \
  ./llama.cpp/build/bin/llama-server \
  --model model/loyal-6gb.gguf --alias loyal --ctx-size 262144 \
  --gpu-layers 99 --flash-attn on --jinja --reasoning-format deepseek \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 1.5 \
  --ubatch-size 256 --host 127.0.0.1 --port 18080
```

위 명령은 로컬 전용입니다. 이미 서비스가 동작 중이면 같은 포트에 두 번째 서버를 실행하지 마세요. 6.16GB는 원본 모델 파일 크기입니다. 실사용 메모리에는 변환한 가중치, KV 캐시와 순환 상태, 임시 버퍼도 포함됩니다.

## launchd와 로컬 CLI

아래는 새 Mac의 로그인 사용자용 설치 예시입니다. 기존 설치 디렉터리나 plist가 있으면 먼저 따로 보존하세요. `prepare.py`는 지정한 디렉터리가 이미 존재하면 중단합니다. 등록된 서비스는 로그인 중에 유지되며 잠자기 중에는 응답하지 않습니다.

```sh
(
set -eu
dest="$HOME/.local/share/loyal-6gb"
label=com.local.loyal-6gb
plist="$HOME/Library/LaunchAgents/$label.plist"
test ! -e "$plist"
ip="$(tailscale ip -4 | head -n 1)"
port=18080
if /usr/sbin/lsof -nP -iTCP:18080 -sTCP:LISTEN >/dev/null; then port=28080; fi
if /usr/sbin/lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null; then echo "Port in use"; exit 1; fi
python3 deployment/prepare.py --tailscale-ip "$ip" --port "$port" --output "$dest"
install -m 700 llama.cpp/build/bin/llama-server "$dest/bin/llama-server"
cp model/loyal-6gb.gguf "$dest/model/"
mkdir -p "$HOME/Library/LaunchAgents"
install -m 600 "$dest/$label.plist" "$plist"
plutil -lint "$plist"
launchctl bootstrap "gui/$(id -u)" "$plist"
)
```

Mac 앱 버전의 Tailscale에서는 `tailscale` 대신 `/Applications/Tailscale.app/Contents/MacOS/Tailscale`을 사용할 수 있습니다. 서버가 준비된 뒤 `~/.local/share/loyal-6gb/status.sh`로 상태를 확인하세요. 수신 주소는 IPv4 및 IPv6 루프백과 지정한 Tailscale IPv4입니다. 별도 API 키는 설정하지 않으므로 해당 포트에 접근할 수 있는 기기를 Tailscale 정책에서 관리하세요.

[셸 별칭](cli/aliases.zsh)을 쓰려면 아래 한 줄을 `~/.zshrc`에 추가하고 새 셸을 열면 됩니다. 이름이 중복되면 기존 별칭을 먼저 보존하세요.

```sh
source "$HOME/.local/share/loyal-6gb/cli/aliases.zsh"
```

`codexl`과 `claudel`은 각 CLI가 설치되어 있어야 합니다. 두 명령은 로컬 설정과 기록을 별도 디렉터리에 두고, 실행 중에만 루프백 도우미로 여러 지시문을 한 시스템 메시지로 합칩니다. Codex CLI 0.177.3과 Claude Code 2.1.352에서 로컬 파일 읽기를 확인했습니다. Claude Code에 모델 이름 경고가 표시될 수 있고, llama.cpp는 일부 Codex `namespace` 도구를 처리하지 않습니다.

### 선택 사항

DFlash2를 쓰려면 아래 파일을 받고 검증한 뒤 서비스 설치 디렉터리의 `experimental/`에 복사하세요. 이미 실행 중인 서버는 다음 시작부터 파일을 인식합니다. 설치본의 시작 스크립트가 요청별 초안 기능을 활성화합니다.

```sh
hf download z-lab/Qwen3.8-27B-DFlash2-GGUF Qwen3.8-27B-DFlash2-Q4_K_M.gguf \
  --revision "$(cat experimental/DFlash2-REVISION)" --local-dir experimental
shasum -a 256 -c experimental/SHA256SUMS
cp experimental/Qwen3.8-27B-DFlash2-Q4_K_M.gguf "$HOME/.local/share/loyal-6gb/experimental/"
```

일반 요청은 가능한 경우 공통 프롬프트를 재사용합니다. 초안 모델은 기본적으로 사용하지 않습니다. `/v1/chat/completions`에 `"loyal_draft": true`를 전달하면 해당 요청의 프롬프트를 다시 처리합니다. 추론이 출력 한도를 모두 쓰면 요청에 `"reasoning_budget_tokens": 256`을 추가하거나 `"chat_template_kwargs": {"enable_thinking": false}`로 추론을 끌 수 있습니다.

## M1 Max 측정 결과

32코어 GPU와 64GiB 통합 메모리에서 99개 레이어를 요청해 66개 모두 GPU에 배치했습니다. 컨텍스트는 262,144로 설정했으며 전체 길이를 채우는 시험은 하지 않았습니다. **일반 단일 요청에서 50토큰/초는 달성하지 못했습니다.**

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
# 등록된 서버에서 두 모드를 비교하려면 보조 모델이 필요합니다.
python3 validation/live-pair-benchmark.py "run-$(date +%s)" --tokens 256 --tasks code math kr en
```

## 출처

- [ggml-org/llama.cpp b12886](https://github.com/ggml-org/llama.cpp/tree/1f1e6cb26a478c772d8d1c1d456f62ecd1a3be6c)의 [MIT 라이선스](llama.cpp/LICENSE)를 유지한 소스 스냅샷입니다. 업스트림 CI 워크플로와 GGUF 어휘 테스트 파일은 제외했습니다. 이 저장소에서 빌드하면 포크의 Git 해시가 표시됩니다.
- 모델 제작사의 [명시적 변환 패치](model/runtime/llama-cpp-explicit-post.patch)는 이미 코드에 반영되어 있습니다. [모델 라이선스](model/LICENSE)와 리비전 및 해시를 보관합니다.
- Metal 작업은 Balint Kardos의 [PR 34953](https://github.com/ggml-org/llama.cpp/pull/34953)과 [dc9a926](https://github.com/ggml-org/llama.cpp/commit/dc9a926adee71938cdde1d440aef54778fc1cd3f)을 바탕으로 로컬 최적화와 검사를 추가했습니다.
- 웹 UI는 [ggml-org/llama-ui](https://huggingface.co/buckets/ggml-org/llama-ui)의 검증된 정적 배포 파일입니다. 선택적 초안 모델은 [z-lab/Qwen3.8-27B-DFlash2-GGUF](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF/tree/2d9571f8ce46e151f61c6499c99dee6079e1d610)에서 받습니다.
