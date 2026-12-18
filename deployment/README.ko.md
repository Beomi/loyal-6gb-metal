# launchd와 Tailscale로 로그인 시 Loyal 실행하기

[English](README.md) · **한국어** · [엔진](../README.ko.md) · [코딩 CLI](../cli/README.ko.md)

새 Mac에 로그인 사용자용 LaunchAgent를 설치하는 방법입니다. 로그인한 상태에서 Mac이 깨어 있는 동안 서버가 실행됩니다. 수신 주소는 IPv4 및 IPv6 루프백과 이 Mac의 Tailscale IPv4 주소입니다.

**별도 API 키를 설정하지 않습니다.** Tailscale 접근 정책으로 해당 포트에 연결할 수 있는 기기를 제한하세요.

## 설치 준비

1. [엔진 안내](../README.ko.md)에 따라 빌드하고 모델을 다운로드한 뒤 체크섬을 검증하세요. 서버를 직접 실행하는 단계는 건너뜁니다.
2. Mac을 Tailscale에 연결하세요. 아래 명령은 `tailscale` 명령과 macOS 앱을 모두 지원합니다.
3. 모든 명령은 저장소 최상위에서 실행합니다. 기존 설치 디렉터리와 plist는 먼저 백업하세요. 둘 중 하나라도 있으면 아래 설치 예시는 중단됩니다.

다음 검사는 모델 서버를 실행하지 않고 Tailscale 연결 상태와 보조 모델 파일 유무에 따른 시작 동작을 확인합니다.

```sh
python3 validation/check-startup.py
python3 validation/check-draft-start.py
```

## LaunchAgent 설치

[prepare.py](prepare.py)가 [plist 템플릿](com.local.loyal-6gb.plist.in)과 CLI 설정을 바탕으로 `~/.local/share/loyal-6gb/` 아래에 설치 파일을 만듭니다. 기본 포트는 18080입니다. 사용 중이면 28080을 선택하고 두 포트가 모두 사용 중이면 중단합니다.

```sh
(
  set -eu
  test -x llama.cpp/build/bin/llama-server
  test -f model/loyal-6gb.gguf
  dest="$HOME/.local/share/loyal-6gb"
  label=com.local.loyal-6gb
  plist="$HOME/Library/LaunchAgents/$label.plist"
  test ! -e "$plist"
  if command -v tailscale >/dev/null 2>&1; then
    ip="$(tailscale ip -4 | head -n 1)"
  else
    ip="$(/Applications/Tailscale.app/Contents/MacOS/Tailscale ip -4 | head -n 1)"
  fi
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

로그인 후 Tailscale 연결이 늦어지면 [시작 스크립트](../bin/start-loyal)가 먼저 루프백에서 서버를 실행합니다. 터널이 준비되면 launchd가 서버를 다시 시작해 두 주소에서 연결을 받습니다. 재시작 시 진행 중이던 요청이 끊길 수 있습니다.

## 실행 확인

모델 로딩이 끝나면 이 Mac에서 수신 주소와 두 엔드포인트를 확인하세요. Python 검사는 스트리밍을 포함한 짧은 요청을 보냅니다.

```sh
~/.local/share/loyal-6gb/status.sh
python3 validation/check-endpoints.py
```

모델 ID는 `loyal`입니다. API 기본 주소는 이 Mac에서는 `http://localhost:18080/v1`, 접근이 허용된 다른 기기에서는 `http://<tailscale-ip>:18080/v1`입니다. 설치 시 28080을 선택했다면 포트를 바꾸세요. 로그는 `~/.local/share/loyal-6gb/logs/`에 있습니다.

## DFlash2 초안 모델 사용하기 (선택)

[고정된 버전의 초안 모델](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF/tree/2d9571f8ce46e151f61c6499c99dee6079e1d610)을 다운로드하고 검증한 뒤 서비스 설치 디렉터리에 복사하세요.

```sh
hf download z-lab/Qwen3.8-27B-DFlash2-GGUF Qwen3.8-27B-DFlash2-Q4_K_M.gguf \
  --revision "$(cat experimental/DFlash2-REVISION)" --local-dir experimental
shasum -a 256 -c experimental/SHA256SUMS
cp experimental/Qwen3.8-27B-DFlash2-Q4_K_M.gguf "$HOME/.local/share/loyal-6gb/experimental/"
```

시작 스크립트는 서버가 시작될 때 파일을 확인합니다. 파일이 없거나 불완전하면 Loyal만 실행합니다. 이미 실행 중이라면 진행 중인 요청이 끝난 뒤 서버를 재시작해 초안 모델을 불러오세요.

```sh
launchctl kill SIGTERM "gui/$(id -u)/com.local.loyal-6gb"
```

기본 요청에서는 초안 모델을 사용하지 않습니다. `/v1/chat/completions`에 `"loyal_draft": true`를 전달하면 해당 요청에서만 사용합니다. 이때 서버는 두 모델의 상태를 맞추기 위해 프롬프트를 다시 처리합니다. 일반 요청은 가능한 경우 프롬프트의 공통 앞부분을 재사용합니다.

초안 모델을 불러오고 Tailscale이 연결된 상태에서 아래 명령으로 네 과제를 비교할 수 있습니다. [측정 스크립트](../validation/live-pair-benchmark.py)는 설치한 plist를 읽어 두 모드의 요청 순서를 번갈아 바꾸고 응답 스트림을 `validation/`에 저장합니다.

```sh
python3 validation/live-pair-benchmark.py "run-$(date +%s)" --tokens 256 --tasks code math kr en
```
