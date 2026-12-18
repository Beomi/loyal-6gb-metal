# Codex CLI와 Claude Code에서 Loyal 사용하기

[English](README.md) · **한국어** · [엔진](../README.ko.md) · [서비스 설치](../deployment/README.ko.md)

[zsh 별칭](aliases.zsh)으로 로컬 `loyal` 모델에 연결합니다. 기존 `codex`와 `claude` 명령은 원래 설정을 그대로 사용합니다.

| 명령 | 필요한 CLI | 로컬 API | 설정과 기록 |
|---|---|---|---|
| `codexl` | Codex CLI | `/v1/responses` | `cli/codex/` |
| `claudel` | Claude Code | `/v1/messages` | `cli/claude/` |

## 별칭 설정

1. 사용할 CLI를 설치하고 실행 파일이 `PATH`에 있는지 확인하세요.
2. [서비스 설치](../deployment/README.ko.md)를 완료하세요. 설치 프로그램이 `~/.local/share/loyal-6gb/` 아래에 연결 도우미와 로컬 프로필을 만들고 서버에 맞춰 포트를 설정합니다.
3. 같은 이름의 별칭을 이미 쓴다면 기존 정의를 먼저 보관하세요. 아래 한 줄을 `~/.zshrc`에 추가하고 새 셸을 여세요. 현재 zsh 세션에서 바로 사용하려면 같은 줄을 직접 실행해도 됩니다.

```zsh
source "$HOME/.local/share/loyal-6gb/cli/aliases.zsh"
```

두 명령이 별칭으로 등록됐는지, 서버가 준비됐는지 확인하세요.

```zsh
whence -w codexl claudel
~/.local/share/loyal-6gb/status.sh
```

## 세션 시작

프로젝트 디렉터리에서 원하는 명령 하나를 실행하세요.

```zsh
codexl
claudel
```

[연결 도우미](loyal-cli.py)는 명령이 실행되는 동안에만 임시 루프백 포트를 엽니다. Loyal의 대화 템플릿에 맞춰 시스템 지시문과 개발자 지시문을 하나의 시스템 메시지로 합칩니다. 각 CLI는 별도 로컬 프로필을 사용하며 추론 단계는 `low`입니다. [Codex 제공자 설정](../deployment/codex.toml.in)과 [모델 정보](loyal-model.json)에서 세부 설정을 볼 수 있습니다.

모델 요청은 로컬 서버로 전달됩니다. 셸 도구와 프로젝트 훅은 네트워크에 접근할 수 있으므로 각 CLI에 부여할 권한을 확인하세요.

## 호환성

Codex CLI 0.177.3과 Claude Code 2.1.352에서 로컬 파일 읽기를 확인했습니다. Claude Code에는 모델 이름 경고가 표시될 수 있습니다. llama.cpp는 일부 Codex `namespace` 도구를 처리하지 않습니다.

메시지 변환과 모델 정보를 오프라인에서 검사하려면 저장소 최상위에서 다음 명령을 실행하세요.

```sh
python3 validation/check-cli.py
```
