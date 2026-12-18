# Use Loyal with Codex CLI and Claude Code

**English** · [한국어](README.ko.md) · [Engine](../README.md) · [Service setup](../deployment/README.md)

The [zsh aliases](aliases.zsh) connect your coding tools to the local `loyal` model. The original `codex` and `claude` commands keep their existing settings.

| Command | Required CLI | Local API | Settings and history |
|---|---|---|---|
| `codexl` | Codex CLI | `/v1/responses` | `cli/codex/` |
| `claudel` | Claude Code | `/v1/messages` | `cli/claude/` |

## Set up the aliases

1. Install the CLI you want to use and make sure its executable is on your `PATH`.
2. Complete the [service setup](../deployment/README.md). The installer creates the bridge and local profiles under `~/.local/share/loyal-6gb/` and sets the port to match the server.
3. If you already use either alias, save its current definition. Add this line to `~/.zshrc` and open a new shell. You can also run the line directly in the current zsh session.

```zsh
source "$HOME/.local/share/loyal-6gb/cli/aliases.zsh"
```

Check that both names resolve to aliases and that the server is ready.

```zsh
whence -w codexl claudel
~/.local/share/loyal-6gb/status.sh
```

## Start a session

From your project directory, run one of these commands.

```zsh
codexl
claudel
```

The [bridge](loyal-cli.py) listens on a temporary loopback port for the duration of the command. It combines system and developer instructions into the single system message expected by Loyal. Each CLI uses its own local profile with low reasoning effort. See the [Codex provider template](../deployment/codex.toml.in) and [model catalog](loyal-model.json).

Model requests go to the local server. Shell tools and project hooks can still access the network. Review the permissions you grant each CLI.

## Compatibility

We verified local file reads with Codex CLI 0.177.3 and Claude Code 2.1.352. Claude Code may display an unrecognized model warning. llama.cpp skips some Codex tools of type `namespace`.

To test message normalization and the model catalog offline, run this command from the repository root.

```sh
python3 validation/check-cli.py
```
