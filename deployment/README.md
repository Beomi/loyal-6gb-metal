# Run Loyal at login with launchd and Tailscale

**English** · [한국어](README.ko.md) · [Engine](../README.md) · [Coding CLIs](../cli/README.md)

This guide installs a per-user LaunchAgent on a fresh Mac. The server stays available while you are logged in and the Mac is awake. It listens on IPv4 and IPv6 loopback and on this Mac’s Tailscale IPv4 address.

**The service has no API key configured.** Use Tailscale access controls to limit which devices can reach the port.

## Prepare the Mac

1. Follow the [engine instructions](../README.md) through the model download and checksum verification. Skip the manual server launch.
2. Connect this Mac to Tailscale. The commands below support the `tailscale` command and the macOS app.
3. Run all commands from the repository root. Back up any existing installation or plist before installing. The example stops if either already exists.

These checks simulate startup with and without a Tailscale connection or draft model. They do not start the model server.

```sh
python3 validation/check-startup.py
python3 validation/check-draft-start.py
```

## Install the LaunchAgent

[prepare.py](prepare.py) renders the [plist template](com.local.loyal-6gb.plist.in) and the CLI configuration under `~/.local/share/loyal-6gb/`. The example selects port 18080, falls back to 28080 if necessary, and stops if both ports are busy.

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

If Tailscale connects after login, [the launcher](../bin/start-loyal) starts on loopback first. When the tunnel becomes available, launchd restarts the server to bind both addresses. That restart can interrupt an active request.

## Verify the service

After the model loads, check the listeners and test both endpoints from this Mac. The Python check sends short requests, including streaming requests.

```sh
~/.local/share/loyal-6gb/status.sh
python3 validation/check-endpoints.py
```

Use model ID `loyal` with `http://localhost:18080/v1` on this Mac or `http://<tailscale-ip>:18080/v1` on another authorized device. Substitute 28080 if the installer selected it. Logs are in `~/.local/share/loyal-6gb/logs/`.

## Optional DFlash2 drafting

Download the [pinned draft model](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF/tree/2d9571f8ce46e151f61c6499c99dee6079e1d610), verify it, and copy it into the service directory.

```sh
hf download z-lab/Qwen3.8-27B-DFlash2-GGUF Qwen3.8-27B-DFlash2-Q4_K_M.gguf \
  --revision "$(cat experimental/DFlash2-REVISION)" --local-dir experimental
shasum -a 256 -c experimental/SHA256SUMS
cp experimental/Qwen3.8-27B-DFlash2-Q4_K_M.gguf "$HOME/.local/share/loyal-6gb/experimental/"
```

The launcher checks the file at startup. If the file is missing or incomplete, the service starts with Loyal alone. If the service is already running, let active requests finish and restart it to load the draft model.

```sh
launchctl kill SIGTERM "gui/$(id -u)/com.local.loyal-6gb"
```

Drafting is off by default. Send `"loyal_draft": true` to `/v1/chat/completions` to use it for one request. The server reprocesses that prompt to keep the target and draft states in sync. Standard requests reuse a common prefix when possible.

With the draft model loaded and Tailscale connected, compare both modes on four tasks. The [benchmark](../validation/live-pair-benchmark.py) reads the installed plist, alternates the request order, and saves the response streams in `validation/`.

```sh
python3 validation/live-pair-benchmark.py "run-$(date +%s)" --tokens 256 --tasks code math kr en
```
