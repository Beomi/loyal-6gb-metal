# Loyal 6GB on Apple Silicon

**English** · [한국어](README.ko.md)

Run [LoyalAI/loyal-6gb](https://huggingface.co/LoyalAI/loyal-6gb/tree/0508997ee518ecf7372cddf59200c83a694ab27f) locally on a Mac. This llama.cpp fork includes Metal kernels for ternary weights, an inference server, a per-user launchd service, and local connections for Codex CLI and Claude Code. We tested it on an Apple M1 Max.

[Compare the optimized code with the baseline](https://github.com/Beomi/loyal-6gb-metal/compare/5d1d395...33d4a04) · [Metal kernels](llama.cpp/ggml/src/ggml-metal/kernels/mul_mv.metal) · [Server](llama.cpp/tools/server) · [LaunchAgent template](deployment/com.local.loyal-6gb.plist.in) · [Benchmark data](benchmarks/m1-max.json)

## How it works

For each input column, Metal packs five ternary weights from adjacent output rows into one byte. It keeps the five original FP16 scale factors for each group of 256 columns. The GGUF file stays unchanged.

During single-token decoding, the kernel converts activations to symmetric 8-bit integers. It masks out zero weights with AND, flips the sign for negative weights with XOR, and counts set bits in each bit plane to compute dot products. Scaling and normalization use floating-point arithmetic.

The same packed weights serve both single-token decoding and verification of multiple candidates. The Metal kernels fuse parts of recurrent state storage, normalization, the Hadamard transform, and activation quantization. Both paths share one Q3_K output cache. When DFlash2 is enabled, Loyal verifies the tokens proposed by the draft model.

## Build and test

You need an Apple Silicon Mac, Xcode Command Line Tools, CMake, and Python 3. Install the Hugging Face CLI (`hf`) to download the model. Run the commands below from the repository root.

```sh
./build.sh
python3 validation/check-penalties.py llama.cpp
python3 validation/check-top-k.py llama.cpp
python3 validation/check-startup.py
python3 validation/check-draft-start.py
python3 validation/check-cli.py
```

The build script checks the [web UI archive checksum](vendor/SHA256SUMS), then builds in Release mode with Metal, Accelerate, and native CPU optimizations. It runs the sampler tests and the TQ1_0 tests on both CPU and Metal. The server and benchmark binaries are in `llama.cpp/build/bin/`.

### Download the model and run locally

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

This command listens on IPv4 loopback only. If the service is already running on port 18080, skip the manual server launch. The 6.16 GB figure is the size of the model file. At runtime, allow additional memory for packed weights, the KV cache, recurrent state, and temporary buffers.

## Run at login with launchd

The following example installs a LaunchAgent on a fresh Mac with Tailscale. It uses port 18080 if available and falls back to 28080. Back up any existing installation or plist first. The script stops if the plist exists, and `prepare.py` refuses to overwrite an existing directory.

The service runs while you are logged in and the Mac is awake.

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

If you installed the Tailscale Mac app, you can replace `tailscale` with `/Applications/Tailscale.app/Contents/MacOS/Tailscale`. Once the server is ready, run `~/.local/share/loyal-6gb/status.sh` to check it.

The server listens on IPv4 and IPv6 loopback and the specified Tailscale IPv4 address. **The server has no API key configured.** Use Tailscale access controls to restrict which devices can reach the port.

### Connect Codex CLI and Claude Code

Install the CLI you want to use. To load the [shell aliases](cli/aliases.zsh), add this line to `~/.zshrc` and open a new shell. If you already use either alias, save its current definition first.

```sh
source "$HOME/.local/share/loyal-6gb/cli/aliases.zsh"
```

Run `codexl` for Codex CLI or `claudel` for Claude Code. Each alias keeps its settings and history separate from your regular CLI sessions. A temporary loopback bridge combines the instructions into a single system message for Loyal. It exits when the CLI closes.

We verified local file reads with Codex CLI 0.177.3 and Claude Code 2.1.352. Claude Code may display an unrecognized model warning. llama.cpp skips some Codex tools of type `namespace`.

### Optional DFlash2 drafting

Download the draft model, verify its checksum, and copy it into the service’s `experimental/` directory. A running server picks up the file on its next start.

```sh
hf download z-lab/Qwen3.8-27B-DFlash2-GGUF Qwen3.8-27B-DFlash2-Q4_K_M.gguf \
  --revision "$(cat experimental/DFlash2-REVISION)" --local-dir experimental
shasum -a 256 -c experimental/SHA256SUMS
cp experimental/Qwen3.8-27B-DFlash2-Q4_K_M.gguf "$HOME/.local/share/loyal-6gb/experimental/"
```

Standard requests reuse a common prompt prefix when possible. Drafting is off by default. To enable it for one request, send `"loyal_draft": true` to `/v1/chat/completions`. The server reprocesses the prompt for that request.

If reasoning uses the entire output allowance, set `"reasoning_budget_tokens": 256` or disable thinking with `"chat_template_kwargs": {"enable_thinking": false}`.

## M1 Max benchmarks

The test Mac had a 32-core GPU and 64 GiB of unified memory. With `--gpu-layers 99`, all 66 layers ran on the GPU. The context window was set to 262,144 tokens. We did not test a full context window.

**General single-request decoding fell short of 50 tokens per second.** The short Python tasks exceeded that rate with drafting enabled.

| Workload | Decode tokens/s |
|---|---:|
| 4 mixed tasks, 256 tokens each | 29.87 |
| Same mixed tasks with drafting | 27.99 |
| 6 short Python functions, each generated three times with drafting | 56.71 |
| llama-bench without drafting at nominal thermal state, 128 tokens per run, mean of 5 runs | 40.52 |
| llama-bench after sustained load, mean of 3 runs per set | 27.00 / 24.69 |

For HTTP tests, we sent one request at a time. We divided the total number of tokens after the first token of each response by the total server decode time. In two tests with thinking enabled, the model spent the entire 2,048-token allowance on reasoning and returned no answer text. Both requests produced answers when repeated with a 256-token reasoning budget. Evaluate answer quality separately from speed.

```sh
GGML_METAL_TQ1_POPCOUNT=1 GGML_METAL_TQ1_VERIFY=1 \
  ./llama.cpp/build/bin/llama-bench -m model/loyal-6gb.gguf -ngl 99 -fa on -t 8 -p 0 -n 128 -r 5
# Comparing both modes on the running service requires the optional draft model.
python3 validation/live-pair-benchmark.py "run-$(date +%s)" --tokens 256 --tasks code math kr en
```

## Sources and licenses

- The source snapshot comes from [ggml-org/llama.cpp b12886](https://github.com/ggml-org/llama.cpp/tree/1f1e6cb26a478c772d8d1c1d456f62ecd1a3be6c) and retains its [MIT license](llama.cpp/LICENSE). It excludes upstream CI workflows and GGUF vocabulary fixtures. Builds from this repository display the fork’s Git commit hash.
- The source already includes the model publisher’s [explicit post-transform patch](model/runtime/llama-cpp-explicit-post.patch). The repository also includes the [model license](model/LICENSE), pinned revision, and checksum.
- The Metal implementation builds on Balint Kardos’s [PR 34953](https://github.com/ggml-org/llama.cpp/pull/34953) and [commit dc9a926](https://github.com/ggml-org/llama.cpp/commit/dc9a926adee71938cdde1d440aef54778fc1cd3f), with additional local optimizations and tests.
- The verified static web UI bundle comes from [ggml-org/llama-ui](https://huggingface.co/buckets/ggml-org/llama-ui). The optional draft model comes from [z-lab/Qwen3.8-27B-DFlash2-GGUF](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF/tree/2d9571f8ce46e151f61c6499c99dee6079e1d610).
