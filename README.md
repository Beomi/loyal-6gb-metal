# Loyal 6GB on Apple Silicon

**English** · [한국어](README.ko.md)

This llama.cpp fork runs [LoyalAI/loyal-6gb](https://huggingface.co/LoyalAI/loyal-6gb/tree/0508997ee518ecf7372cddf59200c83a694ab27f) on Apple Silicon. The Metal backend loads TQ1_0 weights from the original GGUF and uses bitwise operations for single-token decoding.

[Compare the optimized code with the baseline](https://github.com/Beomi/loyal-6gb-metal/compare/5d1d395...33d4a04) · [Metal kernels](llama.cpp/ggml/src/ggml-metal/kernels/mul_mv.metal) · [Server](llama.cpp/tools/server) · [M4 Pro data](benchmarks/m4-pro.json) · [M1 Max data](benchmarks/m1-max.json)

## Build and run

Use an Apple Silicon Mac with Xcode Command Line Tools, CMake, and Python 3. Install the Hugging Face CLI (`hf`) to download the model. Run these commands from the repository root.

### 1. Build the engine

```sh
./build.sh
python3 validation/check-penalties.py llama.cpp
python3 validation/check-top-k.py llama.cpp
```

[build.sh](build.sh) verifies the [web UI checksum](vendor/SHA256SUMS) and builds the Release binaries in `llama.cpp/build/bin/` with Metal, Accelerate, and native CPU optimizations. It also runs the sampler tests and the TQ1_0 tests on CPU and Metal.

### 2. Download and verify the model

```sh
hf download LoyalAI/loyal-6gb loyal-6gb.gguf --revision "$(cat model/REVISION)" --local-dir model
(cd model && shasum -a 256 -c SHA256SUMS)
```

The GGUF file is 6.16 GB. Allow additional memory for packed weights, the KV cache, recurrent state, and temporary buffers.

### 3. Start the local server

```sh
GGML_METAL_TQ1_POPCOUNT=1 GGML_METAL_TQ1_VERIFY=1 \
  ./llama.cpp/build/bin/llama-server \
  --model model/loyal-6gb.gguf --alias loyal --ctx-size 262144 \
  --gpu-layers 99 --flash-attn on --jinja --reasoning-format deepseek \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 1.5 \
  --ubatch-size 256 --host 127.0.0.1 --port 18080
```

This command listens on IPv4 loopback only. If Loyal is already running on port 18080, skip the launch step. Send a request to the `loyal` model from another terminal.

```sh
curl --noproxy '*' -fsS http://127.0.0.1:18080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"loyal","messages":[{"role":"user","content":"What is 8 times 7?"}],"chat_template_kwargs":{"enable_thinking":false},"max_tokens":64}'
```

The example disables thinking for a short answer. To keep reasoning within a budget, replace the `chat_template_kwargs` field with `"reasoning_budget_tokens": 256` and raise `max_tokens` to leave room for the answer. The server reuses a common prompt prefix when a compatible state is available.

## How the Metal backend works

### Weight packing

Five ternary weights have 243 possible combinations, so they fit in one byte. For each input column, the [packing kernel](llama.cpp/ggml/src/ggml-metal/kernels/mul_mv.metal) groups five adjacent output rows and preserves five FP16 scale factors per 256 columns. The GGUF stays unchanged.

### Single-token decoding

The kernel converts activations to symmetric 8-bit integers. AND masks out zero weights, XOR negates contributions from negative weights, and population counts on the eight bit planes produce the integer dot product. Scaling and normalization use floating-point arithmetic.

### Candidate verification

The engine reuses the packed weights and the Q3_K output cache across single-token decoding and multi-token verification. It fuses parts of recurrent state storage, normalization, the Hadamard transform, and activation quantization. With optional DFlash2 drafting, Loyal verifies the proposed tokens.

## M4 Pro vs. M1 Max

With DFlash2 enabled, short Python functions averaged **79.69 tokens/s on M4 Pro** and **56.71 tokens/s on M1 Max**. On the four mixed prompts, drafting improved throughput on M4 Pro and reduced it on M1 Max.

“Off” and “on” refer to DFlash2. A dash means no measurement is available.

| Workload (tokens/s) | M4 Pro off | M1 Max off | M4 Pro on | M1 Max on |
|---|---:|---:|---:|---:|
| **Short Python functions** | **33.39** | **28.34** | **79.69** | **56.71** |
| **Mixed workload (next four rows)** | **34.42** | **29.87** | **39.23** | **27.99** |
| Python code and explanation | 34.89 | 42.00 | 49.84 | 27.72 |
| Math | 34.57 | 26.54 | 50.80 | 37.16 |
| Korean explanation | 34.76 | 27.75 | 32.48 | 24.90 |
| English explanation | 33.50 | 27.49 | 31.83 | 25.15 |
| llama-bench PP512 | 126.56 | — | — | — |
| llama-bench TG128 | 33.57 | 40.52 | — | — |
| TG128 after sustained load | — | 27.00 / 24.69 | — | — |

The [M4 Pro](benchmarks/m4-pro.json) had a 20-core GPU and 48 GiB of unified memory. The [M1 Max](benchmarks/m1-max.json) had a 32-core GPU and 64 GiB. We tested the machines separately and did not control for differences in thermal conditions.

- **HTTP tests.** Both servers offloaded all 66 layers to the GPU and split 262,144 context tokens across four slots. We sent one request at a time with thinking off. Decode speed excludes the first token of each response and uses total server decode time. Each mixed response reached 256 tokens. We generated each of six short functions three times per mode, except for one run each on M1 Max with drafting off. We did not test code correctness or fill the context window.
- **M4 Pro.** We alternated which mode ran first with prompt caching off. The target accepted 94.1% of draft tokens for short functions and 53.4% for mixed tasks (code 59.8%, math 58.2%, Korean 30.3%, English 36.3%). All 18 short requests per mode finished within 512 tokens each. Including prompt processing, they took 49.63 seconds with drafting off and 27.69 seconds with it on. Without the draft model loaded, a separate mixed run reached 34.40 tokens/s.
- **llama-bench.** PP512 measures 512-token prompt processing. TG128 measures 128-token generation. Each result averages five runs except the two sustained-load sets, which average three runs each. The M1 Max recorded 40.52 tokens/s at nominal thermal state.
- **M1 Max reasoning tests.** Two additional requests used all 2,048 tokens for reasoning and returned no answer text. Both produced answers with a 256-token reasoning budget.

```sh
GGML_METAL_TQ1_POPCOUNT=1 GGML_METAL_TQ1_VERIFY=1 \
  ./llama.cpp/build/bin/llama-bench -m model/loyal-6gb.gguf -ngl 99 -fa on -t 8 -p 0 -n 128 -r 5
```

## Related guides

- [macOS deployment with launchd, Tailscale, and optional DFlash2](deployment/README.md)
- [Codex CLI and Claude Code setup](cli/README.md)

## Sources and licenses

- The source snapshot comes from [ggml-org/llama.cpp b12886](https://github.com/ggml-org/llama.cpp/tree/1f1e6cb26a478c772d8d1c1d456f62ecd1a3be6c) and retains its [MIT license](llama.cpp/LICENSE). It excludes upstream CI workflows and GGUF vocabulary fixtures. Builds from this repository display the fork’s Git commit hash.
- The source already includes the model publisher’s [explicit post-transform patch](model/runtime/llama-cpp-explicit-post.patch). The repository also includes the [model license](model/LICENSE), pinned revision, and checksum.
- The Metal implementation builds on Balint Kardos’s [PR 34953](https://github.com/ggml-org/llama.cpp/pull/34953) and [commit dc9a926](https://github.com/ggml-org/llama.cpp/commit/dc9a926adee71938cdde1d440aef54778fc1cd3f), with additional local optimizations and tests.
- The verified static web UI bundle comes from [ggml-org/llama-ui](https://huggingface.co/buckets/ggml-org/llama-ui). The optional draft model comes from [z-lab/Qwen3.8-27B-DFlash2-GGUF](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF/tree/2d9571f8ce46e151f61c6499c99dee6079e1d610).
