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

## M4 Pro benchmarks

On a 20-core GPU with 48 GiB of unified memory, **DFlash2 increased decoding speed from 33.39 to 79.69 tokens/s (2.39×) for short Python functions**. It also sped up the math and longer coding prompts, but slowed down both prose explanations.

| HTTP workload | DFlash2 off (tokens/s) | DFlash2 on (tokens/s) | Draft tokens accepted |
|---|---:|---:|---:|
| Short Python functions, 6 prompts × 3 runs | 33.39 | **79.69** | 94.1% |
| **Mixed workload, 4 prompts below** | **34.42** | **39.23** | **53.4%** |
| Python code and explanation | 34.89 | 49.84 | 59.8% |
| Math | 34.57 | 50.80 | 58.2% |
| Korean explanation | 34.76 | 32.48 | 30.3% |
| English explanation | 33.50 | 31.83 | 36.3% |

We alternated which mode ran first on the same server, with one request at a time, thinking and prompt caching off, and 262,144 context tokens split across four slots. Rates exclude the first token of each response and use total server decode time. All mixed responses hit the 256-token limit. All short functions finished within 512 tokens. Including prompt processing, the 18 short requests took 49.63 seconds without drafting and 27.69 seconds with drafting. We did not test code correctness.

In a separate run without the draft model loaded, the mixed workload reached 34.40 tokens/s. Over five runs, `llama-bench` averaged **126.56 tokens/s** for 512-token prompt processing and **33.57 tokens/s** for 128-token generation. [View the measurements](benchmarks/m4-pro.json).

## M1 Max benchmarks

The test Mac had a 32-core GPU and 64 GiB of unified memory. With `--gpu-layers 99`, all 66 layers ran on the GPU. The context window was set to 262,144 tokens. We did not test a full context window.

**General single-request decoding fell short of 50 tokens per second.** The short Python tasks averaged 56.71 tokens per second with drafting enabled.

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
```

## Related guides

- [macOS deployment with launchd, Tailscale, and optional DFlash2](deployment/README.md)
- [Codex CLI and Claude Code setup](cli/README.md)

## Sources and licenses

- The source snapshot comes from [ggml-org/llama.cpp b12886](https://github.com/ggml-org/llama.cpp/tree/1f1e6cb26a478c772d8d1c1d456f62ecd1a3be6c) and retains its [MIT license](llama.cpp/LICENSE). It excludes upstream CI workflows and GGUF vocabulary fixtures. Builds from this repository display the fork’s Git commit hash.
- The source already includes the model publisher’s [explicit post-transform patch](model/runtime/llama-cpp-explicit-post.patch). The repository also includes the [model license](model/LICENSE), pinned revision, and checksum.
- The Metal implementation builds on Balint Kardos’s [PR 34953](https://github.com/ggml-org/llama.cpp/pull/34953) and [commit dc9a926](https://github.com/ggml-org/llama.cpp/commit/dc9a926adee71938cdde1d440aef54778fc1cd3f), with additional local optimizations and tests.
- The verified static web UI bundle comes from [ggml-org/llama-ui](https://huggingface.co/buckets/ggml-org/llama-ui). The optional draft model comes from [z-lab/Qwen3.8-27B-DFlash2-GGUF](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF/tree/2d9571f8ce46e151f61c6499c99dee6079e1d610).
