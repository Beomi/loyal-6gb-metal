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

With DFlash2, short Python functions reached **79.69 tokens/s on M4 Pro (17.36×, +1,636%)** and **56.71 tokens/s on M1 Max (12.36×, +1,136%)** relative to the original M1 Max Metal run. Against the faster CPU-only run, those rates were **10.58×** and **7.53×**, respectively.

Each cell shows tokens/s, then the multiple and percentage change from [M1 Max llama.cpp with Metal and CPU fallback](benchmarks/llama-cpp-baseline.json). The reference is **4.59 tokens/s for decoding** and **9.40 tokens/s for prefill** (PP512). The reference used a 33-token prompt and a 24-token reply. The workloads, lengths and, for M4 Pro, hardware differ, so these ratios include more than the effect of the code changes.

“Off” and “on” refer to DFlash2. A dash means no measurement is available.

| Workload (tokens/s) | M4 Pro off | M1 Max off | M4 Pro on | M1 Max on |
|---|---:|---:|---:|---:|
| **Short Python functions** | **33.39**<br>7.27× (+627%) | **28.34**<br>6.17× (+517%) | **79.69**<br>17.36× (+1,636%) | **56.71**<br>12.36× (+1,136%) |
| **Mixed workload (next four rows)** | **34.42**<br>7.50× (+650%) | **29.87**<br>6.51× (+551%) | **39.23**<br>8.55× (+755%) | **27.99**<br>6.10× (+510%) |
| Python code and explanation | 34.89<br>7.60× (+660%) | 42.00<br>9.15× (+815%) | 49.84<br>10.86× (+986%) | 27.72<br>6.04× (+504%) |
| Math | 34.57<br>7.53× (+653%) | 26.54<br>5.78× (+478%) | 50.80<br>11.07× (+1,007%) | 37.16<br>8.10× (+710%) |
| Korean explanation | 34.76<br>7.57× (+657%) | 27.75<br>6.05× (+505%) | 32.48<br>7.08× (+608%) | 24.90<br>5.42× (+442%) |
| English explanation | 33.50<br>7.30× (+630%) | 27.49<br>5.99× (+499%) | 31.83<br>6.93× (+593%) | 25.15<br>5.48× (+448%) |
| llama-bench PP512 | 126.56<br>13.46× (+1,246%) | — | — | — |
| llama-bench TG128 | 33.57<br>7.31× (+631%) | 40.52<br>8.83× (+783%) | — | — |
| TG128 after sustained load 1 | — | 27.00<br>5.88× (+488%) | — | — |
| TG128 after sustained load 2 | — | 24.69<br>5.38× (+438%) | — | — |

### M1 Max reference measurements

The original tests used llama.cpp b12886 (`1f1e6cb`) with the [required Loyal patch](model/runtime/llama-cpp-explicit-post.patch), 8 CPU threads and a 262,144-token context. Each mode ran one request. Decode speed excludes the first token. The first TQ1_0 Metal kernel raised decoding to **3.20× (+220%)** the Metal fallback rate.

| M1 Max execution mode | Prefill (tokens/s) | Decode (tokens/s) | ms/token | Total time |
|---|---:|---:|---:|---:|
| Naive CPU | 9.19 | 7.53 | 132.73 | 6.64 s |
| **Naive Metal (CPU fallback)** | **9.40** | **4.59** | 217.95 | 8.52 s |
| First TQ1_0 Metal kernel | 55.83 | 14.68 | 68.10 | 2.16 s |

### Same-device check on M4 Pro

We also tested [the build with only the required patch](benchmarks/llama-cpp-baseline.json) on M4 Pro. These ratios use the M4 Pro baseline for each workload. The baseline ran each HTTP prompt once. Rates are in tokens/s, with DFlash2 off unless specified.

- **PP512** 46.72 → 126.56 (2.71×, +171%)
- **TG128** 7.92 → 33.57 (4.24×, +324%)
- **Mixed HTTP** 8.08 → 34.42 (4.26×, +326%) · DFlash2 on 39.23 (4.85×, +385%)
- **Short Python functions** 8.57 → 33.39 (3.89×, +289%) · DFlash2 on 79.69 (9.29×, +829%)

### Benchmark conditions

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
