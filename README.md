# ternaries

**Three values. Fewer bits. Faster local AI.**

Fast bitwise inference for ternary LLMs on Apple Silicon. Powered by Metal, popcount, and packed ternary kernels.

**English** · [한국어](README.ko.md) · [Download for macOS arm64](https://github.com/Beomi/ternaries/releases/latest) · [Build from source](#build-and-run) · [Credits and licenses](#sources-and-licenses)

ternaries uses and modifies [llama.cpp](https://github.com/ggml-org/llama.cpp) and its ggml backend under the [MIT license](LICENSE). Its [Metal kernels](llama.cpp/ggml/src/ggml-metal/kernels/mul_mv.metal) use masks to skip zero weights and flip signs for negative weights. For Loyal 6GB and Puli, population counts across activation bit planes give the integer dot product.

## Choose a model

| Model and setup | GGUF size | Release launcher | Local port |
|---|---:|---|---:|
| [Loyal 6GB](#loyal-6gb) · original TQ1_0 GGUF | 6.16 GB | `./run-loyal.sh` | 18080 |
| [Loyal Puli 30B](model/loyal-puli-30b/README.md) · dense ternary projections | 8.87 GB | `./run-puli.sh` | 18082 |
| [Pack-of-Pups](model/pack-of-pups/README.md) · 8 of 256 experts per layer | 20.76 GB | `./run-pups.sh` | 18081 |

Download the **arm64 tarball** and **SHA256SUMS** from the [latest release](https://github.com/Beomi/ternaries/releases/latest). Verify with `shasum -a 256 -c SHA256SUMS`, extract the archive, then follow the included README for your model. The launchers ship in the binary archive. Download weights separately. Puli and Pack-of-Pups need the included converters. GGUF size is disk usage, and inference needs additional memory.

Based on Loyal Puli 30B by [Loyal](https://loyal.ai), converted to GGUF bit masks with Metal popcount kernels. See the [Puli license](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/4050012f91e3fb088446b4938b4fbb3553564bc0/LICENSE-NAL.txt).

## Performance on Apple M4 Pro

| Model · mode | Prefill (PP512) | Decode (TG128) |
|---|---:|---:|
| [Loyal 6GB](benchmarks/m4-pro.json) · FP16 prefill, popcount decode | 126.56 | 33.57 |
| [Puli 30B](benchmarks/loyal-puli-m4-pro.json) · default | 129.79 | 23.62 |
| Puli 30B · all projections bitwise | 43.36 | 19.26 |
| [Pack-of-Pups](benchmarks/pack-of-pups-upstream-m4-pro.json) · default | 42.28 | 20.92 |
| Pack-of-Pups · bitwise experts only | 228.92 | 34.95 |

All figures are tokens/s on a 48 GiB M4 Pro. PP512 processes a 512-token prompt. TG128 measures 128 single-token steps in a separate test. Loyal 6GB averages five runs from an earlier build. Puli and Pack-of-Pups average six runs each. The linked results include the test settings.

- **Puli** defaults to tiled Metal prefill for longer prompts and popcount decoding. Set `GGML_METAL_PULI_ALL_BITS=1` to use bitwise kernels for every learned projection, including K/V and the output head.
- **Pack-of-Pups** keeps routed experts bitwise in both modes. Set `GGML_METAL_PUPS_BIT_LINEAR=0` to use standard Metal kernels for the other projections. This was the faster mode in both tests.

## Build and run

Build once from the repository root on an Apple Silicon Mac with Xcode Command Line Tools, CMake and Python 3. Install the Hugging Face CLI (`hf`) to download weights.

```sh
./build.sh
python3 validation/check-penalties.py llama.cpp
python3 validation/check-top-k.py llama.cpp
```

[build.sh](build.sh) checks the [web UI bundle](vendor/SHA256SUMS), builds the Release binaries in `llama.cpp/build/bin/` with Metal and Accelerate, and runs sampler and kernel tests. For the two converted models, continue with the [Puli converter](model/loyal-puli-30b/README.md#build-and-convert) or the [Pack-of-Pups converter](model/pack-of-pups/README.md#build-and-convert).

## Loyal 6GB

This walkthrough uses [LoyalAI/loyal-6gb](https://huggingface.co/LoyalAI/loyal-6gb/tree/0508997ee518ecf7372cddf59200c83a694ab27f). The video, implementation notes and historical benchmarks below cover this model.

### Download and verify the model

```sh
hf download LoyalAI/loyal-6gb loyal-6gb.gguf --revision "$(cat model/REVISION)" --local-dir model
(cd model && shasum -a 256 -c SHA256SUMS)
```

The GGUF file is 6.16 GB. Allow additional memory for packed weights, the KV cache, recurrent state, and temporary buffers.

### Start the local server

```sh
GGML_METAL_TQ1_POPCOUNT=1 GGML_METAL_TQ1_VERIFY=1 GGML_METAL_TQ1_BIT_PREFILL=1 \
  ./llama.cpp/build/bin/llama-server \
  --model model/loyal-6gb.gguf --alias loyal --ctx-size 262144 \
  --gpu-layers 99 --flash-attn on --jinja --reasoning-format deepseek \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 1.5 \
  --ubatch-size 512 --host 127.0.0.1 --port 18080
```

This command enables the M1 Max bitwise prefill path. It can use an additional 5.51 GB for cached lookup weights and can change token selection through Q8 rounding. For FP16 prefill, set `GGML_METAL_TQ1_BIT_PREFILL=0`. Single-token decoding still uses popcount.

This command listens on IPv4 loopback only. If Loyal is already running on port 18080, skip the launch step. Send a request to the `loyal` model from another terminal.

```sh
curl --noproxy '*' -fsS http://127.0.0.1:18080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"loyal","messages":[{"role":"user","content":"What is 8 times 7?"}],"chat_template_kwargs":{"enable_thinking":false},"max_tokens":64}'
```

The example disables thinking for a short answer. To keep reasoning within a budget, replace the `chat_template_kwargs` field with `"reasoning_budget_tokens": 256` and raise `max_tokens` to leave room for the answer. The server reuses a common prompt prefix when a compatible state is available.

### Video walkthrough

https://github.com/user-attachments/assets/601463c0-63a2-4781-80ea-19d5349159f1

The 2:44 intro shows how the engine decodes ternary weights with bitwise operations and how it compares with llama.cpp on M1 Max and M4 Pro ([MP4](media/loyal-6gb-metal-intro.mp4)).

[Compare the optimized code with the baseline](https://github.com/Beomi/ternaries/compare/5d1d395...f34be98) · [Metal kernels](llama.cpp/ggml/src/ggml-metal/kernels/mul_mv.metal) · [Server](llama.cpp/tools/server) · [M4 Pro data](benchmarks/m4-pro.json) · [M1 Max data](benchmarks/m1-max-nominal.json)

## Loyal 6GB benchmarks

On M4 Pro, this fork decoded **33.57 tokens/s** with the original Loyal GGUF. That is **3.69× (+269%)** versus the community Metal kernel and **4.24× (+324%)** versus llama.cpp with CPU fallback.

| Chip · test (tokens/s) | This fork | Community Metal¹ | llama.cpp b12886 · CPU fallback |
|---|---:|---:|---:|
| M4 Pro · decode | **33.57**<br>(4.2x) | 9.09<br>(1.1x) | 7.92 |
| M4 Pro · prefill | **126.56**<br>(2.7x) | 122.05<br>(2.6x) | 46.72 |
| M1 Max · decode² | **43.83** | 14.68 | 4.59 |
| M1 Max · prefill² | **241.53** | — | — |

Parentheses show speed relative to original llama.cpp in the same row.

¹ All M4 Pro builds used llama.cpp b12886 and the required Loyal patch. We measured decoding with TG128 and prefill with PP512, averaging five runs each without speculative decoding. [Community Metal](benchmarks/m4-pro-community.json) adds [Balint Kardos’s TQ1_0 patch](https://github.com/ggml-org/llama.cpp/commit/dc9a926adee71938cdde1d440aef54778fc1cd3f). [Original llama.cpp](benchmarks/llama-cpp-baseline.json) runs unsupported TQ1_0 operations on the CPU.

² The [M1 Max results](benchmarks/m1-max-nominal.json) average five fresh processes per test with bitwise prefill enabled and the macOS thermal state at `nominal`. The earlier Metal and CPU measurements used 33 input and 24 output tokens, so their workloads differ from PP512 and TG128.

## How Loyal 6GB runs on Metal

### Weight packing

Five ternary weights have 243 possible combinations, so they fit in one byte. For each input column, the [packing kernel](llama.cpp/ggml/src/ggml-metal/kernels/mul_mv.metal) groups five adjacent output rows and preserves five FP16 scale factors per 256 columns. The GGUF stays unchanged.

### Single-token decoding

The kernel converts activations to symmetric 8-bit integers. AND masks out zero weights, XOR negates contributions from negative weights, and population counts on the eight bit planes produce the integer dot product. Scaling and normalization use floating-point arithmetic.

### Candidate verification

The engine reuses the packed weights and the Q3_K output cache across single-token decoding and multi-token verification. It fuses parts of recurrent state storage, normalization, the Hadamard transform, and activation quantization. With optional DFlash2 drafting, Loyal verifies the proposed tokens.

## Loyal 6GB benchmark details

The [M4 Pro](benchmarks/m4-pro.json) had a 20-core GPU and 48 GiB of unified memory. The [M1 Max](benchmarks/m1-max.json) had a 32-core GPU and 64 GiB.

PP512 measures 512-token prompt processing. TG128 measures 128 single-token steps from an empty cache. The M1 Max rows use five independent processes at `nominal`. The two sustained-load rows are [earlier three-run averages](benchmarks/m1-max.json) from the build that averaged 40.52 tokens/s at `nominal`.

Only the older rows include the historical speedups against the M1 Max CPU fallback (4.59 tokens/s for decoding and 9.40 for prefill).

| Test (tokens/s) | M4 Pro | M1 Max |
|---|---:|---:|
| llama-bench PP512 | 126.56<br>13.46× (+1,246%) | **241.53** |
| llama-bench TG128 | 33.57<br>7.31× (+631%) | **43.83** |
| TG128 after sustained load 1 | — | 27.00<br>5.88× (+488%) |
| TG128 after sustained load 2 | — | 24.69<br>5.38× (+438%) |

To repeat the M1 Max tests, run each command in a fresh process five times.

```sh
GGML_METAL_TQ1_POPCOUNT=1 GGML_METAL_TQ1_VERIFY=1 GGML_METAL_TQ1_BIT_PREFILL=1 \
  ./llama.cpp/build/bin/llama-bench -m model/loyal-6gb.gguf -ngl 99 -fa on -t 8 -ub 512 -p 512 -n 0 -r 1
GGML_METAL_TQ1_POPCOUNT=1 GGML_METAL_TQ1_VERIFY=1 GGML_METAL_TQ1_BIT_PREFILL=1 \
  ./llama.cpp/build/bin/llama-bench -m model/loyal-6gb.gguf -ngl 99 -fa on -t 8 -ub 512 -p 0 -n 128 -r 1
```

### Experimental bitwise prefill on M1 Max

The 32-core M1 Max processed **1,024 uncached tokens in 4.048 s (252.94 tokens/s)** at the median of [five nominal runs](benchmarks/m1-max-nominal.json). The fastest run reached 253.36 tokens/s. All 248,320 final logits matched across runs. The 1,000 tokens/s target requires 1.024 s, so the doubling test stopped at 1,024 tokens.

In a separate test, each of five processes kept the state from the 1,024-token prompt and continued with 128 greedy decoding steps. The medians were 244.31 tokens/s for prefill and 34.89 tokens/s for decoding, including token selection and first use of the decoder. The combined median was 7.86 s. All five runs generated the same token IDs.

We ran a separate three-process comparison for each row below. The last column gives the range of mean GPU clocks across those runs. The GPU ran at lower clocks in the popcount trials, which affects the size of the speed difference.

| Q8 activation path | Warmup tokens | Median time | Median tokens/s | GPU MHz |
|---|---:|---:|---:|---:|
| Four-trit lookup, balanced | 256 | 4.193 s | **244.21** | 1,274–1,296 |
| Four-trit lookup, original order | 256 | 4.394 s | 233.03 | 1,292–1,296 |
| Decode bit planes with popcount | 256 | 12.641 s | 81.01 | 936–966 |
| Four-trit lookup, balanced | 0 | 4.474 s | 228.87 | 1,282–1,296 |
| Four-trit lookup, original order | 0 | 4.513 s | 226.88 | 1,296 |
| Streamed weights | 256 | 4.484 s | 228.35 | 947–1,296 |

Each run uses one sequence, batch 1,024 and microbatch 512. After warming up on unrelated tokens, the driver clears the KV cache and recurrent state. It times batching, GPU synchronization and retrieving the final logits. It excludes model loading, tokenization and generation. The two rows without warmup include the initial weight conversion.

The same Metal code reached 247.61 tokens/s in a separate three-process check before the full rebuild. An earlier build reached 248.57 tokens/s at 1,296 MHz. The [measurement record](benchmarks/m1-max-bit-prefill.json) includes the raw times, clock samples, dispatch counts and earlier builds.

#### Where the time goes

A separate run with GPU timestamps measured 3.667 s in the 794 main lookup calls and 0.486 s in other kernels. Lookup accounted for **88.3%** of total kernel time. If the other kernels took the same time and we ignored CPU overhead and overlap, the target would leave 0.538 s for lookup, requiring about 6.8× its measured throughput.

Two consecutive tokens now share an output write after their recurrent state updates. The GPU also starts long causal attention with the queries that have the most keys to visit. At 64 or more positions, a compatible GPU can combine the recurrent gate, signed Hadamard transform and Q8 packing. On this input that removed 94 dispatches and reduced cumulative scratch allocations by 24 MiB.

In a development build, comparing the same layer positions across four profiles attributed about 30 ms to these changes. Full-prompt times varied more. The new paths won five of eight pairs with a median saving of 28 ms per pair. See `recurrent_prefill` in the measurement record.

#### How lookup works

Four ternary weights select one of 81 signed sums of Q8 activations. The GPU uses shifts and masks to extract each seven-bit index. Sign symmetry lets it build the table from 14 pair sums. Each 32-bit addition accumulates two tokens. A bias keeps both 16-bit halves in the range 0 to 65,024 over 256 channels, preventing carries between them.

The balanced table gives 40 sums a second slot, for 121 slots in all. During weight conversion the GPU uses masks and population counts to identify simultaneous reads from each memory bank. It redirects a read to the copy if this reduces contention. Lanes requesting the same sum use one address. All addresses still fit in seven bits, so the cache no longer needs a separate 238 MB map. The long-prompt kernel uses 30,976 bytes of threadgroup memory.

| Weight setting | Effect | Peak sampled Metal allocation |
|---|---|---:|
| Default for bitwise prefill | Cache 5.51 GB of balanced indices and scales | 12.81 GB |
| `GGML_METAL_TQ1_LUT_BALANCE=0` | Keep the original 5.51 GB lookup layout | 12.81 GB |
| `GGML_METAL_TQ1_LUT_CACHE=0` | Convert weights per projection | 7.40 GB |

These allocation samples use a 1,024-token context. With a 512-token microbatch, the two prompt passes needed six scratch allocations and reused a buffer across encoders 16 times. The benchmark records these counts in `tq1_scratch` after warmup. Up to 5.06 GB of decode masks can coexist with the lookup cache. With `--load-mode none`, the backend copies the weights and converts them on demand. These options leave the KV cache policy unchanged.

With 4–48 new positions, the engine computes 256-channel sums in parallel and combines them in order. Two or three positions use the decode masks to form the same sums. For 38 tested prompt splits with a final batch of two or more tokens, the final logits matched a 512 + 512 split. A one-token tail retained the decoder's original result.

#### Short attention and checkpoints

The server can split 1,024 tokens into 508, 512 and 4 positions to save checkpoints. Six consecutive requests to a local HTTP server with zero cache hits reached a median of **207.67 tokens/s**.

For two through eight new positions and at least 64 keys, eight SIMD groups process a pair of query heads. They compute running maxima in parallel and apply value updates in key order. In 21 paired checks with a 1,020-token checkpoint, the new table layout reduced the median time for the final four tokens from **42.28 ms to 41.38 ms**. The timing excludes restoration and the prefix. See `duplicate_slots` in the [benchmark data](benchmarks/m1-max-bit-prefill.json).

#### Checking speed and accuracy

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

Use a new output directory per invocation. `--bits --double --runs 3` starts at 1,024 and doubles the input only when the rate at the median elapsed time reaches 1,000 tokens/s. Add `--text FILE` to select a different input. The HTTP check starts its own server on a temporary loopback port. `--compare-layouts` compares the two cache layouts byte for byte at every position, using about 1 GB of temporary space per 1,024 tokens.

The `--recycle` test compares four reused slots with independent requests. In the bitwise Qwen3.5 TQ1_0 path, the engine visits KV rows in token order even when a freed region puts the end of a prompt before its prefix in memory. This keeps the attention reduction order stable.

To verify prefix reuse, run `python3 validation/bench-bit-server.py /tmp/loyal-prefix --runs 2 --check-prefix`. After timing fresh requests, it repeats the prompt and edits the last four or five tokens. For each case the ten highest-scoring token IDs and their log probabilities matched a full evaluation. With a microbatch of 512, editing four tokens reused 1,020, while editing five reused 508. For the five-token edit, microbatches of 64, 128, 256 and 1,024 reused 956, 892, 764 and zero tokens, respectively. Only requests with zero cached tokens contribute to the speed result. See `server_prefix_check` in the [benchmark data](benchmarks/m1-max-bit-prefill.json).

The timing audit checks coverage of 400 ternary projections, 96 recurrent gates, 16 attention layers and the final vocabulary projection. It rejects matrix multiplication dispatches. The gates, attention and Q3_K output use vector reductions. Scaling, normalization and softmax use floating-point arithmetic. The optional [weight check](validation/check-lut-cache.mm) decoded every cached index and matched all 24,326,963,200 trits and 95,027,200 scales to the original GGUF.

Each 256-weight block held 84 zeros and 172 nonzero weights. No scale was zero. The kernel accepts other sparsity patterns. Each prompt also used 91,914,240 groups of four activation channels across eight tokens. No such group was entirely zero on either prompt. See `activation_sparsity` for the diagnostic counts.

The fast lookup uses a different FP32 reduction order from the decoder. The top tokens matched at all 32 sampled checkpoints. The full check found agreement at **2,032 of 2,048 positions (99.22%)**. Six differed on source code and ten on a bilingual document. Generated text can therefore differ. These two prompts do not establish general model quality. `--all-positions` needs about 1 GB of temporary disk space for 1,024 positions.

#### Matching the decoder’s sum order

Set `GGML_METAL_TQ1_BIT_ORDERED=1` with bitwise prefill to reduce 32-channel partial sums in the decoder's order. This mode uses a 5.51 GB cache with bank balancing disabled. The ordered path matched popcount exactly across 320,581,120 logits on three inputs, including a 1,024-token prompt split at position 1,020. The slot test also compares mixed and separate requests with and without recurrent-state rollback.

```sh
python3 validation/bench-prefill.py /tmp/loyal-ordered --bits --ordered --double
python3 validation/bench-prefill.py /tmp/loyal-ordered-check --compare-bits --ordered --all-positions
python3 validation/check-state.py llama.cpp --bit-slots --ordered
```

#### Earlier builds on the same 1,024-token input

This comparison predates the 121-slot layout. It used the same GGUF, input tokens, benchmark driver and 256-token warmup. We ran three fresh processes per mode, with one sequence, a batch of 1,024 and a microbatch of 512. With 99 GPU layers requested, the earliest build sent TQ1_0 operations to the CPU. The last three rows use bitwise prefill and passed the dispatch audit.

| Engine | Median seconds | Tokens/s | Speedup over the first build |
|---|---:|---:|---:|
| Required Loyal patch only (79fe4ff), CPU fallback | 35.096 | 29.18 | 1.00× |
| Earlier Metal engine (6df3d57), FP16 matrix products | 8.395 | 121.98 | 4.18× |
| Bit planes and popcount | 9.813 | 104.35 | 3.58× |
| Lookup with decoder summation order | 7.508 | 136.39 | 4.67× |
| Earlier balanced 81-slot lookup | 4.186 | 244.60 | 8.38× |

The fast lookup path processed about twice as many tokens per second as the earlier Metal engine. This comparison includes differences in clock speed. The mean busy GPU clock was 1,296 MHz in all three fast lookup runs and 1,147–1,201 MHz in the earlier Metal runs.

We also compared every output position against the required-patch build on two 1,024-token inputs. Fast lookup matched its top token at 1,023 positions in code and 1,011 in bilingual documentation (2,034/2,048 or 99.32%). Mean next-token negative log likelihood changed from 1.62616 to 1.62664 nats. This check used 2,046 labels and ran separately from the timings. [Build settings, trial order and per-input results](benchmarks/m1-max-bit-prefill.json) are under `matched_input_comparison`.

#### Measuring the lookup bottleneck

The [isolated lookup test](validation/bench-bit-tables.mm) measured **4.10 TB/s with 81 slots and 4.51 TB/s with 121 slots** (+10.0%, median of 51 runs). It uses the first FFN gate weights and prefilled tables. The CPU independently assigned all 8,388,608 sample indices and checked the GPU's choices. These rates count repeated on-chip reads.

In a separate profile at 1,296 MHz, the lookup kernels took 3.604 s, or 87.3% of GPU kernel time. They read 12.32 TB of logical table entries per 1,024 tokens. Holding all other kernel durations fixed at their combined 0.522 s leaves 0.502 s for lookups at the target speed. That would require 24.54 TB/s for this layout. This estimate assumes no overlap or host overhead. A sweep of 90 configurations is included in the benchmark data.

Run `./build.sh` before using `--balance`. The probe loads the generated Metal source from the local build. For a different build directory, pass the path to `ggml-metal-embed-mul_mv.metal` after the GGUF path.

```sh
clang++ -std=c++17 -O3 -fobjc-arc validation/bench-bit-tables.mm -framework Foundation -framework Metal -o bench-bit-tables
./bench-bit-tables --balance 51 model/loyal-6gb.gguf
./bench-bit-tables --sweep 25 model/loyal-6gb.gguf
```

### FP16 prefill on M1 Max

Each run processed 4,096 new tokens from the bundled source code with one sequence and an empty cache. The [benchmark](validation/bench-prefill.py) measures through the final logits, including GPU synchronization. Loading the model, tokenizing the input, warming up on a separate prompt and generating tokens are outside the timer.

| Engine | Microbatch | Median s | Range s | Tokens/s |
|---|---:|---:|---:|---:|
| Previous kernels | 256 | 32.28 | 29.29–37.09 | 126.88 |
| Updated kernels | 256 | 28.47 | 27.11–35.31 | 143.88 |
| Updated kernels | 2,048 | 28.40 | 28.06–34.32 | 144.21 |

At microbatch 256, median throughput was **13.4% higher** with the update. Each row summarizes three runs. [GPU clocks](benchmarks/m1-max-pp4096.json) varied between runs, so the timing difference includes clock variation. All nine runs returned byte-identical values for all 248,320 final logits.

Run these commands from the repository root after building the engine and downloading the model. Each run needs a new output directory.

```sh
python3 validation/bench-prefill.py /tmp/loyal-before --baseline
python3 validation/bench-prefill.py /tmp/loyal-after
cmp /tmp/loyal-before/last.f32 /tmp/loyal-after/last.f32
```

The new kernels pack groups of 32 positions using 16-byte stores, share keys and values across 32 queries and reuse each query and key across four recurrent state rows. Set `GGML_METAL_TQ1_PREFILL=0` to compare with the previous prefill path while keeping the decode optimizations.

For a threshold test, add `--double` to the benchmark command. It starts at 4,096 tokens in 2 seconds and doubles both the input size and the time budget after each pass, up to 200,000 tokens in 100 seconds. It stops on the first miss.

### M1 Max reference measurements

The original tests used llama.cpp b12886 (`1f1e6cb`) with the [required Loyal patch](model/runtime/llama-cpp-explicit-post.patch), 8 CPU threads and a 262,144-token context. Each mode ran one request. Decode speed excludes the first token. The first TQ1_0 Metal kernel raised decoding to **3.20× (+220%)** the Metal fallback rate.

| M1 Max execution mode | Prefill (tokens/s) | Decode (tokens/s) | ms/token | Total time |
|---|---:|---:|---:|---:|
| Naive CPU | 9.19 | 7.53 | 132.73 | 6.64 s |
| **Naive Metal (CPU fallback)** | **9.40** | **4.59** | 217.95 | 8.52 s |
| First TQ1_0 Metal kernel | 55.83 | 14.68 | 68.10 | 2.16 s |

### M4 Pro vs. CPU fallback on the same device

We also tested [the build with only the required patch](benchmarks/llama-cpp-baseline.json) on M4 Pro. These ratios use the M4 Pro baseline for each workload. The baseline ran each HTTP prompt once. Rates are in tokens/s.

- **PP512** 46.72 → 126.56 (2.71×, +171%)
- **TG128** 7.92 → 33.57 (4.24×, +324%)
- **Mixed HTTP** 8.08 → 34.42 (4.26×, +326%)
- **Short Python functions** 8.57 → 33.39 (3.89×, +289%)

## Loyal 6GB with DFlash2

DFlash2 helped most on short Python functions. On the mixed workload it raised M4 Pro throughput from 34.42 to 39.23 tokens/s and reduced M1 Max throughput from 29.87 to 27.99 tokens/s.

“Off” and “on” refer to DFlash2. Ratios use the same M1 Max CPU fallback baseline (4.59 tokens/s).

| Workload (tokens/s) | M4 Pro off | M1 Max off | M4 Pro on | M1 Max on |
|---|---:|---:|---:|---:|
| **Short Python functions** | **33.39**<br>7.27× (+627%) | **28.34**<br>6.17× (+517%) | **79.69**<br>17.36× (+1,636%) | **56.71**<br>12.36× (+1,136%) |
| **Mixed workload (next four rows)** | **34.42**<br>7.50× (+650%) | **29.87**<br>6.51× (+551%) | **39.23**<br>8.55× (+755%) | **27.99**<br>6.10× (+510%) |
| Python code and explanation | 34.89<br>7.60× (+660%) | 42.00<br>9.15× (+815%) | 49.84<br>10.86× (+986%) | 27.72<br>6.04× (+504%) |
| Math | 34.57<br>7.53× (+653%) | 26.54<br>5.78× (+478%) | 50.80<br>11.07× (+1,007%) | 37.16<br>8.10× (+710%) |
| Korean explanation | 34.76<br>7.57× (+657%) | 27.75<br>6.05× (+505%) | 32.48<br>7.08× (+608%) | 24.90<br>5.42× (+442%) |
| English explanation | 33.50<br>7.30× (+630%) | 27.49<br>5.99× (+499%) | 31.83<br>6.93× (+593%) | 25.15<br>5.48× (+448%) |

Against M4 Pro’s own CPU fallback, drafting reached 4.85× (+385%) on mixed tasks and 9.29× (+829%) on short Python functions.

- **HTTP tests.** Both servers offloaded all 66 layers to the GPU and split 262,144 context tokens across four slots. We sent one request at a time with thinking off. Decode speed excludes the first token of each response and uses total server decode time. Each mixed response reached 256 tokens. We generated each of six short functions three times per mode, except for one run each on M1 Max with drafting off.
- **M4 Pro.** We alternated which mode ran first with prompt caching off. The target accepted 94.1% of draft tokens for short functions and 53.4% for mixed tasks (code 59.8%, math 58.2%, Korean 30.3%, English 36.3%). All 18 short requests per mode finished within 512 tokens each. Including prompt processing, they took 49.63 seconds with drafting off and 27.69 seconds with it on. Without the draft model loaded, a separate mixed run reached 34.40 tokens/s.
- **M1 Max reasoning tests.** Two additional requests used all 2,048 tokens for reasoning and returned no answer text. Both produced answers with a 256-token reasoning budget.

## Related guides for Loyal 6GB

- [macOS deployment with launchd, Tailscale, and optional DFlash2](deployment/README.md)
- [Codex CLI and Claude Code setup](cli/README.md)

## Sources and licenses

- **Code attribution** — This project includes source code from [ggml-org/llama.cpp b12886](https://github.com/ggml-org/llama.cpp/tree/1f1e6cb26a478c772d8d1c1d456f62ecd1a3be6c) in [llama.cpp/](llama.cpp/). ternaries modifies the model loader and the ggml CPU and Metal backends, and adds model converters and validation tools.
- **MIT license** — Copyright (c) 2023-2026 The ggml authors. [LICENSE](LICENSE) and [llama.cpp/LICENSE](llama.cpp/LICENSE) retain the full [upstream license](https://github.com/ggml-org/llama.cpp/blob/1f1e6cb26a478c772d8d1c1d456f62ecd1a3be6c/LICENSE) and copyright notice.
- **Model weights** — Each model has its own terms. See [Loyal 6GB](model/LICENSE), [Pack-of-Pups](https://huggingface.co/LoyalAI/Pack-of-Pups/blob/0fd0bfd5114e9bb85a1423a2908c6eac22ccdc66/LICENSE) and [Loyal Puli 30B](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/4050012f91e3fb088446b4938b4fbb3553564bc0/LICENSE-NAL.txt). The code includes the Loyal 6GB publisher’s [Hadamard patch](model/runtime/llama-cpp-explicit-post.patch).
- The Metal implementation builds on Balint Kardos’s [PR 34953](https://github.com/ggml-org/llama.cpp/pull/34953) and [commit dc9a926](https://github.com/ggml-org/llama.cpp/commit/dc9a926adee71938cdde1d440aef54778fc1cd3f), with additional local optimizations and tests.
- The verified static web UI bundle comes from [ggml-org/llama-ui](https://huggingface.co/buckets/ggml-org/llama-ui). The optional draft model comes from [z-lab/Qwen3.8-27B-DFlash2-GGUF](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF/tree/2d9571f8ce46e151f61c6499c99dee6079e1d610).
