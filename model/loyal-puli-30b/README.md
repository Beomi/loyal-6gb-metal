# Loyal Puli 30B on Metal

Based on Loyal Puli 30B by [Loyal](https://loyal.ai). This fork converts the text checkpoint to packed bit masks and channel multipliers and runs ternary projections with Metal popcount. The upstream benchmark copies use restored Q4_K and Q8_0 weights.

[한국어](#한국어) · [Source revision](https://huggingface.co/LoyalAI/Loyal-Puli-30B/tree/4050012f91e3fb088446b4938b4fbb3553564bc0) · [Model license](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/4050012f91e3fb088446b4938b4fbb3553564bc0/LICENSE-NAL.txt) · [Usage policy](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/4050012f91e3fb088446b4938b4fbb3553564bc0/USAGE_POLICY.md)

## Build and convert

Run from the repository root on Apple Silicon with Xcode Command Line Tools, CMake and Python 3.11–3.13. Allow about 18 GB of disk space for the original and converted checkpoints plus build files. This is text-only inference.

```sh
./build.sh
python3 -m pip install torch numpy safetensors transformers==5.3.0 sentencepiece protobuf huggingface_hub
hf download LoyalAI/Loyal-Puli-30B --revision "$(cat model/loyal-puli-30b/REVISION)" --local-dir stage/Loyal-Puli-30B
(cd stage/Loyal-Puli-30B && shasum -a 256 -c ../../model/loyal-puli-30b/SHA256SUMS)
python3 llama.cpp/convert_loyal_puli.py stage/Loyal-Puli-30B --outfile model/loyal-puli-30b.gguf
python3 validation/check-puli.py stage/Loyal-Puli-30B model/loyal-puli-30b.gguf
```

The pinned publisher manifest lists a stale checksum for README.md. This repository's manifest uses the README from the pinned Git blob, includes the attribution license and checks the original publisher manifest itself. The 55 weight files retain their published hashes. The converter reads safetensors and does not execute downloaded Python files. It streams matrices without creating the full BF16 checkpoint.

## Modes

| Environment | Ternary projections | K, V and language head |
|---|---|---|
| Default | Q8 bit planes and popcount for 1–8 columns. Tiled Metal matrix kernel for longer prompts on compatible GPUs. | Standard GGML Q5_0 / Q8_0 kernels |
| `GGML_METAL_PULI_BIT_PREFILL=1` | Popcount at every length | Standard GGML Q5_0 / Q8_0 kernels |
| `GGML_METAL_PULI_ALL_BITS=1` | Popcount at every length | Signed integer shift-and-add |

Choose flags before starting the process. The last mode takes precedence. The bit paths use floating point for scales, gains, reductions and normalization. Flash Attention still uses standard Metal attention kernels. The CPU fallback uses masks with floating-point activations. Bit-plane quantization and tiled prefill can round differently.

Each of the 52 layers has six ternary matrices. Every 256 weights use 72 bytes in this fork's PULI type. Sixteen 32-bit words hold nonzero and negative masks, four bytes hold the 16 two-bit gains, and two log-scale bytes plus the FP16 row multiplier retain the source scale representation. A group of 16 activations shares one Q8 scale. XOR complements the signed input in each negative position. Counting the negative entries compensates for the one-unit error from complementing instead of negating.

The learned input multipliers are different for each projection, even for Q, K and V. Each projection applies its own multiplier before the normalized 512-point Walsh-Hadamard transform. The embedding lookup applies the transform first. The 3-bit embedding and 4-bit matrices are mapped to odd integer codes in Q4_0 and Q5_0 with halved scales. Eighteen V projections retain their signed 8-bit codes. The local GGUF requires this fork.

## Local API

Based on Loyal Puli 30B by [Loyal](https://loyal.ai), converted to GGUF bit masks. The API returns this credit in `X-Model-Attribution`. Keep the model credit visible in clients and follow the [license](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/4050012f91e3fb088446b4938b4fbb3553564bc0/LICENSE-NAL.txt) when using the model.

```sh
./llama.cpp/build/bin/llama-server -m model/loyal-puli-30b.gguf --alias puli --no-webui \
  -ngl 99 -c 8192 -np 1 --flash-attn on --jinja --reasoning-format deepseek \
  --temp 1 --top-p 0.95 --top-k 64 --min-p 0 --host 127.0.0.1 --port 18082
```

In another terminal run

```sh
curl --noproxy '*' -i -sS http://127.0.0.1:18082/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"puli","messages":[{"role":"user","content":"What is 8 times 7?"}],"chat_template_kwargs":{"reasoning_strength":"low"},"max_tokens":256}'
```

The standalone smoke test starts and stops its own temporary server. Use `python3 validation/check-puli-server.py`, optionally with `--bit-prefill` or `--all-bits`. It checks the header, English and Korean responses, streaming and the Metal kernel log.

## M4 Pro results

Apple M4 Pro, 48 GiB, Flash Attention on, 8 CPU threads. [Raw timing samples and standard deviations](../../benchmarks/loyal-puli-m4-pro.json) cover two processes with three repetitions per test. PP and TG are separate prompt processing and generation workloads in tokens/s. Loading and sampling are excluded. File sizes are decimal GB.

| Mode | GB | PP128 | PP512 | TG64 | TG128 |
|---|---:|---:|---:|---:|---:|
| Upstream Q4_K | 15.69 | 125.46 | 127.47 | 15.68 | 15.66 |
| Upstream Q8_0 | 29.61 | 129.94 | 131.82 | 8.71 | 8.70 |
| Fork Q4_K control | 15.69 | 123.83 | 127.03 | 15.51 | 15.51 |
| PULI default | 8.87 | 127.82 | 129.79 | 23.63 | 23.62 |
| PULI bit prefill | 8.87 | 47.49 | 48.00 | 23.45 | 23.62 |
| PULI all projections bitwise | 8.87 | 43.58 | 43.36 | 19.24 | 19.26 |

## Compare with upstream

Use an unmodified build of [llama.cpp 15dd768f](https://github.com/ggml-org/llama.cpp/commit/15dd768f9eafca0a24d9e2e063876d8034019a57) for the recorded comparison. Allow another 46 GB for the standard files. The helper reverses the latent representation using a normalized FWHT and the individual channel multipliers, rounds the restored rows to BF16, and runs the GGML reference quantizers. The original log scales and gains are included before restoration. The two quantized baselines are approximations. Only the Q4_K control runs use exactly the same file in both engines.

```sh
mkdir -p stage/puli-bench
(cd llama.cpp && c++ -O3 -std=c++17 -Iinclude -Iggml/include -Iggml/src \
  ../validation/puli-standard.cpp build/ggml/src/libggml-base.a -o build/bin/puli-standard)
for q in q4_k q8_0; do
  llama.cpp/build/bin/puli-standard model/loyal-puli-30b.gguf "stage/puli-bench/$q.gguf" "$q"
done
python3 validation/bench-puli.py --work stage/puli-bench --upstream /path/to/llama.cpp --outfile stage/puli-bench/results.json
```

## 한국어

Based on Loyal Puli 30B by [Loyal](https://loyal.ai). 원본 텍스트 모델을 GGUF 비트 마스크 형식으로 변환하고 삼진 투영에 popcount를 적용했습니다. 원본과 변환 파일을 합해 약 16GB입니다. 빌드·다운로드·검증 명령은 위에 있습니다. 배포본의 README 체크섬만 실제 리비전과 달라 이 저장소의 검증 목록에 해당 리비전의 값을 기록했습니다. 모델 가중치 55개 파일의 해시는 배포본과 같습니다.

기본 설정은 짧은 입력과 한 토큰씩 생성할 때 삼진 가중치를 비트 연산으로 처리하고, 긴 프롬프트는 Metal 행렬 커널을 사용합니다. 프리필까지 삼진 가중치에 popcount를 적용하려면 `GGML_METAL_PULI_BIT_PREFILL=1`로 실행하세요. K·V와 출력 헤드까지 일반 행렬곱 커널을 피하려면 `GGML_METAL_PULI_ALL_BITS=1`을 사용하세요. 스케일, 정규화, Flash Attention은 부동소수점 계산을 유지합니다.

기본 서버는 로컬 18082 포트를 사용합니다. 위 API 예시에서 추론 강도는 `low`입니다. 비교용 Q4_K·Q8_0는 원본의 회전과 배율을 가중치에 복원한 뒤 재양자화한 파일입니다. 성능 비교만으로 세 형식의 모델 품질이 같다고 판단할 수 없습니다.
