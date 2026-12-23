# Pack-of-Pups on Apple Silicon

[한국어](#한국어) · [Model and license](https://huggingface.co/LoyalAI/Pack-of-Pups/tree/0fd0bfd5114e9bb85a1423a2908c6eac22ccdc66)

Run from the repository root. Use Apple Silicon, Xcode Command Line Tools, CMake, Python 3.11–3.13 and the Hugging Face CLI. Allow about 40 GB of free disk space for the source and converted weights. The original Loyal GGUF and server configuration stay separate.

## Build and convert

```sh
./build.sh
python3 -m pip install torch numpy safetensors transformers==5.3.0 sentencepiece protobuf huggingface_hub
hf download LoyalAI/Pack-of-Pups --revision "$(cat model/pack-of-pups/REVISION)" --local-dir stage/Pack-of-Pups
(cd stage/Pack-of-Pups && shasum -a 256 -c SHA256SUMS)
python3 llama.cpp/convert_pack_of_pups.py stage/Pack-of-Pups --outfile model/pack-of-pups.gguf
python3 validation/check-pups.py --checkpoint stage/Pack-of-Pups model/pack-of-pups.gguf
```

Use this fork's binaries. The converter streams the v2 shards directly and writes two local GGUF types, PUPS and PUPS_PLE. It skips the BF16 unpacking step. It refuses to overwrite an existing output or partial file. Run `python3 validation/check-pups.py` without arguments to test synthetic packing and rotation. The build runs the CPU and Metal routing tests. After conversion, run `python3 validation/check-pups-server.py` to start a temporary loopback server, check English, Korean and multi-batch prompts, inspect the kernel log and run a CPU-only load and inference check.

## Serve

```sh
./llama.cpp/build/bin/llama-server -m model/pack-of-pups.gguf --alias pack-of-pups \
  -ngl 99 -c 8192 -np 1 --flash-attn on --jinja --reasoning-format deepseek \
  --temp 1 --top-p 0.95 --top-k 20 --min-p 0 --host 127.0.0.1 --port 18081
```

In another terminal run

```sh
curl --noproxy '*' -fsS http://127.0.0.1:18081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"pack-of-pups","messages":[{"role":"user","content":"What is 8 times 7?"}],"chat_template_kwargs":{"enable_thinking":false},"max_tokens":64}'
```

## What uses bit operations

- Each token selects 8 of 256 experts per layer. Both prompt and decode use the same Metal kernel, `kernel_mul_mv_id_pups_f32`. No TQ1 environment flags are needed. The graph uses GGML's routed operation for scheduling. The kernel bypasses the dense matrix kernels.
- The converter folds the checkpoint signs into negative masks. A 512-wide normalized fast Walsh-Hadamard transform runs on activations. For every four weights, the kernel masks zeros, flips signs with XOR, and counts nonzero bits to apply the 2-bit step correction. The scale is shared by 256 weights. Activations, sums and scales use floating point. The result can differ from rounding each reconstructed weight to BF16.
- For the other learned projections (including the attention projections, router, shared layers and output head), Metal extracts the sign, exponent and significand of each weight. The kernel doubles and adds selected activations, applies the exponent, then reduces the sums. It can process four tokens per weight read. Set `GGML_METAL_PUPS_BIT_LINEAR=0` before starting the server to allow standard dense kernels for these projections while keeping the routed experts bitwise.
- The CPU gathers just the requested 128-entry n-gram rows from the packed table. The CPU fallback for non-ternary projections uses standard ggml operations. Flash Attention, recurrent state updates, normalization and other activation operations retain the usual floating-point kernels. This is a text-only model without MTP or vision.

## Apple M4 Pro (48 GiB)

[Three runs per test](../../benchmarks/pack-of-pups-m4-pro.json), in tokens per second. Both modes use bitwise routed experts. The default (`1`) also uses bit operations for the other projections.

| `GGML_METAL_PUPS_BIT_LINEAR` | Prompt (128 tokens) | Decode (64 tokens) |
|---|---:|---:|
| `1` | 43.97 | 21.09 |
| `0` | 229.24 | 35.55 |

## 한국어

저장소 루트에서 위의 빌드·변환 명령을 순서대로 실행하세요. 원본과 변환 파일을 함께 보관하려면 디스크 여유 공간을 약 40GB 확보하세요. 체크포인트를 BF16 전체 모델로 풀지 않고 이 포크 전용 GGUF로 변환합니다. 기존 출력 파일과 변환 중인 파일은 덮어쓰지 않습니다. 서버는 기존 Loyal과 다른 18081 포트를 사용합니다.

매 토큰마다 각 층에서 선택한 전문가 8개의 gate/up 및 down 계산에 비트 연산을 사용합니다. 프리필과 디코딩에서 모두 자동으로 적용됩니다. 512개씩 활성값에 FWHT를 적용한 뒤 비트 마스크와 XOR로 0과 부호를 처리하고, popcount로 가중치 4개 단위의 보정값을 계산합니다. 누적과 스케일 계산은 부동소수점으로 하므로 원본을 BF16으로 복원한 결과와 반올림 차이가 생길 수 있습니다.

Metal에서는 어텐션 투영층, 라우터, 공유층, 출력 헤드의 가중치도 부호·지수·가수로 나눕니다. 활성값을 두 배로 늘리거나 선택해서 더한 뒤 지수를 적용합니다. 일반 행렬곱 커널을 이 투영층에만 다시 사용하려면 서버 시작 전에 `GGML_METAL_PUPS_BIT_LINEAR=0`을 설정하세요. 삼진 전문가의 비트 연산은 그대로 유지됩니다.

Engram 테이블은 CPU에서 필요한 행만 복원합니다. Flash Attention, 순환 상태 갱신, 정규화는 기존 부동소수점 연산을 사용합니다. CPU로 실행하는 비삼진 투영층에는 일반 행렬곱이 남아 있습니다. 텍스트 추론 전용이며 비전과 MTP는 지원하지 않습니다.

변환 후 `python3 validation/check-pups-server.py`를 실행하면 임시 로컬 서버에서 영어·한국어 질문과 여러 배치로 나뉘는 프롬프트를 테스트하고 커널 로그를 확인합니다. 이어서 CPU 전용 추론도 검사합니다.
