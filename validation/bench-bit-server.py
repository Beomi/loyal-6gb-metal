"""Measure 1,024-token uncached prefill through an isolated local llama-server."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import runpy
import secrets
from statistics import median
import subprocess
import tempfile
import time
import urllib.request

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BENCH = runpy.run_path(str(HERE / "bench-prefill.py"))
SIZE = 1024
LOOPBACK = "127.0.0.1"


def wait_for_server(proc, log):
    deadline = time.monotonic() + 180
    pattern = re.compile(rb"listening on http://127\.0\.0\.1:(\d+)")
    while proc.poll() is None and time.monotonic() < deadline:
        for line in log:
            match = pattern.search(line)
            if match:
                return f"http://{LOOPBACK}:{int(match[1])}"
        try:
            proc.wait(timeout=0.2)
        except subprocess.TimeoutExpired:
            pass
    raise RuntimeError(f"Server startup failed or timed out. See {log.name}")


def request_fn(url, key):
    # Bypass proxy environment variables for all local requests.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def call(endpoint, **fields):
        body = json.dumps(fields).encode() if fields else None
        req = urllib.request.Request(url + "/" + endpoint, data=body,
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        with opener.open(req, timeout=180) as response:
            return json.load(response)
    return call


def check_prefix(call, log, ids, options):
    """Compare checkpoint replay with a full evaluation outside the timed runs."""
    def evaluate(prompt, reuse):
        log.seek(0, os.SEEK_END)
        data = call("completion", prompt=prompt, **dict(options, cache_prompt=reuse, n_probs=10))
        tm = data["timings"]
        n = tm["prompt_n"]
        if (not 0 < n <= SIZE or n + tm["cache_n"] != SIZE or
                (not reuse and tm["cache_n"] != 0) or data["truncated"] or
                data["tokens_predicted"] != 1 or len(data["tokens"]) != 1):
            raise RuntimeError("Unexpected prompt accounting in the prefix check")
        audit = BENCH["check_bit_grids"](log.read().decode(errors="replace").splitlines(), n)
        token = data["tokens"][0]
        scores = data["completion_probabilities"][0]["top_logprobs"]
        top = [(s["id"], s["logprob"]) for s in scores]
        if (len(top) != 10 or len({t for t, _ in top}) != 10 or top[0][0] != token or
                not all(math.isfinite(p) for _, p in top)):
            raise RuntimeError("Expected ten finite token scores in the prefix check")
        return {"prompt_n": n, "cache_n": tm["cache_n"], "prompt_ms": tm["prompt_ms"],
                "output_token": token, "bit_audit": audit}, top

    # The server checkpoints four tokens before the end. Editing five
    # tokens forces an earlier checkpoint or a full evaluation.
    results = []
    seed = evaluate(ids, False)
    for changed in (0, 4, 5):
        if changed == 5:
            evaluate(ids, False)
        prompt = ids.copy()
        for j in range(SIZE - changed, SIZE):
            other = ids[(j + 73) % SIZE]
            prompt[j] = other if other != ids[j] else (ids[j] + 19) % 10000
        replay, top = evaluate(prompt, True)
        control, expected = evaluate(prompt, False) if changed else seed
        shared = SIZE - changed
        if replay["cache_n"] > shared or (not changed and not replay["cache_n"]):
            raise RuntimeError("Invalid shared prefix length")
        if top != expected:
            raise RuntimeError(f"Top ten token scores changed after editing {changed} tokens")
        results.append({"shared_prefix": shared, "replay": replay, "control": control,
                        "exact_top_logprobs": len(top)})
        print(f"Prefix check with {changed} edited tokens reused {replay['cache_n']} tokens "
              f"and evaluated {replay['prompt_n']}. All ten scores matched.", flush=True)
    return results


def measure(args, proc, log, text, key):
    call = request_fn(wait_for_server(proc, log), key)
    if call("health").get("status") != "ok":
        raise RuntimeError("Server is not ready")
    ids = call("tokenize", content=text, add_special=False, parse_special=False)["tokens"][:SIZE]
    if len(ids) != SIZE:
        raise ValueError(f"Need at least {SIZE} input tokens")
    h = 14695981039346656037
    for token in ids:
        h = ((h ^ token)*1099511628211) % (1 << 64)
    token_hash = f"{h:016x}"
    if not args.text and token_hash != "8f4893d7999eee86":
        raise ValueError("Input differs from the bundled benchmark corpus")
    options = dict(n_predict=1, cache_prompt=False, temperature=0, top_k=1, repeat_penalty=1,
                   presence_penalty=0.0, ignore_eos=True, return_tokens=True, stream=False)
    warm = call("completion", prompt=[(971*i + 19501) % 248320 for i in range(256)], **options)
    if warm["timings"]["prompt_n"] != 256:
        raise RuntimeError("Incomplete warmup")

    runs = []
    log.seek(0, os.SEEK_END)
    for i in range(args.runs):
        start = time.monotonic()
        data = call("completion", prompt=ids, **options)
        elapsed = time.monotonic() - start
        tm = data["timings"]
        if (tm["cache_n"] != 0 or tm["prompt_n"] != SIZE or data["tokens_evaluated"] != SIZE or
                data["truncated"] or data["tokens_predicted"] != 1 or len(data["tokens"]) != 1):
            raise RuntimeError("Expected an uncached, untruncated prompt and one response token")
        audit = BENCH["check_bit_grids"](log.read().decode(errors="replace").splitlines(), SIZE)
        lookup, pack = BENCH["table_kernels"](args.ordered)
        calls = BENCH["check_table_layout"](audit["dispatches"], args.ordered, args.balance)
        if not audit["dispatches"].get(lookup + ("_balanced" if args.balance else "")):
            raise RuntimeError("Missing ternary lookup dispatch")
        if args.stream_weights and audit["dispatches"].get(pack) != calls:
            raise RuntimeError("Expected fresh weight packing for every lookup")
        run = {"request": i + 1, "timings": tm, "client_seconds": elapsed,
               "output_token": data["tokens"][0], "bit_audit": audit}
        runs.append(run)
        print(f"Request {i + 1} took {tm['prompt_ms']/1000:.4f} s at {tm['prompt_per_second']:.2f} tokens/s "
              f"with {tm['cache_n']} cached tokens", flush=True)
    report = {"token_id_hash": token_hash, "tokens": SIZE, "ubatch": args.ubatch, "warmup": 256,
              "runs": runs, "median_tokens_per_second": median(r["timings"]["prompt_per_second"] for r in runs)}
    if args.check_prefix:
        report["prefix_checks"] = check_prefix(call, log, ids, options)
    if call("health").get("status") != "ok":
        raise RuntimeError("Server health check failed after prefill")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for the log and result.json")
    parser.add_argument("--model", type=Path, default=ROOT / "model/loyal-6gb.gguf")
    parser.add_argument("--text", type=Path, help="use the first 1,024 tokens of another UTF-8 file")
    parser.add_argument("--runs", type=int, default=1, help="requests in the same server process")
    parser.add_argument("--ubatch", type=int, default=512)
    parser.add_argument("--check-prefix", action="store_true",
                        help="after timing, compare repeated and edited prompts to uncached controls")
    parser.add_argument("--ordered", action="store_true", help="use the M1 Max popcount summation order")
    parser.add_argument("--no-lut-balance", action="store_true",
                        help="keep the original four-trit index order in the fast lookup cache")
    parser.add_argument("--stream-weights", action="store_true", help="avoid the persistent lookup weight cache")
    args = parser.parse_args()
    if args.no_lut_balance and (args.stream_weights or args.ordered):
        parser.error("--no-lut-balance requires cached fast lookup")
    args.balance = not (args.no_lut_balance or args.stream_weights or args.ordered)
    binary = ROOT / "llama.cpp/build/bin/llama-server"
    if not binary.is_file() or not args.model.is_file():
        parser.error("build the server and supply the original GGUF")
    if args.runs <= 0 or not 64 <= args.ubatch <= SIZE:
        parser.error("use a positive run count and microbatch between 64 and 1024")
    with tempfile.TemporaryDirectory() as tmp:
        path = args.text or Path(tmp) / "input.txt"
        if not args.text:
            BENCH["make_corpus"](path)
        with path.open(encoding="utf-8") as f:
            # Only the bundled corpus has a known prefix length. A custom
            # prompt may start with enough whitespace to need more input.
            text = f.read() if args.text else f.read(52000)
    if args.output.exists():
        parser.error(f"output already exists ({args.output})")
    args.output.mkdir(mode=0o700, parents=True)
    cmd = [str(binary), "--model", str(args.model), "--alias", "loyal", "--host", LOOPBACK, "--port", "0",
           "--ctx-size", "1536", "--batch-size", str(SIZE), "--ubatch-size", str(args.ubatch), "--parallel", "1",
           "--gpu-layers", "99", "--threads", "8", "--threads-batch", "8", "--kv-unified", "--flash-attn", "on",
           "--no-webui", "--cors-origins", "localhost", "--cache-prompt" if args.check_prefix else "--no-cache-prompt",
           "--cache-ram", "0", "--no-context-shift", "--ctx-checkpoints", "32",
           "--jinja", "--reasoning-format", "deepseek", "--temp", "1.0", "--top-p", "0.95", "--top-k", "20",
           "--min-p", "0", "--presence-penalty", "1.5"]
    # Keep shell or service settings from changing the isolated test.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_METAL_"))}
    key = secrets.token_hex(24)
    env.update(LLAMA_API_KEY=key, GGML_METAL_TQ1_POPCOUNT="1", GGML_METAL_TQ1_VERIFY="1",
               GGML_METAL_TQ1_PREFILL="1", GGML_METAL_TQ1_BIT_PREFILL="1", GGML_METAL_TQ1_BIT_LUT="1",
               GGML_METAL_TRACE_DISPATCH="1")
    env["GGML_METAL_TQ1_LUT_BALANCE"] = "1" if args.balance else "0"
    env["GGML_METAL_TQ1_LUT_CACHE"] = "0" if args.stream_weights else "1"
    env["GGML_METAL_TQ1_BIT_ORDERED"] = "1" if args.ordered else "0"
    report = {"model_sha256": BENCH["digest"](args.model), "stream_weights": args.stream_weights,
              "ordered_lookup": args.ordered, "lut_balance": args.balance}
    logfile = args.output / "engine.log"
    with logfile.open("xb") as writer, logfile.open("rb") as reader:
        proc = subprocess.Popen(cmd, env=env, stdout=writer, stderr=writer)
        try:
            report.update(measure(args, proc, reader, text, key))
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Median prefill throughput was {report['median_tokens_per_second']:.2f} tokens/s")


if __name__ == "__main__":
    main()
