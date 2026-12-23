"""Compare the local Puli kernels with a separately built upstream llama-bench."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
credit = "Based on Loyal Puli 30B by Loyal (https://loyal.ai) - repacked PULI v2 and restored Q4_K / Q8_0 GGUFs"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--upstream", type=Path, required=True, help="separate llama.cpp source tree with build/bin/llama-bench")
parser.add_argument("--work", type=Path, required=True, help="directory containing q4_k.gguf and q8_0.gguf")
parser.add_argument("--summary-only", action="store_true", help="validate and summarize existing runs in --work/runs")
parser.add_argument("--outfile", type=Path, required=True)
args = parser.parse_args()

fork = root / "llama.cpp"
upstream = args.upstream.resolve()
work = args.work.resolve()
runs = work / "runs"
native = root / "model/loyal-puli-30b.gguf"
q4 = work / "q4_k.gguf"
q8 = work / "q8_0.gguf"
cases = {
    "fast": (fork, native, 0, 0),
    "bits": (fork, native, 1, 0),
    "upstream-q4_k": (upstream, q4, 0, 0),
    "fork-q4_k": (fork, q4, 0, 0),
    "upstream-q8_0": (upstream, q8, 0, 0),
    "all-bits": (fork, native, 0, 1),
}
flags = "-ngl 99 -fa on -t 8 -b 2048 -ub 512 -p 128,512 -n 64,128 -r 3 -o json -v"
tests = ("pp128", "pp512", "tg64", "tg128")


def revision(path):
    return subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()


def measure(label, name):
    tree, model, bit_prefill, all_bits = cases[name]
    dest = runs / f"{label}-{name}"
    cmd = [tree / "build/bin/llama-bench", "-m", model, *flags.split()]
    env = dict(os.environ, GGML_METAL_PULI_BIT_PREFILL=str(bit_prefill), GGML_METAL_PULI_ALL_BITS=str(all_bits))
    print(f"{label} {name}", file=sys.stderr, flush=True)
    with dest.with_suffix(".json").open("x") as out, dest.with_suffix(".log").open("x") as log:
        print(credit, name, file=log, flush=True)
        subprocess.run(cmd, stdout=out, stderr=log, env=env, check=True)


print(credit, file=sys.stderr)
if not args.summary_only:
    runs.mkdir(parents=True, exist_ok=False)
    for label, order in (("a", cases), ("b", reversed(cases))):
        for name in order:
            measure(label, name)

report = {
    "attribution": credit,
    "revision": (root / "model/loyal-puli-30b/REVISION").read_text().strip(),
    "upstream": revision(upstream),
    "fork_base": revision(fork),
    "fork_note": "Local working tree with Puli changes. The reported commit is the base.",
    "flags": flags,
    "statistics": "Mean and sample standard deviation of six tokens/second readings, recomputed from nanoseconds.",
    "gguf_sha256": json.loads((work / "hashes.json").read_text()) if (work / "hashes.json").exists() else {},
    "method": "Two processes per mode with three repetitions each. Separate prompt and single-token generation tests, warmup enabled. Loading, sampling, tokenizer and conversion time excluded.",
    "formats": {
        "PULI": "Original ternary projections, gain codes, channel multipliers and log scales. Q8 activations per 16 inputs for popcount. Q4_0 embedding, Q5_0/Q8_0 K/V and Q5_0 head.",
        "q4_k": "Inverse FWHT, channel multiplication, BF16 rounding, then reference Q4_K for all matrices.",
        "q8_0": "Same restoration and BF16 rounding, then reference Q8_0 for all matrices.",
    },
    "runs": {},
}
dates = []
for name, (tree, model, bit_prefill, all_bits) in cases.items():
    results = {test: [] for test in tests}
    build = None
    model_type = None
    for label in "ab":
        path = runs / f"{label}-{name}"
        records = json.loads(path.with_suffix(".json").read_text())
        log = path.with_suffix(".log").read_text()
        assert "offloaded 53/53 layers to GPU" in log, name
        assert "Based on Loyal Puli 30B by Loyal" in log
        if model == native:
            assert "loaded kernel_puli_popcount " in log
            assert ("loaded kernel_puli_popcount_4" in log) == bool(bit_prefill or all_bits)
            assert ("loaded kernel_puli_linear_q5" in log) == bool(all_bits)
            if all_bits:
                assert "loaded kernel_puli_linear_q8" in log
                assert not any(s in log for s in ("loaded kernel_mul_mm_", "loaded kernel_mul_mv_"))
        assert len(records) == 4
        dates.append((records[0]["test_time"], f"{label}-{name}"))
        for run in records:
            assert report["upstream" if tree == upstream else "fork_base"].startswith(run["build_commit"])
            assert run["flash_attn"] == 1 and run["n_gpu_layers"] == 99 and run["n_cpu_moe"] == 0
            assert (run["n_threads"], run["n_batch"], run["n_ubatch"], run["n_depth"]) == (8, 2048, 512, 0)
            assert run["gpu_info"] == report.setdefault("gpu", run["gpu_info"])
            assert run["model_type"] == (model_type or run["model_type"])
            model_type = run["model_type"]
            build = run["build_commit"]
            assert Path(run["model_filename"]).name == model.name
            count = run["n_prompt"] + run["n_gen"]
            assert len(run["samples_ns"]) == 3 and run["n_prompt"] * run["n_gen"] == 0
            key = ("pp" if run["n_prompt"] else "tg") + str(count)
            assert abs(statistics.mean(count*1e9/t for t in run["samples_ns"]) - run["avg_ts"]) < .001
            results[key].extend(run["samples_ns"])
    info = report["runs"][name] = {
        "build_base": build, "type": model_type, "gguf_bytes": model.stat().st_size,
        "GGML_METAL_PULI_BIT_PREFILL": bit_prefill, "GGML_METAL_PULI_ALL_BITS": all_bits,
    }
    for key, timings in results.items():
        assert len(timings) == 6
        rates = [int(key[2:])*1e9/t for t in timings]
        info[key] = dict(mean_tps=round(statistics.mean(rates), 3),
                         sd_tps=round(statistics.stdev(rates), 3), samples_ns=timings)
    print(name, *[f"{k}={info[k]['mean_tps']:.2f}" for k in tests])

report["order_utc"] = sorted(dates)
args.outfile.write_text(json.dumps(report, indent=2) + "\n")
