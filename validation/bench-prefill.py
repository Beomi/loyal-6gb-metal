"""Measure uncached prefill with the local static Metal build."""
import argparse
from array import array
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import shlex
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CORPUS = "1cbb5317960291a54d14712a92772144c768d73d5fa0e769ca5c84c2ed30a024"


def compile_helper(tree, executable):
    # Reuse the static link line from build.sh, including its Metal frameworks.
    wd = tree / "build/tools/llama-bench"
    cmd = shlex.split((wd / "CMakeFiles/llama-bench.dir/link.txt").read_text())
    i = cmd.index("CMakeFiles/llama-bench.dir/main.cpp.o")
    cmd[i:i + 1] = [
        "-std=c++17", "-UNDEBUG", "-I" + str(tree / "ggml/include"),
        "-I" + str(tree / "include"), str(HERE / "bench-prefill.cpp"),
    ]
    cmd[cmd.index("-o") + 1] = str(executable)
    subprocess.run(cmd, cwd=wd, check=True)


def make_corpus(path):
    # Use public sources from this fork. No prompt history or downloads.
    src = ROOT / "llama.cpp/src"
    files = sorted(p for p in src.iterdir() if p.suffix in (".cpp", ".h") and p.is_file())
    data = b"\n".join(p.read_bytes() for p in files)
    if hashlib.sha256(data).hexdigest() != CORPUS:
        raise ValueError("Bundled source corpus changed. Pass --text to use a different input.")
    path.write_bytes(data)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4*1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def fields(line):
    def number(name, text):
        if name == "id_hash":
            return text
        try:
            return int(text)
        except ValueError:
            return float(text)
    result = {}
    for token in line.split()[1:]:
        key, value = token.split("=", 1)
        result[key] = number(key, value)
    return result


def parse(lines):
    summary = {"steps": []}
    for line in lines:
        kind = line.split(" ", 1)[0]
        if kind == "STEP":
            _, end, n, dt, tps, elapsed, average = line.split()
            summary["steps"].append({
                "through": int(end), "tokens": int(n), "seconds": float(dt),
                "tokens_per_second": float(tps), "elapsed_seconds": float(elapsed),
                "average_tokens_per_second": float(average),
            })
        elif kind in ("CONFIG", "START", "RESULT"):
            summary[kind.lower()] = fields(line)
    cfg, start, result = (summary[k] for k in ("config", "start", "result"))
    if start["kv_before"] >= 0 or result["kv_last"] + 1 != cfg["tokens"]:
        raise ValueError("The cache positions did not match a fresh prompt.")
    count = 0
    for step in summary["steps"]:
        count += step["tokens"]
        if count != step["through"]:
            raise ValueError("Inconsistent token counts in progress log.")
    if not count or count != result["tokens"] or count != cfg["tokens"]:
        raise ValueError("Incomplete prefill.")
    return summary


def minimum_lookup_tokens(ordered):
    return 24 if ordered else 4


def table_kernels(ordered):
    if ordered:
        return "kernel_tq1_lut4_ordered", "kernel_tq1_ordered_weights"
    return "kernel_tq1_lut4_8", "kernel_tq1_lut_weights"


def balanced_calls(counts):
    return counts.get("kernel_tq1_lut4_8_balanced", 0) + counts.get("kernel_tq1_lut4_blocks_balanced", 0)


def table_calls(counts, ordered):
    lookup, _ = table_kernels(ordered)
    return counts.get(lookup, 0) + counts.get("kernel_tq1_lut4_blocks", 0) + balanced_calls(counts)


def check_table_layout(counts, ordered, balanced):
    lookup, pack = table_kernels(ordered)
    calls = table_calls(counts, ordered)
    if any(k in counts for k in table_kernels(not ordered)):
        raise ValueError("The lookup layout did not match the requested mode")
    if ordered and calls != counts.get(lookup, 0):
        raise ValueError("Unexpected lookup in ordered mode")
    # Only immutable cached weights can be balanced. The other calls
    # convert one projection at a time, using the original index order.
    expected = calls - counts.get(pack, 0) if balanced else 0
    if balanced_calls(counts) != expected:
        raise ValueError("Incorrect number of bank-balanced lookups")
    return calls


def bit_dispatches(trace, tokens, outputs=1):
    """Reconcile the timed dispatches with Loyal's 64-layer graph."""
    lines = trace.read_text(errors="replace").splitlines()
    begin = lines.index("PREFILL_TRACE_BEGIN")
    end = lines.index("PREFILL_TRACE_END", begin)
    return check_bit_grids(lines[begin + 1:end], tokens, outputs)


def check_bit_grids(lines, tokens, outputs=1):
    """Check one prompt's Metal grid dimensions and reject matrix kernels."""
    ordered = any(line.startswith("METAL_DISPATCH kernel_tq1_lut4_ordered ") for line in lines)
    lookup, pack = table_kernels(ordered)
    counts = {}
    gates = attention = vocabulary = 0
    # Counts include the three final FFN projections only for requested logits.
    rows_expected = {
        1024: 32*tokens, 5120: 127*tokens + outputs, 6144: 48*tokens,
        10240: 48*tokens, 12288: 16*tokens, 17408: 126*tokens + 2*outputs,
    }
    blocks_per_row = {1024: (20,), 5120: (24, 68), 6144: (20,),
                      10240: (20,), 12288: (20,), 17408: (20,)}
    projections = Counter()
    lookup_blocks = Counter()
    lookup_grid = Counter()
    blocks_grid = Counter()
    reduce_grid = Counter()
    expected_blocks = Counter()
    expected_reduce = Counter()
    paired_grid = Counter()
    paired_expected = Counter()
    expected_grid = Counter()
    packing_grid = Counter()
    weight_grid = Counter()
    conversions = Counter()
    lookup_shapes = Counter()
    for line in lines:
        if line.startswith("METAL_Q3_POSITIONS "):
            _, n = line.split()
            n = int(n)
            if not 2 <= n <= tokens:
                raise ValueError("Invalid vocabulary position count")
            vocabulary += n
            paired_expected[(12416, (n + 1)//2, 1)] += 1
            continue
        if line.startswith("METAL_LUT_BALANCE "):
            _, blocks, rows, groups = line.split()
            blocks, rows, groups = int(blocks), int(rows), int(groups)
            if (ordered or not rows or blocks % rows or blocks//rows not in blocks_per_row.get(rows, ())
                    or groups*128 != blocks):
                raise ValueError("Invalid cached lookup conversion")
            conversions[blocks//rows, rows] += 1
            continue
        if line.startswith("METAL_LUT_SHAPE "):
            _, nb, rows, n = line.split()
            nb, rows, n = int(nb), int(rows), int(n)
            minimum = minimum_lookup_tokens(ordered)
            if nb not in blocks_per_row.get(rows, ()) or not minimum <= n <= tokens:
                raise ValueError("Invalid lookup shape")
            if not ordered and n <= 48:
                units = (n + 3)//4
                expected_blocks[(units, rows//1024, nb)] += 1
                expected_reduce[(rows//256, units, 1)] += 1
            else:
                width, height = (4, 512) if ordered else (8, 1024)
                tiles = (n + width - 1)//width
                if n <= 256 and tiles%4:
                    expected_grid[(tiles, rows//height, 1)] += 1
                else:
                    expected_grid[(rows//height*4, (tiles + 3)//4, 1)] += 1
            weight_grid[(nb*rows//(512 if ordered else 256), 1, 1)] += 1
            projections[rows] += n
            lookup_blocks[nb, rows] += n
            lookup_shapes[nb, rows] += 1
            continue
        if not line.startswith("METAL_DISPATCH "):
            continue
        _, name, gx, gy, gz = line.split()
        gx, gy, gz = int(gx), int(gy), int(gz)
        if min(gx, gy, gz) <= 0:
            raise ValueError("Empty dispatch grid")
        counts[name] = counts.get(name, 0) + 1
        if name in ("kernel_tq1_lut4_8_balanced", "kernel_tq1_lut4_blocks_balanced"):
            if ordered:
                raise ValueError("Balanced lookup in ordered mode")
            name = name[:-len("_balanced")]
        if name == lookup:
            lookup_grid[(gx, gy, gz)] += 1
        elif name == "kernel_tq1_lut4_blocks":
            blocks_grid[(gx, gy, gz)] += 1
        elif name == "kernel_tq1_lut4_reduce":
            reduce_grid[(gx, gy, gz)] += 1
        elif name == pack:
            packing_grid[(gx, gy, gz)] += 1
        elif name in table_kernels(not ordered):
            raise ValueError("Mixed lookup weight layouts in one prompt")
        elif name.startswith(("kernel_tq1_bit_batch_", "kernel_mul_mv_tq1_popcount_", "kernel_tq1_block_")):
            columns = int(name.rsplit("_", 1)[1])
            batched = name.startswith("kernel_tq1_bit_batch_")
            if columns not in ((1, 2, 3, 4) if batched else range(1, 9)) or gz != 1 or (not batched and gy != 1):
                raise ValueError("Invalid bit-plane dispatch")
            whole = name.startswith("kernel_tq1_block_")
            if whole and (ordered or columns not in (2, 3)):
                raise ValueError("Invalid short bit-plane reduction")
            tile = 40 if columns == 1 or whole else 10
            sizes = [m for m in rows_expected if (m + tile - 1)//tile == gx]
            if len(sizes) != 1:
                raise ValueError("Unknown bit-plane row count")
            projections[sizes[0]] += gy*columns
        elif name in ("kernel_tq1_rec_front", "kernel_tq1_rec_front_replay"):
            # Single-token recurrent front ends consume both gate vectors.
            if (gx, gy, gz) != (68, 1, 1):
                raise ValueError("Invalid one-token recurrent dispatch")
            gates += 2
        elif name == "kernel_mul_mv_f16_f32_4":
            if (gx, gy, gz) != (24, 1, 1):
                raise ValueError("Invalid one-token gate vector")
            gates += 1
        elif name in ("kernel_tq1_bit_gate", "kernel_tq1_bit_gate_4"):
            if gx != 3 or gz != 1:
                raise ValueError("Invalid state gate coverage")
            gates += gy*(4 if name.endswith("_4") else 1)
        elif name in ("kernel_tq1_stream_dense", "kernel_tq1_stream_rows",
                      "kernel_tq1_stream_dense_short", "kernel_tq1_stream_rows_short",
                      "kernel_tq1_stream_dense_6", "kernel_tq1_stream_rows_6"):
            if name.endswith("_short") and not 2 <= gx <= 8:
                raise ValueError("Unexpected short attention query count")
            if gy != (4 if name.endswith("_6") else 12) or gz != 1:
                raise ValueError("Invalid query head coverage")
            attention += gx
        elif name == "kernel_flash_attn_ext_vec_f16_dk256_dv256":
            # One token may be left over after processing a full microbatch.
            if gx != 1 or gy != 24:
                raise ValueError("Invalid one-token vector attention")
            attention += 1
        elif name == "kernel_flash_attn_ext_vec_reduce":
            if (gx, gy, gz) != (24, 1, 1):
                raise ValueError("Invalid vector attention reduction")
        elif name == "kernel_mul_mv_packed_q3_K":
            if (gx, gy, gz) != (24832, 1, 1):
                raise ValueError("Invalid vocabulary projection")
            vocabulary += 1
        elif name == "kernel_mul_mv_packed_q3_K_2":
            paired_grid[(gx, gy, gz)] += 1
        elif ("_mm" in name or "flash_attn" in name or name.startswith("kernel_mul_mv_") or
              name.startswith(("kernel_tq1_head_", "kernel_tq1_batch_", "kernel_tq1_prefill_f16", "kernel_mul_mat"))):
            raise ValueError(f"Unexpected matrix path during bit prefill ({name})")
    if counts.get("kernel_flash_attn_ext_vec_reduce", 0) != counts.get("kernel_flash_attn_ext_vec_f16_dk256_dv256", 0):
        raise ValueError("Incomplete single-token vector attention")
    if sum(conversions.values()) > balanced_calls(counts) or conversions - lookup_shapes:
        raise ValueError("Unexpected cached lookup conversion")
    if any(count > weight_grid[grid] for grid, count in packing_grid.items()):
        raise ValueError("Streamed weights do not match the projection shapes")
    # The state/attention output and FFN down projections both have
    # 5120 rows. Their input blocks differ, and tails can use bit planes.
    if lookup_blocks[24, 5120] > 64*tokens or lookup_blocks[68, 5120] > 63*tokens + outputs:
        raise ValueError("Invalid coverage of 5120-row projections")
    if blocks_grid != expected_blocks or reduce_grid != expected_reduce:
        raise ValueError("Incomplete split-block lookup or reduction")
    if lookup_grid != expected_grid:
        raise ValueError("Mismatch between lookup shapes and dispatched grids")
    if projections != rows_expected or gates != 96*tokens or attention != 16*tokens:
        raise ValueError(f"Incomplete bit prefill coverage ({dict(projections)}, {gates}, {attention})")
    if paired_grid != paired_expected or vocabulary != outputs:
        raise ValueError("Unexpected number of vocabulary projections")
    return {"ternary_positions": sum(projections.values()), "gate_positions": gates,
            "attention_positions": attention, "dispatches": counts}


def scratch_stats(trace):
    """Count scratch allocations in the prompt, excluding the warmup."""
    lines = trace.read_text(errors="replace").splitlines()
    begin = lines.index("PREFILL_TRACE_BEGIN")
    end = lines.index("PREFILL_TRACE_END", begin)
    new = reused = allocated = largest = 0
    for line in lines[begin + 1:end]:
        if not line.startswith("METAL_TQ1_SCRATCH "):
            continue
        _, action, request, capacity = line.split()
        request, capacity = int(request), int(capacity)
        if request < 65536 or capacity < request:
            raise ValueError("Invalid TQ1 scratch capacity")
        if action == "alloc" and request == capacity:
            new += 1
            allocated += capacity
        elif action == "reuse" and capacity <= largest:
            reused += 1
        else:
            raise ValueError("Invalid TQ1 scratch reuse")
        largest = max(largest, capacity)
    if new:
        return {"allocations": new, "new_bytes": allocated, "largest_buffer_bytes": largest,
                "reuses_across_encoders": reused}
    return None


def run_one(args, env, exe, text, dest, tokens, ctx, summary):
    dest.mkdir(parents=True)
    logits = dest / "last.f32"
    cmd = [str(exe), str(args.model), str(text), str(tokens), str(args.ubatch),
           str(ctx), str(args.batch), str(args.warmup), str(logits)]
    if args.all_positions:
        # The first pass writes logits to the benchmark's private temporary
        # directory. The next pass streams them so only one row is needed.
        if args.compare_layouts:
            mode = "verify" if summary["lut_balance"] else "write"
        else:
            mode = "read" if summary["four_trit_tables"] else "write"
        cmd.extend([str(exe.parent / "reference.f32"), mode])
    elif args.compare_bits:
        cmd.append(str(dest / "samples.f32"))
    trace = dest / "engine.log"
    log = dest / "progress.log"
    with trace.open("wb") as err, log.open("w") as out:
        with subprocess.Popen(cmd, env=env, text=True, stdout=subprocess.PIPE, stderr=err) as proc:
            for line in proc.stdout:
                if not summary.get("accuracy_only"):
                    print(line, end="", flush=True)
                out.write(line)
                out.flush()
        if proc.returncode:
            sys.exit(f"benchmark exited with code {proc.returncode}, see {trace}")
    report = parse(log.read_text().splitlines())
    if report["result"]["tokens"] != tokens or logits.stat().st_size != 4*report["result"]["finite"]:
        sys.exit("unexpected token count or output size")
    if args.bits:
        outputs = len(report["steps"]) if args.compare_bits else 1
        if args.all_positions:
            outputs = tokens
        report["bit_audit"] = bit_dispatches(trace, tokens, outputs)
        scratch = scratch_stats(trace)
        if scratch:
            # Cumulative allocations count new buffers, not peak memory.
            report["tq1_scratch"] = scratch
        seen = report["bit_audit"]["dispatches"]
        _, pack = table_kernels(args.ordered)
        calls = check_table_layout(seen, args.ordered, summary["lut_balance"])
        used = calls != 0
        report["used_four_trit_tables"] = used
        # Tiny batches only need bit planes, so there are no lookup
        # weights to pack even when streaming is enabled.
        if env["GGML_METAL_TQ1_BIT_LUT"] == "1":
            width = min(tokens, args.batch, report["config"]["ub"])
            if not used and width >= minimum_lookup_tokens(args.ordered):
                raise ValueError("No lookup kernel was dispatched for an eligible batch")
            if args.stream_weights and seen.get(pack, 0) != calls:
                raise ValueError("Expected fresh weight packing for every lookup")
        if args.load_mode == "none":
            if seen.get(pack, 0) != calls:
                raise ValueError("Missing temporary lookup weights")
            heads = seen.get("kernel_mul_mv_packed_q3_K", 0) + seen.get("kernel_mul_mv_packed_q3_K_2", 0)
            if seen.get("kernel_q3_K_pack_weights") != heads:
                raise ValueError("Missing temporary vocabulary weights")
            if any(k.startswith(("kernel_tq1_bit_batch_", "kernel_mul_mv_tq1_popcount_", "kernel_tq1_block_")) for k in seen):
                if "kernel_tq1_pack_weights" not in seen:
                    raise ValueError("Missing temporary bit masks")
        if env["GGML_METAL_TQ1_BIT_LUT"] == "0" and used:
            raise ValueError("Lookup dispatch during a popcount-only run")
    report.update(summary)
    if summary.get("accuracy_only"):
        # Accuracy samples request extra projections and include file I/O.
        # Do not mix these executions into speed measurements.
        report.pop("steps")
        report["result"].pop("seconds")
        report["result"].pop("tps")
    report["logits_sha256"] = digest(logits)
    if args.double:
        if args.bits:
            target = tokens/1000.0
        else:
            target = 100.0 if tokens == 200000 else tokens/2048.0
        report["target_seconds"] = target
        report["passed"] = report["result"]["seconds"] <= target
    (dest / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def all_positions(path, tokens):
    rows = []
    for line in path.read_text().splitlines():
        if not line.startswith("POSITION "):
            continue
        _, pos, a, b, cos, kl, loss_a, loss_b = line.split()
        values = (float(x) for x in (cos, kl, loss_a, loss_b))
        if int(pos) != len(rows) + 1 or not all(map(math.isfinite, values)):
            raise ValueError("Invalid per-position comparison")
        rows.append({"position": int(pos), "popcount_top1": int(a), "lookup_top1": int(b),
                     "cosine": float(cos), "kl_popcount_to_lookup": float(kl),
                     "popcount_nll": float(loss_a) if int(pos) < tokens else None,
                     "lookup_nll": float(loss_b) if int(pos) < tokens else None})
    if len(rows) != tokens:
        raise ValueError("Incomplete per-position comparison")
    return rows


def compare_layouts(args, env, exe, text, dest, tokens, ctx, common):
    reports = []
    for label, balance in (("original", False), ("balanced", True)):
        print(f"Checking {label} lookup", flush=True)
        settings = dict(env, GGML_METAL_TQ1_LUT_BALANCE=str(int(balance)))
        info = dict(common, lut_balance=balance, accuracy_only=True, all_positions=True)
        report = run_one(args, settings, exe, text, dest / label, tokens, ctx, info)
        counts = report["bit_audit"]["dispatches"]
        calls = table_calls(counts, False)
        if not calls or counts.get("kernel_tq1_lut_weights", 0):
            raise ValueError("The layout comparison requires cached lookup for both runs")
        reports.append((report, calls))
    (a, original_calls), (b, copy_calls) = reports
    vocab = a["result"]["finite"]
    if (vocab != b["result"]["finite"] or a["config"]["id_hash"] != b["config"]["id_hash"]
            or original_calls != copy_calls or a["logits_sha256"] != b["logits_sha256"]):
        raise ValueError("Lookup runs differ in input, vocabulary, coverage or final logits")
    reference = exe.parent / "reference.f32"
    if reference.stat().st_size != tokens*vocab*4:
        raise ValueError("Unexpected lookup reference size")
    summary = {"token_id_hash": a["config"]["id_hash"], "tokens": tokens,
               "exact_logits_checked": tokens*vocab, "lookup_dispatches_per_layout": original_calls,
               "all_logits_sha256": digest(reference), "final_logits_sha256": a["logits_sha256"]}
    print(json.dumps(summary, indent=2))
    (dest / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")


def compare_bits(args, env, exe, text, dest, tokens, ctx, common):
    reports = []
    for label, lookup in (("popcount", False), ("lookup", True)):
        print(f"Collecting {label} logits", flush=True)
        settings = dict(env, GGML_METAL_TQ1_BIT_LUT=str(int(lookup)))
        info = dict(common, four_trit_tables=lookup, ordered_lookup=lookup and args.ordered,
                    stream_weights=lookup and args.stream_weights, lut_balance=lookup and common["lut_balance"],
                    accuracy_only=True)
        if args.all_positions:
            info["all_positions"] = True
        reports.append(run_one(args, settings, exe, text, dest / label, tokens, ctx, info))
    a, b = reports
    vocab = a["result"]["finite"]
    if vocab != b["result"]["finite"] or a["config"]["id_hash"] != b["config"]["id_hash"]:
        raise ValueError("The two runs used different inputs or vocabularies")

    def sample(f):
        values = array("f")
        values.fromfile(f, vocab)
        if not all(map(math.isfinite, values)):
            raise ValueError("Non-finite logits in comparison")
        return values

    if args.all_positions:
        rows = all_positions(dest / "lookup/progress.log", tokens)
    else:
        rows = []
        with (dest / "popcount/samples.f32").open("rb") as f, (dest / "lookup/samples.f32").open("rb") as g:
            for start in range(0, tokens, args.batch):
                x, y = sample(f), sample(g)
                if args.ordered and x.tobytes() != y.tobytes():
                    raise ValueError(f"Ordered lookup differs from popcount at position {min(start + args.batch, tokens)}")
                xx = math.fsum(v*v for v in x)
                yy = math.fsum(v*v for v in y)
                xy = math.fsum(u*v for u, v in zip(x, y))
                if not xx or not yy:
                    raise ValueError("Cannot compare all-zero logits")
                rows.append({"position": min(start + args.batch, tokens),
                             "popcount_top1": x.index(max(x)), "lookup_top1": y.index(max(y)),
                             "cosine": xy/math.sqrt(xx*yy)})
            if f.read(1) or g.read(1):
                raise ValueError("Unexpected trailing logits")
    summary = {"token_id_hash": a["config"]["id_hash"], "samples": len(rows),
               "top1_matches": sum(r["popcount_top1"] == r["lookup_top1"] for r in rows),
               "mean_cosine": math.fsum(r["cosine"] for r in rows)/len(rows),
               "minimum_cosine": min(r["cosine"] for r in rows)}
    if args.all_positions:
        summary["mean_kl_popcount_to_lookup"] = math.fsum(r["kl_popcount_to_lookup"] for r in rows)/tokens
        summary["next_token_count"] = tokens - 1
        if tokens > 1:
            for path in ("popcount", "lookup"):
                summary[path + "_mean_nll"] = math.fsum(r[path + "_nll"] for r in rows[:-1])/(tokens - 1)
    if args.ordered:
        summary["exact_logits_checked"] = len(rows)*vocab
    print(json.dumps(summary, indent=2))
    (dest / "comparison.json").write_text(json.dumps(dict(summary, checkpoints=rows), indent=2) + "\n")


def run_trials(args, env, exe, text, out, tokens, ctx, common):
    if args.runs == 1:
        return run_one(args, env, exe, text, out, tokens, ctx, common)

    out.mkdir(parents=True)
    trials = []
    prompt_id = None
    for i in range(args.runs):
        folder = f"run-{i + 1:02d}"
        print(f"Trial {i + 1}/{args.runs} at {tokens} tokens", flush=True)
        trial = run_one(args, env, exe, text, out / folder, tokens, ctx, common)
        result = trial["result"]
        if i == 0:
            prompt_id = trial["config"]["id_hash"]
        if trial["config"]["id_hash"] != prompt_id:
            raise ValueError("Token IDs changed between trials")
        trials.append({
            "path": folder, "seconds": result["seconds"], "tokens_per_second": result["tps"],
            "top1": result["argmax"], "logits_sha256": trial["logits_sha256"],
        })
    elapsed = [r["seconds"] for r in trials]
    seconds = median(elapsed)
    summary = {
        **common, "tokens": tokens, "token_id_hash": prompt_id, "runs": trials,
        "warmup": args.warmup, "batch": args.batch, "ubatch": args.ubatch, "ctx": ctx,
        "median_seconds": seconds, "tokens_per_second_at_median_time": tokens/seconds,
        "min_seconds": min(elapsed), "max_seconds": max(elapsed),
        "identical_logits": len({r["logits_sha256"] for r in trials}) == 1,
    }
    if args.double:
        summary["target_seconds"] = trial["target_seconds"]
        summary["passed"] = seconds <= summary["target_seconds"]
    (out / "result.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Median time {seconds:.6f} s, {tokens/seconds:.2f} tokens/s, "
          f"range {min(elapsed):.6f} to {max(elapsed):.6f} s")
    if not summary["identical_logits"]:
        print("Warning: final logits differ between trials.", file=sys.stderr)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for timings, engine log and final logits")
    parser.add_argument("--model", type=Path, default=ROOT / "model/loyal-6gb.gguf")
    parser.add_argument("--tree", type=Path, default=ROOT / "llama.cpp", help="engine source with a build.sh build")
    parser.add_argument("--text", type=Path, help="input file, defaults to the bundled llama.cpp sources")
    length = parser.add_mutually_exclusive_group()
    length.add_argument("--tokens", type=int, help="default 1024 with --bits, 4096 otherwise")
    length.add_argument("--double", action="store_true",
                        help="double only on success. With --bits start at 1024 tokens and 1000 tokens/s, "
                             "otherwise start at 4096 tokens in 2 s.")
    parser.add_argument("--batch", type=int, help="default 1024 with --bits, 2048 otherwise")
    parser.add_argument("--ubatch", type=int, help="default 512 with --bits, 256 otherwise")
    parser.add_argument("--runs", type=int, default=1,
                        help="fresh processes per length, using median elapsed time for --double")
    parser.add_argument("--warmup", type=int, help="unrelated tokens before clearing the cache (default up to 256)")
    parser.add_argument("--ctx", type=int, help="default rounds the larger of batch and tokens up to 256")
    path = parser.add_mutually_exclusive_group()
    path.add_argument("--bits", action="store_true", help="bitwise Q8 prefill with a Metal dispatch audit")
    path.add_argument("--compare-bits", action="store_true",
                      help="compare popcount and lookup logits after every batch (default 64), without timing")
    path.add_argument("--compare-layouts", action="store_true",
                      help="verify every logit with and without lookup bank balancing, without timing. "
                           "Uses about 1 MB of temporary space per token")
    path.add_argument("--baseline", action="store_true", help="disable the new prefill kernels")
    parser.add_argument("--all-positions", action="store_true",
                        help="with --compare-bits, score every position. Temporarily stores about 1 MB per token")
    parser.add_argument("--ordered", action="store_true",
                        help="use the M1 Max popcount summation order for lookup and check exact logits in comparisons")
    parser.add_argument("--popcount", action="store_true", help="use bit planes without the four-trit tables (requires --bits)")
    parser.add_argument("--no-lut-balance", action="store_true",
                        help="keep the original four-trit index order in the fast lookup cache")
    parser.add_argument("--stream-weights", action="store_true",
                        help="repack ternary weights per projection instead of keeping the lookup cache")
    parser.add_argument("--load-mode", choices=("auto", "none"), default="auto",
                        help="use llama.cpp's default loading mode or copy weights into backend buffers")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    comparison = args.compare_bits or args.compare_layouts
    if comparison and args.runs != 1:
        parser.error("--runs is for timings, use a single run for comparisons")
    if args.all_positions and not comparison:
        parser.error("--all-positions requires a comparison")
    if args.compare_layouts:
        if args.ordered or args.no_lut_balance or args.stream_weights or args.load_mode == "none":
            parser.error("--compare-layouts requires both cached fast lookup layouts")
        args.all_positions = True
    if comparison:
        if args.double or args.popcount:
            parser.error("comparisons run both paths at one length")
        args.bits = True
        if args.batch is None:
            args.batch = 512 if args.all_positions else 64
    if args.stream_weights and (not args.bits or args.popcount):
        parser.error("--stream-weights requires --bits or --compare-bits with lookup tables")
    if args.no_lut_balance and (not args.bits or args.popcount or args.ordered or args.stream_weights or args.load_mode == "none"):
        parser.error("--no-lut-balance requires cached fast lookup")
    if args.ordered and (not args.bits or args.popcount):
        parser.error("--ordered requires --bits or --compare-bits with lookup tables")
    if args.popcount and not args.bits:
        parser.error("--popcount requires --bits")
    if args.tokens is None:
        args.tokens = 1024 if args.bits else 4096
    if args.batch is None:
        args.batch = 1024 if args.bits else 2048
    if args.ubatch is None:
        args.ubatch = min(512 if args.bits else 256, args.batch)
    if args.warmup is None:
        args.warmup = min(256, args.batch)
    if args.bits and args.ubatch > 4096:
        parser.error("the bit prefill kernels support microbatches up to 4096 tokens")
    minimum = minimum_lookup_tokens(args.ordered)
    if comparison and (args.tokens < minimum or args.ubatch < minimum):
        parser.error(f"comparisons need at least {minimum} tokens per input and microbatch")
    if args.double and args.ctx is not None:
        parser.error("--double chooses a new context size per step")
    if not args.model.is_file():
        parser.error(f"missing model {args.model}")
    if not (0 < args.ubatch <= args.batch <= 262144 and 0 <= args.warmup <= args.batch):
        parser.error("expected 0 < ubatch <= batch <= 262144 and 0 <= warmup <= batch")
    sizes = [args.tokens]
    if args.double:
        sizes = ([2**i for i in range(10, 19)] if args.bits else
                 [4096, 8192, 16384, 32768, 65536, 131072, 200000])
    if args.tokens <= 0 or args.tokens > 262144:
        parser.error("expected 0 < tokens <= 262144")
    if args.ctx is not None and not (max(args.tokens, args.batch) <= args.ctx <= 262144):
        parser.error("context must fit the requested input and batch within 262144 positions")
    dest = args.output.resolve()
    if dest.exists():
        parser.error(f"output already exists ({dest})")

    env = dict(os.environ, GGML_METAL_TQ1_POPCOUNT="1", GGML_METAL_TQ1_VERIFY="1",
               GGML_METAL_TQ1_PREFILL="0" if args.baseline else "1")
    env.pop("LLAMA_KV_ROWS_DISABLE", None)
    env.pop("LOYAL_BENCH_COPY_WEIGHTS", None)
    if args.load_mode == "none":
        env["LOYAL_BENCH_COPY_WEIGHTS"] = "1"
    env["GGML_METAL_TQ1_BIT_PREFILL"] = "1" if args.bits else "0"
    env["GGML_METAL_TQ1_BIT_ORDERED"] = "1" if args.ordered else "0"
    balance = (args.bits and not args.no_lut_balance and not args.ordered and not args.popcount
               and not args.stream_weights and args.load_mode != "none")
    env["GGML_METAL_TQ1_LUT_BALANCE"] = "1" if balance else "0"
    if args.bits:
        env["GGML_METAL_TRACE_DISPATCH"] = "1"
        env["GGML_METAL_TQ1_BIT_LUT"] = "0" if args.popcount else "1"
        env["GGML_METAL_TQ1_LUT_CACHE"] = "0" if args.stream_weights else "1"
    else:
        env.pop("GGML_METAL_TRACE_DISPATCH", None)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        exe = tmp / "bench-prefill"
        compile_helper(args.tree.resolve(), exe)
        text = args.text or tmp / "corpus.txt"
        if args.text is None:
            make_corpus(text)
        common = {
            "corpus_sha256": digest(text),
            "model_sha256": digest(args.model),
            "residency_disabled": "GGML_METAL_NO_RESIDENCY" in env,
            "prefill_enabled": not args.baseline,
            "bit_prefill": args.bits,
            "four_trit_tables": args.bits and not args.popcount,
            "ordered_lookup": args.ordered, "lut_balance": balance,
            "stream_weights": args.stream_weights,
            "load_mode": args.load_mode,
            "kv_type": "f16", "gpu_layers": 99, "flash_attention": True, "sequences": 1,
        }
        for tokens in sizes:
            ctx = args.ctx or (max(tokens, args.batch) + 255)//256*256
            if args.compare_layouts:
                compare_layouts(args, env, exe, text, dest, tokens, ctx, common)
                return
            if args.compare_bits:
                compare_bits(args, env, exe, text, dest, tokens, ctx, common)
                return
            out = dest / str(tokens) if args.double else dest
            report = run_trials(args, env, exe, text, out, tokens, ctx, common)
            if args.double and not report["passed"]:
                print(f"Stopped after {tokens} tokens. The {report['target_seconds']:g} s target was missed.")
                break


if __name__ == "__main__":
    main()
