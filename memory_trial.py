"""Single CPU process, fixed 12,288 real targets, no Git writes or model saves.

First run fetch.py for the original 866 base. Use a separate process for each
mode. A disk trial writes 34.1 GB to the temporary file over its lifetime.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import statistics
import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter, process_time

import live
from fiveio import CACHE, ROOT, check, parent_blocks, spec

LIMIT = 13 * 2**30 - 256 * 2**20
MODES = ("full", "recompute", "disk", "cold")


def io_bytes():
    fields = {}
    for line in Path("/proc/self/io").read_text().splitlines():
        k, v = line.split(":")
        if k in ("read_bytes", "write_bytes"):
            fields[k] = int(v)
    return fields


def peak():
    fields = Path("/proc/self/status").read_text().splitlines()
    check(
        all(int(s.split()[1]) == 0 for s in fields if s.startswith("VmSwap:")),
        "Swap detected",
    )
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def subtract(a, b):
    return {k: v - b[k] for k, v in a.items()}


def score(net):
    """16 windows per GEMM, same labeled WB-2023 windows as w03_compare."""
    import torch
    import torch.nn.functional as F

    from paged_cpu import Paged
    from w03_compare import development

    out = {}
    with torch.inference_mode():
        for lang, x in development().items():
            inputs = x[:, :-1]
            labels = x[:, 1:].clone()
            labels[:, :16] = -100
            count = int(labels.ne(-100).sum().item())
            check(count == 4096)
            if isinstance(net, Paged):
                features = net.hidden(inputs, group=16)
            else:
                features = torch.cat([net.hidden(xx) for xx in inputs.split(16)])
            values = []
            for f, y in zip(features.split(16), labels.split(16), strict=True):
                mask = y.ne(-100)
                z = F.linear(f[mask], net.emb.weight)
                ys = y[mask]
                # Keep the entire vocabulary but slice the FP32 workspace.
                for p, q in zip(z.split(8), ys.split(8), strict=True):
                    loss = F.cross_entropy(p.float(), q, reduction="none")
                    check(torch.isfinite(loss).all().item())
                    values.extend(loss.tolist())
                del z, p, q, loss
            check(len(values) == count)
            out[lang] = {"targets": count, "nll": statistics.mean(values)}
            del f, features
    return out


def run(args, context):
    import torch

    from live_fingerprint import optimizer_hash, weights_hash
    from live_inputs import dataset
    from paged_cpu import Paged
    from train import step
    from weights import optimizer_bytes, stream_to_model

    check(torch.__version__.split("+")[0] == "2.8.0")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    _, parent, shard = spec(1)
    check(parent["step"] == 866)
    start = perf_counter()
    source = parent_blocks(parent, args.cache)
    if args.mode == "full":
        net = stream_to_model(source)
    else:
        scratch = None if args.mode == "recompute" else args.scratch
        net = context.enter_context(Paged(scratch, drop_cache=args.mode == "cold"))
        net.load(source, parent["model_sha256"])
    check(net.count() == 1543714304)
    opt = live.optimizer(optimizer_bytes((ROOT / "optimizer.safetensors").read_bytes()))
    layout = live.layout("native-chunk8-4")
    records = []
    h = hashlib.sha256()
    initial_peak = peak()
    boot = perf_counter() - start
    logical0 = net.io.copy() if isinstance(net, Paged) else {}
    observed0 = io_bytes()
    start = perf_counter()
    cpu = process_time()
    for n in range(12):
        j = 867 + n
        t = perf_counter()
        rows = dataset(1, n)
        count = int(rows[:, 1:].ne(-100).sum().item())
        check(rows.shape == (8, 129) and count == 1024)
        h.update(rows.numpy().astype("<i4").tobytes())
        if isinstance(net, Paged):
            info = net.step(opt, rows, j, layout)
            digest = info["weights"]
            check(info["targets"] == count)
        else:
            info = step(net, opt, rows, j, layout, 0.00006)
            digest = weights_hash(net)
        state = optimizer_hash(opt.state)
        check(len(opt.trace) == 198 and len(opt.state) == 311)
        check(info["least_changes"] > 0 and opt.trace["emb.weight"]["changed"] > 0)
        rec = {
            "step": j,
            "targets": count,
            "loss": info["loss"],
            "least_changes": info["least_changes"],
            "weights": digest,
            "optimizer": state,
            "wall_s": perf_counter() - t,
            "peak_kib": peak(),
        }
        records.append(rec)
        print(json.dumps(rec), file=sys.stderr, flush=True)
    elapsed, cpu_s = perf_counter() - start, process_time() - cpu
    training_peak = peak()
    observed = subtract(io_bytes(), observed0)
    logical = subtract(net.io, logical0) if isinstance(net, Paged) else {}
    count = sum(r["targets"] for r in records)
    check(count == 12288)
    if isinstance(net, Paged) and net.disk:
        check(
            logical["read_bytes"] == 24 * net.storage
            and logical["write_bytes"] == 12 * net.storage
        )
    t = perf_counter()
    check(
        live.signature(net, opt) == (digest, state),
        "Stored state differs from last update",
    )
    final_read = perf_counter() - t
    t = perf_counter()
    dev = score(net)
    return {
        "schema": 1,
        "mode": args.mode,
        "parent": parent["model_sha256"],
        "shard": shard["sha256"],
        "examples_sha256": h.hexdigest(),
        "steps": records,
        "threads": 4,
        "kernel": "native-chunk8-4",
        "params": net.count(),
        "targets": count,
        "shared_credit": 0,
        "init_s": boot,
        "training_s": elapsed,
        "cpu_s": cpu_s,
        "cpu_threads_used": cpu_s / elapsed,
        "targets_per_s": count / elapsed,
        "scratch_length": net.storage if isinstance(net, Paged) and net.disk else 0,
        "logical_scratch_during_training": logical,
        "proc_io_during_training": observed,
        "reread_verification_s": final_read,
        "dev": dev,
        "dev_s": perf_counter() - t,
        "init_peak_kib": initial_peak,
        "training_peak_kib": training_peak,
        "all_peak_kib": peak(),
        "swap_at_checks_kib": 0,
        "torch": torch.__version__,
    }


def compare(items):
    check(len(items) >= 2 and len({r["mode"] for r in items}) == len(items))
    ref = next(r for r in items if r["mode"] == "full")
    for r in items:
        check(r["mode"] in MODES and len(r["steps"]) == 12 and r["targets"] == 12288)
        check(
            all(
                r[k] == ref[k]
                for k in (
                    "schema",
                    "parent",
                    "shard",
                    "examples_sha256",
                    "threads",
                    "kernel",
                    "params",
                    "torch",
                    "targets",
                    "dev",
                )
            )
        )
        for a, b in zip(r["steps"], ref["steps"], strict=True):
            check(
                all(
                    a[k] == b[k]
                    for k in (
                        "step",
                        "targets",
                        "loss",
                        "weights",
                        "optimizer",
                        "least_changes",
                    )
                ),
                f"Mismatch in {r['mode']} at step {a['step']}",
            )
    return [
        {
            "mode": r["mode"],
            "targets_per_s": round(r["targets_per_s"], 2),
            "training_peak_gib": round(r["training_peak_kib"] / 2**20, 3),
            "all_peak_gib": round(r["all_peak_kib"] / 2**20, 3),
            "speed_percent": round(
                100 * (r["targets_per_s"] / ref["targets_per_s"] - 1), 2
            ),
            "memory_saved_percent": round(
                100 * (1 - r["training_peak_kib"] / ref["training_peak_kib"]), 2
            ),
            "matched_updates": 12,
            "dev": r["dev"],
        }
        for r in items
    ]


if __name__ == "__main__":
    check(__debug__)
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--mode", choices=MODES)
    action.add_argument("--compare", type=Path, nargs="+")
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--scratch", type=Path, default=ROOT)
    a = p.parse_args()
    if a.compare:
        print(
            json.dumps(
                compare([json.loads(x.read_text()) for x in a.compare]), allow_nan=False
            )
        )
    else:
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        resource.setrlimit(
            resource.RLIMIT_AS, (min(x for x in (soft, hard, LIMIT) if x > 0), hard)
        )
        with ExitStack() as ctx:
            result = run(a, ctx)
        print(json.dumps(result, allow_nan=False, sort_keys=True), flush=True)
