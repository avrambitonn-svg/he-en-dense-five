"""Train the assigned dense replica on CPU, from authenticated public weights."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import time

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "RAYON_NUM_THREADS",
):
    os.environ[key] = "1"
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"

from filelock import FileLock
import torch
from safetensors.torch import load_file
from allocation import PER_WORKER
from dense_fast import Native, backward_tape
from dense_loss import PartitionedLoss
from gated import FULL
from fiveio import (
    ROOT,
    CACHE,
    MODEL_SIZE,
    PARENT_STEP,
    round_id,
    atomic,
    canonical,
    timing_for,
    read,
    check,
    spec,
    sha,
)
from weights import restore, save


def worker_id(name):
    roster = read(ROOT / "workers.json")["workers"]
    if name in roster:
        return int(roster[name]["id"])
    if name in {str(role["id"]) for role in roster.values()}:
        return int(name)
    raise ValueError("Unknown worker. Use the exact assigned name or number.")


def configure(args):
    worker = worker_id(args.name)
    book, parent, assignment = spec(worker)
    info = read(ROOT / "training.json")
    check(
        info["cfg"] == FULL
        and info["step"] == PARENT_STEP
        and info["vocab_sha256"] == book["tokenizer_sha256"]
    )
    check(info["peak_lr"] == book["learning_rate"] == 0.00006)
    check(
        1 <= args.threads <= 64
        and args.seconds >= 0
        and 1 <= args.checkpoint_every <= 1024
    )
    check(1 <= args.steps <= assignment["steps"])
    return worker, book, parent, assignment, info


def data(assignment):
    v = load_file(ROOT / "shards" / assignment["name"])["pairs"]
    check(v.shape == (4096, 2, 129) and v.dtype == torch.int32)
    check(
        sha(v[:, :, 1:].numpy().astype("<i4").tobytes()) == assignment["target_digest"]
    )
    check(v.min().item() >= 3 and v.max().item() < FULL["vocab"])
    return v.reshape(-1, 8, 129).long()


def step(net, opt, rows, index, layout, rate):
    start = time.monotonic()
    cpu = time.process_time()
    opt.start(index, rate)
    loss = backward_tape(net, rows[:, :-1], rows[:, 1:], opt, layout=layout)
    trace = opt.trace
    counts = [
        sum(t["changed"] for k, t in trace.items() if k.startswith(f"blocks.{i}."))
        for i in range(len(net.blocks))
    ]
    check(len(counts) == 28 and min(counts) > 0 and trace["emb.weight"]["changed"] > 0)
    check(sum(t["count"] for t in trace.values()) == MODEL_SIZE == net.count())
    check(all(torch.isfinite(s).all().item() for s in opt.state.values()))
    return {
        "loss": loss,
        "least_changes": min(counts),
        "changed": sum(q["changed"] for q in trace.values()),
        "seconds": time.monotonic() - start,
        "cpu_s": time.process_time() - cpu,
    }


def fresh(worker, parent, assignment, mode, threads):
    return dict(
        schema=1,
        round=round_id(worker),
        worker=worker,
        parent=parent["model_sha256"],
        shard=assignment["sha256"],
        layers=28,
        params=MODEL_SIZE,
        steps=0,
        targets=0,
        targets_per_language=0,
        remaining_assignment=PER_WORKER,
        steps_with_all_layers_updated=0,
        least_changes=MODEL_SIZE,
        loss_sum=0.0,
        wall_s=0.0,
        cpu_s=0.0,
        step_wall_s=0.0,
        peak_kib=0,
        mode=mode,
        threads=threads,
        torch=str(torch.__version__),
    )


def train(args):
    worker, book, parent, assignment, info = configure(args)
    cache = args.cache.resolve()
    work = args.work.resolve() / f"w{worker}"
    work.mkdir(exist_ok=True, parents=True)
    print(
        "Worker",
        worker,
        "mode",
        args.mode,
        "initial budget",
        assignment["targets"],
        "long-term",
        PER_WORKER,
        flush=True,
    )
    check(not (work / "STOP").exists(), "Remove your own STOP marker to resume")
    with FileLock(work / "exclusive.lock", timeout=0):
        samples = data(assignment)
        started = time.monotonic()
        net, state, saved = restore(work, worker, parent, assignment, cache)
        record = saved or fresh(worker, parent, assignment, args.mode, args.threads)
        check(
            record["mode"] == args.mode
            and record["threads"] == args.threads
            and record["torch"] == str(torch.__version__),
            "Restore with same mode, threads and torch version",
        )
        prev_wall = (
            timing_for(work, record, read(work / "latest.json")["sha256"])
            if saved
            else 0.0
        )
        start = record["steps"]
        if start >= args.steps:
            print(
                "Already reached",
                start,
                "retained targets",
                record["targets"],
                "file",
                work / "latest.zip",
                flush=True,
            )
            return
        check(
            shutil.disk_usage(work).free >= parent["weights_bytes"] + (160 << 20),
            "Insufficient free disk for an atomic checkpoint",
        )
        opt = Native(
            threads=args.threads,
            seed=info["optimizer_seed"],
            block=info["chunk"],
            states=state,
        )
        layout = PartitionedLoss(64) if args.mode == "chunked" else None
        halt = False

        def pause(*unused):
            nonlocal halt
            halt = True

        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, pause)
        print(
            "Verified parent step",
            PARENT_STEP,
            "local resume step",
            start,
            "params",
            net.count(),
            flush=True,
        )
        for i in range(start + 1, args.steps + 1):
            row = step(
                net, opt, samples[i - 1], PARENT_STEP + i, layout, book["learning_rate"]
            )
            t = 1024
            record["steps"] = i
            record["steps_with_all_layers_updated"] += 1
            record["least_changes"] = min(row["least_changes"], record["least_changes"])
            record["targets"] += t
            record["targets_per_language"] += t // 2
            record["remaining_assignment"] -= t
            record["loss_sum"] += row["loss"] * t
            record["cpu_s"] += row["cpu_s"]
            record["step_wall_s"] += row["seconds"]
            record["peak_kib"] = max(
                record["peak_kib"], resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            )
            check(
                record["targets"]
                == 1024 * i
                == PER_WORKER - record["remaining_assignment"]
            )
            message = {
                "worker": worker,
                "local": i,
                "full_targets": record["targets"],
                "layers": 28,
                **row,
            }
            line = json.dumps(message, allow_nan=False)
            print(line, flush=True)
            with (work / "steps.jsonl").open("a") as f:
                f.write(line + "\n")
            stop = (
                halt
                or i == args.steps
                or (work / "STOP").exists()
                or bool(args.seconds and time.monotonic() - started >= args.seconds)
            )
            if stop or i % args.checkpoint_every == 0:
                record["wall_s"] = prev_wall + time.monotonic() - started
                result = save(work, worker, parent, assignment, cache, net, opt, record)
                through = prev_wall + time.monotonic() - started
                timing = dict(
                    archive_sha256=result["sha256"],
                    wall_through_save_s=through,
                    last_save_s=through - record["wall_s"],
                    targets=record["targets"],
                    training_targets_per_second=record["targets"] / through,
                )
                atomic(work / "timing.json", canonical(timing))
                print(
                    "Saved",
                    i,
                    result["sha256"],
                    result["bytes"],
                    "bytes",
                    timing,
                    flush=True,
                )
            if stop:
                break
        print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)
        print("RETURN", work / "latest.zip", "SHA256", result["sha256"], flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use python without -O")
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--work", type=Path, default=ROOT / "work")
    parser.add_argument(
        "--mode",
        choices=("standard", "chunked"),
        default="standard",
        help="chunked reduces peak softmax memory. Both modes train all layers and vocabulary.",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--steps", type=int, default=1024, help="Local step to reach in this data shard"
    )
    parser.add_argument(
        "--seconds",
        type=int,
        default=0,
        help="Active time before final save. Allow additional time for saving.",
    )
    parser.add_argument("--checkpoint-every", type=int, default=128)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    train(args)
