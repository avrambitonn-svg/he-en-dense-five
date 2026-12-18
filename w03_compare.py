"""Optional, isolated comparison of two completed public step-866 assignments.

Never publish, rewrite a return, alter the live trainer or add to the ledger.
Only w01's existing public numeric anchor may be downloaded, into a new cache.
Run one arm per process to avoid retaining two full models in memory.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import statistics
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter, process_time

DEV_SHA = "045d9ac63658d50a4b4460885a1b818bc1734466dbbe412e38597c53674077e7"
W3_FILE = "3050713d28fff2596f57913d345cbffcf2627db9279e12aa2ed42eb938b936bd"
W3_WEIGHTS = "cff892b5f95e994b0a738d4ce6b7189da938d8b2bdb76dad0808cdf7e6b7566c"
W3_OPT = "325e3b3981a88354d436f3d4f5cb61f79830825d7ca8639765b1d9528cece449"
W1_AFTER = (
    "86e0218c3068e6b82489a02f21de5bbf09eb6cff9cbd12b5fc383afea5dc7343",
    "06152133a24142511b0e266cdd541f1b595d0bba4fb535ff242237bac1b8e3a4",
)
ORDER = ("w01", "w03", "mean")
ROOT = Path(__file__).resolve().parent


def require(ok, what):
    if not ok:
        raise ValueError(what)


def development():
    import torch

    from fiveio import digest, sha

    p = ROOT / "wiki-dev-4096.json"
    require(not p.is_symlink() and p.stat().st_size == 75753, "Unexpected dev file")
    body = p.read_bytes()
    require(sha(body) == DEV_SHA, "Wrong development digest")
    doc = json.loads(body)
    require(doc["tokenizer_sha256"] == digest(ROOT / "tokenizer.json"), "Tokenizer")
    out = {}
    for lang in ("he", "en"):
        x = torch.tensor(
            [a["ids"] for a in doc["sources"][lang]["windows"]], dtype=torch.long
        )
        require(
            x.shape == (128, 49) and x.min() >= 3 and x.max() < 151936,
            "Invalid development IDs",
        )
        out[lang] = x
    return out


def evaluate(net, dev):
    import torch
    import torch.nn.functional as F

    result = {}
    net.eval()
    with torch.inference_mode():
        for k, values in dev.items():
            means = []
            count = 0
            for x in values.split(16):
                y = x[:, 1:].clone()
                y[:, :16] = -100
                mask = y.ne(-100)
                count += int(mask.sum().item())
                h = net.hidden(x[:, :-1])[mask]
                z = F.linear(h, net.emb.weight)
                loss = F.cross_entropy(z.float(), y[mask], reduction="none")
                require(torch.isfinite(loss).all().item(), "Nonfinite loss")
                means.extend(loss.double().reshape(-1, 32).mean(1).tolist())
                del z, h
            require(count == 4096 and len(means) == 128, "Label count")
            result[k] = {
                "targets": count,
                "nll": statistics.mean(means),
                "windows": means,
            }
    return result


def prepare_one(claim, cache, anchor):
    from fiveio import inspect_zip, restored, spec
    from live_fingerprint import optimizer_hash
    from replica_mean import open_numeric
    from weights import optimizer_bytes, stream_to_model

    _, base, assignment = spec(claim.worker)
    with ExitStack() as stack:
        z = open_numeric(stack, claim, base)
        receipt, body = inspect_zip(
            z, claim.worker, assignment, base, require_full=True
        )
        require(not receipt.get("local_simulation"), "Simulation not eligible")
        state = optimizer_bytes(body)
        if claim.worker == 3:
            require(
                receipt["weights_sha256"] == W3_WEIGHTS
                and receipt["optimizer_sha256"] == W3_OPT,
                "W03 receipt",
            )
        else:
            require(
                claim.worker == 1
                and receipt["weights_sha256"] == anchor["weights"]
                and optimizer_hash(state) == anchor["optimizer"],
                "W01 receipt",
            )
        net = stream_to_model(restored(base, z, receipt, cache))
    return net, state


def local_archive(p):
    from fiveio import digest

    require(
        p is not None
        and p.is_file()
        and not p.is_symlink()
        and p.stat().st_size == 1615868356
        and digest(p) == W3_FILE,
        "Need the original complete w03 numeric return, SHA-256 mismatch or missing file",
    )


def run(a):
    import torch

    from dense_fast import Native
    from dense_loss import PartitionedLoss
    from fiveio import read
    from live_fingerprint import optimizer_hash, weights_hash
    from live_inputs import DOC, contract, dataset, get_anchor
    from replica_mean import ReturnFile, candidate
    from train import step

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    require(torch.__version__.split("+")[0] == "2.8.0", "Use project CPU torch version")
    start = perf_counter()
    begin = process_time()
    origin = contract()
    require(
        origin["step"] == 1890 and origin["targets"] == 1929216, "Unexpected anchor"
    )
    dev = development()
    anchor = read(DOC)
    report = {
        "arm": a.arm,
        "isolated": True,
        "retained_targets": 0,
        "dev": DEV_SHA,
        "base": anchor["base"],
        "step_at_start": 1890,
        "publications": 0,
        "torch": str(torch.__version__),
    }
    if a.arm in ("w03", "mean"):
        local_archive(a.local)
        third = ReturnFile(3, a.local, W3_FILE)
    if a.arm in ("w01", "mean"):
        require(not a.anchor_cache.is_symlink(), "Refusing a symlinked cache")
        if a.offline:
            require(
                (a.anchor_cache / "direct-start.zip").is_file(),
                "Missing offline w01 file",
            )
        first = ReturnFile(1, get_anchor(a.anchor_cache, anchor), anchor["sha256"])
    if a.arm == "mean":
        net, state, meta = candidate([first, third], a.cache)
        require(
            meta["input_targets"] == 2097152
            and meta["blocks_changed_per_return"] == 28
            and meta["table_changed"]
            and not meta["promoted"],
            "Invalid average",
        )
        report["merge"] = meta
    else:
        net, state = prepare_one(first if a.arm == "w01" else third, a.cache, anchor)
    require(net.count() == 1543714304 and len(state) == 311, "Incomplete network")
    from check_rope import examine
    from gated import rotary

    rotary(torch.arange(1), 128, 1000000)
    for length in (48, 128):
        pos = torch.arange(length)
        require(
            all(
                v["all_match"]
                for v in examine([rotary(pos, 128) for _ in range(3)], length)
            ),
            "Rotary mismatch, preserve the log",
        )
    report["before"] = evaluate(net, dev)
    if a.arm == "w01":
        for lang, ref in (("he", 7.971144057446509), ("en", 6.683794223386485)):
            require(
                abs(report["before"][lang]["nll"] - ref) < 1e-5,
                "w01 anchor score differs",
            )
    report["targets_in_trial"] = 0
    if a.follow:
        info = read(ROOT / "training.json")
        opt = Native(
            threads=4, seed=info["optimizer_seed"], block=info["chunk"], states=state
        )
        layout = PartitionedLoss(8)
        net.train()
        record = []
        for i in range(12):
            rows = dataset(1, 1024 + i)
            require(
                rows.shape == (8, 129) and rows[:, 1:].ne(-100).sum().item() == 1024,
                "Bad target count",
            )
            entry = step(net, opt, rows, 1891 + i, layout, info["peak_lr"])
            require(
                math.isfinite(entry["loss"]) and entry["least_changes"] > 0,
                "Update failed",
            )
            record.append(entry)
            print(a.arm, i + 1, entry["loss"], file=sys.stderr, flush=True)
        report["updates"] = record
        report["targets_in_trial"] = 12288
        report["after"] = evaluate(net, dev)
        fingerprints = weights_hash(net), optimizer_hash(opt.state)
        if a.arm == "w01":
            require(fingerprints == W1_AFTER, "w01 final replay fingerprints differ")
        report["final_digests"] = list(fingerprints)
    report.update(
        wall_s=perf_counter() - start,
        cpu_s=process_time() - begin,
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    print(json.dumps(report, allow_nan=False, sort_keys=True), flush=True)


def main():
    require(__debug__, "Require active checks")
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=ROOT / "cache")
    p.add_argument("--local", type=Path, help="Original w03 latest.zip")
    p.add_argument("--anchor-cache", type=Path, default=ROOT / "case-w03" / "anchor")
    p.add_argument("--arm", choices=(*ORDER, "all"), default="all")
    p.add_argument(
        "--follow",
        action="store_true",
        help="Add exactly 12 matched experimental updates per arm",
    )
    p.add_argument("--offline", action="store_true")
    a = p.parse_args()
    os.environ.update(
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        OMP_WAIT_POLICY="PASSIVE",
        OPENBLAS_NUM_THREADS="1",
        OMP_MAX_ACTIVE_LEVELS="1",
        MALLOC_ARENA_MAX="2",
    )
    ceiling = 12 * 2**30 + 896 * 2**20
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    resource.setrlimit(
        resource.RLIMIT_AS, (min(x for x in (soft, hard, ceiling) if x > 0), hard)
    )
    if a.arm == "all":
        local_archive(a.local)
        for arm in ORDER:
            subprocess.run(
                [sys.executable, "-u", __file__, *sys.argv[1:], "--arm", arm],
                check=True,
            )
    else:
        run(a)


if __name__ == "__main__":
    main()
