"""Contribute one worker's targets from a pair of trusted, layer-partitioned CPUs.

Run with exactly two torchrun ranks on a private, trusted network only.
The two ranks cooperate on one 1024-label step, not two independent batches.
GitHub stores the same checked sequential transactions as live.py. Gloo is
neither authenticated nor encrypted, and must never be exposed publicly.
"""

from __future__ import annotations

import argparse
import gc
import os
import resource
import shutil
import signal
import tempfile
import zipfile
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
from filelock import FileLock
from safetensors.torch import load as load_state
from safetensors.torch import save as encode_state

import live
from fetch import fetch
from fiveio import CACHE, ROOT, atomic, check, inspect_zip, read, restored, spec
from gated import FULL
from live_course import LIMIT
from live_fingerprint import optimizer_hash, two_stage_hashes
from live_groups import DiskMean, agree
from live_inputs import DOC, contract, dataset, get_anchor
from live_ledger import KERNELS, MAX_BYTES, Ledger, identity
from staged_cpu import Stage, allocate, load_local, owned
from weights import optimizer_bytes


class Blocks:
    """Small sequential reader over checked, reconstructed public fragments."""

    def __init__(self, source):
        self.source = iter(source)
        self.buffer = memoryview(b"")

    def readinto(self, out):
        pos = 0
        while pos < len(out):
            if not self.buffer:
                self.buffer = memoryview(next(self.source, b""))
                if not self.buffer:
                    break
            n = min(len(out) - pos, len(self.buffer))
            out[pos : pos + n] = self.buffer[:n]
            self.buffer = self.buffer[n:]
            pos += n
        return pos

    def read(self, n):
        buf = bytearray(n)
        return buf[: self.readinto(buf)]


def start(net, cache, origin, path):
    _, base, assignment = spec(1)
    with zipfile.ZipFile(path) as z:
        receipt, raw = inspect_zip(z, 1, assignment, base, True)
        check(
            receipt["weights_sha256"] == origin["weights"]
            and not receipt.get("local_simulation")
        )
        state = optimizer_bytes(raw)
        check(optimizer_hash(state) == origin["optimizer"])
        load_local(Blocks(restored(base, z, receipt, cache)), net, origin["weights"])
    return owned(net, state)


def pages(net):
    for key, v in net.named_parameters():
        if not v.is_meta:
            yield key, memoryview(v.detach().view(torch.uint8).numpy()).cast("B")


def save(path, stage, log):
    check(log.events and not path.is_symlink())
    check(two_stage_hashes(stage.net, stage.opt.state) == (log.weights, log.optimizer))
    need = sum(len(b) for _, b in pages(stage.net)) + (96 << 20)
    check(
        shutil.disk_usage(path.parent).free > need,
        "Insufficient local room for atomic stage checkpoint",
    )
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        p = Path(tmp) / "new.zip"
        with zipfile.ZipFile(p, "x", compression=zipfile.ZIP_STORED) as z:
            z.writestr("events.jsonl", log.body)
            z.writestr("optimizer.safetensors", encode_state(stage.opt.state))
            for k, b in pages(stage.net):
                z.writestr(k, b)
        with zipfile.ZipFile(p) as z:
            check(z.testzip() is None and z.read("events.jsonl") == log.body)
            check(
                optimizer_hash(load_state(z.read("optimizer.safetensors")))
                == optimizer_hash(stage.opt.state)
            )
        with p.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(p, path)
        fd = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    dist.barrier()
    live.show(
        phase="stage_saved", rank=stage.rank, step=log.step, bytes=path.stat().st_size
    )


def checkpoint(path, net, head):
    from live_store import offset_only

    if not path.exists():
        return None
    check(path.is_file() and not path.is_symlink())
    entries = {"events.jsonl": MAX_BYTES, "optimizer.safetensors": 32 << 20}
    entries.update({k: len(b) for k, b in pages(net)})
    check(path.stat().st_size <= sum(entries.values()) + (1 << 20))
    with zipfile.ZipFile(path) as z:
        check(not z.comment and sorted(z.namelist()) == sorted(entries))
        for v in z.infolist():
            check(
                v.compress_type == zipfile.ZIP_STORED
                and not v.comment
                and offset_only(v)
                and v.flag_bits == 0
            )
            check(0 < v.file_size == v.compress_size <= entries[v.filename])
        saved = Ledger(head.origin, z.read("events.jsonl"))
        check(
            saved.events and head.extension_of(saved),
            "Different local stage history. Keep a copy and use a fresh work directory.",
        )
        return saved


def from_recent(net, cache, head, path, expected):
    from live_store import verified_contents, verify_path

    _, base, _ = spec(1)
    verify_path(path, base)
    with zipfile.ZipFile(path) as z:
        archived, state, prior = verified_contents(z, base, head)
        check(prior.state() == expected.state())
        source = restored(base, z, {"weights_sha256": archived}, cache)
        load_local(Blocks(source), net, archived)
    local = owned(net, state)
    check(two_stage_hashes(net, local) == (prior.weights, prior.optimizer))
    return local, prior


def load_pair(net, layers, cache, path, head, anchor, recent=None):
    prior = checkpoint(path, net, head)
    tip = torch.tensor(
        list(bytes.fromhex(prior.tip)) if prior else [0] * 32, dtype=torch.uint8
    )
    peers = [torch.empty_like(tip) for _ in range(2)]
    dist.all_gather(peers, tip)
    if prior and torch.equal(*peers):
        with zipfile.ZipFile(path) as z:
            check(z.read("events.jsonl") == prior.body)
            state = owned(net, load_state(z.read("optimizer.safetensors")))
            for k, b in pages(net):
                check(z.getinfo(k).file_size == len(b))
                with z.open(k) as f:
                    for off in range(0, len(b), 1 << 20):
                        dst = b[off : off + (1 << 20)]
                        check(f.readinto(dst) == len(dst))
                    check(not f.read(1))
        check(
            two_stage_hashes(net, state) == (prior.weights, prior.optimizer),
            "Stage snapshot mismatch",
        )
    elif recent is not None:
        state, prior = from_recent(net, cache, head, anchor, recent[1])
        live.show(
            phase="snapshot_start", step=prior.step, targets=prior.targets, credited=0
        )
    else:
        prior = Ledger(head.origin)
        state = start(net, cache, head.origin, anchor)
    return Stage(net, layers, live.optimizer(state), 0), prior


def execute(stage, local, ranks, count, kernel, folder):
    check(0 < count <= local.remaining(ranks))
    stage.layout = live.layout(kernel)
    least = stage.net.count()
    scores = []
    stage.reset_counters()
    for i in range(count):
        j = local.step + i + 1
        size = len(ranks)
        if size > 1:
            need = sum(len(b) for _, b in pages(stage.net)) * 2 + (128 << 20)
            check(
                shutil.disk_usage(folder).free > need,
                "Provide space for prior multi-worker gradient sums",
            )
        with (
            tempfile.TemporaryDirectory(dir=folder)
            if size > 1
            else nullcontext() as tmp
        ):
            for m, w in enumerate(ranks):
                rows = dataset(w, local.seen[str(w)] + i)
                check(rows[:, 1:].ne(-100).sum().item() == 1024)
                sink = DiskMean(stage.opt, Path(tmp), size, m) if size > 1 else None
                loss = stage.step(rows[:, :-1], rows[:, 1:], j, 0.00006, sink=sink)
                if stage.rank == 0:
                    scores.append(loss)
        trace = stage.opt.trace
        least = min(
            least,
            min(
                sum(
                    v["changed"]
                    for k, v in trace.items()
                    if k.startswith(f"blocks.{l}.")
                )
                for l in stage.layers
            ),
        )
        check(
            least > 0
            and sum(v["count"] for v in trace.values())
            == sum(w.numel() for w in stage.net.parameters() if not w.is_meta)
        )
    value = torch.tensor([sum(scores) / (size * count)], dtype=torch.float64)
    dist.broadcast(value, 0)
    changes = torch.tensor([least], dtype=torch.long)
    dist.all_reduce(changes, op=dist.ReduceOp.MIN)
    wh, oh = two_stage_hashes(stage.net, stage.opt.state)
    event = {
        **local.material(ranks, count),
        "parent": local.tip,
        "ranks": ranks,
        "steps": count,
        "weights": wh,
        "optimizer": oh,
        "loss": float(value.item()),
        "layers": 28,
        "changed": int(changes.item()),
        "kernel": kernel,
    }
    agree(identity(event))
    return event


def work(args, where, w, link, prior):
    from recent_snapshot import obtain, select

    begin = perf_counter()
    agree(
        identity(
            [
                args.steps,
                args.every,
                args.save_every,
                args.split,
                args.kernel,
                args.pull,
                args.verify,
            ]
        )
    )
    rev, head, _ = link.head(prior)
    if not args.pull and not link.rank:
        link.repo.preflight(rev)
    target = head.seen[str(w)] + min(
        args.steps or head.remaining([w]), head.remaining([w])
    )
    check(args.pull or head.remaining([w]), "End of this worker's allocation")
    with FileLock(str(args.cache) + ".fetch.lock", timeout=7200):
        fetch(w, args.cache)
    recent = select(head, from_origin=getattr(args, "from_origin", False))
    agree(recent[1].tip if recent is not None else identity(head.origin))
    with FileLock(str(args.anchor_cache) + ".fetch.lock", timeout=7200):
        anchor = (
            obtain(args.anchor_cache, recent)
            if recent is not None
            else get_anchor(args.anchor_cache, read(DOC))
        )
    path = where / "stage.zip"
    acknowledged = where / "confirmed.jsonl"
    stop = []

    def pause(*args):
        stop.append(True)

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, pause)
    stage = None
    collisions = 0
    while True:
        if stage is None:
            net, layers = allocate(FULL, args.split, link.rank)
            stage, local = load_pair(
                net, layers, args.cache, path, head, anchor, recent
            )
            del net
            lag = 0
            refresh = local.step < head.step
            live.show(
                phase="stage_loaded",
                rank=link.rank,
                first=min(layers),
                last=max(layers),
                step=local.step,
                head=head.step,
                parameters=sum(
                    v.numel() for v in stage.net.parameters() if not v.is_meta
                ),
            )
        for event in head.events[len(local.events) :]:
            result = execute(
                stage, local, event["ranks"], event["steps"], event["kernel"], where
            )
            check(
                all(event[k] == result[k] for k in ("weights", "optimizer", "changed")),
                "Split replay differs. No update published.",
            )
            local.advance(event)
            lag += event["steps"]
            if not link.rank:
                live.show(
                    phase="replay",
                    step=local.step,
                    credited=0,
                    activation_and_rng_bytes=stage.sent + stage.received,
                    weights=local.weights,
                    optimizer=local.optimizer,
                )
            if lag >= args.save_every and not args.verify:
                save(path, stage, local)
                lag = 0
        atomic(acknowledged, local.body)
        if (
            args.pull
            or local.seen[str(w)] >= target
            or link.halt(bool(stop) or (where / "STOP").exists())
        ):
            break
        if refresh:
            refresh = False
            rev, head, accepted = link.head(local)
            check(not accepted and head.extension_of(local))
            if not link.rank:
                live.show(
                    phase="refresh_after_replay",
                    loaded=local.step,
                    step=head.step,
                    credited=0,
                )
            continue
        n = min(args.every if not collisions else 1, target - local.seen[str(w)])
        result = execute(stage, local, [w], n, args.kernel, where)
        rev, head, ok = link.head(local, rev, result)
        if not ok:
            collisions += 1
            del stage
            stage = None
            gc.collect()
            if not link.rank:
                live.show(phase="retry_on_new_parent", credited=0)
            continue
        local.advance(result)
        atomic(acknowledged, local.body)
        lag += n
        collisions = 0
        if not link.rank:
            live.show(
                phase="accepted",
                step=local.step,
                targets=local.targets,
                credited=n * 1024,
                worker=w,
                revision=rev,
                activation_and_rng_bytes=stage.sent + stage.received,
                weights=local.weights,
                optimizer=local.optimizer,
            )
        if lag >= args.save_every and not args.verify:
            save(path, stage, local)
            lag = 0
    if lag and not args.verify:
        save(path, stage, local)
    dist.barrier()
    live.show(
        phase="verified_stage",
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        rank=link.rank,
        worker=w,
        step=local.step,
        targets=local.targets,
        tip=local.tip,
        elapsed_seconds=round(perf_counter() - begin, 3),
    )


def main(args):
    check(__debug__ and torch.__version__.split("+")[0] == "2.8.0")
    check(
        1 <= args.split <= 27
        and 1 <= args.every <= 128
        and 0 <= args.steps <= LIMIT
        and 1 <= args.save_every <= 1024
    )
    os.umask(0o077)
    torch.set_num_threads(4)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    (w,) = live.names(args.name)
    origin = contract()
    rank = int(os.environ.get("RANK", "-1"))
    check(
        rank in (0, 1) and os.environ.get("WORLD_SIZE") == "2",
        "Use two torchrun ranks on a trusted private network",
    )
    args.cache = args.cache.resolve()
    if args.verify:
        args.pull = True
    args.anchor_cache = (args.anchor_cache or args.cache).resolve()
    args.anchor_cache.parent.mkdir(parents=True, exist_ok=True)
    args.cache.parent.mkdir(exist_ok=True, parents=True)
    where = args.work.resolve() / f"pair-w{w:02d}-split{args.split:02d}" / str(rank)
    where.mkdir(parents=True, exist_ok=True)
    with FileLock(where / "local.lock", timeout=0):
        confirmed = where / "confirmed.jsonl"
        prior = Ledger(origin, confirmed.read_bytes() if confirmed.is_file() else b"")
        link = live.Link(where, origin, [w], stages=True)
        try:
            work(args, where, w, link, prior)
        finally:
            link.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--work", type=Path, default=ROOT / "work" / "direct")
    parser.add_argument("--split", type=int, default=10)
    parser.add_argument(
        "--from-origin",
        action="store_true",
        help="Use 1890 as the fallback if the pair has no common local snapshot",
    )
    parser.add_argument("--kernel", choices=KERNELS, default=KERNELS[0])
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=64)
    parser.add_argument("--pull", action="store_true")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Read and verify without writing a large local snapshot or publishing any updates",
    )
    parser.add_argument(
        "--anchor-cache",
        type=Path,
        help="Optional separate cache for the shared starting archive",
    )
    main(parser.parse_args())
