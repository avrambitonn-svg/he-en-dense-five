"""End-to-end local integration fixture. No real weights or network operations."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import load

import fetch
import fiveio
import live
import live_inputs
import live_ledger
import live_store as io
import paged_cpu
import recent_snapshot
import train
from check_live import origin
from check_recent import fixture
from fiveio import check, sha
from gated import FULL, FullDense
from live_ledger import Ledger, Remote, git
from weights import pieces, stream_to_model


def exercise(folder, phase="solo", memory="full"):
    torch.manual_seed(44322)
    config = {**FULL, "d": 24, "heads": 3, "kv": 1, "inner": 48, "vocab": 384}
    initial = FullDense(config).to(torch.bfloat16)
    old = b"".join(bytes(t) for t in pieces(initial))
    p = {"weights_bytes": len(old), "model_sha256": sha(old), "parts": [{}]}
    start = origin()
    start["weights"] = sha(old)
    repo = folder / "fixture.git"
    if phase in ("solo", "init"):
        repo.mkdir()
        git(repo, "init", "--bare", "-q")
        official = Remote(folder / "w0", start, local_fixture=repo)
        official.initialize()
        if phase == "init":
            return
    elif phase in ("read", "after_pair"):
        official = Remote(folder / "w0", start, local_fixture=repo)

    def starting(cache, log, *, into=None):
        return io.read_weights([old], sha(old), into), {}, Ledger(log)

    def sample(w, n):
        g = torch.Generator().manual_seed(44333 + w * 1000 + n)
        return torch.randint(3, 384, (8, 129), generator=g)

    def run(worker, steps, chunk=False, mode="full"):
        x = SimpleNamespace(
            name=str(worker),
            status=False,
            pull=not steps,
            steps=steps,
            every=1,
            save_every=2,
            kernel=live.KERNELS[1 if chunk else 0],
            memory=mode,
            cache=folder / "cache",
            work=folder / "work",
        )
        live.main(x)

    class TinyPages(paged_cpu.Paged):
        def __init__(self, folder):
            super().__init__(folder, config)

    with (
        patch.object(recent_snapshot, "PIN", None),
        patch.object(paged_cpu, "Paged", TinyPages),
        patch.object(live, "contract", lambda: start),
        patch.object(
            live, "Remote", lambda where, log: Remote(where, log, local_fixture=repo)
        ),
        patch.object(live, "dataset", sample),
        patch.object(fetch, "fetch", lambda *args: None),
        patch.object(live_inputs, "get_anchor", lambda *args: None),
        patch.object(live_inputs, "DOC", live.ROOT / "training.json"),
        patch.object(train, "MODEL_SIZE", initial.count()),
        patch.object(io, "spec", lambda w: ({}, p, {})),
        patch.object(io, "starting", starting),
        patch.object(io, "optimizer_bytes", load),
        patch.object(io, "parent_blocks", lambda *args: iter([old])),
        patch.object(io, "stream_to_model", lambda data: stream_to_model(data, config)),
        patch.object(fiveio, "parent_blocks", lambda *args: iter([old])),
        patch.object(
            io.shutil, "disk_usage", lambda *args: SimpleNamespace(free=9 << 30)
        ),
    ):
        if phase == "collective":
            run("2,3", 2, True)
            return
        if phase.startswith("pair"):
            import live_pair
            from staged_cpu import load_local

            reading = phase == "pair_recent"
            if reading:
                recent_snapshot.DOC = folder / "mock-recent.json"
                recent_snapshot.PIN = sha(recent_snapshot.DOC.read_bytes())

            def from_anchor(net, cache, origin, path):
                check(phase == "pair0", "Expected a local stage checkpoint on restart")
                load_local(
                    live_pair.Blocks(iter([old[:127], old[127:799], old[799:]])),
                    net,
                    origin["weights"],
                )
                return {}

            with (
                patch.object(live_pair, "spec", io.spec),
                patch.multiple(
                    live_pair,
                    FULL=config,
                    contract=lambda: start,
                    dataset=sample,
                    fetch=lambda *args: None,
                    get_anchor=lambda *args: None,
                    DOC=live.ROOT / "training.json",
                    start=from_anchor,
                ),
            ):
                live_pair.main(
                    SimpleNamespace(
                        name="7" if reading else "5",
                        steps=2 if phase == "pair0" else 1,
                        every=2,
                        split=10,
                        anchor_cache=None,
                        verify=reading,
                        save_every=2,
                        pull=False,
                        kernel=live.KERNELS[0 if phase == "pair0" else 1],
                        cache=folder / "cache",
                        work=folder / "work",
                    )
                )
            return
        if phase == "after_pair":
            run(6, 0)
            _, log = official.read()
            check(
                log.targets == 880640 + 7 * 1024
                and log.step == 871
                and log.seen["5"] == 3
            )
            net, opt, cp = io.restore(
                folder / "work" / "rank-06" / io.LOCAL, folder / "cache", log
            )
            check(
                cp.state() == log.state()
                and io.weights_hash(net) == log.weights
                and io.optimizer_hash(opt) == log.optimizer
            )
            print(
                "Layer pair replayed earlier group, published two transactions, resumed from two stage files, serial worker reproduced 5 updates and 7 batches."
            )
            return
        if phase == "read":
            run(4, 0)
            _, log = official.read()
            with fixture(folder, log, folder / "work" / "rank-02" / io.LOCAL):
                run(5, 0, mode="disk")
            check(
                log.targets == 880640 + 4096
                and log.step == 868
                and log.seen["2"] == log.seen["3"] == 2
            )
            for i in (2, 3, 4, 5):
                net, opt, cp = io.restore(
                    folder / "work" / f"rank-{i:02d}" / io.LOCAL, folder / "cache", log
                )
                check(
                    cp.state() == log.state()
                    and io.weights_hash(net) == log.weights
                    and io.optimizer_hash(opt) == log.optimizer
                )
            print(
                "Shared branch reached two global steps, four distinct minibatches and four bit-identical copies"
            )
            return
        run(2, 2, mode=memory)
        run(3, 1, True, "recompute" if memory == "disk" else "full")
        _, prior = official.read()
        run(2, 1, mode=memory)
        # Skip three steps. The last step must be independently replayed.
        with (
            fixture(folder, prior, folder / "work" / "rank-03" / io.LOCAL),
            patch.object(
                io, "starting", side_effect=AssertionError("Unexpected full replay")
            ),
        ):
            run(4, 0, mode=memory)
        run(3, 0, mode=memory)
        head, log = official.read()
        check(log.targets == 880640 + 4096 and log.step == 870)
        check((log.seen["2"], log.seen["3"]) == (3, 1))
        check(git(repo, "rev-list", "--count", live_ledger.REF).strip() == b"5")
        for i in (2, 3, 4):
            net, opt, copy = io.restore(
                folder / "work" / f"rank-{i:02d}" / io.LOCAL, folder / "cache", log
            )
            check(copy.state() == log.state() and io.weights_hash(net) == log.weights)
            check(io.optimizer_hash(opt) == log.optimizer and len(opt) == 311)
        check(official.read()[0] == head)
        print(
            "Verified two writers, resume, catchup and an independent third reader. Four real updates on a miniature model."
        )


def collective(rank, folder, phase="collective"):
    from datetime import timedelta

    from torch import distributed as dist

    os.environ.update(WORLD_SIZE="2", RANK=str(rank), GLOO_SOCKET_IFNAME="lo")
    real = dist.init_process_group

    def local_init(backend, **unused):
        return real(
            backend,
            init_method=(folder / ("local-only-" + phase)).as_uri(),
            rank=rank,
            world_size=2,
            timeout=timedelta(seconds=150),
        )

    with patch.object(dist, "init_process_group", local_init):
        exercise(folder, phase)


def group_test(folder):
    exercise(folder, "init")
    torch.multiprocessing.spawn(collective, args=(folder,), nprocs=2, join=True)
    exercise(folder, "read")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--group", action="store_true")
    p.add_argument("--pair", action="store_true")
    p.add_argument("--paged", action="store_true")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        if args.group or args.pair:
            group_test(Path(temp))
        else:
            exercise(Path(temp), memory="disk" if args.paged else "full")
        if args.pair:
            for phase in ("pair0", "pair1", "pair_recent"):
                torch.multiprocessing.spawn(
                    collective, args=(Path(temp), phase), nprocs=2, join=True
                )
            exercise(Path(temp), "after_pair")
