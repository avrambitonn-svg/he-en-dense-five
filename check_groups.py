"""Two local CPU ranks versus a serial reader. No public reference or real branch."""

from __future__ import annotations

import os

os.environ["GLOO_SOCKET_IFNAME"] = "lo"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import tempfile
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import live_groups
from dense_fast import Native, backward_tape
from dense_loss import PartitionedLoss
from fiveio import canonical, check, read
from gated import FULL, FullDense
from live_groups import Group, agree, broadcast, replay_group
from live_store import optimizer_hash, weights_hash


def setup():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(91022)
    live_groups.TILE = 1024
    cfg = {**FULL, "d": 24, "heads": 3, "kv": 1, "inner": 40, "vocab": 256}
    net = FullDense(cfg).to(torch.bfloat16)
    data = torch.randint(
        3, 256, (2, 2, 2, 17), generator=torch.Generator().manual_seed(77711)
    )
    return net, Native(threads=1), data


def runner(rank, folder):
    net, opt, data = setup()
    dist.init_process_group(
        "gloo",
        init_method=(folder / "meet").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=120),
    )
    try:
        key = weights_hash(net)
        agree(key)
        check(broadcast(b"123" if rank == 0 else None, 4) == b"123")
        shared = Group(opt)
        out = []
        for i, layout in enumerate((None, PartitionedLoss(8))):
            shared.start(i + 1, 0.00006)
            rows = data[i, rank]
            backward_tape(net, rows[:, :-1], rows[:, 1:], shared, layout=layout)
            model = weights_hash(net)
            state = optimizer_hash(opt.state)
            check(model != key and len(opt.trace) == 198 and len(opt.state) == 311)
            agree(model)
            agree(state)
            out.append([model, state])
            key = model
        (folder / f"r{rank}.json").write_bytes(canonical(out))
    finally:
        dist.destroy_process_group()


def exercise(folder):
    mp.spawn(runner, args=(folder,), nprocs=2, join=True)
    net, opt, data = setup()
    expected = read(folder / "r0.json")
    check(expected == read(folder / "r1.json"))
    for i, layout in enumerate((None, PartitionedLoss(8))):
        replay_group(net, opt, list(data[i]), i + 1, 0.00006, layout, folder)
        check([weights_hash(net), optimizer_hash(opt.state)] == expected[i])
    print(
        "Identical weights and optimizer state on 2 Gloo ranks and serial replay, 2 steps, synthetic 28-layer network"
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        exercise(Path(d))
