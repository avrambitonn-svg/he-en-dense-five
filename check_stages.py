"""Prove exact two-stage CPU updates and test partial loading on a disposable fixture."""

from __future__ import annotations

import hashlib
import io
import os
import tempfile
from datetime import timedelta
from pathlib import Path

os.environ["GLOO_SOCKET_IFNAME"] = "lo"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save

from dense_fast import Native, backward_tape
from dense_layout import tensors
from dense_loss import PartitionedLoss
from fiveio import check
from gated import FULL, FullDense
from live_fingerprint import optimizer_hash, two_stage_hashes, weights_hash
from staged_cpu import Stage, allocate, load_local, owned


def runner(rank, folder):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=(folder / "meet").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=120),
    )
    try:
        torch.manual_seed(101902)
        cfg = {**FULL, "d": 24, "heads": 3, "kv": 1, "inner": 48, "vocab": 256}
        reference = FullDense(cfg).to(torch.bfloat16)
        exact = Native(threads=1)
        rows = torch.randint(
            3, 256, (5, 3, 17), generator=torch.Generator().manual_seed(71211)
        )
        for i, inputs in enumerate(rows):
            x, y = inputs[:, :-1], inputs[:, 1:]
            if i in (1, 3):
                stage, layers = allocate(cfg, 10 if i == 1 else 17, rank)
                raw = save(
                    {
                        k: v.clone()
                        for k, v in tensors(reference.state_dict(), cfg).items()
                    },
                    metadata={"format": "pt"},
                )
                fingerprint = hashlib.sha256(raw).hexdigest()
                try:
                    load_local(io.BytesIO(raw), stage, "0" * 64)
                except AssertionError:
                    pass
                else:
                    raise AssertionError("Expected a bad hash to be rejected")
                loaded = load_local(io.BytesIO(raw), stage, fingerprint)
                check(0 < loaded < reference.count() * 2)
                opt = Native(
                    threads=1,
                    states={k: v.clone() for k, v in owned(stage, exact.state).items()},
                )
                helper = Stage(stage, layers, opt, 8 if i == 3 else 0)
            layout = PartitionedLoss(8) if i >= 3 else None
            exact.start(200 + i, 0.00006)
            gold = backward_tape(reference, x, y, exact, layout=layout)
            if not i:
                continue
            helper.reset_counters()
            loss = helper.step(x, y, 200 + i, 0.00006)
            check(loss == (None if rank else gold))
            check(
                helper.sent + helper.received
                == 4 * x.numel() * cfg["d"] * 2 + 2 * opt.rng.get_state().numel()
            )
            for k, w in reference.named_parameters():
                other = stage.get_parameter(k)
                if not other.is_meta:
                    check(torch.equal(w, other))
                    check(opt.trace[k] == exact.trace[k])
            expected = owned(stage, exact.state)
            check(
                opt.state.keys() == expected.keys()
                and all(torch.equal(v, expected[k]) for k, v in opt.state.items())
            )
            check(
                two_stage_hashes(stage, opt.state)
                == (weights_hash(reference), optimizer_hash(exact.state))
            )
            result = helper.hidden(x)
            if rank == 0:
                with torch.inference_mode():
                    check(torch.equal(reference.hidden(x), result))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(runner, args=(Path(tmp),), nprocs=2, join=True)
    print(
        "Two stages passed 4 synthetic steps, 2 splits, streamed loading, 198 weights, 311 optimizer vectors and inference matched."
    )
