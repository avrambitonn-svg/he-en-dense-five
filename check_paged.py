"""No-download numeric and fail-closed checks for local paging."""

from __future__ import annotations

import io
import os
import tempfile
from pathlib import Path

import torch

from dense_fast import Native, backward_tape
from dense_loss import PartitionedLoss
from fiveio import check, sha
from gated import from_seed
from live_fingerprint import optimizer_hash, weights_hash
from paged_cpu import Paged
from weights import pieces


def small():
    return {
        "vocab": 512,
        "d": 128,
        "layers": 4,
        "heads": 4,
        "kv": 2,
        "inner": 320,
        "eps": 1e-6,
        "theta": 1_000_000,
    }


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Malformed data accepted")


def encode(net):
    return b"".join(bytes(v) for v in pieces(net))


def compare(folder, cold=False):
    cfg = small()
    control = from_seed(cfg, seed=411, dtype=torch.bfloat16).eval()
    raw = encode(control)

    def parts():
        for i in range(0, len(raw), 3187):
            yield raw[i : i + 3187]

    a, b = (Native(threads=1, seed=17) for _ in range(2))
    g = torch.Generator().manual_seed(101)
    with Paged(folder, cfg, drop_cache=cold) as paged:
        paged.load(parts(), sha(raw))
        check(paged.fingerprint() == weights_hash(control))
        for j, layout in enumerate(
            (None, PartitionedLoss(8), PartitionedLoss(128), PartitionedLoss(8)), 31
        ):
            ids = torch.randint(3, cfg["vocab"], (4, 17), generator=g)
            ids[:, :3] = 19
            a.start(j, 0.00006)
            reference = backward_tape(
                control, ids[:, :-1], ids[:, 1:], a, layout=layout
            )
            old = paged.io.copy()
            row = paged.step(b, ids, j, layout)
            check(reference == row["loss"] and row["targets"] == 64)
            if folder is not None:
                check(paged.io["read_bytes"] - old["read_bytes"] == 2 * paged.storage)
                check(paged.io["write_bytes"] - old["write_bytes"] == paged.storage)
            check(paged.fingerprint() == row["weights"] == weights_hash(control))
            check(optimizer_hash(a.state) == optimizer_hash(b.state))
            check(
                a.trace == b.trace and torch.equal(a.rng.get_state(), b.rng.get_state())
            )
            check(torch.equal(control.hidden(ids), paged.hidden(ids, group=4)))
            check(b"".join(bytes(v) for v in paged.stream()) == encode(control))
    reject(paged.fingerprint)


def damaged(folder):
    cfg = small()
    raw = encode(from_seed(cfg, dtype=torch.bfloat16))
    for altered, wanted in (
        (raw[:-1], sha(raw)),
        (raw + b"!", sha(raw + b"!")),
        (b"\xff" * 8 + raw[8:], sha(raw)),
        (raw, "0" * 64),
        (raw.replace(b"BF16", b"BF32", 1), sha(raw)),
    ):
        with Paged(folder, cfg) as m:
            reject(lambda data=altered, exp=wanted: m.load(io.BytesIO(data), exp))
            reject(m.fingerprint)
    with Paged(folder, cfg) as m:
        m.load(io.BytesIO(raw), sha(raw))
        f = m.handle
        f.seek(m.stride + 8192)
        before = f.read(1)
        f.seek(-1, 1)
        f.write(bytes([before[0] ^ 8]))
        opt = Native(threads=1)
        reject(lambda: m.step(opt, torch.ones(4, 9, dtype=torch.long), 1, None))
        check(not m.ready and opt.trace == {})
        reject(m.fingerprint)
    with Paged(folder, cfg) as m:
        m.load(io.BytesIO(raw), sha(raw))
        m.handle.truncate(m.stride)
        reject(m.fingerprint)


if __name__ == "__main__":
    check(__debug__)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    compare(None)
    with tempfile.TemporaryDirectory() as path:
        work = Path(path)
        compare(work)
        if hasattr(os, "posix_fadvise") and hasattr(os, "fdatasync"):
            compare(work, cold=True)
        damaged(work)
        check(not list(work.iterdir()))
    print(
        "PASS exact paging, recomputation, target counts, moments, RNG order, serialized weights and scratch rejection"
    )
