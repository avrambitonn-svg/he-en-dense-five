"""Offline data and transport checks. No model quality evaluations."""

from __future__ import annotations
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
import zstandard as zs
from allocation import schedule, WORKERS, PER_WORKER
from fiveio import ROOT, read, check, sha, delta, undo, split, unpack
from gated import FULL, from_seed
from weights import pieces, split_stream, stream_to_model, optimizer_bytes
from train import configure, data


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert schedule() == read(ROOT / "allocation.json")
    assert (
        sum(v["budget"] for v in read(ROOT / "workers.json")["workers"].values())
        == len(WORKERS) * PER_WORKER
    )
    found = set()
    roster = read(ROOT / "workers.json")["workers"]
    for alias, role in roster.items():
        worker, _, parent, assignment, info = configure(
            SimpleNamespace(
                name=alias, threads=4, steps=1024, seconds=0, checkpoint_every=128
            )
        )
        check(worker == role["id"] and worker in WORKERS)
        dataset = data(assignment)
        for row in dataset.reshape(-1, 129).numpy():
            digest = sha(row[1:].astype("<u4").tobytes())
            check(digest not in found)
            found.add(digest)
        source = read(ROOT / "shards" / f"w{worker}.sources.json")
        check(len(source["sources_by_pair"]) == 4096)
        check(
            all(
                a in source["items"] and b in source["items"]
                for a, b in source["sources_by_pair"]
            )
        )
    check(len(found) == len(WORKERS) * 8192)
    optimizer_bytes((ROOT / "optimizer.safetensors").read_bytes())
    cfg = {
        **FULL,
        "d": 48,
        "heads": 4,
        "kv": 1,
        "inner": 144,
        "layers": 2,
        "vocab": 320,
    }
    fake = from_seed(cfg, 93628, torch.bfloat16)
    out = stream_to_model(split_stream(pieces(fake)), cfg)
    check(
        all(torch.equal(w, out.state_dict()[k]) for k, w in fake.state_dict().items())
    )
    c = zs.ZstdCompressor(level=2, write_checksum=True)
    a, b = os.urandom(65536), os.urandom(65536)
    check(unpack(c.compress(split(a)), len(a)) == a)
    check(undo(a, delta(a, b, c)) == b)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "bytes"
        p.write_bytes(delta(a, b, c))
        try:
            undo(a, p.read_bytes()[:-1])
        except (ValueError, zs.ZstdError):
            pass
        else:
            raise AssertionError("Truncated input accepted")
    print(
        "15 distinct shards, 122880 disjoint target windows of length 128, matching assignments and exact transport."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    main()
