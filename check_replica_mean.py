"""Finite synthetic checks for the independent, streaming candidate builder."""

from __future__ import annotations

import copy
import json
import tempfile
import zipfile
from contextlib import ExitStack
from pathlib import Path

import torch
import zstandard as zs

from fiveio import check, delta, digest, sha, undo
from gated import FULL, from_seed
from replica_mean import ReturnFile, candidate, moments, open_numeric, streams
from weights import pieces, stream_to_model


def expect_fail(fn):
    try:
        fn()
    except (ValueError, AssertionError, KeyError, zs.ZstdError):
        return
    raise AssertionError("An invalid input was accepted")


def main():
    torch.set_num_threads(1)
    cfg = {
        **FULL,
        "d": 48,
        "layers": 3,
        "vocab": 320,
        "heads": 4,
        "kv": 1,
        "inner": 144,
    }

    def raw(net):
        return b"".join(pieces(net))

    def chunks(b):
        return [b[i : i + 16000] for i in range(0, len(b), 16000)]

    parent = from_seed(cfg, 405, torch.bfloat16)
    base = chunks(raw(parent))
    peers = {w: from_seed(cfg, 910 + w, torch.bfloat16) for w in (1, 2, 3, 4, 5)}
    total = sum(peers)
    meta = {
        w: {"targets": w * 1024, "weights_sha256": sha(raw(v))}
        for w, v in peers.items()
    }
    comp = zs.ZstdCompressor(level=2, write_checksum=True)
    deltas = {
        w: [
            delta(old, new, comp) for old, new in zip(base, chunks(raw(v)), strict=True)
        ]
        for w, v in peers.items()
    }
    readers = {w: lambda i, o, key=w: undo(o, deltas[key][i]) for w in reversed(peers)}

    def build(workers=readers, metadata=meta):
        stats = {"restore_s": 0.0, "merge_math_s": 0.0}
        net = stream_to_model(streams(base, workers, metadata, stats, cfg), cfg)
        check(stats["weights_sha256"] == sha(raw(net)))
        return net, stats

    net, stats = build()
    for name, w in net.state_dict().items():
        ref = (
            sum(k * other.state_dict()[name].float() for k, other in peers.items())
            / total
        )
        assert torch.equal(w, ref.bfloat16()), name
    bad = copy.deepcopy(meta)
    bad[3]["weights_sha256"] = "0" * 64
    expect_fail(lambda: build(metadata=bad))

    def header(i, b):
        a = readers[2](i, b)
        return b"X" + a[1:] if not i else a

    expect_fail(lambda: build(workers={**readers, 2: header}))
    frozen = {**readers, 1: lambda i, b: b}
    expect_fail(
        lambda: build(
            frozen, {**meta, 1: {"targets": 1024, "weights_sha256": sha(raw(parent))}}
        )
    )
    states = {k: {"x": torch.tensor([float(k)])} for k in peers}
    assert (
        moments(states, meta)["x"].item()
        == torch.tensor([sum(x * x for x in peers) / total]).item()
    )
    states[2]["x"][0] = float("inf")
    expect_fail(lambda: moments(states, meta))
    duplicate = ReturnFile(1, Path("unused.zip"), "3" * 64)
    expect_fail(lambda: candidate([duplicate, duplicate], None))
    with tempfile.TemporaryDirectory() as ds, ExitStack() as stack:
        p = Path(ds) / "fixture.zip"
        with zipfile.ZipFile(p, "x") as z:
            z.writestr("a", b"one")
            z.writestr("b", b"two")
        d = {"weights_bytes": p.stat().st_size, "parts": []}
        good = ReturnFile(1, p, digest(p))
        assert open_numeric(stack, good, d).read("b") == b"two"
        expect_fail(lambda: open_numeric(stack, ReturnFile(1, p, "b" * 64), d))
        expect_fail(lambda: open_numeric(stack, good, {**d, "parts": [1]}))
    print(
        json.dumps(
            {
                "success": True,
                "synthetic": True,
                "workers": len(peers),
                "weight_tensors": len(net.state_dict()),
                "rejected_cases": 7,
                "energy_fraction": stats["mean_delta_energy_fraction"],
                "live_change": False,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
