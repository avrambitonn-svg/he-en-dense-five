"""Diagnose the first actual rotary call in a fresh local process.

Optional --cache uses already downloaded public step-866 weights. No remote
fetch, alteration of tables, training, checkpoint write or ledger access.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

# Independently observed on AMD EPYC 9V45 and in steady-state Xeon probes.
# Raw, contiguous PyTorch tensor bytes, native little-endian CPU.
EXPECTED = {
    128: {
        "cos": (
            "9d2c70f9793d23373c67b2eae9f3e430844edffd804e3b07c6c8a120f81dfd73",
            "f2311c20b71ca4f2ff5099ae6c382c8afed375608e2bafebaa77f561303314d8",
        ),
        "sin": (
            "491e1a1b154c754ccc2a5d519adcd0a105496da45e1a75d0aa4006a03d3b5a2a",
            "bc4197dda17f2a96ca7cdfec7c5bf32d30ef8d6da72312e3dfe6de2694299c32",
        ),
    },
    48: {
        "cos": (
            "edd7003d55d5da72ec65b8a516bd9fc0cb5f55ccd5a7b7431c1e5b59f78d1b7e",
            "ea4e019b18b366689430490aeb864d73e3a9e0eda8addb23d36c270354590172",
        ),
        "sin": (
            "1d8d8d184498b799d0cbc2713ea2d6b960fdcd921202fa66b7bac997a6cbc2ab",
            "1ebd7e75350732e354556e863632d6ebd39d74b3eee826a916174ae8e0ef5adb",
        ),
    },
}


def digest(x):
    import torch

    return hashlib.sha256(
        x.contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def examine(tables, length):
    import torch

    result = []
    if len(tables) != 3 or any(len(t) != 2 for t in tables):
        raise ValueError("Expected three sin/cos pairs")
    for key, values in zip(("cos", "sin"), zip(*tables, strict=True), strict=True):
        if any(x.dtype != torch.float32 or x.shape != (length, 64) for x in values):
            raise ValueError("Unexpected rotary tensor format")
        for dtype, ref in zip(
            (torch.float32, torch.bfloat16), EXPECTED[length][key], strict=True
        ):
            v = [x.to(dtype) for x in values]
            hashes = [digest(x) for x in v]
            diff = [int((a != b).sum()) for a, b in ((v[0], v[1]), (v[1], v[2]))]
            result.append(
                {
                    "function": key,
                    "dtype": str(dtype),
                    "hashes": hashes,
                    "first_match": hashes[0] == ref,
                    "all_match": hashes == [ref] * 3,
                    "changed_1_2_2_3": diff,
                }
            )
    return result


def checked_parent(root):
    """Validate only the two manifests needed for restoring weights offline."""
    from fiveio import PARENT_STEP, ROUND_ID, check, sha

    def verified(name, expected):
        path = root / name
        check(
            path.is_file()
            and not path.is_symlink()
            and 0 < path.stat().st_size <= 1 << 20
        )
        raw = path.read_bytes()
        check(sha(raw) == expected, f"Unexpected {name}")
        return json.loads(raw)

    manifest = verified("round.json", ROUND_ID)
    parent = verified("parent.json", manifest["parent_sha256"])
    check(
        parent["format"] == "dense-bf16-split-v1"
        and parent["model_sha256"] == manifest["model_sha256"]
        and parent["step"] == manifest["step"] == PARENT_STEP
    )
    return parent


def run(length, threads, cache, *, prime=False):
    import torch

    from gated import rotary

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    parent = None
    if cache is not None:
        from fiveio import ROOT, parent_blocks
        from weights import stream_to_model

        parent = checked_parent(ROOT)
        model = stream_to_model(parent_blocks(parent, cache))
        if model.count() != 1543714304:
            raise ValueError("Unexpected parent architecture")
    if prime:
        rotary(torch.arange(1), 128, 1_000_000)
    pos = torch.arange(length)
    # Capture all three results before any digest, cast or comparison.
    tables = [rotary(pos, 128, 1_000_000) for _ in range(3)]
    info = examine(tables, length)
    data = {
        "threads": threads,
        "length": length,
        "one_position_warmup": prime,
        "torch": str(torch.__version__),
        "loaded_parent": parent["step"] if parent else None,
        "measurements": info,
        "targets": 0,
        "ok": all(q["all_match"] for q in info),
    }
    print(json.dumps(data, allow_nan=False, indent=2))
    return data["ok"]


def main():
    if not __debug__:
        raise RuntimeError("Enable checks")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("length", type=int, choices=sorted(EXPECTED))
    p.add_argument("--threads", type=int, choices=(1, 2, 3, 4), default=4)
    p.add_argument(
        "--prime",
        action="store_true",
        help="Run a one-position probe before the three full tables in this process only",
    )
    p.add_argument(
        "--cache", type=Path, help="Read locally cached public step-866 fragments first"
    )
    a = p.parse_args()
    os.environ.update(
        OMP_NUM_THREADS=str(a.threads),
        MKL_NUM_THREADS=str(a.threads),
        OMP_MAX_ACTIVE_LEVELS="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_WAIT_POLICY="PASSIVE",
    )
    if not run(a.length, a.threads, a.cache, prime=a.prime):
        raise SystemExit(
            "Rotary mismatch. Preserve the evidence and pause the comparison."
        )


if __name__ == "__main__":
    main()
