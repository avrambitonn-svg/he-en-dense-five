"""Offline BF16 parity probe. The live trainer does not import this file.

Run after training on an idle x86 Linux CPU with the project dependencies.
Only generated numeric matrices go through the optimizer implementation.
No corpus, weights, Git access, downloads, network or retained updates.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from time import perf_counter

import native_lane


def equal(a, b):
    import torch

    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.isfinite(b).all() and torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    )


def parity(reverse=False):
    import torch

    from dense_fast import Native

    scanned = native_lane.diagnostic()
    a, b = (scanned["cases"][k] for k in ("control", "last_only"))
    assert all(
        a["optimizer_loops"][k] == b["optimizer_loops"][k] for k in ("moments", "rms")
    )
    print(json.dumps(scanned), flush=True)
    run_b = native_lane.build()
    rng = torch.Generator().manual_seed(94373)
    records = []
    for threads in [1, 4]:
        for m, n in [
            (1, 1),
            (3, 7),
            (10, 33),
            (131, 4097),
            (2048, 1536),
            (1536, 1536),
            (1536, 8960),
            (17920, 1536),
        ]:
            old = Native(threads=threads)
            new = Native(threads=threads)
            new.native = run_b
            x = torch.randn((m, n), generator=rng).mul_(0.01).bfloat16()
            y = x.clone()
            log = []
            for it in range(6):
                if it == 2:
                    grad = torch.zeros_like(x)
                elif it == 4:
                    grad = torch.randn((n, m), generator=rng).bfloat16().T
                else:
                    grad = (
                        torch.randn((m, n), generator=rng)
                        .mul_(10 ** (it - 3))
                        .bfloat16()
                    )
                order = [(old, x, "reference"), (new, y, "vector")]
                times = {}
                for op, w, k in order if it % 2 == int(reverse) else order[::-1]:
                    op.start(it + 1891, 6e-5)
                    t = perf_counter()
                    op.put("matrix", w, grad)
                    times[k] = perf_counter() - t
                assert old.trace == new.trace and old.state.keys() == new.state.keys()
                equal(x, y)
                for k, v in old.state.items():
                    equal(v, new.state[k])
                equal(old.rng.get_state(), new.rng.get_state())
                log.append(
                    dict(
                        **times,
                        changes=old.trace["matrix"]["changed"],
                        rms=old.trace["matrix"]["rms"],
                    )
                )
                del grad
            records.append({"threads": threads, "size": [m, n], "passes": log})
            print("IDENTICAL", threads, m, n, len(log), flush=True)
            del old, new, x, y
    stable = [
        p
        for s in records
        if s["threads"] == 4 and s["size"][0] * s["size"][1] >= 1_000_000
        for i, p in enumerate(s["passes"])
        if i not in (0, 2, 4)
    ]
    n = sum(len(r["passes"]) for r in records)
    ratio = statistics.median(q["reference"] / q["vector"] for q in stable)
    assert n == 96
    print(
        json.dumps(
            {
                "verified_pairs": n,
                "large_first": "reference" if reverse else "vector",
                "large_median_ratio": ratio,
                "large_pairs": len(stable),
                "credited_targets": 0,
                "whole_model_speed": None,
            }
        )
    )
    return stable, [(v["changes"], v["rms"]) for r in records for v in r["passes"]]


def run(both):
    import torch

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    a, x = parity()
    if both:
        # Recreate the same matrices and gradients with only the order swapped.
        b, y = parity(True)
        assert x == y and len(a) == len(b) == 12
        left = sum(q["reference"] for q in a + b)
        right = sum(q["vector"] for q in a + b)
        print(
            json.dumps(
                {
                    "verified_pairs": len(x) + len(y),
                    "large_pairs": len(a + b),
                    "large_reference_s": left,
                    "large_vector_s": right,
                    "large_pooled_ratio": left / right,
                    "credited_targets": 0,
                    "whole_model_speed": None,
                }
            )
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep integrity checks enabled")
    os.environ.update(
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        OMP_MAX_ACTIVE_LEVELS="1",
        OMP_WAIT_POLICY="PASSIVE",
        OPENBLAS_NUM_THREADS="1",
    )
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--both-orders",
        action="store_true",
        help="Repeat the same inputs in reverse order to reduce timing bias",
    )
    run(p.parse_args().both_orders)
