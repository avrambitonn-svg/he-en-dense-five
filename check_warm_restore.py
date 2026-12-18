"""Isolated warm-restart experiment. No network or modifications to any live job.

The miniature 28-layer test goes through the real ZIP, checkpoint, update,
gradient and validation code paths. The optional full-size measurement only
reads, decompresses and hashes the base cache. It never allocates the model.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import tempfile
import time
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import zstandard as zs
from filelock import FileLock

import fetch
import fiveio
from fiveio import check, parent_blocks, sha


def available(worker, cache):
    """Only chooses a path. This does not assert that contents are trustworthy."""
    _, base, _ = fetch.spec(worker)
    check(cache.is_dir() and not cache.is_symlink())
    for i, item in enumerate(base["parts"]):
        check(item["name"] == f"parent-{i:03}.zst")
        path = cache / item["name"]
        check(not path.is_symlink())
        if not path.exists():
            return False
        check(path.is_file() and path.stat().st_size == item["bytes"])
    return True


def prepare(worker, cache, single):
    if single and available(worker, cache):
        return
    with redirect_stdout(io.StringIO()):
        fetch.fetch(worker, cache)


def blocked(*args, **kw):
    raise AssertionError("Network is disabled for the experiment")


def model_test(folder):
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load

    import live
    import live_store as store
    import train
    import weights
    from check_live import origin
    from gated import FULL, FullDense
    from live_ledger import Ledger

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(743521)
    cfg = {**FULL, "d": 24, "inner": 48, "heads": 3, "kv": 1, "vocab": 384}
    net = FullDense(cfg).to(torch.bfloat16)
    net.eval()
    initial = b"".join(weights.pieces(net))
    batch = torch.randint(3, cfg["vocab"], (8, 129))
    future = torch.randint(3, cfg["vocab"], (8, 129))
    held = {k: torch.randint(3, cfg["vocab"], (32, 129)) for k in ("en", "he")}
    base = {"model_sha256": sha(initial), "weights_bytes": len(initial), "parts": []}
    log = Ledger({**origin(), "weights": sha(initial)})
    width = 65536
    comp = zs.ZstdCompressor(level=1, write_checksum=True)
    cache = folder / "cache"
    cache.mkdir()
    for i, k in enumerate(range(0, len(initial), width)):
        raw = initial[k : k + width]
        name = f"parent-{i:03}.zst"
        data = comp.compress(fiveio.split(raw))
        (cache / name).write_bytes(data)
        base["parts"].append(
            {
                "name": name,
                "bytes": len(data),
                "sha256": sha(data),
                "raw_bytes": len(raw),
                "raw_sha256": sha(raw),
            }
        )
    check(len(base["parts"]) > 2)
    archive = folder / "checkpoint.zip"

    def spec(worker):
        check(worker in (1, 3))
        return {}, base, {"targets": 1024**2}

    def run(single):
        with FileLock(str(cache) + ".lock", timeout=0):
            prepare(3, cache, single)
            # Restore exhausts the mandatory verified generator before it
            # returns any model. No caller uses a partially decoded network.
            model, state, prior = store.restore(archive, cache, log)
        check(prior.state() == log.state())
        opt = live.optimizer(state)
        grads = {}
        orig = opt.put

        def observe(name, w, g):
            check(name not in grads)
            grads[name] = sha(
                g.detach().contiguous().view(torch.uint8).numpy().tobytes()
            )
            orig(name, w, g)

        opt.put = observe
        with (
            patch.object(live, "dataset", return_value=future),
            redirect_stdout(io.StringIO()),
        ):
            first = live.run_segment(
                model, opt, prior, [3], 1, live.KERNELS[1], folder, 0
            )
        check(len(grads) == len(opt.trace) == 198)
        results = {}
        with torch.inference_mode():
            for lang, x in held.items():
                labels = x[:, 1:].reshape(-1)
                check(labels.numel() == 4096)
                z = model(x[:, :-1]).reshape(-1, cfg["vocab"]).float()
                results[lang] = F.cross_entropy(z, labels).item()
        return first, grads, opt.trace, results

    def reject(fn):
        try:
            fn()
        except (ValueError, RuntimeError, zipfile.BadZipFile, EOFError):
            return
        raise AssertionError("Bad input accepted")

    with (
        patch.object(fetch, "spec", spec),
        patch.object(store, "spec", spec),
        patch.object(train, "MODEL_SIZE", net.count()),
        patch.object(store, "optimizer_bytes", load),
        patch.object(
            store, "stream_to_model", lambda x: weights.stream_to_model(x, cfg)
        ),
        patch.object(weights, "PART", width),
        patch.object(live, "dataset", return_value=batch),
        patch.object(fetch, "urlopen", blocked),
    ):
        opt = live.optimizer({})
        with redirect_stdout(io.StringIO()):
            event = live.run_segment(net, opt, log, [1], 1, live.KERNELS[1], folder, 0)
        log.advance(event)
        store.snapshot(archive, cache, net, opt.state, log)
        first = run(False)
        second = run(True)
        check(first == second)
        rejected = 0
        for mode in (False, True):
            for key in ("sha256", "raw_sha256", "bytes"):
                part = base["parts"][-1]
                with patch.dict(
                    part, {key: part[key] + 1 if key == "bytes" else "1" * 64}
                ):
                    reject(lambda selected=mode: run(selected))
                    rejected += 1
            # A base hash mismatch is only visible after the final yield.
            with patch.dict(base, {"model_sha256": "2" * 64}):
                reject(lambda selected=mode: run(selected))
                rejected += 1
            tail = cache / base["parts"][-1]["name"]
            data = tail.read_bytes()
            try:
                tail.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
                reject(lambda selected=mode: run(selected))
                rejected += 1
            finally:
                tail.write_bytes(data)
            with patch.dict(log.origin, {"source": "4" * 64}):
                reject(lambda selected=mode: run(selected))
                rejected += 1
        # Missing content must route through ordinary verified fetch, and
        # symlink substitution must not be accepted as a cached shard.
        tail.rename(cache / "hold")
        check(not available(3, cache))
        with patch.object(fetch, "fetch") as fallback:
            prepare(3, cache, True)
            fallback.assert_called_once_with(3, cache)
        tail.symlink_to(cache / "hold")
        reject(lambda: available(3, cache))
        tail.unlink()
        (cache / "hold").rename(tail)
        check(run(True) == first)
    print(
        "Passed offline ZIP restore, 198 gradients and updates, optimizer, two synthetic NLLs,",
        rejected,
        "corruptions, missing part and symlink checks.",
    )


def component(cache, order):
    """Time the base verification component, including a full iterator drain."""
    p = cache.absolute()
    _, base, _ = fetch.spec(1)
    n = sum(q["bytes"] for q in base["parts"])
    with (
        FileLock(str(p) + ".fetch.lock", timeout=0),
        patch.object(fetch, "urlopen", blocked),
    ):
        check(available(1, p), "Complete base cache needed")
        for mark in order:
            check(mark in ("A", "B"))
            start = time.perf_counter()
            cpu = time.process_time()
            prepare(1, p, mark == "B")
            count = sum(map(len, parent_blocks(base, p)))
            wall = time.perf_counter() - start
            check(count == base["weights_bytes"])
            print(
                json.dumps(
                    {
                        "mode": mark,
                        "wall_s": wall,
                        "cpu_s": time.process_time() - cpu,
                        "compressed_logical_bytes": n * (3 if mark == "A" else 1),
                        "decompressed_logical_bytes": count * (2 if mark == "A" else 1),
                        "parts": len(base["parts"]),
                        "base": base["model_sha256"],
                        "credit": 0,
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    check(__debug__)
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path)
    p.add_argument("--order", choices=("ABBA", "BAAB"), default="ABBA")
    opts = p.parse_args()
    if opts.cache:
        component(opts.cache, opts.order)
    else:
        with tempfile.TemporaryDirectory() as path:
            model_test(Path(path))
