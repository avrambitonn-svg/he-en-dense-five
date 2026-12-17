"""Strict byte-level transport for public numeric tensors and training receipts."""

from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np
import zstandard as zs

from allocation import plan, WORKERS, PER_WORKER

ROOT = Path(__file__).resolve().parent
BASE = "https://github.com/avrambitonn-svg/he-en-dense-five"
ROUND_ID = "033cd19b5695684729eb36488a42578cb58f5999051a1e9e747ab42a000cdf77"
TEAM_ID = "f2ccd7566da64fd8e41efff6320e0713bb4a944cb5d7584c0a786bab7ee43273"
PART = 32 << 20
MODEL_SIZE = 1543714304
PARENT_STEP = 866
CACHE = ROOT / "cache"


def check(test, msg="Integrity check failed"):
    if not test:
        raise ValueError(msg)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def canonical(value):
    return (
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()


def read(p):
    return json.loads(Path(p).read_bytes())


def atomic(p, body):
    with tempfile.NamedTemporaryFile(dir=p.parent, delete=False) as f:
        f.write(body)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, p)


def verify(path, rule):
    check(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size == rule["bytes"]
        and digest(path) == rule["sha256"],
        f"Invalid file {path.name}",
    )


def round_id(worker):
    check(type(worker) is int and worker in WORKERS)
    return ROUND_ID if worker <= 5 else TEAM_ID


def spec(worker):
    if not __debug__:
        raise RuntimeError("Run without -O")
    check(type(worker) is int and worker in WORKERS)
    path = ROOT / ("round.json" if worker <= 5 else "round-team.json")
    check(digest(path) == round_id(worker))
    book = read(path)
    if worker > 5:
        check(book["first_five_round_sha256"] == ROUND_ID)
    check(digest(ROOT / "parent.json") == book["parent_sha256"])
    parent = read(ROOT / "parent.json")
    check(
        parent["format"] == "dense-bf16-split-v1"
        and parent["model_sha256"] == book["model_sha256"]
        and parent["step"] == book["step"] == PARENT_STEP
    )
    for k, item in parent["files"].items():
        check(k in ("optimizer.safetensors", "training.json"))
        verify(ROOT / k, item)
    assignment = book["workers"][str(worker)]
    check(
        assignment["worker"] == worker
        and assignment["name"] == f"w{worker}.safetensors"
    )
    allowance = plan(0)
    check(
        assignment["targets"] == allowance["targets"]
        and assignment["steps"] == allowance["steps"]
    )
    verify(ROOT / "shards" / assignment["name"], assignment)
    check(
        digest(ROOT / "shards" / f"w{worker}.sources.json")
        == assignment["credits_sha256"]
    )
    check(digest(ROOT / "tokenizer.json") == book["tokenizer_sha256"])
    return book, parent, assignment


def split(raw):
    return np.frombuffer(raw, dtype="u1").reshape(-1, 2).T.copy()


def interleaved(data):
    # Use two independent byte copies instead of a transposed strided copy.
    src = np.frombuffer(data, dtype="u1").reshape(2, -1)
    result = np.empty((src.shape[1], 2), dtype="u1")
    result[:, 0] = src[0]
    result[:, 1] = src[1]
    return result


def join(data):
    return interleaved(data).tobytes()


def unpack_array(data, n):
    check(n > 0 and n <= PART and n % 2 == 0)
    check(zs.frame_content_size(data) == n)
    return interleaved(
        zs.ZstdDecompressor().decompress(
            data, max_output_size=n, allow_extra_data=False
        )
    )


def unpack(data, n):
    return unpack_array(data, n).tobytes()


def delta(old, new, comp):
    check(len(old) == len(new))
    d = np.subtract(
        np.frombuffer(new, dtype="<u2"), np.frombuffer(old, dtype="<u2"), dtype="<u2"
    )
    d += np.uint16(128)
    return comp.compress(split(d))


def undo(old, encoded):
    d = unpack_array(encoded, len(old)).view("<u2").ravel()
    d -= np.uint16(128)
    d += np.frombuffer(old, dtype="<u2")
    return d.tobytes()


def parent_blocks(parent, cache=CACHE):
    h = hashlib.sha256()
    n = 0
    for index, item in enumerate(parent["parts"]):
        check(f"parent-{index:03}.zst" == item["name"])
        p = cache / item["name"]
        check(
            p.is_file() and not p.is_symlink() and p.stat().st_size == item["bytes"],
            f"Missing or invalid {p.name}, run fetch.py",
        )
        b = p.read_bytes()
        check(sha(b) == item["sha256"])
        raw = unpack(b, item["raw_bytes"])
        check(sha(raw) == item["raw_sha256"])
        h.update(raw)
        n += len(raw)
        yield raw
    check(n == parent["weights_bytes"] and h.hexdigest() == parent["model_sha256"])


def restored(parent, archive, receipt, cache=CACHE):
    h = hashlib.sha256()
    for i, old in enumerate(parent_blocks(parent, cache)):
        b = undo(old, archive.read(name(i)))
        h.update(b)
        yield b
    check(h.hexdigest() == receipt["weights_sha256"])


def name(index):
    return f"update-{index:03}.zst"


def sanity(receipt, worker, assignment, parent, require_full=False):
    check(
        receipt["schema"] == 1
        and receipt["round"] == round_id(worker)
        and receipt["worker"] == worker
    )
    check(
        receipt["parent"] == parent["model_sha256"]
        and receipt["shard"] == assignment["sha256"]
    )
    check(receipt["layers"] == 28 and receipt["params"] == MODEL_SIZE)
    n = receipt["steps"]
    check(type(n) is int and 0 < n <= assignment["steps"])
    check(receipt["targets"] == 1024 * n <= PER_WORKER)
    check(
        receipt["steps_with_all_layers_updated"] == n and receipt["least_changes"] > 0
    )
    check(receipt["targets_per_language"] * 2 == receipt["targets"])
    check(receipt["weights_sha256"] != parent["model_sha256"])
    check((not require_full) or n == assignment["steps"], "Incomplete assignment")
    check(receipt["remaining_assignment"] == PER_WORKER - receipt["targets"])
    check(
        all(
            0 <= receipt[k] < 1e12
            for k in ("loss_sum", "cpu_s", "step_wall_s", "wall_s", "peak_kib")
        )
    )
    return receipt


def inspect_zip(z, worker, assignment, parent, require_full=False):
    expected = [name(i) for i in range(len(parent["parts"]))] + [
        "optimizer.safetensors",
        "receipt.json",
    ]
    check(sorted(z.namelist()) == sorted(expected), "Unexpected ZIP members")
    for item in z.infolist():
        cap = 65536 if item.filename == "receipt.json" else PART + 1024 * 1024
        check(
            item.compress_type == zipfile.ZIP_STORED
            and 0 < item.file_size <= cap
            and item.compress_size == item.file_size
        )
    r = sanity(
        json.loads(z.read("receipt.json")), worker, assignment, parent, require_full
    )
    raw = z.read("optimizer.safetensors")
    check(sha(raw) == r["optimizer_sha256"] and len(raw) < 16 << 20)
    return r, raw


def check_claim(path, worker, sha256, require_full=True):
    _, parent, assignment = spec(worker)
    check(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size <= parent["weights_bytes"] + (150 << 20)
    )
    check(digest(path) == sha256, "Wrong receipt file digest")
    with zipfile.ZipFile(path) as z:
        r, _ = inspect_zip(z, worker, assignment, parent, require_full)
    return r


def timing_for(work, receipt, archive_sha):
    """Recover time through the last save, or the pre-save time on older runs."""
    elapsed = receipt["wall_s"]
    p = work / "timing.json"
    if not p.exists():
        return elapsed
    t = read(p)
    if t.get("archive_sha256") != archive_sha:
        return elapsed
    final = t["wall_through_save_s"]
    check(type(final) in (float, int) and elapsed <= final < 1e12)
    return final
