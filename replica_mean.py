"""Stream verified numeric returns into an experimental model, never the live trainer.

Process one common BF16 parent block at a time. An unauthenticated report is
insufficient. Each input needs an independently supplied archive digest and a
unique assignment. Short replicas are exclusively for the local control study.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import zipfile
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import torch

PUBLIC = Path(__file__).resolve().parent
from fiveio import check, inspect_zip, name, parent_blocks, sha, spec, undo
from gated import FULL
from weights import optimizer_bytes, stream_to_model


@dataclass(frozen=True)
class ReturnFile:
    worker: int
    path: Path
    sha256: str


def open_numeric(stack, claim, parent):
    p = claim.path
    check(p.is_file() and not p.is_symlink())
    f = stack.enter_context(p.open("rb"))
    length = f.seek(0, 2)
    check(22 < length <= parent["weights_bytes"] + (150 << 20))
    f.seek(-22, 2)
    signature, disk, central_disk, n1, n2, size, start, comment = struct.unpack(
        "<4s4H2LH", f.read(22)
    )
    check(signature == b"PK\x05\x06" and disk == central_disk == comment == 0)
    check(
        n1 == n2 == len(parent["parts"]) + 2
        and 0 < size < 65536
        and start + size + 22 == length
    )
    f.seek(0)
    check(
        hashlib.file_digest(f, "sha256").hexdigest() == claim.sha256,
        "Untrusted return digest",
    )
    f.seek(0)
    archive = stack.enter_context(zipfile.ZipFile(f))
    check(
        all(v.flag_bits == 0 and len(v.extra) == 0 for v in archive.infolist()),
        "Noncanonical ZIP format",
    )
    return archive


def header_fields(raw, cfg):
    # Only the locally signed parent supplies the schema. stream_to_model also
    # checks the exact names, offsets, dtypes and dimensions of the returned model.
    n = int.from_bytes(raw[:8], "little")
    check(0 < n <= 2**20 and n % 8 == 0 and n + 8 <= len(raw))
    head = raw[: n + 8]
    desc = json.loads(head[8:])
    check(
        desc.pop("__metadata__") == {"format": "pt"}
        and len(desc) == 12 * cfg["layers"] + 2
    )
    intervals = []
    for key, r in desc.items():
        a, b = r["data_offsets"]
        check(r["dtype"] == "BF16" and a % 2 == 0 and b % 2 == 0 and a < b)
        if key == "model.embed_tokens.weight":
            group = "table"
        elif key == "model.norm.weight":
            group = "norm"
        else:
            check(key.startswith("model.layers."))
            layer = int(key.split(".")[2])
            check(0 <= layer < cfg["layers"])
            group = str(layer)
        intervals.append((a, b, group))
    return head, sorted(intervals)


def parse_bf16(data):
    check(len(data) % 2 == 0)
    return torch.frombuffer(bytearray(data), dtype=torch.bfloat16)


def square_sum(x):
    # Break reductions into small chunks to limit the FP32 partial-sum error.
    return sum(float(torch.dot(part, part)) for part in x.split(65536))


def update_groups(groups, slices, offset, changed):
    end = offset + 2 * len(changed)
    for start, stop, key in slices:
        if start >= end:
            break
        if stop <= offset or key in groups:
            continue
        a = (max(start, offset) - offset) // 2
        b = (min(stop, end) - offset) // 2
        if changed[a:b].any().item():
            groups.add(key)


def streams(source, workers, meta, stats, cfg):
    """All byte differences are undone before any floating-point operation."""
    ids = sorted(workers)
    total = sum(meta[w]["targets"] for w in ids)
    shas = {w: hashlib.sha256() for w in ids}
    h = hashlib.sha256()
    changed = {w: set() for w in [*ids, 0]}
    strength = {w: 0.0 for w in [*ids, 0]}
    base_norm = mean_norm = 0.0
    offset = 0
    head = b""
    intervals = []
    for i, base in enumerate(source):
        if not i:
            head, intervals = header_fields(base, cfg)
        prefix = len(head) if not i else 0
        old = parse_bf16(memoryview(base)[prefix:])
        check(torch.isfinite(old).all().item())
        original = old.float()
        base_norm += square_sum(original)
        accumulator = torch.zeros_like(original)
        for w in ids:
            t = perf_counter()
            raw = workers[w](i, base)
            check(len(raw) == len(base))
            shas[w].update(raw)
            if not i:
                check(raw[:prefix] == head, "Tensor header mismatch")
            values = parse_bf16(memoryview(raw)[prefix:])
            check(torch.isfinite(values).all().item(), "Nonfinite weight")
            stats["restore_s"] += perf_counter() - t
            t = perf_counter()
            update_groups(changed[w], intervals, offset, values.ne(old))
            f = values.float()
            accumulator.add_(f, alpha=meta[w]["targets"])
            f.sub_(original)
            strength[w] += square_sum(f)
            del values, raw, f
            stats["merge_math_s"] += perf_counter() - t
        t = perf_counter()
        accumulator.div_(total)
        bf16 = accumulator.to(torch.bfloat16)
        check(torch.isfinite(bf16).all().item())
        update_groups(changed[0], intervals, offset, bf16.ne(old))
        mean_norm += square_sum(accumulator.sub_(original))
        strength[0] += square_sum(bf16.float().sub_(original))
        offset += bf16.numel() * 2
        body = base[:prefix] + bf16.view(torch.uint8).numpy().tobytes()
        h.update(body)
        stats["merge_math_s"] += perf_counter() - t
        del accumulator, old, original, bf16
        yield body
    for w in ids:
        check(
            shas[w].hexdigest() == meta[w]["weights_sha256"],
            "Restored worker digest mismatch",
        )
    expected = {"table", *(str(i) for i in range(cfg["layers"]))}
    for key, groups in changed.items():
        check(expected.issubset(groups), f"Missing update to model block for {key}")
    check(base_norm > 0 and offset == max(v for _, v, _ in intervals))
    mean_delta = sum(strength[w] * meta[w]["targets"] / total for w in ids)
    check(mean_delta > 0 and 0 <= mean_norm <= mean_delta * 1.0001)
    stats.update(
        weights_sha256=h.hexdigest(),
        parent_l2=math.sqrt(base_norm),
        delta_relative_l2={
            str(w): math.sqrt(strength[w] / base_norm) for w in [0, *ids]
        },
        mean_delta_energy_fraction=mean_norm / mean_delta,
        between_worker_variance=max(0.0, mean_delta - mean_norm),
        blocks_changed_per_return=cfg["layers"],
        table_changed=True,
    )


def moments(states, receipts):
    ids = sorted(states)
    keys = set(states[ids[0]])
    check(all(set(v) == keys for v in states.values()))
    total = sum(receipts[w]["targets"] for w in ids)
    averaged = {}
    for key in sorted(keys):
        value = torch.zeros_like(states[ids[0]][key], dtype=torch.float32)
        for w in ids:
            part = states[w][key]
            check(
                part.dtype == torch.float32
                and part.shape == value.shape
                and torch.isfinite(part).all().item()
                and part.min().item() >= 0
            )
            value.add_(part, alpha=receipts[w]["targets"])
        value.div_(total)
        check(torch.isfinite(value).all().item() and value.min().item() >= 0)
        averaged[key] = value
    return averaged


@torch.no_grad()
def candidate(claims, cache, *, experiment_steps=None, factors="mean"):
    """Accept only a complete set of equally advanced clients in production.

    The candidate is returned in RAM with its trial optimizer state. This
    function cannot promote a checkpoint or modify a worker file.
    """
    started = perf_counter()
    check(__debug__ and factors in ("mean", "parent"))
    check(2 <= len(claims) <= 15)
    check(
        len({c.worker for c in claims})
        == len({c.sha256 for c in claims})
        == len(claims)
    )
    check(experiment_steps is None or experiment_steps == 12)
    receipts = {}
    states = {}
    workers = {}
    parent = None
    stats = {
        "restore_s": 0.0,
        "merge_math_s": 0.0,
        "optimizer_mode": factors,
        "experimental": experiment_steps is not None,
        "promoted": False,
    }
    with ExitStack() as stack:
        for claim in sorted(claims, key=lambda c: c.worker):
            w = claim.worker
            _, p, a = spec(w)
            if parent is None:
                parent = p
            check(parent == p)
            archive = open_numeric(stack, claim, parent)
            r, raw = inspect_zip(
                archive, w, a, parent, require_full=experiment_steps is None
            )
            check(r["steps"] == (experiment_steps or a["steps"]))
            check(r["mode"] in ("chunked", "standard"))
            check(
                (experiment_steps is not None) == bool(r.get("local_simulation", False))
            )
            check(r["targets"] == 1024 * r["steps"] and r["loss_sum"] > 0)
            receipts[w] = r
            states[w] = optimizer_bytes(raw)
            workers[w] = lambda i, block, z=archive: undo(block, z.read(name(i)))
        check(len({r["weights_sha256"] for r in receipts.values()}) == len(claims))
        check(len({r["shard"] for r in receipts.values()}) == len(claims))
        check(len({r["steps"] for r in receipts.values()}) == 1)
        stats["verify_files_s"] = perf_counter() - started
        t = perf_counter()
        if factors == "parent":
            raw = (PUBLIC / "optimizer.safetensors").read_bytes()
            check(sha(raw) == parent["files"]["optimizer.safetensors"]["sha256"])
            state = optimizer_bytes(raw)
        else:
            state = moments(states, receipts)
        stats["optimizer_s"] = perf_counter() - t
        del states
        t = perf_counter()
        net = stream_to_model(
            streams(parent_blocks(parent, cache), workers, receipts, stats, FULL)
        )
        assembled = perf_counter() - t
        stats["assemble_s"] = assembled
        stats["read_parent_and_load_s"] = (
            assembled - stats["restore_s"] - stats["merge_math_s"]
        )
    stats.update(
        duration_s=perf_counter() - started,
        workers=sorted(receipts),
        parent=parent["model_sha256"],
        assigned_local_steps=next(iter(receipts.values()))["steps"],
        input_targets=sum(r["targets"] for r in receipts.values()),
        archive_bytes={str(v.worker): v.path.stat().st_size for v in claims},
        hashes={str(v.worker): v.sha256 for v in claims},
    )
    return net, state, stats
