"""Restore BF16 tensors without loading a second copy or executing archive code."""

from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import tempfile
import os
import zipfile
import sys

import torch
from safetensors.torch import load as load_safe, save as save_safe
import zstandard as zs

from gated import FULL, FullDense
from dense_layout import tensors
from fiveio import (
    ROOT,
    PART,
    MODEL_SIZE,
    atomic,
    canonical,
    check,
    digest,
    read,
    name,
    inspect_zip,
    restored,
    parent_blocks,
    delta,
    sha,
    sanity,
)


def schema(net):
    fields = {}
    offset = 0
    for k, w in tensors(net.state_dict(), net.cfg).items():
        check(w.is_contiguous() and w.dtype == torch.bfloat16)
        end = offset + w.numel() * 2
        fields[k] = dict(dtype="BF16", shape=list(w.shape), data_offsets=[offset, end])
        offset = end
    check(offset == 2 * net.count())
    return fields


def stream_to_model(source, cfg=FULL):
    check(sys.byteorder == "little")
    with torch.device("meta"):
        net = FullDense(cfg).to(torch.bfloat16)
    net.to_empty(device="cpu")
    expected = schema(net)
    parts = tensors(net.state_dict(), cfg)
    it = iter(source)
    first = next(it)
    header_n = int.from_bytes(first[:8], "little")
    check(0 < header_n <= 2**20 and header_n % 8 == 0 and len(first) >= 8 + header_n)
    fields = json.loads(first[8 : 8 + header_n])
    check(fields.pop("__metadata__") == {"format": "pt"} and fields == expected)
    tail = memoryview(first)[8 + header_n :]
    for key in expected:
        target = memoryview(parts[key].view(torch.uint8).numpy()).cast("B")
        while target:
            if not tail:
                tail = memoryview(next(it))
            n = min(len(target), len(tail))
            target[:n] = tail[:n]
            tail = tail[n:]
            target = target[n:]
        for part in parts[key].reshape(-1).split(2**20):
            check(torch.isfinite(part).all().item(), f"Nonfinite parameter in {key}")
    check(not tail and next(it, None) is None)
    if cfg == FULL:
        check(net.count() == MODEL_SIZE)
    return net.eval()


def pieces(net):
    fields = {"__metadata__": {"format": "pt"}, **schema(net)}
    data = json.dumps(fields, separators=(",", ":")).encode()
    data += b" " * (-len(data) % 8)
    yield len(data).to_bytes(8, "little") + data
    for w in tensors(net.state_dict(), net.cfg).values():
        yield memoryview(w.view(torch.uint8).numpy()).cast("B")


def split_stream(parts):
    buf = bytearray()
    for raw in parts:
        part = memoryview(raw)
        while part:
            n = min(PART - len(buf), len(part))
            buf.extend(part[:n])
            part = part[n:]
            if len(buf) == PART:
                yield bytes(buf)
                buf.clear()
    if buf:
        yield bytes(buf)


def optimizer_bytes(raw):
    state = load_safe(raw)
    ref = load_safe((ROOT / "optimizer.safetensors").read_bytes())
    check(set(state) == set(ref))
    for key, t in state.items():
        check(t.dtype == ref[key].dtype == torch.float32 and t.shape == ref[key].shape)
        check(
            torch.isfinite(t).all().item() and t.min().item() >= 0,
            "Invalid second moment",
        )
    return state


def journal(out):
    pending = out / "pending.json"
    current = out / "latest.zip"
    tmp = out / "candidate.zip"
    if pending.exists():
        value = read(pending)
        if tmp.exists():
            check(digest(tmp) == value["sha256"], "Unexpected checkpoint")
            os.replace(tmp, current)
        check(digest(current) == value["sha256"])
        os.replace(pending, out / "latest.json")
    if tmp.exists():
        raise RuntimeError("Unfinished candidate, move it aside before resuming")


def restore(out, worker, parent, assignment, cache):
    journal(out)
    current = out / "latest.zip"
    receipt = out / "latest.json"
    if not current.exists():
        check(not receipt.exists())
        raw = (ROOT / "optimizer.safetensors").read_bytes()
        return stream_to_model(parent_blocks(parent, cache)), optimizer_bytes(raw), None
    info = read(receipt)
    check(digest(current) == info["sha256"])
    with zipfile.ZipFile(current) as z:
        r, state = inspect_zip(z, worker, assignment, parent)
        check(r == info["receipt"])
        model = stream_to_model(restored(parent, z, r, cache))
    return model, optimizer_bytes(state), r


def save_archive(out, worker, parent, assignment, cache, blocks, state, summary):
    journal(out)
    # Incoming state is a numeric safetensors payload.
    optimizer_bytes(state)
    h = hashlib.sha256()
    comp = zs.ZstdCompressor(level=2, write_checksum=True)
    with tempfile.TemporaryDirectory(dir=out) as td:
        path = Path(td) / "checkpoint.zip"
        with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_STORED) as z:
            for i, (old, new) in enumerate(
                zip(parent_blocks(parent, cache), blocks, strict=True)
            ):
                check(len(old) == len(new))
                h.update(new)
                z.writestr(name(i), delta(old, new, comp))
            z.writestr("optimizer.safetensors", state)
            r = dict(summary, weights_sha256=h.hexdigest(), optimizer_sha256=sha(state))
            sanity(r, worker, assignment, parent)
            check(math.isfinite(r["loss_sum"]))
            z.writestr("receipt.json", canonical(r))
        with zipfile.ZipFile(path) as z:
            actual, _ = inspect_zip(z, worker, assignment, parent)
            check(r == actual and z.testzip() is None)
        info = {"sha256": digest(path), "bytes": path.stat().st_size, "receipt": r}
        os.replace(path, out / "candidate.zip")
        atomic(out / "pending.json", canonical(info))
        journal(out)
        return info


def save(out, worker, parent, assignment, cache, net, opt, summary):
    return save_archive(
        out,
        worker,
        parent,
        assignment,
        cache,
        split_stream(pieces(net)),
        save_safe(opt.state),
        summary,
    )
