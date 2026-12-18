"""Portable, byte-checked numeric snapshots. Retain the old file until verification."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import tempfile
import zipfile

import zstandard as zs
from safetensors.torch import save as safebytes

from fiveio import (
    PART,
    canonical,
    check,
    delta,
    digest,
    inspect_zip,
    name,
    parent_blocks,
    read,
    restored,
    spec,
    undo,
)
from live_fingerprint import optimizer_hash
from live_fingerprint import weights_hash as full_hash
from live_inputs import DOC, get_anchor
from live_ledger import Ledger, hexdigest
from paged_cpu import Paged
from weights import optimizer_bytes, pieces, split_stream, stream_to_model

LOCAL = "state.zip"


def weights_hash(net):
    return net.fingerprint() if isinstance(net, Paged) else full_hash(net)


def read_weights(stream, expected, into):
    if into is not None:
        return into.load(stream, expected)
    return stream_to_model(stream)


def starting(cache, origin, *, into=None):
    item = read(DOC)
    path = get_anchor(cache, item)
    _, parent, assignment = spec(1)
    with zipfile.ZipFile(path) as z:
        r, raw = inspect_zip(z, 1, assignment, parent, True)
        check(
            r["weights_sha256"] == origin["weights"] and not r.get("local_simulation")
        )
        state = optimizer_bytes(raw)
        check(optimizer_hash(state) == origin["optimizer"])
        net = read_weights(restored(parent, z, r, cache), origin["weights"], into)
    return net, state, Ledger(origin)


def offset_only(entry):
    """Python's central directory uses ZIP64 offsets past 2 GiB.

    All numeric members are independently bounded below that size. Permit
    only the exact offset field, never an arbitrary ZIP extension.
    """
    return not entry.extra or (
        entry.header_offset > zipfile.ZIP64_LIMIT
        and entry.extra == struct.pack("<HHQ", 1, 8, entry.header_offset)
    )


def local_meta(z, base):
    expected = [name(i) for i in range(len(base["parts"]))] + [
        "optimizer.safetensors",
        "events.jsonl",
        "state.json",
    ]
    check(
        sorted(z.namelist()) == sorted(expected),
        f"Wrong numeric snapshot members. Found {len(z.namelist())}, expected {len(expected)}.",
    )
    check(not z.comment)
    for entry in z.infolist():
        cap = 4096 if entry.filename == "state.json" else (PART + (1 << 20))
        check(
            entry.compress_type == zipfile.ZIP_STORED
            and entry.file_size == entry.compress_size
            and 0 <= entry.file_size <= cap
            and entry.flag_bits == 0
            and not entry.comment
            and offset_only(entry)
        )
    return json.loads(z.read("state.json"))


def verify_path(path, base):
    check(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size <= base["weights_bytes"] + (150 << 20)
    )


def verified_contents(z, base, current):
    summary = local_meta(z, base)
    archived = summary.pop("archive_model_sha256")
    check(hexdigest(archived))
    prior = Ledger(current.origin, z.read("events.jsonl"))
    check(
        summary == prior.state() and current.extension_of(prior),
        "Local cache belongs to a different model history",
    )
    state = optimizer_bytes(z.read("optimizer.safetensors"))
    check(optimizer_hash(state) == prior.optimizer)
    return archived, state, prior


def restore(path, cache, current, *, into=None):
    _, base, _ = spec(1)
    verify_path(path, base)
    with zipfile.ZipFile(path) as z:
        archived, state, prior = verified_contents(z, base, current)
        required = {"weights_sha256": archived}
        net = read_weights(restored(base, z, required, cache), archived, into)
    check(
        (weights_hash(net) if prior.events else archived) == prior.weights,
        "Snapshot weights differ from shared tip",
    )
    return net, state, prior


def snapshot(path, cache, net, state, log):
    # Encoded against 866 for size only. The logical parent is the ledger head.
    _, base, _ = spec(1)
    parent = path.parent
    check(
        not path.is_symlink()
        and shutil.disk_usage(parent).free >= base["weights_bytes"] + (160 << 20),
        "Provide at least 3.1 GiB of free disk for the atomic snapshot",
    )
    check(optimizer_hash(state) == log.optimizer)
    raw = safebytes(state)
    check(optimizer_hash(optimizer_bytes(raw)) == log.optimizer)
    comp = zs.ZstdCompressor(level=2, write_checksum=True)
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        candidate = type(path)(tmp) / "new.zip"
        h = hashlib.sha256()
        with zipfile.ZipFile(candidate, "x", compression=zipfile.ZIP_STORED) as z:
            source = net.stream() if isinstance(net, Paged) else pieces(net)
            for i, (old, new) in enumerate(
                zip(parent_blocks(base, cache), split_stream(source), strict=True)
            ):
                check(len(old) == len(new))
                encoded = delta(old, new, comp)
                check(undo(old, encoded) == new)
                h.update(new)
                z.writestr(name(i), encoded)
            check(
                (weights_hash(net) if log.events else h.hexdigest()) == log.weights,
                "Model bytes differ from committed weights",
            )
            z.writestr("optimizer.safetensors", raw)
            z.writestr("events.jsonl", log.body)
            summary = {**log.state(), "archive_model_sha256": h.hexdigest()}
            z.writestr("state.json", canonical(summary))
        with zipfile.ZipFile(candidate) as z:
            check(local_meta(z, base) == summary and z.testzip() is None)
            check(
                z.read("events.jsonl") == log.body
                and z.read("optimizer.safetensors") == raw
            )
        with candidate.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(candidate, path)
        d = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(d)
        finally:
            os.close(d)
    return {
        "step": log.step,
        "targets": log.targets,
        "bytes": path.stat().st_size,
        "sha256": digest(path),
    }
