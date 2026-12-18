"""Offline tests for the recent archive manifest and a prefilled numeric cache."""

from __future__ import annotations

import io
import tempfile
import zipfile
from pathlib import Path
from unittest.mock import patch

import recent_snapshot as recent
from check_live import event, expect_error, origin
from fiveio import canonical, check, sha
from live_ledger import Ledger


def manifest(prefix, buf):
    return {
        "format": "direct-public-snapshot-v1",
        "state": prefix.state(),
        "revision": "b" * 40,
        "sha256": sha(buf),
        "bytes": len(buf),
        "parts": [{"bytes": len(buf), "name": "recent-000.bin", "sha256": sha(buf)}],
    }


def fixture(folder, log, archive):
    """Place a tiny signed-by-digest fixture in a temporary cache."""
    doc = folder / "mock-recent.json"
    b = archive.read_bytes()
    raw = canonical(manifest(log, b))
    doc.write_bytes(raw)
    cache = folder / "cache" / ("recent-" + log.tip[:20])
    cache.mkdir(exist_ok=True, parents=True)
    (cache / "direct-start.zip").write_bytes(b)
    return patch.multiple(recent, PIN=sha(raw), DOC=doc)


def large_offset():
    from fiveio import name
    from live_store import local_meta

    # Cut the limit for a tiny offline archive with a real ZIP64 offset.
    raw = io.BytesIO()
    base = {"parts": [{}]}
    with patch.object(zipfile, "ZIP64_LIMIT", 700):
        with zipfile.ZipFile(raw, "w", compression=zipfile.ZIP_STORED) as z:
            z.writestr(name(0), b"A" * 480)
            z.writestr("optimizer.safetensors", b"B" * 465)
            z.writestr("events.jsonl", b"C" * 48)
            z.writestr("state.json", b"{}")
        with zipfile.ZipFile(raw) as z:
            row = z.getinfo("state.json")
            check(len(row.extra) == 12 and local_meta(z, base) == {})
            good = row.extra
            row.extra = good[:-1] + b"\x80"
            expect_error(lambda: local_meta(z, base))
            row.extra = good + b"CD"
            expect_error(lambda: local_meta(z, base))
            row.extra = good
            row.comment = b"unknown"
            expect_error(lambda: local_meta(z, base))


def verify(folder):
    parent = Ledger(origin())
    parent.advance(event(parent, 1))
    prefix = parent.fork()
    prefix.advance(event(prefix, 2, 3))
    head = prefix.fork()
    head.advance(event(head, 3))
    b = b"synthetic"
    info = manifest(prefix, b)
    raw = canonical(info)
    pin = sha(raw)
    check(recent.checked(raw, pin, head)[1].state() == prefix.state())
    expect_error(lambda: recent.checked(raw, "0" * 64, head))
    expect_error(lambda: recent.checked(raw, pin, parent))
    rival = parent.fork()
    rival.advance(event(rival, 4, 3))
    expect_error(lambda: recent.checked(raw, pin, rival))
    changes = [
        {"revision": "../a"},
        {"bytes": -1},
        {"parts": []},
        {"parts": [{**info["parts"][0], "name": "../bad"}]},
        {"state": {**info["state"], "targets": prefix.targets + 1}},
        {"state": {**info["state"], "weights": "c" * 64}},
        {"format": "different"},
        {"url": "https://invalid.invalid"},
    ]
    for update in changes:
        altered = canonical({**info, **update})
        expect_error(lambda buf=altered: recent.checked(buf, sha(buf), head))
    tmp = folder / "test.zip"
    tmp.write_bytes(b)
    with fixture(folder, prefix, tmp):
        selection = recent.select(head)
        check(recent.select(head, from_origin=True) is None)
        cache = folder / "cache"
        path = recent.obtain(cache, selection)
        check(path.read_bytes() == b)
        path.write_bytes(b"corrupted")
        expect_error(lambda: recent.obtain(cache, selection))
    print(
        "Recent prefix, unsigned substitutions, counter inflation, cache tampering and fork checks passed."
    )


if __name__ == "__main__":
    large_offset()
    with tempfile.TemporaryDirectory() as folder:
        verify(Path(folder))
