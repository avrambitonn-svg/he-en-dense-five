"""Skip a verified prefix of the public update history when joining fresh.

The public history still starts at 1890. A recent snapshot is an optional
acceleration of local reconstruction. Neither its counters nor a URL come from
the worker-supplied event log. The pinned archive is numeric only.
"""

from __future__ import annotations

import json
from pathlib import Path

from fiveio import ROOT, canonical, check, sha
from live_inputs import get_anchor
from live_ledger import Ledger, hexdigest

DOC = ROOT / "recent.json"
PIN = None
PART = 32 << 20


def checked(raw, pin, head):
    check(0 < len(raw) <= 128 << 10 and sha(raw) == pin, "Wrong recent manifest")
    desc = json.loads(raw)
    check(set(desc) == {"format", "state", "revision", "bytes", "sha256", "parts"})
    check(desc["format"] == "direct-public-snapshot-v1")
    check(hexdigest(desc["revision"], 40) and hexdigest(desc["sha256"]))
    n = desc["bytes"]
    check(type(n) is int and 0 < n <= (3072 + 128) << 20)
    parts = desc["parts"]
    check(type(parts) is list and len(parts) == (n + PART - 1) // PART)
    for i, piece in enumerate(parts):
        check(set(piece) == {"bytes", "name", "sha256"})
        check(piece["name"] == f"recent-{i:03d}.bin" and hexdigest(piece["sha256"]))
        check(type(piece["bytes"]) is int and piece["bytes"] == min(n - i * PART, PART))
    length = desc["state"]["updates"]
    check(
        type(length) is int and 0 < length <= len(head.events),
        "The observed branch predates the recent snapshot",
    )
    body = b"".join(canonical(e) for e in head.events[:length])
    prefix = Ledger(head.origin, body)
    check(
        canonical(desc["state"]) == canonical(prefix.state())
        and head.extension_of(prefix),
        "Recent snapshot belongs to a different history",
    )
    return desc, prefix


def select(head, *, from_origin=False):
    if PIN is None or from_origin:
        return None
    check(DOC.is_file() and not DOC.is_symlink() and DOC.stat().st_size <= 128 << 10)
    return checked(DOC.read_bytes(), PIN, head)


def obtain(cache, selected):
    desc, prefix = selected
    folder = Path(cache) / ("recent-" + prefix.tip[:20])
    check(not folder.is_symlink())
    folder.mkdir(parents=True, exist_ok=True)
    check(not (folder / "direct-start.zip").is_symlink())
    return get_anchor(folder, desc)
