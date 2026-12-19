"""Separate, append-only allocation for the coordinator's public reading.

The original contract and all previously accepted event hashes stay fixed.
Only new events using this new material carry the additional manifest digest.
"""

from __future__ import annotations

import hashlib
import json

from fiveio import ROOT, check, digest, verify

ORIGIN = "626c97179354a8abaa52c85152d3ded222bb91b12ec3f25630005fb4d5bdb108"
FIRST = (10, 11, 16, 17, 18, 19)
BOUNDARY = 1024 * (1 + len(FIRST))
FOLDER = ROOT / "continuation"
DOC = FOLDER / "reading.json"
PIN = "2c767ff53eb4f6beb49c479291a8d2d35f51d3ba8986ec81050517f2fa05eaba"
FIRST_READING = tuple(range(20, 34)) if PIN else ()
WEEK_BOUNDARY = BOUNDARY + 1024 * len(FIRST_READING)
WEEK_PIN = "50a3b68e2e94223ece808d52056cbfddef15bbdc15830718ce10d178f2854f91"
WEEK = tuple(range(34, 90)) if WEEK_PIN else ()
ADDED = FIRST_READING + WEEK
LIMIT = BOUNDARY + 1024 * len(ADDED)
SIZE = 4227160


def _manifest(path, pin, offset, blocks, base_digest, tokenizer):
    import re

    check(path.is_file() and not path.is_symlink() and path.stat().st_size < 131072)
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == pin, "Different extra reading bank")
    d = json.loads(raw)
    check(d["schema"] == 1 and d["worker"] == 1 and d["start_offset"] == offset)
    check(
        d["continuation_sha256"] == base_digest and d["tokenizer_sha256"] == tokenizer
    )
    check(tuple(row["block"] for row in d["blocks"]) == blocks)
    for n, row in zip(blocks, d["blocks"], strict=True):
        check(row["targets"] == 1024**2 and row["name"] == f"c{n}.safetensors.zst")
        check(row["raw_bytes"] == SIZE and 0 < row["bytes"] < SIZE)
        check(524288 < row["book_targets"] <= row["targets"])
        for key in ("credits_sha256", "sha256", "raw_sha256", "target_digest"):
            check(re.fullmatch("[0-9a-f]{64}", row[key]) is not None)
    return d["blocks"]


def extra(base_digest, tokenizer):
    if not PIN:
        return []
    first = _manifest(DOC, PIN, BOUNDARY, FIRST_READING, base_digest, tokenizer)
    if not WEEK_PIN:
        return first
    return first + _manifest(
        FOLDER / "week.json", WEEK_PIN, WEEK_BOUNDARY, WEEK, PIN, tokenizer
    )


def load_block(meta):
    import zstandard as zs
    from safetensors.torch import load

    n = meta["block"]
    check(n in ADDED and meta["name"] == f"c{n}.safetensors.zst")
    path = FOLDER / meta["name"]
    verify(path, meta)
    check(digest(FOLDER / f"c{n}.sources.json") == meta["credits_sha256"])
    body = path.read_bytes()
    check(zs.frame_content_size(body) == meta["raw_bytes"] == SIZE)
    raw = zs.ZstdDecompressor(max_window_size=1 << 15).decompress(
        body, max_output_size=SIZE, allow_extra_data=False
    )
    check(len(raw) == SIZE and hashlib.sha256(raw).hexdigest() == meta["raw_sha256"])
    tensors = load(raw)
    check(set(tensors) == {"pairs"})
    return tensors["pairs"]
