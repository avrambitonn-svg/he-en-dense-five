"""Static, checked bilingual training streams and one verified shared starting point."""

from __future__ import annotations

import hashlib
import os
import shutil
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from fiveio import ROOT, check, digest, read, sha, spec, verify
from live_course import ADDED, FIRST, extra, load_block
from live_ledger import hexdigest, identity

CONT = ROOT / "continuation"
INDEX = "475b82edd7d257b31d9597919e0672f1c4b513ddc57fb4906d5b02d4ae250253"
BLOCKS = FIRST + ADDED
DOC = ROOT / "live-origin.json"


def index():
    check(digest(CONT / "index.json") == INDEX)
    doc = read(CONT / "index.json")
    check(
        doc["schema"] == doc["worker"] == 1
        and doc["tokenizer_sha256"] == digest(ROOT / "tokenizer.json")
    )
    check(tuple(t["block"] for t in doc["blocks"]) == FIRST)
    return doc["blocks"] + extra(INDEX, doc["tokenizer_sha256"])


def dataset(w, offset):
    check(type(w) is int and 1 <= w <= 15 and type(offset) is int and offset >= 0)
    block = offset // 1024
    check(block == 0 or (w == 1 and block <= len(BLOCKS)), "End of public allocation")
    return _load(w, block)[offset % 1024]


@lru_cache(maxsize=3)
def _load(w, block):
    import torch
    from safetensors.torch import load_file

    if block == 0:
        _, _, meta = spec(w)
        f = ROOT / "shards" / meta["name"]
        x = load_file(f)["pairs"]
    elif block > len(FIRST):
        check(w == 1)
        meta = index()[block - 1]
        x = load_block(meta)
    else:
        meta = index()[block - 1]
        check(w == 1 and meta["name"] == f"c{BLOCKS[block - 1]}.safetensors")
        check(
            digest(CONT / f"c{BLOCKS[block - 1]}.sources.json")
            == meta["credits_sha256"]
        )
        f = CONT / meta["name"]
        verify(f, meta)
        x = load_file(f)["pairs"]
    check(
        x.dtype == torch.int32
        and tuple(x.shape) == (4096, 2, 129)
        and 3 <= x.min().item()
        and x.max().item() < 151936
    )
    check(sha(x[:, :, 1:].numpy().astype("<i4").tobytes()) == meta["target_digest"])
    return x.view(-1, 8, 129).long()


def protocol(anchor):
    _, parent, _ = spec(1)
    check(anchor["base"] == parent["model_sha256"])
    check(anchor["count"] == 1024 and anchor["worker"] == 1)
    check(
        anchor["weights"] != anchor["base"]
        and hexdigest(anchor["weights"])
        and hexdigest(anchor["optimizer"])
    )
    check(hexdigest(anchor["revision"], 40) and hexdigest(anchor["sha256"]))
    check(
        len(anchor["parts"]) <= 160
        and 0 < anchor["bytes"] < parent["weights_bytes"] + (150 << 20)
    )
    for i, m in enumerate(anchor["parts"]):
        check(m["name"] == f"direct-{i:03}.bin" and hexdigest(m["sha256"]))
        check(type(m["bytes"]) is int and 0 < m["bytes"] <= (32 << 20))
    check(sum(p["bytes"] for p in anchor["parts"]) == anchor["bytes"])
    index()
    n = read(ROOT / "training.json")["trained_positions"]
    info = {
        "protocol": "bilingual-direct-v1",
        "source": identity(
            {
                "anchor": anchor,
                "continuation": INDEX,
                "round": digest(ROOT / "round.json"),
                "team": digest(ROOT / "round-team.json"),
            }
        ),
        "weights": anchor["weights"],
        "optimizer": anchor["optimizer"],
        "step": parent["step"] + 1024,
        "targets": n + 1024**2,
        "seen": {str(k): 1024 if k == 1 else 0 for k in range(1, 16)},
        "limits": {
            str(k): 1024 * (1 + len(FIRST) if k == 1 else 1) for k in range(1, 16)
        },
    }
    return info


def contract():
    from live_anchor import PIN

    check(digest(DOC) == PIN, "Mismatched live origin")
    return protocol(read(DOC))


def get_anchor(cache, desc):
    # Resume an interrupted download at a verified part boundary. Re-hash all
    # previously written bytes. The archive itself is immutable.
    folder = Path(cache)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "direct-start.zip"
    if path.exists():
        verify(path, desc)
        return path
    staging = folder / "direct-start.partial"
    check(not staging.is_symlink() and not path.is_symlink())
    offset = 0
    h = hashlib.sha256()
    with staging.open("a+b") as f:
        check(
            shutil.disk_usage(folder).free + f.seek(0, 2) > desc["bytes"] + (96 << 20),
            "No room for starting archive",
        )
        for i, part in enumerate(desc["parts"]):
            f.seek(offset)
            b = f.read(part["bytes"])
            if len(b) != part["bytes"] or sha(b) != part["sha256"]:
                url = (
                    "https://raw.githubusercontent.com/avrambitonn-svg/he-en-dense-five/"
                    + desc["revision"]
                    + "/"
                    + part["name"]
                )
                with urlopen(
                    Request(url, headers={"User-Agent": "bilingual-direct/1"}),
                    timeout=180,
                ) as r:
                    dest = urlparse(r.geturl())
                    check(
                        dest.scheme == "https"
                        and dest.hostname.endswith(".githubusercontent.com")
                    )
                    b = r.read(part["bytes"] + 1)
                check(
                    len(b) == part["bytes"] and sha(b) == part["sha256"],
                    "Bad anchor fragment",
                )
                f.truncate(offset)
                f.seek(0, 2)
                f.write(b)
                f.flush()
            h.update(b)
            offset += len(b)
            if i % 8 == 7:
                print(
                    "Direct checkpoint fragments",
                    i + 1,
                    "of",
                    len(desc["parts"]),
                    flush=True,
                )
        check(
            f.seek(0, 2) == offset == desc["bytes"] and h.hexdigest() == desc["sha256"]
        )
        os.fsync(f.fileno())
    os.replace(staging, path)
    return path
