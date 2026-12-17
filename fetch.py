"""Download only public checkpoint chunks. Resume by verifying each existing file."""

from __future__ import annotations
import argparse
import os
import shutil
import tempfile
from urllib.request import Request, urlopen
from urllib.parse import urlparse
from pathlib import Path
from fiveio import CACHE, check, sha, verify, parent_blocks, spec


WEIGHTS_REV = "cc548b65517cd7f8f5be75a173e852fb4159ff6a"


def get(item, cache):
    path = cache / item["name"]
    check(path.name == item["name"] and not path.is_symlink())
    if path.exists():
        verify(path, item)
        return
    url = (
        "https://raw.githubusercontent.com/avrambitonn-svg/he-en-dense-five/"
        + WEIGHTS_REV
        + "/"
        + item["name"]
    )
    request = Request(
        url,
        headers={
            "User-Agent": "he-en-dense-five/1",
            "Accept": "application/octet-stream",
        },
    )
    with urlopen(request, timeout=120) as stream:
        redir = urlparse(stream.geturl())
        check(
            redir.scheme == "https"
            and (
                redir.hostname == "github.com"
                or redir.hostname.endswith(".githubusercontent.com")
            )
        )
        data = stream.read(item["bytes"] + 1)
    check(
        len(data) == item["bytes"] and sha(data) == item["sha256"],
        "Download truncated or corrupt",
    )
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        file = Path(tmp) / path.name
        file.write_bytes(data)
        try:
            os.link(file, path)
        except FileExistsError:
            verify(path, item)


def fetch(worker, cache=CACHE, offline=False):
    _, meta, assignment = spec(worker)
    cache.mkdir(exist_ok=True, parents=True)
    if not offline:
        missing = sum(
            r["bytes"] for r in meta["parts"] if not (cache / r["name"]).exists()
        )
        check(
            shutil.disk_usage(cache).free > missing + (128 << 20),
            "Insufficient storage for checkpoint",
        )
        for i, item in enumerate(meta["parts"], 1):
            get(item, cache)
            if i % 8 == 0:
                print("Downloaded and checked", i, "of", len(meta["parts"]), flush=True)
    n = sum(map(len, parent_blocks(meta, cache)))
    print(
        "Verified",
        meta["model_sha256"],
        n,
        "bytes. Worker",
        worker,
        "initial targets",
        assignment["targets"],
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("worker", type=int, choices=range(1, 16))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    fetch(args.worker, args.cache, args.offline)
