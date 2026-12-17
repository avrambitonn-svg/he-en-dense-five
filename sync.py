"""One-shot coordination. Never write to main or to a shared model file.

Workers with explicit repository write access may publish their own bounded
numeric receipt to a separate branch. An offline receipt works without access.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import os
import subprocess
import tempfile
from urllib.request import urlopen

from fiveio import ROOT, BASE, canonical, check, read, round_id, spec, check_claim, sha
from allocation import WORKERS, PER_WORKER
from fiveio import timing_for

LOCK = "book-866-v1"
BASELINE = "https://raw.githubusercontent.com/avrambitonn-svg/he-en-dense-five/main/coordination.json"


def contract():
    members = {}
    start = None
    for w in WORKERS:
        _, parent, item = spec(w)
        if start is None:
            start = parent["model_sha256"]
        check(parent["model_sha256"] == start)
        members[str(w)] = dict(
            assignment=round_id(w),
            shard=item["sha256"],
            initial_targets=item["targets"],
            budget=PER_WORKER,
            branch=f"progress/866/w{w:02d}",
        )
    return dict(schema=1, epoch=LOCK, parent=start, first_step=866, members=members)


def confirmed(w, online=False):
    doc = read(ROOT / "coordination.json")
    check(doc == contract(), "Local contract mismatch")
    if online:
        with urlopen(BASELINE, timeout=30) as f:
            remote = json.loads(f.read(512 << 10))
        check(
            remote == doc,
            "Coordinator changed the work. Do not continue with a stale parent.",
        )
    return doc["members"][str(w)]


def status(worker, work):
    member = confirmed(worker)
    root = work / f"w{worker}"
    info = read(root / "latest.json")
    path = root / "latest.zip"
    reported = check_claim(path, worker, info["sha256"], require_full=False)
    check(reported == info["receipt"] and path.stat().st_size == info["bytes"])
    total = reported["targets"]
    return dict(
        schema=1,
        epoch=LOCK,
        format="update-zip-v1",
        worker=worker,
        parent=reported["parent"],
        round=reported["round"],
        shard=reported["shard"],
        steps=reported["steps"],
        targets=total,
        mean_nll=reported["loss_sum"] / total,
        wall_s=timing_for(root, reported, info["sha256"]),
        cpu_s=reported["cpu_s"],
        peak_kib=reported["peak_kib"],
        layers=reported["layers"],
        state="shard-complete" if total == member["initial_targets"] else "partial",
        zip_bytes=info["bytes"],
        zip_sha256=info["sha256"],
        weights_sha256=reported["weights_sha256"],
    )


def validate(x, w):
    fields = """schema epoch format worker parent round shard steps targets mean_nll
    wall_s cpu_s peak_kib layers state zip_bytes zip_sha256 weights_sha256""".split()
    check(type(x) is dict and set(x) == set(fields))
    for key in (
        "schema",
        "worker",
        "steps",
        "targets",
        "layers",
        "zip_bytes",
        "peak_kib",
    ):
        check(type(x[key]) is int and x[key] > 0)
    check(
        x["format"] == "update-zip-v1"
        or (w == 1 and x["format"] == "dense-language-zip-v1")
    )
    check(x["parent"] != x["weights_sha256"])
    conf = confirmed(w)
    check(x["epoch"] == LOCK and x["worker"] == w and x["schema"] == 1)
    check(x["parent"] == read(ROOT / "parent.json")["model_sha256"])
    check(x["round"] == conf["assignment"] and x["shard"] == conf["shard"])
    check(
        0 < x["steps"] <= 1024
        and x["targets"] == x["steps"] * 1024
        and x["layers"] == 28
    )
    check(x["state"] == ("shard-complete" if x["steps"] == 1024 else "partial"))
    for key in ("zip_sha256", "weights_sha256"):
        check(
            type(x[key]) is str
            and len(x[key]) == 64
            and bytes.fromhex(x[key]).hex() == x[key]
        )
    for key in ("mean_nll", "cpu_s", "wall_s", "peak_kib", "zip_bytes"):
        check(type(x[key]) in (float, int) and 0 <= x[key] < 1e12)


def run_git(where, *args):
    p = subprocess.run(
        [
            "git",
            "-c",
            "user.name=Training worker",
            "-c",
            "user.email=training@localhost",
            *args,
        ],
        cwd=where,
        stdout=subprocess.PIPE,
        text=True,
        check=True,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
    )
    return p.stdout.strip()


def publish(report):
    w = report["worker"]
    validate(report, w)
    member = confirmed(w, online=True)
    ref = "refs/heads/" + member["branch"]
    repo = BASE + ".git"
    with tempfile.TemporaryDirectory() as tmp:

        def git(*args):
            return run_git(tmp, *args)

        git("init", "-q", "-b", "status")
        prior = git("ls-remote", "--heads", repo, ref)
        if prior:
            previous = prior.split()[0]
            git("fetch", "-q", "--depth", "1", repo, ref)
            check(
                git("rev-parse", "FETCH_HEAD") == previous,
                "Concurrent writer. Recheck before sending.",
            )
            check(git("ls-tree", "--name-only", previous) == "report.json")
            check(int(git("cat-file", "-s", previous + ":report.json")) < 4096)
            existing = json.loads(git("show", previous + ":report.json"))
            validate(existing, w)
            if existing == report:
                return previous
            check(
                existing["targets"] < report["targets"],
                "Conflicting or newer receipt already exists",
            )
            git("update-ref", "refs/heads/status", previous)
        body = canonical(report)
        check(len(body) < 4096)
        (Path(tmp) / "report.json").write_bytes(body)
        git("add", "--", "report.json")
        git("commit", "-q", "-m", f"Worker {w} retained {report['targets']} targets")
        git("push", repo, "HEAD:" + ref)
        rev = git("rev-parse", "HEAD")
        check(git("ls-remote", "--heads", repo, ref).split()[0] == rev)
        return rev


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Validation required")
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("worker", type=int, choices=WORKERS)
    p.add_argument("action", choices=("check", "report", "publish"))
    p.add_argument("--work", type=Path, default=ROOT / "work")
    args = p.parse_args()
    if args.action == "check":
        print("Confirmed", LOCK, confirmed(args.worker, online=True))
    else:
        s = status(args.worker, args.work)
        validate(s, args.worker)
        out = canonical(s)
        print(out.decode().strip(), flush=True)
        print("Report SHA256", sha(out), flush=True)
        if args.action == "publish":
            print("Published the numeric status only", publish(s), flush=True)
