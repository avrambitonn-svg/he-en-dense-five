"""One read-only team snapshot. A progress message is not a returned model."""

from __future__ import annotations
import argparse
import json
import os
import re
import subprocess
from urllib.request import urlopen

from fiveio import ROOT, BASE, check, read
from sync import LOCK, confirmed, validate


def heads():
    out = subprocess.run(
        [
            "git",
            "-c",
            "credential.helper=",
            "ls-remote",
            "--heads",
            BASE + ".git",
            "refs/heads/progress/866/*",
        ],
        check=True,
        text=True,
        capture_output=True,
        timeout=45,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
    )
    refs = {}
    for line in out.stdout.splitlines():
        rev, ref = line.split()
        if not re.fullmatch("refs/heads/progress/866/w(0[1-9]|1[0-5])", ref):
            continue
        check(re.fullmatch("[a-f0-9]{40}", rev))
        refs[ref.removeprefix("refs/heads/")] = rev
    return refs


def read_worker(rev, w):
    check(re.fullmatch("[a-f0-9]{40}", rev))
    url = f"https://raw.githubusercontent.com/avrambitonn-svg/he-en-dense-five/{rev}/report.json"
    with urlopen(url, timeout=20) as f:
        body = f.read(4096)
    check(len(body) < 4096)
    x = json.loads(body)
    validate(x, w)
    return x


def snapshot():
    confirmed(1, online=True)
    refs = heads()
    members = read(ROOT / "coordination.json")["members"]
    rows = []
    for w in sorted(map(int, members)):
        conf = members[str(w)]
        rev = refs.get(conf["branch"])
        row = dict(worker=w, revision=rev, state="no-report", reported_targets=None)
        if rev:
            try:
                x = read_worker(rev, w)
                row.update(
                    state=x["state"],
                    reported_targets=x["targets"],
                    weights_sha256=x["weights_sha256"],
                    container_sha256=x["zip_sha256"],
                    checkpoint=x["format"],
                )
            except (
                ValueError,
                OSError,
                KeyError,
                TypeError,
                OverflowError,
                RecursionError,
            ):
                row["state"] = "unverified"
        rows.append(row)
    return dict(
        epoch=LOCK,
        workers=rows,
        reported_targets=sum(r["reported_targets"] or 0 for r in rows),
        returned_weights_checked=False,
        merged_targets=None,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    state = snapshot()
    if a.json:
        print(json.dumps(state, sort_keys=True, allow_nan=False))
    else:
        print(state["epoch"], "  progress reports only")
        for row in state["workers"]:
            print(
                f"w{row['worker']:02}  {row['state']:<15}   {row['reported_targets'] or '-':>8}"
            )
        print("Reported training targets", state["reported_targets"])
        print(
            "A missing report provides no information about whether a worker is running."
        )
        print(
            "Actual returned weights and merged model quality must be checked separately."
        )
