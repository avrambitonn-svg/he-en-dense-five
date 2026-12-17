"""Explain one live worker's counters locally, without locking or restarting it."""

from __future__ import annotations
import argparse
from collections import deque
import json
from pathlib import Path
import math

from allocation import WORKERS, PER_WORKER, PER_ROUND, BATCH, GOAL
from fiveio import ROOT, read, check, spec, sanity, timing_for


def tail_count(log, w):
    # A resumed run can replay unsaved steps. Never sum the log. Use the last
    # contiguous run through the latest complete line, even if it went back.
    recent = deque(maxlen=64)
    if log.exists():
        with log.open("rb") as f:
            for raw in f:
                if not raw.endswith(b"\n"):
                    break
                check(0 < len(raw) < 8192)
                x = json.loads(raw)
                n = x["local"]
                check(
                    x["worker"] == w and type(n) is int and 0 < n <= PER_ROUND // BATCH
                )
                check(x["full_targets"] == BATCH * n and x["layers"] == 28)
                check(0 < x["seconds"] < 1e7 and math.isfinite(x["seconds"]))
                if recent and recent[-1]["local"] + 1 != n:
                    recent.clear()
                recent.append(x)
    if not recent:
        return 0, None, 0
    rate = BATCH * len(recent) / sum(x["seconds"] for x in recent)
    return recent[-1]["full_targets"], rate, len(recent)


def report(work, w):
    _, parent, assignment = spec(w)
    folder = work / f"w{w}"
    check(folder.is_dir(), "This worker has no local working directory here")
    live, rate, m = tail_count(folder / "steps.jsonl", w)
    saved = 0
    elapsed = None
    if (folder / "latest.json").exists():
        meta = read(folder / "latest.json")
        receipt = sanity(meta["receipt"], w, assignment, parent, False)
        saved = receipt["targets"]
        elapsed = timing_for(folder, receipt, meta["sha256"])
    n = max(live, saved)
    total = assignment["targets"]
    return dict(
        worker=w,
        base_step=parent["step"],
        last_log_targets=live,
        saved_manifest_targets=saved,
        shard_targets=total,
        shard_remaining=total - n,
        shard_percent=n * 100 / total,
        budget=PER_WORKER,
        budget_percent=n * 100 / PER_WORKER,
        still_unassigned=PER_WORKER - total,
        segment_count=math.ceil(PER_WORKER / PER_ROUND),
        recent_steps=m,
        step_tps=rate,
        reported_saved_tps=saved / elapsed if elapsed else None,
        minutes_to_shard_end=(total - n) / rate / 60 if rate else None,
        days_to_budget_at_step_rate=(PER_WORKER - n) / rate / 86400 if rate else None,
        goal=GOAL,
    )


def show(d):
    n = max(d["last_log_targets"], d["saved_manifest_targets"])
    print(f"Worker {d['worker']} | parent step {d['base_step']}")
    print(
        f"Current shard     {n:,} / {d['shard_targets']:,}   ({d['shard_percent']:.2f}%)"
    )
    print(
        f"Saved manifest    {d['saved_manifest_targets']:,}   (archive verification separate)"
    )
    print(f"Long-term budget  {n:,} / {d['budget']:,}   ({d['budget_percent']:.5f}%)")
    print(
        f"Not allocated yet {d['still_unassigned']:,}   ({d['segment_count']} shards in the full plan)"
    )
    if d["step_tps"] is not None:
        print(
            f"Recent rate       {d['step_tps']:.2f} targets/s over {d['recent_steps']} steps"
        )
        print(f"Current shard ETA {d['minutes_to_shard_end']:.1f} minutes")
        print(
            f"Budget estimate   {d['days_to_budget_at_step_rate']:.2f} days with fresh data, continuous compute and no overhead"
        )
    if d["reported_saved_tps"] is not None:
        print(
            f"Last save rate    {d['reported_saved_tps']:.2f} targets/s per available timing"
        )
    print(
        "Only the current shard is ready. Additional shards require an explicit new assignment."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("worker", type=int, choices=WORKERS)
    p.add_argument("--work", type=Path, default=ROOT / "work")
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    doc = report(a.work, a.worker)
    if a.json:
        print(json.dumps(doc, allow_nan=False))
    else:
        show(doc)
