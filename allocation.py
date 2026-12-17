"""Per-worker budget in full-network next-token targets. No hidden repeats."""

from __future__ import annotations
import json
from pathlib import Path

UNIT = 256  # one English and one Hebrew row of 128 targets each
BATCH = 1024
PER_ROUND = 1024 * BATCH
PER_WORKER = 1_000_000_000
WORKERS = tuple(range(1, 16))
GOAL = 212_000_000_000


def plan(trained: int):
    if type(trained) is not int or not (0 <= trained <= PER_WORKER) or trained % UNIT:
        raise ValueError("Expected a whole number of bilingual training pairs")
    targets = min(PER_ROUND, PER_WORKER - trained)
    full, tail = divmod(targets, BATCH)
    return dict(
        start=trained,
        targets=targets,
        pairs=targets // UNIT,
        full_steps=full,
        final_step_targets=tail,
        steps=full + int(tail != 0),
        balance=PER_WORKER - trained - targets,
    )


def schedule():
    v = []
    n = 0
    while n < PER_WORKER:
        item = plan(n)
        v.append(item)
        n += item["targets"]
    assert n == PER_WORKER
    assert sum(q["steps"] for q in v) == 976563 and v[-1]["final_step_targets"] == 512
    return dict(
        schema=1,
        total_goal=GOAL,
        assigned=len(WORKERS) * PER_WORKER,
        allocations={f"w{w}": PER_WORKER for w in WORKERS},
        unit="Full-network supervised target tokens. One token per loss position.",
        ready_per_worker=PER_ROUND,
        unprepared_per_worker=PER_WORKER - PER_ROUND,
        schedule_per_worker=v,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable validation")
    result = schedule()
    dest = Path(__file__).resolve().with_name("allocation.json")
    if dest.exists():
        assert json.loads(dest.read_text()) == result
    else:
        with dest.open("x") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
    seq = result["schedule_per_worker"]
    print(result["allocations"], len(seq), seq[-1])
