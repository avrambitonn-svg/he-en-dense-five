"""Extract only validated, aggregate development metrics from an isolated comparison."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

from w03_compare import DEV_SHA, ORDER, W1_AFTER, require


def summarize(path):
    require(path.stat().st_size <= 1_000_000, "Unexpected result length")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    require([r["arm"] for r in rows] == list(ORDER), "Expected all three arms in order")
    follow = rows[0]["targets_in_trial"]
    require(follow in (0, 12288), "Unexpected follow-up")
    require(len({r["base"] for r in rows}) == 1, "Different parents")
    if follow:
        require(tuple(rows[0]["final_digests"]) == W1_AFTER, "Unverified first control")
    report = []
    for r in rows:
        require(
            r["isolated"] and r["retained_targets"] == r["publications"] == 0,
            "Unexpected credit",
        )
        require(
            r["step_at_start"] == 1890
            and r["dev"] == DEV_SHA
            and r["targets_in_trial"] == follow,
            "Different setup",
        )
        line = {"arm": r["arm"], "follow": follow}
        if r["arm"] == "mean":
            q = r["merge"]
            require(
                q["workers"] == [1, 3]
                and q["table_changed"]
                and q["blocks_changed_per_return"] == 28
                and not q["promoted"],
                "Bad merge",
            )
            line["merge_seconds"] = round(q["duration_s"], 3)
            line["merged_arrays_sha256"] = q["weights_sha256"]
        if follow:
            require(
                len(r["updates"]) == 12
                and all(x["least_changes"] > 0 for x in r["updates"]),
                "Incomplete training",
            )
        for phase in ("before", "after") if follow else ("before",):
            for lang in ("he", "en"):
                item = r[phase][lang]
                values = item["windows"]
                require(
                    item["targets"] == 4096
                    and len(values) == 128
                    and all(math.isfinite(x) and x >= 0 for x in values),
                    "Invalid development result",
                )
                require(
                    abs(statistics.mean(values) - item["nll"]) < 1e-10, "Wrong mean"
                )
                line[phase + "_" + lang] = round(item["nll"], 8)
        line["peak_gib"] = round(r["peak_kib"] / 2**20, 3)
        line["wall_s"] = round(r["wall_s"], 3)
        line["cpu_s"] = round(r["cpu_s"], 3)
        report.append(line)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    print(json.dumps(summarize(parser.parse_args().file), indent=2, allow_nan=False))
