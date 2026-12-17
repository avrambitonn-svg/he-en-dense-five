"""Local-only round and conflict tests using a disposable Git repository."""

import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import sync
from fiveio import check, timing_for, canonical
import team


def main():
    doc = sync.contract()
    check(doc == json.loads((sync.ROOT / "coordination.json").read_text()))
    check(len({v["shard"] for v in doc["members"].values()}) == len(sync.WORKERS))
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        check(timing_for(folder, {"wall_s": 10}, "ab") == 10)
        (folder / "timing.json").write_bytes(
            canonical(dict(archive_sha256="ab", wall_through_save_s=13))
        )
        check(timing_for(folder, {"wall_s": 10}, "ab") == 13)
        check(timing_for(folder, {"wall_s": 10}, "bb") == 10)
    w = 6
    member = doc["members"][str(w)]
    example = dict(
        schema=1,
        epoch=sync.LOCK,
        format="update-zip-v1",
        worker=w,
        parent=doc["parent"],
        round=member["assignment"],
        shard=member["shard"],
        steps=128,
        targets=131072,
        mean_nll=7.6,
        wall_s=1500,
        cpu_s=5750,
        peak_kib=8800000,
        layers=28,
        state="partial",
        zip_bytes=100_000_000,
        zip_sha256="ab" * 32,
        weights_sha256="01" * 32,
    )
    with (
        patch.object(team, "confirmed"),
        patch.object(team, "heads", return_value={member["branch"]: "a" * 40}),
        patch.object(team, "read_worker", return_value=example),
    ):
        state = team.snapshot()
        check(state["reported_targets"] == 131072 and state["merged_targets"] is None)
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.object(sync, "BASE", str(Path(tmp) / "test")),
        patch.object(
            sync,
            "confirmed",
            side_effect=lambda worker, online=False: doc["members"][str(worker)],
        ),
    ):
        sync.run_git(tmp, "init", "-q", "--bare", "test.git")
        a = sync.publish(example)
        check(a == sync.publish(example))
        new = dict(
            example,
            steps=256,
            targets=262144,
            weights_sha256="02" * 32,
            zip_sha256="bc" * 32,
        )
        b = sync.publish(new)
        check(a != b)
        for malformed in [
            example,
            dict(new, targets=12),
            dict(new, parent="bb" * 32),
            dict(new, unexpected_key=15),
            dict(new, shard=doc["members"]["5"]["shard"]),
            dict(new, zip_sha256="cd" * 32),
            dict(new, worker=8),
        ]:
            try:
                sync.publish(malformed)
            except ValueError:
                continue
            raise AssertionError("Accepted an invalid or stale receipt")
        check(
            sync.run_git(tmp, "ls-remote", "--heads", sync.BASE + ".git").split()
            == [b, "refs/heads/" + member["branch"]]
        )
        check(sync.run_git(sync.BASE + ".git", "rev-parse", b + "^") == a)
        print(
            "Verified the contract, independent reporting, history, and rejection of stale or conflicting updates."
        )


if __name__ == "__main__":
    main()
