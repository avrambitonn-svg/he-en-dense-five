"""Offline course integrity, isolation, history compatibility and boundary checks."""

from __future__ import annotations

from collections import Counter
from unittest.mock import patch

import torch
from check_live import event, expect_error
from fiveio import ROOT, check, read, sha
from live_inputs import BLOCKS, _load, contract, dataset, index

import live_course as bank
from live_ledger import Ledger, identity, progress


def boundaries():
    origin = contract()
    check(identity(origin) == bank.ORIGIN)
    log = Ledger(origin)
    check(
        log.limit(1) == bank.LIMIT == 21504 + 1024 * len(bank.WEEK)
        and log.remaining([1, 2]) == 1024
    )
    check(all(log.limit(w) == 1024 for w in range(2, 16)))
    check(log.seen["1"] + 48 * 128 == bank.BOUNDARY)
    early = {**event(log, 1), "reading_sha256": bank.PIN}
    expect_error(lambda: log.fork().advance(early))
    for _ in range(47):
        log.advance(event(log, 1, 128))
    mixed = log.fork()
    mixed.advance(event(mixed, 1, 127))
    across = event(mixed, 1, 2)
    expect_error(lambda: mixed.fork().advance(across))
    mixed.advance({**across, **mixed.material([1], 2)})
    check(mixed.seen["1"] == bank.BOUNDARY + 1)
    log.advance(event(log, 1, 128))
    with patch.object(bank, "PIN", None):
        old = Ledger(origin, log.body)
        check(old.state() == log.state() and progress(old) == progress(log))
        check(old.remaining([1]) == 0)
    check(
        log.remaining([1]) == bank.LIMIT - bank.BOUNDARY and log.material([2], 1) == {}
    )
    log.fork().advance(event(log, 2, 1))
    step = event(log, 1)
    expect_error(lambda: log.fork().advance(step))
    wrong = {**step, "reading_sha256": "f" * 64}
    expect_error(lambda: log.fork().advance(wrong))
    for _ in range(112):
        log.advance({**event(log, 1, 128), **log.material([1], 128)})
    check(log.seen["1"] == bank.WEEK_BOUNDARY == 21504)
    check(log.targets == origin["targets"] + 1024 * 20480)
    check(log.remaining([1]) == 1024 * len(bank.WEEK))
    old_step = event(log, 1)
    expect_error(lambda: log.fork().advance({**old_step, "reading_sha256": bank.PIN}))
    expect_error(
        lambda: log.fork().advance(
            {**old_step, "reading_sha256": bank.PIN, "week_sha256": "a" * 64}
        )
    )
    for _ in range(8 * len(bank.WEEK)):
        log.advance({**event(log, 1, 128), **log.material([1], 128)})
    check(log.remaining([1]) == 0 and log.seen["1"] == bank.LIMIT)
    expect_error(lambda: log.fork().advance({**event(log, 1), **log.material([1], 1)}))
    check(Ledger(origin, log.body).state() == log.state())
    check(all(log.remaining([w]) == 1024 for w in range(2, 16)))
    expect_error(lambda: dataset(1, bank.LIMIT))
    expect_error(lambda: dataset(15, 1024))
    print("Ledger OK. All prior hashes retained. Boundaries and overflow checked.")


def inputs():
    torch.set_num_threads(1)
    docs, held, protected = set(), set(), set()
    for lang, v in read(ROOT / "wiki-dev-4096.json")["sources"].items():
        for win in v["windows"]:
            held.add(lang + "wiki-" + win["article"].split("curid=")[1])
            ids = torch.tensor(win["ids"][17:], dtype=torch.int32)
            protected.add(ids.numpy().astype("<i4").tobytes())
    check(len(held) == len(protected) == 256)
    lead = {s[:4] for s in protected}
    used, counts, fresh = set(), Counter(), set()
    records = index()
    work = [(w, 0) for w in range(1, 16)]
    work.extend((1, k) for k in range(1, len(BLOCKS) + 1))
    for w, b in work:
        new = b > len(bank.FIRST)
        path = (
            ROOT / "shards" / f"w{w}.sources.json"
            if b == 0
            else bank.FOLDER / f"c{BLOCKS[b - 1]}.sources.json"
        )
        refs = read(path)
        pairs = refs["sources_by_pair"]
        names = {s for pair in pairs for s in pair}
        check(len(pairs) == 4096 and not names.intersection(held))
        if new:
            check(set(refs["items"]) == names and not names.intersection(docs))
            fresh.update(names)
        else:
            docs.update(names)
        x = _load(w, b).view(4096, 2, 129).numpy().astype("<u4")
        before = sum(counts.values())
        for pair, ids in zip(pairs, x, strict=True):
            check(len(pair) == 2)
            for lang, name, row in zip(("en", "he"), pair, ids, strict=True):
                raw = row.tobytes()
                stamp = sha(raw[4:])
                if new:
                    check(stamp not in used, "Repeated target window")
                    check(
                        name.startswith(
                            ("by-", "hewiki-")
                            if lang == "he"
                            else ("edition-", "enwiki-")
                        )
                    )
                    check(refs["items"][name]["language"] == lang)
                    counts[name.split("-")[0]] += 128
                used.add(stamp)
                check(
                    not any(
                        raw[i : i + 128] in protected
                        for i in range(0, len(raw) - 127, 4)
                        if raw[i : i + 4] in lead
                    ),
                    "Development targets found in training",
                )
        if new:
            entry = records[b - 1]
            books = (
                sum(q.startswith(("by-", "edition-")) for p in pairs for q in p) * 128
            )
            check(sum(counts.values()) - before == entry["targets"] == 1048576)
            check(books == entry["book_targets"] > 524288)
            if BLOCKS[b - 1] == 33:
                check(len(fresh) == 25115)
                check(counts["by"] + counts["edition"] == 9404416)
                docs.update(fresh)
                fresh.clear()
    check(
        counts["by"] + counts["hewiki"]
        == counts["edition"] + counts["enwiki"]
        == 7340032 + len(bank.WEEK) * 524288
    )
    check(sum(counts.values()) == len(bank.ADDED) * 1048576)
    print(
        "Inputs OK.",
        len(work),
        "shards,",
        sum(counts.values()),
        "additional targets,",
        dict(counts),
    )


if __name__ == "__main__":
    boundaries()
    inputs()
