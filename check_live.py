"""Offline concurrency fixtures. No GitHub access and no training budget."""

from __future__ import annotations

import io
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import live
import live_ledger
from fiveio import canonical, sha
from live_ledger import PAGE, REF, Ledger, Remote, git, pages


def origin():
    return {
        "protocol": "bilingual-direct-v1",
        "source": "3" * 64,
        "weights": "1" * 64,
        "optimizer": "2" * 64,
        "step": 866,
        "targets": 880640,
        "seen": {str(i): 0 for i in range(1, 16)},
        "limits": {str(i): 1024 for i in range(1, 16)},
    }


def event(log, w, n=1):
    stamp = canonical([log.tip, w, n])
    return {
        "parent": log.tip,
        "ranks": [w],
        "steps": n,
        "weights": sha(b"w" + stamp),
        "optimizer": sha(b"o" + stamp),
        "loss": 7.2,
        "layers": 28,
        "changed": 10,
        "kernel": "native-full-4",
    }


def expect_error(fn):
    try:
        fn()
    except (ValueError, RuntimeError, TypeError):
        return
    raise RuntimeError("Invalid test case accepted")


def check_delays(tmp):
    # The remote path is never contacted. Simulate delayed transport and
    # hard denials separately, with a clock stub so the test remains fast.
    ok = subprocess.CompletedProcess(["git"], 0, b"ok", b"")
    flaky = subprocess.CompletedProcess(["git"], 128, b"", b"HTTP 503")
    args = (tmp, "fetch", "--quiet", live_ledger.REMOTE, REF)
    with (
        patch.object(
            live_ledger.subprocess, "run", side_effect=[flaky] * 4 + [ok]
        ) as run,
        patch.object(live_ledger.time, "sleep") as delay,
    ):
        assert git(*args) == b"ok" and run.call_count == 5
        assert (
            tuple(c.args[0] for c in delay.call_args_list) == live_ledger.RETRY_DELAYS
        )
    with (
        patch.object(live_ledger.subprocess, "run", return_value=flaky) as run,
        patch.object(live_ledger.time, "sleep") as delay,
    ):
        expect_error(lambda: git(*args))
        assert run.call_count == 5 and delay.call_count == 4
    for status in (b"HTTP 401", b"HTTP 403", b"HTTP 429", b"Permission denied"):
        denied = subprocess.CompletedProcess(["git"], 128, b"", status)
        with (
            patch.object(live_ledger.subprocess, "run", return_value=denied) as run,
            patch.object(live_ledger.time, "sleep") as delay,
        ):
            expect_error(lambda: git(*args))
            assert run.call_count == 1 and delay.call_count == 0
    print(
        "Temporary network failure recovery, bounded retry and permission checks passed."
    )


def exercise(tmp):
    remote = tmp / "origin"
    remote.mkdir()
    git(remote, "init", "--bare", "-q")
    a, b, c = [Remote(tmp / q, origin(), local_fixture=remote) for q in "abc"]
    r0, l0 = a.initialize()
    expect_error(b.initialize)
    assert live.names("w03") == [3] and live.names("קלוד,G06") == [2, 6]
    expect_error(lambda: live.names("3,w03"))
    expect_error(lambda: live.names("w16"))
    with (
        patch.object(live, "contract", origin),
        patch.object(
            live,
            "Remote",
            lambda path, parent: Remote(path, parent, local_fixture=remote),
        ),
        redirect_stdout(io.StringIO()) as out,
    ):
        live.main(SimpleNamespace(status=True, name=""))
    published = json.loads(out.getvalue())
    assert (
        published["revision"] == r0
        and published["phase"] == "published"
        and published["step"] == 866
    )

    assert b.read()[0] == r0
    trials = [event(l0, w) for w in (2, 3)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(k.submit, r0, l0, q)
            for k, q in zip([a, b], trials, strict=True)
        ]
        results = [f.result() for f in futures]
    assert sum(x[2] for x in results) == 1
    r1, l1 = c.read(l0)
    assert l1.step == 867 and l1.targets == 881664
    who = 2 if l1.seen["2"] == 0 else 3
    # A stale computation is never promoted. Recompute on the new parent.
    r2, l2, ok = c.submit(r1, l1, event(l1, who))
    assert ok and l2.step == 868 and l2.targets == 882688
    assert a.read(l2)[0] == b.read(l2)[0] == r2
    assert l2.seen["2"] == l2.seen["3"] == 1
    # Retry when a push succeeded but the acknowledgement was lost.
    _, duplicate, ok = a.submit(r0, l0, l1.events[0])
    assert ok and duplicate.step == 868 and duplicate.body == l2.body
    expect_error(lambda: c.submit(r2, l2, trials[0]))
    checks = [
        {"ranks": [2, 2]},
        {"ranks": [3, 2]},
        {"ranks": [0]},
        {"ranks": [16]},
        {"ranks": [True]},
        {"steps": 0},
        {"steps": -1},
        {"steps": 129},
        {"steps": True},
        {"layers": 27},
        {"loss": float("inf")},
        {"loss": 0},
        {"weights": l2.weights},
        {"optimizer": l2.optimizer},
        {"weights": ".*"},
        {"kernel": "some program"},
        {"execute": "never"},
        {"parent": "0" * 64},
        {"changed": 0},
    ]
    for override in checks:
        bad = {**event(l2, 2), **override}
        expect_error(lambda bad=bad: Ledger(origin(), l2.body).advance(bad))
    expect_error(lambda: Ledger(origin(), l2.body + b"{}\n"))
    expect_error(lambda: Ledger(origin(), l2.body + l2.body))
    expect_error(lambda: Ledger(origin(), l2.body[:-1]))
    expect_error(lambda: Ledger(origin(), l2.body + b'{"step":1,"step":2}\n'))
    assert c.read()[0] == r2
    # The sample count is global, whereas the optimizer advances once per group.
    group = event(l2, 4, 3)
    group["ranks"] = [4, 5, 6]
    _, l3, ok = c.submit(r2, l2, group)
    assert ok and l3.step == 871 and l3.targets == 882688 + 9 * 1024
    assert l3.seen["4"] == l3.seen["5"] == l3.seen["6"] == 3
    assert l3.remaining([2, 4, 9]) == 1021
    assert not l1.extension_of(l3)
    # No stray branch, user checkout or main updated.
    assert git(remote, "for-each-ref", "--format=%(refname)").decode().splitlines() == [
        REF
    ]
    assert int(git(remote, "rev-list", "--count", REF)) == 4
    assert (
        json.loads(git(remote, "cat-file", "blob", REF + ":state.json")) == l3.state()
    )
    # Sealed pages are immutable even when the tail rolls over. A cold
    # reader reconstructs the same exact byte stream from all pages.
    log = l3.fork()
    while len(log.events) < PAGE * 2:
        log.advance(event(log, 7))
    assert len(l3.events) == 3 and log.seen["7"] == 2 * PAGE - 3
    current = git(remote, "rev-parse", REF).strip().decode()
    page_rev, latest, ok = c._push(current, log)
    assert ok and pages(log)["events.jsonl"] == b""
    check_same = Remote(tmp / "guest", origin(), local_fixture=remote)
    rev2, reloaded = check_same.read(l3)
    assert rev2 == page_rev and latest.body == reloaded.body
    _, final, ok = check_same.submit(rev2, reloaded, event(reloaded, 8))
    assert (
        ok and pages(final)["events-000001.jsonl"] == pages(log)["events-000001.jsonl"]
    )
    assert a.read(log)[1].body == final.body
    # No proposal should be lost on a transient RPC failure. If the server
    # committed but the response was lost, reading the remote confirms it once.
    rev, log = a.read()
    for lose_ack in (False, True):
        calls = []

        def interrupted(where, *args, lose_ack=lose_ack, calls=calls, **kw):
            if args[0] == "push":
                calls.append(args[-1])
                if len(calls) == 1:
                    if lose_ack:
                        git(where, *args, **kw)
                        raise subprocess.TimeoutExpired(["git", "push"], 1)
                    return subprocess.CompletedProcess(
                        ["git"], 128, b"", b"RPC failed: HTTP 503"
                    )
            return git(where, *args, **kw)

        step = log.step
        with patch.object(live_ledger, "git", interrupted):
            rev, log, ok = a.submit(rev, log, event(log, 9))
        assert ok and log.step == step + 1 and len(calls) == (1 if lose_ack else 2)
        assert len(set(calls)) == 1 and c.read()[1].body == log.body
    assert not live_ledger.transient(
        subprocess.CompletedProcess(["git"], 128, b"", b"HTTP 403")
    )
    print("Sealed pages, tail rollover and fresh-reader reconstruction OK")
    print(
        "CAS collision, retry, interrupted acknowledgements, group accounting, and",
        len(checks) + 4,
        "rejections OK",
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable checks")
    with tempfile.TemporaryDirectory() as d:
        check_delays(Path(d))
        exercise(Path(d))
