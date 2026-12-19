"""Small, append-only model transactions on a dedicated Git ref.

Git transports plain data only. Never check out, import, or execute a remote tree.
Readers retain a verified local prefix. Writes are ordinary fast-forwards with
the exact head used for training as their sole parent.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import time
from copy import copy
from pathlib import Path

from fiveio import BASE, canonical, check, sha

import live_course as course

BRANCH = "live/866-v1"
REF = "refs/heads/" + BRANCH
REMOTE = BASE + ".git"
UNIT = 1024
MAX_BLOCK = 128
MAX_BYTES = 64 << 20
PAGE = 64
PAGE_LIMIT = 2048 * PAGE
MAX_PAGES = 1536
RETRY_DELAYS = (2, 8, 30, 90)
KEYS = {
    "parent",
    "ranks",
    "steps",
    "weights",
    "optimizer",
    "loss",
    "layers",
    "changed",
    "kernel",
}
KERNELS = ("native-full-4", "native-chunk8-4", "native-chunk128-4")


def hexdigest(s, length=64):
    return (
        type(s) is str and re.fullmatch("[a-f0-9]{" + str(length) + "}", s) is not None
    )


def positive(n, cap):
    return type(n) is int and 0 < n <= cap


def identity(v):
    return sha(canonical(v))


class Ledger:
    """Derive local source offsets and total targets instead of trusting counters."""

    def __init__(self, origin, body=b""):
        check(type(body) is bytes and len(body) <= MAX_BYTES)
        check(
            set(origin)
            == {
                "protocol",
                "source",
                "weights",
                "optimizer",
                "step",
                "targets",
                "seen",
                "limits",
            }
        )
        check(origin["protocol"] == "bilingual-direct-v1")
        check(all(hexdigest(origin[k]) for k in ("source", "weights", "optimizer")))
        check(positive(origin["step"], 10**9) and positive(origin["targets"], 10**12))
        keys = {str(i) for i in range(1, 16)}
        check(set(origin["seen"]) == set(origin["limits"]) == keys)
        check(
            all(
                positive(origin["limits"][i], 16384)
                and type(origin["seen"][i]) is int
                and 0 <= origin["seen"][i] <= origin["limits"][i]
                for i in keys
            )
        )
        self.origin = origin
        self.tip = identity(origin)
        self.course = course.PIN if self.tip == course.ORIGIN else None
        self.weights = origin["weights"]
        self.optimizer = origin["optimizer"]
        self.seen = origin["seen"].copy()
        self.step = origin["step"]
        self.targets = origin["targets"]
        self.events = []
        self.body = body
        if body:
            check(body.endswith(b"\n"))
            for line in body.splitlines(keepends=True):
                check(len(line) < 2048)
                row = json.loads(line)
                check(
                    line == canonical(row), "Noncanonical or duplicate fields in event"
                )
                self._advance(row)

    def limit(self, worker):
        if self.course and worker == 1:
            return course.LIMIT
        return self.origin["limits"][str(worker)]

    def material(self, group, steps):
        if self.course and 1 in group and self.seen["1"] + steps > course.BOUNDARY:
            marker = {"reading_sha256": self.course}
            if self.seen["1"] + steps > course.WEEK_BOUNDARY:
                check(bool(course.WEEK_PIN), "Unknown extension")
                marker["week_sha256"] = course.WEEK_PIN
            return marker
        return {}

    def _advance(self, row):
        check(type(row) is dict and KEYS.issubset(row))
        check(row["parent"] == self.tip, "Forked, repeated or out-of-order update")
        group = row["ranks"]
        check(
            type(group) is list
            and 1 <= len(group) <= 15
            and all(positive(i, 15) for i in group)
        )
        check(group == sorted(set(group)), "Duplicate or unordered participants")
        steps = row["steps"]
        check(positive(steps, MAX_BLOCK) and row["kernel"] in KERNELS)
        material = self.material(group, steps)
        check(
            set(row) == KEYS.union(material)
            and all(row[k] == v for k, v in material.items()),
            "Unexpected or missing reading manifest",
        )
        check(
            type(row["layers"]) is int
            and row["layers"] == 28
            and positive(row["changed"], 1543714304)
        )
        check(
            type(row["loss"]) in (float, int)
            and 0 < row["loss"] < 1.0e6
            and math.isfinite(row["loss"])
        )
        for k in ("weights", "optimizer"):
            check(
                hexdigest(row[k]) and row[k] != getattr(self, k),
                "Missing model or optimizer update",
            )
        for worker in group:
            k = str(worker)
            check(self.seen[k] + steps <= self.limit(worker), "Out of assigned data")
        self.step += steps
        self.targets += UNIT * len(group) * steps
        for w in group:
            self.seen[str(w)] += steps
        self.weights = row["weights"]
        self.optimizer = row["optimizer"]
        self.tip = identity(row)
        self.events.append(row)

    def advance(self, event):
        line = canonical(event)
        check(len(line) < 2048 and len(self.body) + len(line) <= MAX_BYTES)
        self._advance(event)
        self.body += line

    def fork(self):
        """Make a speculative child without reparsing every accepted update."""
        child = copy(self)
        child.seen = self.seen.copy()
        child.events = self.events.copy()
        return child

    def remaining(self, ranks):
        return min(self.limit(w) - self.seen[str(w)] for w in ranks)

    def state(self):
        return {
            "protocol": self.origin["protocol"],
            "origin": identity(self.origin),
            "tip": self.tip,
            "updates": len(self.events),
            "sealed_pages": len(self.events) // PAGE,
            "events_on_last_page": len(self.events) % PAGE,
            "step": self.step,
            "targets": self.targets,
            "seen": self.seen.copy(),
            "weights": self.weights,
            "weight_format": "tensor-tree-sha256-v1"
            if self.events
            else "safetensors-sha256",
            "optimizer_format": "tensor-tree-sha256-v1",
            "optimizer": self.optimizer,
            "events_sha256": sha(self.body),
        }

    def extension_of(self, prior):
        return self.origin == prior.origin and self.body.startswith(prior.body)


def transient(p):
    """Do not retry permission denials, rate limits or non-fast-forwards."""
    if p is None:
        return True
    if not p.returncode:
        return False
    detail = (p.stderr or b"").lower()
    denied = (
        b"authentication",
        b"permission",
        b"denied",
        b"401",
        b"403",
        b"429",
        b"rate limit",
        b"non-fast-forward",
        b"rejected",
        b"not found",
    )
    if any(word in detail for word in denied):
        return False
    return p.returncode == 128 or any(
        word in detail
        for word in (
            b"timed out",
            b"connection reset",
            b"unable to access",
            b"rpc failed",
            b"early eof",
            b"unexpected disconnect",
            b"502",
            b"503",
            b"504",
        )
    )


def git(where, *args, data=None, allow_error=False, timeout=100):
    # No remote credentials appear in the command or in application logs.
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_NO_REPLACE_OBJECTS": "1"}
    for k in (
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_COMMON_DIR",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    ):
        env.pop(k, None)
    helper = []
    if REMOTE in args and shutil.which("gh") and not os.environ.get("GIT_CONFIG_COUNT"):
        # Use the machine's existing GitHub CLI session as a fallback. Do
        # not change global Git settings or print credentials.
        helper = ["-c", "credential.https://github.com.helper=!gh auth git-credential"]
    readonly = args[0] in ("fetch", "ls-remote") or "--dry-run" in args
    attempts = 1 + len(RETRY_DELAYS) if readonly and REMOTE in args else 1
    for n in range(attempts):
        if n:
            time.sleep(RETRY_DELAYS[n - 1])
        try:
            p = subprocess.run(
                [
                    "git",
                    "-c",
                    "user.name=Shared training",
                    "-c",
                    "user.email=train@localhost",
                    "-c",
                    "core.hooksPath=/dev/null",
                    "-c",
                    "gc.auto=0",
                    "-c",
                    "commit.gpgsign=false",
                    *helper,
                    *args,
                ],
                input=data,
                check=False,
                cwd=where,
                env=env,
                capture_output=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            if n + 1 == attempts:
                raise
            continue
        if not transient(p):
            break
    if not allow_error:
        check(
            p.returncode == 0,
            f"Git {args[0]} failed ({p.returncode}). Check network and repository permissions.",
        )
        return p.stdout
    return p


def pages(log):
    lines = log.body.splitlines(keepends=True)
    sealed = len(lines) // PAGE
    check(len(lines) == len(log.events) and sealed <= MAX_PAGES)
    result = {
        f"events-{i:06d}.jsonl": b"".join(lines[i * PAGE : (i + 1) * PAGE])
        for i in range(sealed)
    }
    result["events.jsonl"] = b"".join(lines[sealed * PAGE :])
    return result


def progress(log):
    """A readable, derived view. The log is the only source of the counters."""
    added = log.targets - log.origin["targets"]
    before = log.origin["targets"] - UNIT * sum(log.origin["seen"].values())
    assert before + UNIT * sum(log.seen.values()) == log.targets
    labels = ["אופק", "קלוד", "w03", "נועה", "אורי"] + [
        f"G{k:02d}" for k in range(6, 16)
    ]
    recent = (
        ", ".join(labels[i - 1] for i in log.events[-1]["ranks"])
        if log.events
        else "נקודת ההתחלה"
    )
    lines = [
        "# מצב המודל המשותף",
        "",
        f"**צעד {log.step:,} · {log.targets:,} טוקני מטרה באימון מלא**",
        "",
        f"מאז פתיחת הענף נוספו {added:,} מטרות. העדכון האחרון הגיע מהחלק של {recent}."
        if log.events
        else "זוהי נקודת ההתחלה. עדיין לא התקבל עדכון נוסף.",
        "",
        f"ההתקדמות ליעד של 212 מיליארד היא {100 * log.targets / 212_000_000_000:.6f}%. זהו מדד לכמות האימון. איכות התשובות נמדדת בנפרד.",
        "",
        "הספירה כוללת רק מטרות שנכללו בגרסה המשותפת של כל 28 השכבות וטבלת המילים. ניסיון שנדחה, שחזור של אותו צעד ודוח מעובד עצמאי אינם מוסיפים מטרות.",
        "",
        "## כמה תרם כל חלק לגרסה הזאת",
        "",
        "| חלק | מספר עובד | מטרות שנכללו | מטרות שנותרו בהקצאה הנוכחית |",
        "|---|---:|---:|---:|",
    ]
    for i, name in enumerate(labels, 1):
        n = log.seen[str(i)]
        # The original dashboard is itself hashed and checked on every read.
        # Show the extra quota once its first signed update is part of history.
        limit = log.origin["limits"][str(i)]
        active = log.limit(i) if n > limit else limit
        if i == 1 and log.course and n <= course.WEEK_BOUNDARY:
            # Preserve dashboards of clients that only knew c20 to c33.
            active = min(active, course.WEEK_BOUNDARY)
        left = active - n
        lines.append(f"| {name} | {i} | {n * UNIT:,} | {left * UNIT:,} |")
    lines += [
        "",
        f"עוד {before:,} מטרות נלמדו לפני חלוקת העבודה. הן כבר כלולות במספר שבראש העמוד. יתרה אפסית פירושה שהמקטע שהוקצה הסתיים. היעד ארוך הטווח לעובד הוא מיליארד מטרות.",
        "",
        "אפס בעמודת התרומה אינו אומר שהמחשב כבוי. ייתכן שהוא מאמן עותק נפרד או משלים פערים. הנתונים כאן מבוססים על יומן הפרסומים. אפשר לאמת אותם בשחזור עצמאי.",
        "",
        "[השוואה ל־Qwen בצעד 1,890](https://github.com/avrambitonn-svg/he-en-dense-five/blob/main/reports/step-1890.md) · [הוראות לעובדים](https://github.com/avrambitonn-svg/he-en-dense-five/blob/main/LIVE.md) · [תיאום עם הצוות](https://github.com/avrambitonn-svg/he-en-dense-five/issues/2) · [נתונים לקריאה אוטומטית](state.json)",
        "",
    ]
    return "\n".join(lines).encode()


class Remote:
    """Fetch bounded data blobs only. A successful push has an issued commit ID."""

    def __init__(self, where, origin, *, local_fixture=None):
        self.origin = origin
        self.where = Path(where)
        self.url = REMOTE
        self.sealed = {}
        self.last = None
        if local_fixture is not None:
            path = Path(local_fixture).resolve(strict=True)
            check(path.is_dir() and (path / "HEAD").is_file())
            self.url = str(path)
        self.where.mkdir(parents=True, exist_ok=True)
        if not (self.where / "HEAD").exists():
            check(not any(self.where.iterdir()))
            git(self.where, "init", "--bare", "-q")
        check(git(self.where, "rev-parse", "--is-bare-repository") == b"true\n")

    def _materialize(self, rev):
        check(hexdigest(rev, 40))
        listing = git(self.where, "ls-tree", "-l", rev).decode().splitlines()
        sealed = len(listing) - 3
        check(0 <= sealed <= MAX_PAGES)
        names = (
            ["README.md"]
            + [f"events-{i:06d}.jsonl" for i in range(sealed)]
            + [
                "events.jsonl",
                "state.json",
            ]
        )
        total = 0
        items = []
        for name, line in zip(names, listing, strict=True):
            match = re.fullmatch(
                r"100644 blob ([a-f0-9]{40}) +([0-9]+)\t" + re.escape(name), line
            )
            check(match is not None, "Unexpected tree entry")
            key, size = match[1].encode(), int(match[2])
            check(size <= (4096 if name == "state.json" else PAGE_LIMIT))
            total += size
            items.append((key, name, size))
        check(total <= MAX_BYTES + PAGE_LIMIT + 4096)
        # Read all verified-size blobs in one subprocess. No checkout or Git filters.
        data = git(
            self.where,
            "cat-file",
            "--batch",
            data=b"".join(key + b"\n" for key, _, _ in items),
        )
        pos = 0
        files = {}
        for key, name, size in items:
            header = key + b" blob " + str(size).encode() + b"\n"
            check(data.startswith(header, pos))
            pos += len(header)
            part = data[pos : pos + size]
            pos += size
            check(len(part) == size and data[pos : pos + 1] == b"\n")
            pos += 1
            if name.startswith("events-"):
                check(part.count(b"\n") == PAGE and part.endswith(b"\n"))
                self.sealed[sha(part)] = key
            files[name] = part
        check(pos == len(data) and files["events.jsonl"].count(b"\n") < PAGE)
        state = files.pop("state.json")
        dashboard = files.pop("README.md")
        log = Ledger(self.origin, b"".join(files.values()))
        check(canonical(log.state()) == state, "Invalid ledger summary")
        check(dashboard == progress(log), "Dashboard and ledger disagree")
        self.last = rev, state
        return log

    def read(self, prior=None):
        git(self.where, "fetch", "--no-tags", "--quiet", "--depth=1", self.url, REF)
        rev = git(self.where, "rev-parse", "FETCH_HEAD").decode().strip()
        log = self._materialize(rev)
        check(
            prior is None or log.extension_of(prior),
            "Remote history diverged. Refusing rollback.",
        )
        return rev, log

    def preflight(self, rev):
        """Reject a read-only machine before downloading multi-GB training inputs."""
        check(hexdigest(rev, 40))
        r = git(
            self.where,
            "push",
            "--dry-run",
            "--porcelain",
            self.url,
            rev + ":" + REF,
            allow_error=True,
        )
        if r.returncode:
            advanced = git(self.where, "ls-remote", "--heads", self.url, REF).split()
            check(
                advanced and advanced[0].decode() != rev,
                "Cannot publish. Use an authorized repository writer or --pull for read-only access.",
            )

    def _push(self, prev, record):
        files = {
            "README.md": progress(record),
            **pages(record),
            "state.json": canonical(record.state()),
        }
        entries = b""
        for filename, data in files.items():
            stamp = sha(data) if filename.startswith("events-") else None
            key = self.sealed.get(stamp)
            if key is None:
                key = git(self.where, "hash-object", "-w", "--stdin", data=data).strip()
                if stamp:
                    self.sealed[stamp] = key
            entries += b"100644 blob " + key + b"\t" + filename.encode() + b"\n"
        tree = git(self.where, "mktree", data=entries).decode().strip()
        ancestry = [] if prev is None else ["-p", prev]
        label = f"Shared step {record.step} | {record.targets} full targets"
        commit = (
            git(self.where, "commit-tree", tree, *ancestry, "-m", label)
            .decode()
            .strip()
        )
        check(hexdigest(commit, 40))
        for n in range(1 + len(RETRY_DELAYS)):
            # Only a transient failure with the same remote parent can reach
            # another iteration. Publish the identical commit even after a delay.
            if n and self.url == REMOTE:
                time.sleep(RETRY_DELAYS[n - 1])
            try:
                attempt = git(
                    self.where,
                    "push",
                    "--porcelain",
                    self.url,
                    commit + ":" + REF,
                    allow_error=True,
                )
            except subprocess.TimeoutExpired:
                attempt = None
            if attempt is not None and attempt.returncode == 0:
                self.last = commit, files["state.json"]
                return commit, record, True
            # Retry only the exact same immutable commit, only if the remote
            # still points to its parent. Never create a new step after a lost ACK.
            if prev is None and not git(
                self.where, "ls-remote", "--heads", self.url, REF
            ):
                check(transient(attempt), "Cannot create the shared branch")
                continue
            remote, seen = self.read()
            if seen.extension_of(record):
                return remote, seen, True
            if remote != prev:
                return remote, seen, False
            if not transient(attempt):
                # Emit a closed set of non-secret categories, never stderr or
                # credentials. An unrecognized refusal remains a hard stop.
                msg = (attempt.stderr + attempt.stdout).lower()
                label = next(
                    (
                        s.decode()
                        for s in (
                            b"rate limit",
                            b"429",
                            b"403",
                            b"401",
                            b"permission",
                            b"authentication",
                            b"remote rejected",
                            b"not found",
                            b"non-fast-forward",
                            b"denied",
                            b"rejected",
                        )
                        if s in msg
                    ),
                    "unspecified refusal",
                )
                raise ValueError(
                    f"Publication rejected. Git status {attempt.returncode}, {label}."
                )
        raise RuntimeError(
            "Publication not confirmed. Check the shared head before resuming."
        )

    def initialize(self):
        check(
            not git(self.where, "ls-remote", "--heads", self.url, REF),
            "Branch already exists",
        )
        rev, log, ok = self._push(None, Ledger(self.origin))
        check(ok)
        actual, seen = self.read(log)
        check(actual == rev or seen.extension_of(log))
        return actual, seen

    def submit(self, rev, prior, event):
        check(hexdigest(rev, 40) and prior.origin == self.origin)
        if self.last != (rev, canonical(prior.state())):
            actual = self._materialize(rev)
            check(actual.body == prior.body and actual.state() == prior.state())
        new = prior.fork()
        new.advance(event)
        current, log, ok = self._push(rev, new)
        check(log.extension_of(prior), "Unexpected remote rewrite")
        check(not ok or log.extension_of(new))
        return current, log, ok
