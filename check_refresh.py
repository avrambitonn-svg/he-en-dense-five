"""Transport-only fixtures. A new publication during replay or after refresh."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import live
from check_live import event, origin
from fiveio import check
from live_ledger import Ledger, Remote, git


def exercise(folder):
    base = origin()
    repo = folder / "fixture.git"
    repo.mkdir()
    git(repo, "init", "-q", "--bare")
    a = Remote(folder / "a", base, local_fixture=repo)
    b = Remote(folder / "b", base, local_fixture=repo)
    a.initialize()
    rev, chain = a.read()
    # The reader was behind by 31 positions since a prior checkpoint.
    rev, chain, ok = a.submit(rev, chain, event(chain, 1, 31))
    check(ok)
    local = Ledger(base, chain.body)
    link = live.Link.__new__(live.Link)
    link.group = False
    link.repo = b
    link.rank = 0
    snapshots = []
    checked = []
    dest = folder / "confirmed"

    def save(net, opt, model):
        snapshots.append(model.step)

    def run(net, opt, prior, ranks, n, kernel, where):
        checked.append((ranks, n))
        return event(prior, ranks[0], n)

    def refresh(rev, lag):
        return live.after_replay(
            link, rev, local, None, None, folder, lag, 32, save, dest
        )

    with patch.object(live, "run_segment", side_effect=run):
        # No move requires no numerical replay or additional local write.
        check(refresh(rev, 31) == (rev, 31) and not dest.exists() and not checked)
        # New work before refresh, at a checkpoint boundary.
        rh, nextlog, ok = a.submit(rev, chain, event(chain, 3))
        check(ok)
        moved, lag = refresh(rev, 31)
        check(moved == rh and lag == 0 and snapshots == [base["step"] + 32])
        check(checked == [([3], 1)] and dest.read_bytes() == nextlog.body)
        check(local.state() == nextlog.state() and local.seen["2"] == 0)
        # Same-rank credit reduces the remaining work after a refresh.
        rh2, log2, ok = a.submit(rh, nextlog, event(nextlog, 2, 4))
        check(ok)
        moved, lag = refresh(rh, 0)
        check(moved == rh2 and lag == 4 and local.remaining([2]) == 1020)
        # Another race after the read must still lose the original CAS.
        proposal = event(local, 2)
        r3, log3, ok = a.submit(rh2, log2, event(log2, 4))
        check(ok)
        current, seen, accepted = link.head(local, moved, proposal)
        check(not accepted and current == r3 and seen.state() == log3.state())
        check(seen.seen["2"] == 4 and local.seen["4"] == 0)
        check(seen.targets == base["targets"] + 37 * 1024)
    print(
        "Unchanged head, pre/post refresh races, same-rank remainder and save interval passed."
    )


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        exercise(Path(tmp))
