"""Train the one shared experimental ledger, or reconstruct its current head.

Standalone mode uses one ordinary Git fast-forward per transaction. Optional
trusted-network groups use the same ledger with a single gradient reduction
per parameter. A failed or stale transaction never advances a source cursor.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import signal
import time
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "4"
os.environ.update(
    OMP_WAIT_POLICY="PASSIVE",
    OPENBLAS_NUM_THREADS="1",
    OMP_MAX_ACTIVE_LEVELS="1",
    TOKENIZERS_PARALLELISM="false",
    RAYON_NUM_THREADS="1",
)

from filelock import FileLock

from fiveio import CACHE, ROOT, atomic, check, read
from live_course import LIMIT
from live_inputs import contract, dataset
from live_ledger import KERNELS, MAX_BYTES, Ledger, Remote, hexdigest, identity


def show(**data):
    print(
        json.dumps(data, allow_nan=False, ensure_ascii=False, sort_keys=True),
        flush=True,
    )


def names(text):
    known = read(ROOT / "workers.json")["workers"]
    mapping = {n: q["id"] for n, q in known.items()}
    mapping.update({str(v): v for v in mapping.values()})
    mapping.update({f"w{v:02d}": v for v in mapping.values()})
    q = text.split(",")
    check(all(w in mapping for w in q), "Use your assigned name or number")
    roles = [mapping[w] for w in q]
    check(roles == sorted(set(roles)), "List each worker once in increasing ID order")
    return roles


def layout(kernel):
    from dense_loss import PartitionedLoss

    check(kernel in KERNELS)
    return (
        None
        if kernel == KERNELS[0]
        else PartitionedLoss(8 if kernel == KERNELS[1] else 128)
    )


def signature(net, opt):
    from live_store import optimizer_hash, weights_hash

    return weights_hash(net), optimizer_hash(opt.state)


def optimizer(state):
    from dense_fast import Native

    info = read(ROOT / "training.json")
    check(
        info["peak_lr"] == 0.00006
        and info["threads"] == 4
        and info["update"] == "native-v1"
    )
    return Native(
        threads=4, seed=info["optimizer_seed"], block=info["chunk"], states=state
    )


def run_segment(
    net, opt, log, ranks, count, kernel, where, rank=None, *, observer=None
):
    """rank=None is a single-machine reconstruction of an already accepted event."""
    import torch
    import torch.distributed as dist

    from live_groups import Group, agree, replay_group
    from paged_cpu import Paged
    from train import MODEL_SIZE, step

    check(0 < count <= log.remaining(ranks))
    objective = layout(kernel)
    collective = len(ranks) > 1 and rank is not None
    reducer = Group(opt) if collective else opt
    losses = []
    minimum = 1543714304
    for i in range(count):
        cpu0, clock0 = time.process_time(), time.perf_counter()
        j = log.step + i + 1
        if rank is None and len(ranks) > 1:
            rows = [dataset(w, log.seen[str(w)] + i) for w in ranks]
            loss = replay_group(net, opt, rows, j, 0.00006, objective, where)
            counts = [
                sum(
                    x["changed"]
                    for key, x in opt.trace.items()
                    if key.startswith(f"blocks.{k}.")
                )
                for k in range(28)
            ]
            check(min(counts) > 0 and opt.trace["emb.weight"]["changed"] > 0)
            least = min(counts)
        else:
            w = ranks[0 if rank is None else rank]
            batch = dataset(w, log.seen[str(w)] + i)
            if isinstance(net, Paged):
                result = net.step(reducer, batch, j, objective, 0.00006)
                check(result["targets"] == 1024 and net.count() == MODEL_SIZE)
            else:
                result = step(net, reducer, batch, j, objective, 0.00006)
            loss = result["loss"]
            least = result["least_changes"]
            if collective:
                value = torch.tensor([loss], dtype=torch.float64)
                dist.all_reduce(value)
                loss = float(value.item() / len(ranks))
        losses.append(loss)
        minimum = min(minimum, least)
        if observer is not None:
            observer(
                j,
                i,
                loss,
                least,
                opt.trace,
                time.process_time() - cpu0,
                time.perf_counter() - clock0,
            )
        if rank in (0, None):
            show(
                phase="replay" if rank is None else "computed",
                step=j,
                loss=round(loss, 6),
                valid_targets=1024 * len(ranks),
                committed=False,
            )
    if isinstance(net, Paged) and (rank is not None or len(ranks) == 1):
        from live_fingerprint import optimizer_hash

        # The final pass hashed each updated tensor before eviction. Each
        # scratch read checks the file again, including on local snapshot.
        weights, state = result["weights"], optimizer_hash(opt.state)
    else:
        weights, state = signature(net, opt)
    event = {
        **log.material(ranks, count),
        "parent": log.tip,
        "ranks": ranks,
        "steps": count,
        "weights": weights,
        "optimizer": state,
        "loss": sum(losses) / len(losses),
        "layers": 28,
        "changed": minimum,
        "kernel": kernel,
    }
    if collective:
        agree(identity(event))
    return event


def catch_up(net, opt, local, latest, where, interval, save, since_save=0):
    """Only accept actual locally reproduced model and moment digests."""
    check(latest.extension_of(local))
    check(0 <= since_save < interval)
    for row in latest.events[len(local.events) :]:
        result = run_segment(
            net, opt, local, row["ranks"], row["steps"], row["kernel"], where
        )
        check(
            all(row[k] == result[k] for k in ("weights", "optimizer", "changed")),
            "Replay mismatch. Use the original CPU/software configuration or a verified shared checkpoint. No fork published.",
        )
        local.advance(row)
        since_save += row["steps"]
        if since_save >= interval:
            save(net, opt, local)
            since_save = 0
    check(local.state() == latest.state())
    return since_save


def after_replay(link, rev, model, net, opt, where, lag, interval, save, seen_path):
    """Bound the refresh to one read. A later race still goes through submit."""
    before = model.step
    current, latest, accepted = link.head(model)
    check(not accepted and latest.extension_of(model))
    if current == rev:
        check(latest.state() == model.state())
    if latest.step > before:
        lag = catch_up(net, opt, model, latest, where, interval, save, lag)
        atomic(seen_path, model.body)
    show(phase="refresh_after_replay", loaded=before, step=model.step, credited=0)
    return current, lag


class Link:
    def __init__(self, where, origin, ranks, *, stages=False):
        self.rank = 0
        self.group = stages or len(ranks) > 1
        self.origin = origin
        if self.group:
            import torch.distributed as dist

            from live_groups import agree

            check(
                int(os.environ.get("WORLD_SIZE", "0")) == (2 if stages else len(ranks)),
                "A group requires a trusted torchrun session with one rank per worker",
            )
            dist.init_process_group("gloo", timeout=timedelta(hours=6))
            self.rank = dist.get_rank()
            agree(identity({"origin": origin, "ranks": ranks, "stages": stages}))
        else:
            check(
                int(os.getenv("WORLD_SIZE", "1")) == 1,
                "A multi-rank launch needs all worker IDs",
            )
        self.repo = Remote(where / "ledger.git", origin) if self.rank == 0 else None

    def head(self, prior, rev=None, event=None):
        if self.rank == 0:
            if event is None:
                current, latest = self.repo.read(prior)
                ok = False
            else:
                current, latest, ok = self.repo.submit(rev, prior, event)
            if not self.group:
                return current, latest, ok
            packet = current.encode() + bytes([int(ok)]) + latest.body
        else:
            packet = None
        from live_groups import broadcast

        raw = broadcast(packet, MAX_BYTES + 41)
        current = raw[:40].decode()
        latest = Ledger(self.origin, raw[41:])
        check(
            hexdigest(current, 40) and raw[40] in (0, 1) and latest.extension_of(prior)
        )
        ok = bool(raw[40])
        if ok:
            check(event is not None and latest.events[len(prior.events)] == event)
        return current, latest, ok

    def halt(self, stop):
        if self.group:
            import torch
            import torch.distributed as dist

            flag = torch.tensor(int(stop), dtype=torch.int32)
            dist.all_reduce(flag)
            return bool(flag.item())
        return stop

    def close(self):
        if self.group:
            import torch.distributed as dist

            dist.destroy_process_group()


def work(args, where, ranks, link, prior, pages):
    import torch
    import torch.distributed as dist

    from fetch import fetch
    from live_store import LOCAL, restore, snapshot, starting
    from paged_cpu import Paged
    from recent_snapshot import obtain, select

    torch.set_num_threads(4)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    check(
        torch.__version__.split("+")[0] == "2.8.0",
        "Install the recorded PyTorch CPU version 2.8.0",
    )
    t0 = time.monotonic()
    seen_path = where / "confirmed.jsonl"
    local_path = where / LOCAL
    rev, head, _ = link.head(prior)
    if not args.pull and link.rank == 0:
        link.repo.preflight(rev)
    show(
        phase="head", revision=rev, step=head.step, targets=head.targets, seen=head.seen
    )
    anchor_seen = tuple(head.seen[str(w)] for w in ranks)
    want = min(args.steps or head.remaining(ranks), head.remaining(ranks))
    check(
        args.pull or want > 0,
        "No remaining data in this allocation. Choose --pull to read the model.",
    )
    if link.group:
        from live_groups import agree

        agree(
            identity(
                {
                    "steps": want,
                    "every": args.every,
                    "kernel": args.kernel,
                    "save": args.save_every,
                    "pull": args.pull,
                }
            )
        )

    def save(net, opt, log):
        item = snapshot(local_path, args.cache, net, opt.state, log)
        show(phase="snapshot", **item)

    def load(current):
        mode = getattr(args, "memory", "full")
        check(mode in ("full", "recompute", "disk"))
        into = None
        if mode != "full":
            into = pages.enter_context(Paged(where if mode == "disk" else None))
        if local_path.exists():
            net, state, local = restore(local_path, args.cache, current, into=into)
        elif recent is not None:
            net, state, local = restore(archive, args.cache, current, into=into)
            check(local.state() == recent[1].state())
            show(
                phase="snapshot_start",
                step=local.step,
                targets=local.targets,
                credited=0,
            )
        else:
            net, state, local = starting(args.cache, current.origin, into=into)
        opt = optimizer(state)
        behind = local.step < current.step
        lag = catch_up(net, opt, local, current, where, args.save_every, save)
        atomic(seen_path, local.body)
        return net, opt, local, lag, behind

    recent = (
        None
        if local_path.exists()
        else select(head, from_origin=getattr(args, "from_origin", False))
    )
    with FileLock(str(args.cache.absolute()) + ".fetch.lock", timeout=7200):
        fetch(ranks[0], args.cache)
        if recent is not None:
            archive = obtain(args.cache, recent)
        elif not local_path.exists():
            from live_inputs import DOC, get_anchor

            get_anchor(args.cache, read(DOC))
    signals = []

    def pause(*unused):
        signals.append(True)

    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, pause)
    net, opt, model, lag, loaded_behind = load(head)
    refresh = not args.pull and link.halt(loaded_behind)
    collisions = 0
    while not args.pull:
        remaining = min(
            want - (model.seen[str(w)] - n)
            for w, n in zip(ranks, anchor_seen, strict=True)
        )
        if remaining <= 0 or link.halt(bool(signals) or (where / "STOP").exists()):
            break
        if refresh:
            rev, lag = after_replay(
                link, rev, model, net, opt, where, lag, args.save_every, save, seen_path
            )
            refresh = False
            continue
        if link.group:
            agree(identity(model.state()))
        n = min(args.every if collisions == 0 else 1, remaining)
        proposal = run_segment(net, opt, model, ranks, n, args.kernel, where, link.rank)
        current, new, ok = link.head(model, rev, proposal)
        if ok:
            model.advance(proposal)
            atomic(seen_path, model.body)
            lag += n
            collisions = 0
            show(
                phase="accepted",
                revision=current,
                step=model.step,
                targets=model.targets,
                weights=model.weights,
                optimizer=model.optimizer,
                ranks=ranks,
                credited=1024 * len(ranks) * n,
            )
            if lag >= args.save_every:
                save(net, opt, model)
                lag = 0
            if new.body != model.body:
                lag = catch_up(net, opt, model, new, where, args.save_every, save, lag)
                atomic(seen_path, model.body)
        else:
            show(
                phase="retry_on_new_parent",
                discarded_steps=n,
                credited=0,
                revision=current,
            )
            # The stale RAM copy has no authority. Keep the last good local file.
            pages.close()
            del net, opt
            gc.collect()
            net, opt, model, lag, loaded_behind = load(new)
            refresh = link.halt(loaded_behind)
            collisions += 1
        rev = current
    if lag or not local_path.exists():
        save(net, opt, model)
    if link.group:
        dist.barrier()
    show(
        phase="verified_local_copy",
        step=model.step,
        targets=model.targets,
        tip=model.tip,
        elapsed_seconds=round(time.monotonic() - t0, 3),
        file=str(local_path),
    )


def main(args):
    check(__debug__, "Run Python without -O")
    os.umask(0o077)
    origin = contract()
    if args.status:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            rev, head = Remote(Path(tmp), origin).read()
            show(phase="published", revision=rev, **head.state())
        return
    check(args.name, "Specify the assigned worker name")
    selected = names(args.name)
    if args.pull:
        check(len(selected) == 1)
    check(
        0 <= args.steps <= LIMIT
        and 1 <= args.every <= 128
        and 1 <= args.save_every <= 1024
    )
    rank = int(os.environ.get("RANK", "0"))
    check(0 <= rank < len(selected))
    args.cache = args.cache.resolve()
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    where = args.work.resolve() / f"rank-{selected[rank]:02d}"
    where.mkdir(parents=True, exist_ok=True)
    with FileLock(where / "local.lock", timeout=0):
        seen = where / "confirmed.jsonl"
        prior = Ledger(origin, seen.read_bytes() if seen.exists() else b"")
        link = Link(where, origin, selected)
        try:
            with ExitStack() as pages:
                work(args, where, selected, link, prior, pages)
        finally:
            link.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", nargs="?", default="")
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--work", type=Path, default=ROOT / "work" / "direct")
    p.add_argument(
        "--steps",
        type=int,
        default=0,
        help="Additional local steps. Default is all remaining assigned data.",
    )
    p.add_argument(
        "--every", type=int, default=1, help="Publish every 1 to 128 complete updates."
    )
    p.add_argument("--save-every", type=int, default=64)
    p.add_argument(
        "--from-origin",
        action="store_true",
        help="On a fresh work directory, replay the entire history from 1890",
    )
    p.add_argument(
        "--memory",
        choices=("full", "recompute", "disk"),
        default="full",
        help="Recompute activations, optionally paging layers to a temporary local file.",
    )
    p.add_argument("--kernel", choices=KERNELS)
    action = p.add_mutually_exclusive_group()
    action.add_argument("--status", action="store_true")
    action.add_argument("--pull", action="store_true")
    a = p.parse_args()
    if a.kernel is None:
        a.kernel = KERNELS[0 if a.memory == "full" else 1]
    if not a.name and (a.status or a.pull):
        a.name = "1"
    main(a)
