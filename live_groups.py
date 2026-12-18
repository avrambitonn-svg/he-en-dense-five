"""One global optimizer step over equal local batches on a trusted network.

Communicate BF16 gradients as bytes. Rank 0 sums each slice in FP32, in fixed
worker order, then distributes one rounded BF16 mean. Each machine uses the
unchanged Native optimizer and its own identical counter seed. No pickle.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist

from dense_fast import backward_tape
from fiveio import check, sha

TILE = 1 << 20


def agree(key):
    # Bounded numeric collective. An exception aborts the foreground group.
    x = torch.tensor(list(bytes.fromhex(key)), dtype=torch.uint8)
    check(x.numel() == 32)
    peers = [torch.empty_like(x) for _ in range(dist.get_world_size())]
    dist.all_gather(peers, x)
    check(
        all(torch.equal(u, x) for u in peers),
        "Rendezvous mismatch. Nothing may be published.",
    )


def broadcast(raw, limit):
    leader = dist.get_rank() == 0
    n = torch.tensor([len(raw) if leader else 0], dtype=torch.long)
    dist.broadcast(n, 0)
    size = int(n.item())
    check(0 < size <= limit)
    b = (
        torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        if leader
        else torch.empty(size, dtype=torch.uint8)
    )
    dist.broadcast(b, 0)
    return b.numpy().tobytes()


class Group:
    def __init__(self, native):
        self.native = native
        self.n = dist.get_world_size()
        check(2 <= self.n <= 15)

    @property
    def trace(self):
        return self.native.trace

    @property
    def state(self):
        return self.native.state

    def start(self, *args):
        self.native.start(*args)

    @torch.no_grad()
    def put(self, name, w, g):
        check(g.dtype == w.dtype == torch.bfloat16)
        flat = g.contiguous().view(-1)
        avg = torch.empty_like(flat)
        leader = dist.get_rank() == 0
        for start in range(0, flat.numel(), TILE):
            sl = slice(start, start + TILE)
            raw = flat[sl].view(torch.uint8)
            parts = [torch.empty_like(raw) for _ in range(self.n)] if leader else None
            dist.gather(raw, gather_list=parts, dst=0)
            if leader:
                value = parts[0].view(g.dtype).float()
                for t in parts[1:]:
                    value.add_(t.view(g.dtype))
                avg[sl].copy_(value.div_(self.n))
            dist.broadcast(avg[sl].view(torch.uint8), src=0)
        self.native.put(name, w, avg.view(w.shape))


class DiskMean:
    """Bound memory when a single reader replays an earlier group transaction."""

    def __init__(self, native, folder, n, index):
        self.native = native
        self.folder = folder
        self.n = n
        self.index = index
        self.trace = {}

    @torch.no_grad()
    def put(self, name, w, g):
        check(name not in self.trace and g.dtype == w.dtype == torch.bfloat16)
        f = self.folder / sha(name.encode())
        check(f.exists() == (self.index != 0))
        v = torch.from_file(
            str(f), shared=True, size=g.numel(), dtype=torch.float32
        ).reshape(g.shape)
        if self.index == 0:
            v.copy_(g)
        else:
            v.add_(g)
        if self.index == self.n - 1:
            self.native.put(name, w, v.div_(self.n).to(g.dtype))
        self.trace[name] = True


def replay_group(net, native, rows, j, lr, layout, folder):
    from paged_cpu import Paged

    n = len(rows)
    check(2 <= n <= 15 and all(t.shape == rows[0].shape for t in rows))
    need = 4 * net.count() + (128 << 20)
    check(
        shutil.disk_usage(folder).free > need,
        "A single-machine group replay requires space for temporary FP32 gradient sums",
    )
    native.start(j, lr)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        values = []
        for k, data in enumerate(rows):
            mean = DiskMean(native, Path(tmp), n, k)
            if isinstance(net, Paged):
                values.append(net.step(native, data, j, layout, lr, sink=mean)["loss"])
            else:
                values.append(
                    backward_tape(net, data[:, :-1], data[:, 1:], mean, layout=layout)
                )
        keys = (
            net.keys
            if isinstance(net, Paged)
            else {key for key, _ in net.named_parameters()}
        )
        check(set(native.trace) == keys)
    return sum(values) / n
