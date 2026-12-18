"""Two trusted CPU ranks sharing one dense decoder, without copying the weights.

Rank zero owns the tied table, final norm and a prefix of decoder blocks.
Rank one owns the remaining decoder blocks. No parameter, gradient for a
parameter or optimizer vector crosses the link during a step. There are
four boundary activations/adjoints and two small vector-rounding RNG states.
This is a memory experiment, not a concurrent pipeline or an internet service.
Use only inside a trusted private process group. Gloo has no authentication.
"""

from __future__ import annotations

import hashlib
import json
import math
from time import perf_counter

import torch
from torch import distributed as dist
from torch.nn import functional as F

from dense_layout import tensors
from dense_loss import PartitionedLoss
from gated import FullDense


def allocate(cfg, split, rank):
    if rank not in (0, 1) or not 0 < split < cfg["layers"]:
        raise ValueError("Expected a nonempty partition of the decoder into two stages")
    with torch.device("meta"):
        net = FullDense(cfg).to(torch.bfloat16)
    if rank == 0:
        net.emb.to_empty(device="cpu")
        net.norm.to_empty(device="cpu")
    layers = range(split) if rank == 0 else range(split, cfg["layers"])
    for i in layers:
        net.blocks[i].to_empty(device="cpu")
    return net, layers


@torch.no_grad()
def load_local(stream, net, expected):
    """Hash the entire safetensors member, retaining only owned CPU pages."""
    if not __debug__:
        raise RuntimeError("Integrity checks required")
    h = hashlib.sha256()

    def take(n):
        x = stream.read(n)
        if len(x) != n:
            raise EOFError("Truncated input")
        h.update(x)
        return x

    size = int.from_bytes(take(8), "little")
    assert 0 < size < 2**20 and not size % 8
    header = json.loads(take(size))
    assert header.pop("__metadata__") == {"format": "pt"}
    parts = tensors(net.state_dict(), net.cfg)
    assert set(header) == set(parts)
    pos = loaded = 0
    temp = memoryview(bytearray(1 << 20))
    for k, info in sorted(header.items(), key=lambda t: t[1]["data_offsets"][0]):
        w = parts[k]
        nb = 2 * w.numel()
        assert w.is_contiguous() and w.dtype == torch.bfloat16
        assert info == {
            "shape": list(w.shape),
            "dtype": "BF16",
            "data_offsets": [pos, pos + nb],
        }
        dst = None if w.is_meta else memoryview(w.view(torch.uint8).numpy()).cast("B")
        for offset in range(0, nb, len(temp)):
            n = min(len(temp), nb - offset)
            piece = temp[:n] if dst is None else dst[offset : offset + n]
            if stream.readinto(piece) != n:
                raise EOFError("Truncated tensor " + k)
            h.update(piece)
        if dst is not None:
            loaded += nb
        pos += nb
    assert not stream.read(1) and pos == net.count() * 2 and h.hexdigest() == expected
    assert loaded == sum(2 * p.numel() for p in net.parameters() if not p.is_meta)
    return loaded


def owned(net, state):
    names = {k for k, v in net.named_parameters() if not v.is_meta}
    result = {k: v for k, v in state.items() if k[2:] in names}
    if state:
        wanted = {
            (p + "." + k)
            for k, v in net.named_parameters()
            if k in names
            for p in (("r", "c") if v.ndim == 2 else ("v",))
        }
        if wanted != set(result):
            raise ValueError("Incomplete optimizer state")
    return result


class Stage:
    def __init__(self, net, layers, opt, chunk):
        if not __debug__ or dist.get_world_size() != 2:
            raise RuntimeError("Two ranks with integrity checks required")
        self.net = net
        self.cfg = net.cfg
        self.emb = net.emb
        self.layers = layers
        self.opt = opt
        self.rank = dist.get_rank()
        self.peer = 1 - self.rank
        assert bool(self.rank) == self.emb.weight.is_meta
        self.names = {k for k, v in net.named_parameters() if not v.is_meta}
        self.layout = PartitionedLoss(chunk) if chunk else None
        self.reset_counters()

    def reset_counters(self):
        self.sent = self.received = 0
        self.send_s = self.recv_s = 0.0

    def send(self, x):
        t = perf_counter()
        b = x.detach().contiguous().view(torch.uint8)
        dist.send(b, self.peer)
        self.sent += b.numel()
        self.send_s += perf_counter() - t

    def receive(self, shape, *, dtype=torch.bfloat16):
        t = perf_counter()
        x = torch.empty(shape, dtype=dtype)
        b = x.view(torch.uint8)
        dist.recv(b, self.peer)
        self.received += b.numel()
        self.recv_s += perf_counter() - t
        return x

    def inbound(self, shape):
        dh = self.receive(shape)
        rng = self.receive(self.opt.rng.get_state().shape, dtype=torch.uint8)
        self.opt.rng.set_state(rng)
        return dh

    def outbound(self, dh):
        self.send(dh)
        self.send(self.opt.rng.get_state())

    @torch.inference_mode()
    def hidden(self, x):
        shape = (*x.shape, self.cfg["d"])
        rope = self.net.rope(x)
        h = self.receive(shape) if self.rank else self.emb(x)
        for i in self.layers:
            h = self.net.blocks[i](h, rope)
        self.send(h)
        if self.rank == 0:
            return self.net.norm(self.receive(shape))
        return None

    def step(self, x, y, j, lr, *, update=True, sink=None):
        assert x.shape == y.shape and x.ndim == 2
        assert y.min() >= 3 and y.max() < self.cfg["vocab"]
        shape = (*x.shape, self.cfg["d"])
        opt = self.opt
        if update:
            opt.start(j, lr)

        def put(k, w, grad):
            if update:
                (opt if sink is None else sink).put(k, w, grad)

        with torch.no_grad():
            rope = self.net.rope(x)
            h = self.receive(shape) if self.rank else self.emb(x)
        stack = []
        for i in self.layers:
            a = h.detach().requires_grad_(True)
            h = self.net.blocks[i](a, rope, attention_bias=None)
            stack.append((i, a, h))
        self.send(h)
        del h, a
        value = None
        if self.rank == 0:
            last = self.receive(shape).requires_grad_(True)
            if self.layout is None:
                z = F.linear(self.net.norm(last), self.emb.weight)
                loss = F.cross_entropy(z.float().flatten(0, 1), y.reshape(-1))
                del z
            else:
                loss = self.layout.objective(self.net, last, y)
            value = float(loss.detach())
            if not math.isfinite(value):
                raise FloatingPointError("Nonfinite loss")
            dh, embedding, norm = torch.autograd.grad(
                loss, (last, self.emb.weight, self.net.norm.weight)
            )
            del last, loss
            put("norm.weight", self.net.norm.weight, norm)
            self.outbound(dh)
        dh = self.inbound(shape)
        while stack:
            i, a, h = stack.pop()
            params = dict(self.net.blocks[i].named_parameters())
            gs = torch.autograd.grad(h, (a, *params.values()), grad_outputs=dh)
            dh = gs[0]
            for (k, w), g in zip(params.items(), gs[1:], strict=True):
                put(f"blocks.{i}.{k}", w, g)
            del a, h, gs, g
        if self.rank:
            self.outbound(dh)
        else:
            with torch.no_grad():
                embedding.index_add_(0, x.reshape(-1), dh.reshape(-1, dh.shape[-1]))
            put("emb.weight", self.emb.weight, embedding)
        if update and (sink is None or sink.index == sink.n - 1):
            assert self.names == set(opt.trace)
            for i in self.layers:
                assert (
                    sum(
                        v["changed"]
                        for k, v in opt.trace.items()
                        if k.startswith(f"blocks.{i}.")
                    )
                    > 0
                )
            if not self.rank:
                assert opt.trace["emb.weight"]["changed"] > 0
        return value
