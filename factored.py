"""Full-gradient training with one live decoder block, no hidden teacher or frozen layers.

The tied head contributes both the projection and lookup gradients. One block
is recomputed at a time. Factorized second moments are 32-bit and only the
current tensor chunk is widened for the update.
"""

from __future__ import annotations

import math
import torch
from torch.nn import functional as F


def rounded(x, dtype, rng):
    if dtype == torch.float32:
        return x
    if dtype != torch.bfloat16:
        raise ValueError("Unsupported training storage")
    # Draw an independent uniform low 16-bit integer before discarding the
    # bottom 16 bits. Works for both signs. Input is checked to be finite.
    bits = x.contiguous().view(torch.int32)
    noise = torch.randint(65536, bits.shape, dtype=torch.int32, generator=rng)
    return ((bits + noise) >> 16).to(torch.int16).view(torch.bfloat16)


class Factored:
    def __init__(self, *, seed=366131, block=512 * 1024, states=None):
        self.seed = seed
        self.block = block
        self.state = {} if states is None else states
        self.rng = torch.Generator(device="cpu")
        self.trace = {}

    def start(self, j, lr):
        assert j >= 1 and 0 < lr < 1
        self.rng.manual_seed(self.seed + j)
        self.decay = 1 - j ** (-0.8)
        self.lr = lr
        self.trace = {}

    def average(self, k, est):
        if k in self.state:
            moment = self.state[k]
            if moment.shape != est.shape or moment.dtype != torch.float32:
                raise ValueError("Optimizer shape mismatch")
            moment.mul_(self.decay).add_(est, alpha=1 - self.decay)
        else:
            moment = self.state[k] = est.clone()
        return moment

    def tiles(self, grad):
        width = grad.size(-1) if grad.ndim == 2 else 1
        size = max(1, self.block // width)
        for k in range(0, grad.size(0), size):
            yield slice(k, k + size)

    @torch.no_grad()
    def put(self, name, w, grad):
        if name in self.trace or grad.shape != w.shape or grad.ndim not in (1, 2):
            raise ValueError("Unrecognized gradient")
        if grad.ndim == 2:
            row = torch.empty(len(grad))
            col = torch.zeros(grad.size(1))
            for sl in self.tiles(grad):
                t = grad[sl].float().square()
                row[sl] = t.mean(1)
                col.add_(t.sum(0))
            col.div_(len(grad))
            row = self.average("r." + name, row.add_(1e-30))
            col = self.average("c." + name, col.add_(1e-30))
            fr = (row / row.mean()).rsqrt()
            fc = col.rsqrt()
        else:
            fr = self.average("v." + name, grad.float().square().add_(1e-30)).rsqrt()
            fc = None

        def update(sl):
            g = grad[sl].float()
            if fc is None:
                return g * fr[sl]
            return (g * fr[sl, None]) * fc

        sq = torch.zeros(())
        for sl in self.tiles(grad):
            sq.add_(update(sl).square().sum())
        rms = math.sqrt(float(sq) / w.numel())
        if not math.isfinite(rms):
            raise FloatingPointError(name)
        rate = self.lr / max(1.0, rms)
        changed = 0
        # Preserve a deterministic draw order across restart and leave
        # exactly the same BF16 values on disk as in the live network.
        for sl in self.tiles(grad):
            part = w[sl]
            moved = part.float().add(update(sl), alpha=-rate)
            new = rounded(moved, w.dtype, self.rng)
            changed += int(torch.count_nonzero(part != new))
            part.copy_(new)
        self.trace[name] = {"count": w.numel(), "changed": changed, "rms": rms}


def backward_blockwise(model, x, y, opt, record=None):
    """Exact chain rule through a full decoder with no simultaneous layer gradients.
    No dropout or other mutable forward state is permitted in these blocks.
    """

    def send(name, w, g):
        if record is not None:
            record[name] = g.detach().clone()
        if opt is not None:
            opt.put(name, w, g)

    with torch.no_grad():
        rope = model.rope(x)
        stack = [model.emb(x)]
        for layer in model.blocks:
            stack.append(layer(stack[-1], rope))
    top = stack.pop().detach().requires_grad_(True)
    logits = F.linear(model.norm(top), model.emb.weight)
    loss = F.cross_entropy(logits.float().flatten(0, 1), y.reshape(-1))
    value = float(loss.detach())
    if not math.isfinite(value):
        raise FloatingPointError("Nonfinite objective")
    dh, embed_grad, norm_grad = torch.autograd.grad(
        loss, (top, model.emb.weight, model.norm.weight)
    )
    del logits, loss, top
    send("norm.weight", model.norm.weight, norm_grad)
    for j in reversed(range(len(model.blocks))):
        prefix = f"blocks.{j}."
        block = model.blocks[j]
        inp = stack.pop().detach().requires_grad_(True)
        out = block(inp, rope)
        weights = dict(block.named_parameters())
        gs = torch.autograd.grad(out, (inp, *weights.values()), grad_outputs=dh)
        dh = gs[0]
        for (name, w), g in zip(weights.items(), gs[1:], strict=True):
            send(prefix + name, w, g)
        del out, inp, gs, g
    # All uses of the tied vocabulary have now contributed. Apply one update.
    with torch.no_grad():
        embed_grad.index_add_(0, x.reshape(-1), dh.reshape(-1, dh.shape[-1]))
    send("emb.weight", model.emb.weight, embed_grad)
    assert not stack
    if opt is not None:
        assert set(opt.trace) == {k for k, _ in model.named_parameters()}
    return value


@torch.no_grad()
def measure(model, x, y):
    pred = model(x)
    return float(F.cross_entropy(pred.float().flatten(0, 1), y.reshape(-1)))
