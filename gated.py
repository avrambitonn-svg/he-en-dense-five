"""Dense causal blocks implemented here from public architectural dimensions.
No model hub access, imported checkpoints or reference inference.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

FULL = dict(
    vocab=151936,
    d=1536,
    layers=28,
    heads=12,
    kv=2,
    inner=8960,
    theta=1_000_000,
    eps=1e-6,
)
FULL_N = 1543714304


def size(cfg):
    d = cfg["d"]
    p = d // cfg["heads"]
    head = d + 2 * cfg["kv"] * p
    block = d * head + head + d * d + 3 * d * cfg["inner"] + 2 * d
    return cfg["layers"] * block + cfg["vocab"] * d + d


class RMS(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        y = x.float()
        return self.weight * (
            y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)
        ).to(x.dtype)


def rotary(positions, head, theta=1_000_000):
    inv = theta ** (
        -torch.arange(0, head, 2, device=positions.device, dtype=torch.float32) / head
    )
    angles = positions[..., None] * inv
    if angles.ndim == 3:
        angles = angles.unsqueeze(1)
    return angles.cos(), angles.sin()


def rotate(x, rope):
    a, b = x.chunk(2, -1)
    c, s = (v.to(x.dtype) for v in rope)
    return torch.cat([a * c - b * s, b * c + a * s], -1)


class DenseBlock(nn.Module):
    """Pre-normalized GQA with three Q/K/V biases, RoPE and a SwiGLU MLP."""

    def __init__(self, d=384, heads=6, kv=1, inner=2240, eps=1e-6):
        super().__init__()
        assert d % heads == 0 and heads % kv == 0 and d // heads % 2 == 0
        self.d = d
        self.nheads = heads
        self.kv = kv
        self.k = d // heads
        self.in_norm = RMS(d, eps)
        self.qkv = nn.Linear(d, d + 2 * kv * self.k, bias=True)
        self.proj = nn.Linear(d, d, bias=False)
        self.post_norm = RMS(d, eps)
        self.ff = nn.Linear(d, inner * 2, bias=False)
        self.down = nn.Linear(inner, d, bias=False)

    @torch.no_grad()
    def initialize(self, identity=False):
        for w in (self.qkv.weight, self.ff.weight):
            nn.init.normal_(w, std=0.02)
        for w in (self.proj.weight, self.down.weight):
            if identity:
                nn.init.zeros_(w)
            else:
                nn.init.normal_(w, std=0.02)
        self.qkv.bias.zero_()
        self.in_norm.weight.fill_(1.0)
        self.post_norm.weight.fill_(1.0)
        return self

    def forward(self, x, rope, cache=None, attention_bias=None):
        b, t, d = x.shape
        grouped = (
            self.qkv(self.in_norm(x))
            .view(b, t, self.nheads + self.kv * 2, self.k)
            .transpose(1, 2)
        )
        q, k, v = grouped.split([self.nheads, self.kv, self.kv], dim=1)
        q, k = rotate(q, rope), rotate(k, rope)
        if cache is not None:
            assert attention_bias is None
            if cache:
                assert t == 1
                k = torch.cat([cache[0], k], 2)
                v = torch.cat([cache[1], v], 2)
            cache[:] = [k, v]
        if self.nheads != self.kv:
            group = self.nheads // self.kv
            k = k.repeat_interleave(group, dim=1)
            v = v.repeat_interleave(group, dim=1)
        a = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attention_bias,
            is_causal=(t > 1 and attention_bias is None),
        )
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
        gate, up = self.ff(self.post_norm(x)).chunk(2, -1)
        return x + self.down(F.silu(gate) * up)


class FullDense(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = dict(cfg)
        d = cfg["d"]
        self.emb = nn.Embedding(cfg["vocab"], d)
        self.blocks = nn.ModuleList(
            DenseBlock(d, cfg["heads"], cfg["kv"], cfg["inner"], cfg["eps"])
            for _ in range(cfg["layers"])
        )
        self.norm = RMS(d, cfg["eps"])
        assert size(cfg) == sum(p.numel() for p in self.parameters())

    def rope(self, tokens, offset=0):
        pos = torch.arange(offset, offset + tokens.shape[1], device=tokens.device)
        return rotary(pos, self.cfg["d"] // self.cfg["heads"], self.cfg["theta"])

    def hidden(self, x, cache=None):
        pos = cache.get("pos", 0) if cache is not None else 0
        rope = self.rope(x, pos)
        h = self.emb(x)
        for idx, block in enumerate(self.blocks):
            h = block(h, rope, None if cache is None else cache.setdefault(idx, []))
        if cache is not None:
            cache["pos"] = pos + x.size(1)
        return self.norm(h)

    def forward(self, x, cache=None, last=False):
        h = self.hidden(x, cache)
        return F.linear(h[:, -1:] if last else h, self.emb.weight)

    def count(self):
        return sum(p.numel() for p in self.parameters())


@torch.no_grad()
def from_seed(cfg=FULL, seed=901771, dtype=torch.float32):
    torch.manual_seed(seed)
    with torch.device("meta"):
        model = FullDense(cfg).to(dtype)
    model.to_empty(device="cpu")
    nn.init.normal_(model.emb.weight, std=0.02)
    for block in model.blocks:
        block.initialize(identity=False)
    model.norm.weight.fill_(1.0)
    return model


if __name__ == "__main__":
    assert size(FULL) == FULL_N
    print("architecture", FULL, size(FULL))
