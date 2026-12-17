"""Compute the full-vocabulary CE gradient in small position chunks.

The logits are still evaluated over all vocabulary rows. Only the large FP32
softmax intermediates are limited to one chunk. The original forward and
linear backward remain in BF16 with one full GEMM in each direction.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F


class _CrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, y, chunk):
        if z.ndim != 2 or y.shape != (z.size(0),) or chunk < 1 or len(y) < 1:
            raise ValueError("Expected a flat table and one target per row")
        if not z.is_contiguous() or z.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("Use contiguous, full CPU logits")
        if z.device.type != "cpu" or y.device.type != "cpu" or y.dtype != torch.int64:
            raise ValueError("CPU logits and integer targets required")
        if int(y.min()) < 0 or int(y.max()) >= z.size(1):
            raise ValueError("Out-of-range target")
        n = len(y)
        dz = torch.empty_like(z)
        values = torch.empty((n,), dtype=torch.float32)
        # The adjoint to each per-token loss in a mean is 1/n.
        for i in range(0, n, chunk):
            sl = slice(i, min(i + chunk, n))
            with torch.enable_grad():
                part = z[sl].detach().float().requires_grad_(True)
                losses = F.cross_entropy(part, y[sl], reduction="none")
                (g,) = torch.autograd.grad(
                    losses, part, grad_outputs=torch.full_like(losses, 1 / n)
                )
            values[sl].copy_(losses.detach())
            dz[sl].copy_(g)
            del part, losses, g
        ctx.save_for_backward(dz)
        return values.mean()

    @staticmethod
    def backward(ctx, upstream):
        (dz,) = ctx.saved_tensors
        if float(upstream) == 1.0:
            return dz, None, None
        return dz.mul(upstream), None, None


class PartitionedLoss:
    def __init__(self, positions=128):
        self.chunk = positions

    @staticmethod
    def attention(model, x):
        return model.rope(x), None

    def objective(self, model, last, y):
        z = F.linear(model.norm(last), model.emb.weight).flatten(0, 1)
        return _CrossEntropy.apply(z, y.reshape(-1), self.chunk)
