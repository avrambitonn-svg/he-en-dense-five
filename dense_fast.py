"""Accelerated, restartable full-size training. No inference model or teacher used."""

from __future__ import annotations

import ctypes as c
import hashlib
import math
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import torch
from torch.nn import functional as F

from factored import Factored

FLAGS = [
    "-std=c++17",
    "-O3",
    "-ffp-contract=off",
    "-fno-math-errno",
    "-fopenmp",
    "-march=native",
    "-Wall",
    "-Werror",
    "-fPIC",
    "-shared",
]


@lru_cache(maxsize=1)
def kernel():
    """Build the included source in a private directory. Never load a cached library from the working directory."""
    src = Path(__file__).with_name("factored_cpu.cpp")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "update.so"
        subprocess.run(["g++", *FLAGS, str(src), "-o", str(path)], check=True)
        module = c.CDLL(str(path))
    fn = module.update_matrix
    fn.argtypes = (
        [c.c_void_p] * 4
        + [c.c_int] * 2
        + [c.c_float] * 3
        + [c.c_uint32, c.c_int, c.POINTER(c.c_double)]
    )
    fn.restype = c.c_int
    return fn


class Native(Factored):
    """Same factorization as Factored, different rounding stream and reduction order."""

    def __init__(self, *, threads=1, **kw):
        super().__init__(**kw)
        self.threads = threads
        self.native = kernel()

    def start(self, j, lr):
        super().start(j, lr)
        self.j = j

    def key(self, name):
        data = f"dense-fast-v1/{self.seed}/{self.j}/{name}".encode()
        return int.from_bytes(hashlib.blake2s(data, digest_size=4).digest(), "little")

    @torch.no_grad()
    def put(self, name, w, grad):
        if grad.ndim != 2 or w.dtype != torch.bfloat16:
            return super().put(name, w, grad)
        if (
            name in self.trace
            or w.device.type != "cpu"
            or grad.device.type != "cpu"
            or w.shape != grad.shape
            or not w.is_contiguous()
            or grad.dtype != w.dtype
            or grad.numel() > 2**31 - 1
        ):
            raise ValueError("Expected one new contiguous BF16 matrix on CPU")
        rows, cols = w.shape

        def aux(key, n):
            if key not in self.state:
                self.state[key] = torch.zeros(n, dtype=torch.float32)
            u = self.state[key]
            if not (
                u.shape == (n,)
                and u.dtype == torch.float32
                and u.device.type == "cpu"
                and u.is_contiguous()
            ):
                raise ValueError("Invalid optimizer vector")
            return u

        r, s = aux("r." + name, rows), aux("c." + name, cols)
        grad = grad.contiguous()
        arrays = [w, grad, r, s]
        if len({t.untyped_storage().data_ptr() for t in arrays}) != 4:
            raise ValueError("Update buffers must not overlap")
        out = (c.c_double * 2)()
        rc = self.native(
            *(t.data_ptr() for t in arrays),
            rows,
            cols,
            self.decay,
            1.0 - self.decay,
            self.lr,
            self.key(name),
            self.threads,
            out,
        )
        if rc or not math.isfinite(out[0]):
            raise FloatingPointError((name, rc))
        self.trace[name] = dict(count=w.numel(), changed=int(out[1]), rms=out[0])


def backward_tape(model, x, y, opt, record=None, *, layout=None):
    """Preserve one autograd graph per block. Release each gradient after use.

    Avoid a second forward over all blocks. Extra memory scales with batch length.
    The reverse pass uses only gradients of already materialized intermediates.
    """

    def emit(k, p, g):
        if record is not None:
            record[k] = g.detach().clone()
        if opt is not None:
            opt.put(k, p, g)

    with torch.no_grad():
        if layout is None:
            rope, attn = model.rope(x), None
        else:
            rope, attn = layout.attention(model, x)
        h = model.emb(x)
    stack = []
    for i, layer in enumerate(model.blocks):
        a = h.detach().requires_grad_(True)
        h = layer(a, rope, attention_bias=attn)
        stack.append((i, a, h))
    last = h.detach().requires_grad_(True)
    del h, a
    if layout is None:
        z = F.linear(model.norm(last), model.emb.weight)
        loss = F.cross_entropy(z.float().flatten(0, 1), y.reshape(-1))
        del z
    else:
        loss = layout.objective(model, last, y)
    value = float(loss.detach())
    if not math.isfinite(value):
        raise FloatingPointError("Nonfinite loss")
    dh, embedding, norm = torch.autograd.grad(
        loss, (last, model.emb.weight, model.norm.weight)
    )
    del loss, last
    emit("norm.weight", model.norm.weight, norm)
    while stack:
        i, a, h = stack.pop()
        params = dict(model.blocks[i].named_parameters())
        gs = torch.autograd.grad(h, (a, *params.values()), grad_outputs=dh)
        dh = gs[0]
        for (name, w), g in zip(params.items(), gs[1:], strict=True):
            emit(f"blocks.{i}.{name}", w, g)
        del a, h, gs, g
    with torch.no_grad():
        embedding.index_add_(0, x.reshape(-1), dh.reshape(-1, dh.shape[-1]))
    emit("emb.weight", model.emb.weight, embedding)
    if opt is not None:
        assert set(opt.trace) == {k for k, _ in model.named_parameters()}
    return value
