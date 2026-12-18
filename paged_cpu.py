"""Exact local CPU training with activation recomputation and optional disk paging.

Only the temporary file owned by this instance can be written. No pickle,
network, shared-memory service or persistent cache. Call load() before use.
A failure mid-update invalidates the instance. Start from the last verified
snapshot instead of trying to recover partially updated layers.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F

from dense_layout import tensors
from fiveio import check
from gated import FULL, FullDense
from live_fingerprint import leaves, root
from weights import pieces, schema


def view(p):
    check(p.dtype == torch.bfloat16 and p.is_contiguous() and not p.is_meta)
    return memoryview(p.detach().view(torch.uint8).numpy()).cast("B")


class Blocks:
    """Finite, single-pass reader for the validated byte blocks in fiveio."""

    def __init__(self, parts):
        self.it = iter(parts)
        self.left = memoryview(b"")

    def readinto(self, dst):
        done = 0
        while done < len(dst):
            if not self.left:
                block = next(self.it, None)
                if block is None:
                    break
                self.left = memoryview(block).cast("B")
                check(len(self.left) > 0)
            n = min(len(dst) - done, len(self.left))
            dst[done : done + n] = self.left[:n]
            self.left = self.left[n:]
            done += n
        return done


class Paged:
    """One tied embedding and a reusable CPU block, or all blocks in memory.

    The scratch layout is internal. External streams always use the same
    safetensors format as the full-size training code. Each file-backed
    block is verified against its last in-process digest on every reload.
    """

    def __init__(self, folder, cfg=FULL, *, drop_cache=False):
        check(__debug__ and sys.byteorder == "little" and cfg["layers"] > 0)
        self.ready = False
        self.handle = None
        self.disk = folder is not None
        self.drop_cache = drop_cache
        if drop_cache:
            check(
                self.disk and hasattr(os, "posix_fadvise") and hasattr(os, "fdatasync"),
                "Use Linux with a local file for the cold-cache test",
            )
        self.n = cfg["layers"]
        with torch.device("meta"):
            self.net = FullDense(cfg).to(torch.bfloat16)
        if self.disk:
            self.net.emb.to_empty(device="cpu")
            self.net.norm.to_empty(device="cpu")
            self.net.blocks[0].to_empty(device="cpu")
        else:
            self.net.to_empty(device="cpu")
        self.net.eval()
        self.emb = self.net.emb
        self.norm = self.net.norm
        self.keys = {k for k, _ in self.net.named_parameters()}
        views = tensors(self.net.state_dict(), cfg)
        self.main = [
            view(views[k]) for k in ("model.embed_tokens.weight", "model.norm.weight")
        ]
        self.groups = []
        for i in range(1 if self.disk else self.n):
            pages = [
                view(v) for k, v in views.items() if k.startswith(f"model.layers.{i}.")
            ]
            check(len(pages) == 12)
            self.groups.append(pages)
        self.stride = sum(map(len, self.groups[0]))
        self.storage = self.stride * self.n
        check(self.storage + sum(map(len, self.main)) == 2 * self.net.count())
        self.digests = [None] * self.n
        self.io = {"read_bytes": 0, "write_bytes": 0, "read_s": 0.0, "write_s": 0.0}
        if self.disk:
            folder = Path(folder)
            check(
                folder.is_dir() and not folder.is_symlink(),
                "Choose a local scratch directory",
            )
            check(
                shutil.disk_usage(folder).free > self.storage + (128 << 20),
                "Not enough free space for temporary layers",
            )
            self.handle = tempfile.TemporaryFile(mode="w+b", buffering=0, dir=folder)  # noqa: SIM115 - closed by this context manager

    def close(self):
        self.ready = False
        if self.handle is not None:
            self.handle.close()

    def count(self):
        return self.net.count()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _read(self, i):
        if not self.disk:
            return self.net.blocks[i]
        t0 = perf_counter()
        f = self.handle
        f.seek(i * self.stride)
        h = hashlib.sha256()
        for v in self.groups[0]:
            check(f.readinto(v) == len(v), "Incomplete scratch layer")
            h.update(v)
        check(h.digest() == self.digests[i], "Changed scratch layer")
        if self.drop_cache:
            os.posix_fadvise(
                f.fileno(), i * self.stride, self.stride, os.POSIX_FADV_DONTNEED
            )
        self.io["read_s"] += perf_counter() - t0
        self.io["read_bytes"] += self.stride
        return self.net.blocks[0]

    def _write(self, i):
        if not self.disk:
            return
        t0 = perf_counter()
        f = self.handle
        f.seek(i * self.stride)
        h = hashlib.sha256()
        for v in self.groups[0]:
            h.update(v)
            check(f.write(v) == len(v), "Incomplete scratch write")
        if self.drop_cache:
            os.fdatasync(f.fileno())
            os.posix_fadvise(
                f.fileno(), i * self.stride, self.stride, os.POSIX_FADV_DONTNEED
            )
        self.digests[i] = h.digest()
        self.io["write_s"] += perf_counter() - t0
        self.io["write_bytes"] += self.stride

    @torch.no_grad()
    def load(self, src, expected):
        check(not self.ready and len(expected) == 64)
        if not hasattr(src, "readinto"):
            src = Blocks(src)
        h = hashlib.sha256()

        def fill(v):
            check(src.readinto(v) == len(v), "Truncated weight file")
            h.update(v)

        size = memoryview(bytearray(8))
        fill(size)
        n = int.from_bytes(size, "little")
        check(0 < n <= 2**20 and n % 8 == 0)
        header = memoryview(bytearray(n))
        fill(header)
        data = json.loads(header.tobytes())
        check(data.pop("__metadata__") == {"format": "pt"} and data == schema(self.net))
        for v in self.main:
            fill(v)
        for i in range(self.n):
            for v in self.groups[0 if self.disk else i]:
                fill(v)
            self._write(i)
        check(src.readinto(memoryview(bytearray(1))) == 0, "Trailing bytes")
        check(h.hexdigest() == expected, "Weight fingerprint mismatch")
        self.ready = True
        return self

    def stream(self):
        """Views expire at the next layer. Consume each one before advancing."""
        check(self.ready)
        yield next(pieces(self.net))
        yield from self.main
        for i in range(self.n):
            self._read(i)
            yield from self.groups[0 if self.disk else i]

    def _base_leaves(self):
        return leaves(
            [("emb.weight", self.emb.weight), ("norm.weight", self.norm.weight)],
            torch.bfloat16,
        )

    def _add(self, nodes, layer, i):
        nodes.update(
            leaves(layer.named_parameters(prefix=f"blocks.{i}"), torch.bfloat16)
        )

    def fingerprint(self):
        check(self.ready)
        nodes = self._base_leaves()
        for i in range(self.n):
            self._add(nodes, self._read(i), i)
        check(set(nodes) == self.keys)
        return root(nodes)

    @torch.inference_mode()
    def hidden(self, x, group=16):
        """Same per-block arithmetic with many evaluation batches in one read."""
        check(self.ready and group > 0)
        parts = [self.emb(xx) for xx in x.split(group)]
        rope = self.net.rope(x)
        for i in range(self.n):
            layer = self._read(i)
            for n, a in enumerate(parts):
                parts[n] = layer(a, rope, attention_bias=None)
        return torch.cat([self.norm(p) for p in parts], dim=0)

    @torch.enable_grad()
    def step(self, opt, rows, index, layout, rate=0.00006, *, sink=None):
        """Follow backward_tape's exact parameter and stochastic-rounding order."""
        check(
            self.ready
            and rows.dtype == torch.long
            and rows.ndim == 2
            and rows.shape[1] > 1
        )
        x, y = rows[:, :-1], rows[:, 1:]
        check(int(rows.min()) >= 0 and int(rows.max()) < self.net.cfg["vocab"])
        self.ready = False
        if sink is None:
            opt.start(index, rate)
        # During serial reconstruction of a group, only the last batch
        # applies the accumulated average. All earlier passes use one parent.
        updating = sink is None or sink.index == sink.n - 1
        put = opt.put if sink is None else sink.put
        with torch.no_grad():
            rope, bias = (
                (self.net.rope(x), None)
                if layout is None
                else layout.attention(self.net, x)
            )
            h = self.emb(x)
        inputs = []
        for i in range(self.n):
            layer = self._read(i)
            a = h.detach().requires_grad_(True)
            inputs.append(a)
            # Same training forward kernel. Retain only its input for backward.
            h = layer(a, rope, attention_bias=bias).detach()
        last = h.requires_grad_(True)
        del h, a, layer
        if layout is None:
            z = F.linear(self.norm(last), self.emb.weight)
            loss = F.cross_entropy(z.float().flatten(0, 1), y.reshape(-1))
            del z
        else:
            loss = layout.objective(self.net, last, y)
        value = float(loss.detach())
        check(math.isfinite(value), "Nonfinite loss")
        dh, table_grad, norm_grad = torch.autograd.grad(
            loss, (last, self.emb.weight, self.norm.weight)
        )
        del last, loss
        put("norm.weight", self.norm.weight, norm_grad)
        nodes = {}
        for i in reversed(range(self.n)):
            layer = self._read(i)
            a = inputs.pop()
            h = layer(a, rope, attention_bias=bias)
            params = dict(layer.named_parameters())
            gradients = torch.autograd.grad(h, (a, *params.values()), grad_outputs=dh)
            dh = gradients[0]
            for (k, w), g in zip(params.items(), gradients[1:], strict=True):
                put(f"blocks.{i}.{k}", w, g)
            del a, h, gradients, g, w, params
            if updating:
                self._add(nodes, layer, i)
                self._write(i)
        with torch.no_grad():
            table_grad.index_add_(0, x.reshape(-1), dh.reshape(-1, dh.shape[-1]))
        put("emb.weight", self.emb.weight, table_grad)
        del table_grad
        if sink is not None:
            check(set(sink.trace) == self.keys)
        if not updating:
            check(not opt.trace)
            self.ready = True
            return {"loss": value}
        nodes.update(self._base_leaves())
        check(set(nodes) == self.keys == set(opt.trace))
        check(sum(d["count"] for d in opt.trace.values()) == self.net.count())
        check(all(torch.isfinite(t).all().item() for t in opt.state.values()))
        changes = [
            sum(
                t["changed"]
                for k, t in opt.trace.items()
                if k.startswith(f"blocks.{i}.")
            )
            for i in range(self.n)
        ]
        check(min(changes) > 0 and opt.trace["emb.weight"]["changed"] > 0)
        self.ready = True
        return {
            "loss": value,
            "weights": root(nodes),
            "least_changes": min(changes),
            "targets": int(y.ne(-100).sum().item()),
        }
