"""Canonical tensor fingerprints that can be computed on one machine or two stages.

The root is SHA256 over a domain and sorted (name, dtype, shape, leaf hash)
records, never over paths, pickle or archive metadata. The original archive
SHA256 is separately checked on every restore. Leaves can be hashed in parallel.
"""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor

import torch

from fiveio import canonical, check

DOMAIN = b"bilingual-live-tensors-v1\0"


def leaf(item):
    key, kind, shape, buf = item
    h = hashlib.sha256(canonical([key, kind, shape]))
    h.update(buf)
    return key, h.digest()


def leaves(items, kind, *, partial=False):
    ordered = []
    for k, p in sorted(items):
        if partial and p.is_meta:
            continue
        t = p.detach()
        check(
            t.device.type == "cpu"
            and t.dtype == kind
            and t.ndim in (1, 2)
            and t.is_contiguous()
        )
        if kind == torch.float32:
            check(
                t.ndim == 1 and torch.isfinite(t).all().item() and t.min().item() >= 0
            )
        buf = memoryview(t.view(torch.uint8).numpy()).cast("B")
        ordered.append((k, str(kind), list(t.shape), buf))
    if kind == torch.bfloat16 and sum(len(x[-1]) for x in ordered) > 8 << 20:
        ordered.sort(key=lambda item: len(item[-1]), reverse=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            return dict(pool.map(leaf, ordered))
    return dict(map(leaf, ordered))


def root(nodes):
    h = hashlib.sha256(DOMAIN)
    for name, digest in sorted(nodes.items()):
        check(len(digest) == 32)
        h.update(canonical(name))
        h.update(digest)
    return h.hexdigest()


def weights_hash(model):
    return root(leaves(model.named_parameters(), torch.bfloat16))


def optimizer_hash(state):
    return root(leaves(state.items(), torch.float32))


def two_stage_hashes(model, state):
    """Checkpoint identity using two fixed-size, non-executable digest lists."""
    import torch.distributed as dist

    check(dist.get_world_size() == 2)
    params = dict(model.named_parameters())
    names = sorted(params)
    vectors = sorted(
        p + "." + k
        for k, v in params.items()
        for p in (("r", "c") if v.ndim == 2 else ("v",))
    )
    local = leaves(params.items(), torch.bfloat16, partial=True)
    check(set(state) == {k for k in vectors if k[2:] in local})
    local.update(leaves(state.items(), torch.float32))
    ordered = names + vectors
    zero = b"\x00" * 32
    packed = bytearray(
        b"".join(bytes([int(k in local)]) + local.get(k, zero) for k in ordered)
    )
    raw = torch.frombuffer(packed, dtype=torch.uint8)
    other = torch.empty_like(raw)
    shards = [raw.clone(), other]
    dist.all_gather(shards, raw)
    x, y = (shard.numpy().tobytes() for shard in shards)
    combined = {}
    for i, name in enumerate(ordered):
        j = 33 * i
        check((x[j], y[j]) in ((0, 1), (1, 0)), "Missing or duplicated tensor owner")
        combined[name] = (x if x[j] else y)[j + 1 : j + 33]
    return root({k: combined[k] for k in names}), root(
        {k: combined[k] for k in vectors}
    )
