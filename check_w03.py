"""Exercise evaluation, checksums and fail-closed paths without real training."""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import torch

from w03_compare import development, evaluate, local_archive, require


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(64, 16)
        torch.nn.init.zeros_(self.emb.weight)

    def hidden(self, ids):
        return self.emb(ids)


def main():
    require(__debug__, "Enable checks")
    torch.set_num_threads(1)
    dev = development()
    assert dev.keys() == {"he", "en"}
    tiny = {k: rows % 64 for k, rows in dev.items()}
    net = Toy()
    scores = evaluate(net, tiny)
    for lang, items in scores.items():
        assert items["targets"] == 4096
        assert len(items["windows"]) == 128
        assert abs(items["nll"] - math.log(64)) < 1e-5
        changed = tiny[lang][:, :17].clone()
        tiny[lang][:, :17] = 0
        assert evaluate(net, {lang: tiny[lang]})[lang] == items
        tiny[lang][:, :17] = changed
    assert all(v.grad is None for v in net.parameters())
    with tempfile.TemporaryDirectory() as t:
        bad = Path(t) / "bad.zip"
        bad.write_bytes(b"not a numeric return")
        for arg in (None, bad):
            try:
                local_archive(arg)
            except ValueError:
                continue
            raise AssertionError("Accepted missing or wrong file")
    print(
        "Verified development manifest, toy NLL, 4,096 targets per language and missing/malformed return rejection."
    )


if __name__ == "__main__":
    main()
