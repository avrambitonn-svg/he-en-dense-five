"""Small CPU-only reproducibility probe. Uses synthetic numbers, never model data.

Run once while the CPU is idle: python cpu_probe.py
Diagnostic run only: python cpu_probe.py --diagnose
No files, downloads, device identifiers or updates. This is not training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
from pathlib import Path
from time import perf_counter, process_time


def probe(diagnose=False):
    for k in ("ONEDNN_VERBOSE", "DNNL_VERBOSE", "MKLDNN_VERBOSE"):
        os.environ.pop(k, None)
    os.environ.update(
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
        OMP_MAX_ACTIVE_LEVELS="1",
        OMP_WAIT_POLICY="PASSIVE",
        OMP_DYNAMIC="FALSE",
        MKL_DYNAMIC="FALSE",
    )
    if diagnose:
        os.environ["ONEDNN_VERBOSE"] = "1"
    import torch

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    gen = torch.Generator().manual_seed(643891)

    def matrix(m, n):
        return (
            torch.randint(-125, 126, (m, n), dtype=torch.int16, generator=gen)
            .to(torch.bfloat16)
            .mul_(1 / 128)
        )

    def digest(t):
        return hashlib.sha256(
            memoryview(t.view(torch.uint8).numpy()).cast("B")
        ).hexdigest()

    cpu = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
    fields = {
        line.partition(":")[0].strip(): line.partition(":")[2].strip()
        for line in cpu.splitlines()
    }
    x, w, g = matrix(1024, 1536), matrix(17920, 1536), matrix(1024, 17920)
    pairs = {"forward": (x, w.T), "dx": (g, w), "dw": (g.T, x)}
    result = {
        "schema": 1,
        "model": fields["model name"],
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "interop": torch.get_num_interop_threads(),
        "visible_cpus": len(os.sched_getaffinity(0)),
        "bf16_flag": "avx512_bf16" in fields["flags"].split(),
        "input_sha256": [digest(t) for t in (x, w, g)],
        "flops_per_call": 2 * 1024 * 1536 * 17920,
        "targets": 0,
        "diagnostic_only": diagnose,
    }
    cpu_max = Path("/sys/fs/cgroup/cpu.max")
    if cpu_max.exists():
        result["cpu_max"] = cpu_max.read_text().strip()
    samples = {k: [] for k in pairs}
    warmup = {}
    outputs = {}
    with torch.inference_mode():
        for i in range(1 if diagnose else 6):
            names = list(pairs)
            for name in names[i % 3 :] + names[: i % 3]:
                a, b = pairs[name]
                c = process_time()
                t = perf_counter()
                y = torch.mm(a, b)
                wall = perf_counter() - t
                used = process_time() - c
                if y.dtype != torch.bfloat16 or y.shape != (a.shape[0], b.shape[1]):
                    raise ValueError("Wrong output")
                if i == 0 or i == 5:
                    h = digest(y)
                    if outputs.setdefault(name, h) != h:
                        raise ValueError("Unstable output")
                if i == 0:
                    warmup[name] = round(1000 * wall, 4)
                else:
                    samples[name].append([round(wall * 1000, 4), round(used * 1000, 4)])
                del y
    result["output_sha256"] = outputs
    if not diagnose:
        result["unscored_warmup_ms"] = warmup
        result["samples_wall_cpu_ms"] = samples
        result["median_ms"] = {
            k: statistics.median(s[0] for s in v) for k, v in samples.items()
        }
        result["median_cpu_ms"] = {
            k: statistics.median(s[1] for s in v) for k, v in samples.items()
        }
        result["aggregate_gflops_s"] = round(
            15
            * result["flops_per_call"]
            / 1e6
            / sum(u[0] for v in samples.values() for u in v),
            3,
        )
    print(json.dumps(result, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnose", action="store_true")
    probe(parser.parse_args().diagnose)
