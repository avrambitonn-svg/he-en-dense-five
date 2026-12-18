"""Exact final-pass vectorization test for the fixed stochastic BF16 update.

Isolates cs.data() only where no floating-point reduction is performed.
Reference: he-en-dense-five issue 1, comment 7827780033.
"""

from __future__ import annotations

import ast
import ctypes
import hashlib
import json
import re
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

HOME = Path(__file__).resolve().parent
ORIGINAL = "972588c6eac67a931dd86f28b3decdcd597d1088b21dd3e02ad26ebeb0c3aba2"
WRAPPER = "49ab643df596791c5ca63724a3965d42b8ca689393cb34e928068b88eb171110"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def source():
    raw = (HOME / "factored_cpu.cpp").read_bytes()
    wrapper = (HOME / "dense_fast.py").read_bytes()
    if not __debug__ or sha(raw) != ORIGINAL or sha(wrapper) != WRAPPER:
        raise RuntimeError("Unrecognized C++ source or Python wrapper")
    original = raw.decode()
    lines = original.splitlines(keepends=True)
    assert "float eta =" in lines[105]
    assert (
        lines[94] == lines[116]
        and "cs[j]" in lines[116]
        and "u16 previous" in lines[117]
    )
    lines[116] = lines[116].replace("cs[j]", "col_scale[j]")
    lines.insert(106, "        const float * const col_scale = cs.data();\n")
    tuned = "".join(lines)
    assert tuned.count("col_scale") == 2
    assert tuned.split("float eta =")[0] == original.split("float eta =")[0]
    flags = [
        ast.literal_eval(n.value)
        for n in ast.parse(wrapper).body
        if isinstance(n, ast.Assign) and n.targets[0].id == "FLAGS"
    ]
    assert (
        len(flags) == 1
        and "-ffp-contract=off" in flags[0]
        and "-ffast-math" not in flags[0]
    )
    return (original, tuned), flags[0]


def diagnostic():
    texts, flags = source()
    info = {
        "compiler": subprocess.check_output(
            ["g++", "--version"], text=True
        ).splitlines()[0],
        "flags": flags,
        "cases": {},
    }
    for label, s in zip(("control", "last_only"), texts, strict=True):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "step.cpp").write_text(s)
            subprocess.run(
                [
                    "g++",
                    *flags,
                    "-fopt-info-vec-all=vec.txt",
                    "-S",
                    "step.cpp",
                    "-o",
                    "step.s",
                ],
                cwd=p,
                check=True,
            )
            report = (p / "vec.txt").read_text()
            output = (p / "step.s").read_text()
            result = {}
            for i, line in enumerate(s.splitlines(), 1):
                if "float grad=" not in line and "float x=widen(g" not in line:
                    continue
                group = "moments" if i < 75 else "rms" if i < 104 else "round"
                result[group] = [
                    v
                    for v in report.splitlines()
                    if v.startswith(f"step.cpp:{i}:")
                    and ("loop vectorized" in v or "couldn't vectorize loop" in v)
                ]
            info["cases"][label] = {
                "sha256": sha(s.encode()),
                "optimizer_loops": result,
                "vpmulld": len(re.findall(r"\bvpmulld\b", output)),
                "imul": len(re.findall(r"\bimull\b", output)),
            }
    return info


@lru_cache(maxsize=1)
def build():
    from dense_fast import FLAGS, kernel

    ref = kernel()
    texts, flags = source()
    assert flags == FLAGS
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        (folder / "step.cpp").write_text(texts[1])
        subprocess.run(
            ["g++", *FLAGS, "step.cpp", "-o", "step.so"], check=True, cwd=folder
        )
        fn = ctypes.CDLL(str(folder / "step.so")).update_matrix
    fn.argtypes = ref.argtypes
    fn.restype = ref.restype
    return fn


if __name__ == "__main__":
    print(json.dumps(diagnostic(), indent=2))
