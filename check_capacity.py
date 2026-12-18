"""Offline checks for capacity.py. No training, downloads or credentials."""

from pathlib import Path
from tempfile import TemporaryDirectory

from capacity import (
    FULL,
    GIB,
    RSS_KIB,
    SMALL_CHUNK_RSS_KIB,
    describe,
    known_download,
    memory,
)


def test():
    with TemporaryDirectory() as tmp:
        d = Path(tmp)
        proc = d / "meminfo"
        assert memory(proc, d) == (None, None)
        proc.write_text("MemTotal: 33554432 kB\nMemAvailable: 20971520 kB\n")
        (d / "memory.max").write_text("max")
        assert memory(proc, d) == (32 * GIB, 20 * GIB)
        (d / "memory.max").write_text(str(16 * GIB))
        (d / "memory.current").write_text(str(12 * GIB))
        assert memory(proc, d) == (16 * GIB, 4 * GIB)
        (d / "memory.current").write_text(str(17 * GIB))
        assert memory(proc, d) == (16 * GIB, 0)
    assert known_download() == 3_785_408_113
    assert 2 * FULL == 3_087_428_608
    assert [round(v / 2**20, 2) for v in RSS_KIB] == [8.25, 4.54, 4.10]
    peaks = ("7.28", "3.78", "3.91")
    assert tuple(f"{x / 2**20:.2f}" for x in SMALL_CHUNK_RSS_KIB) == peaks
    for n in (1, 5, 15):
        for p, expected in [
            (FULL, "8.25"),
            (7_000_000_000, "13.039"),
            (9_000_000_000, "אין מקום"),
        ]:
            text = "\n".join(describe(p, n, 16 * GIB))
            assert "לכל היותר 16.00 GiB" in text and expected in text
            assert ("1,891" in text) == (p == FULL)
            assert all((value in text) == (p == FULL) for value in peaks)
    print(
        "OK: local limits, isolated machines, BF16 sizes, measured peaks and download bytes."
    )


if __name__ == "__main__":
    test()
