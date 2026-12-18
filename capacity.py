"""Read-only memory check and BF16 sizing examples. Standard library only."""

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GIB = 2**30
FULL = 1_543_714_304
# Linux ru_maxrss in KiB from our complete step 1,891 (one local host).
RSS_KIB = (8_653_260, 4_758_040, 4_294_740)
# Independent CPU tests matched against their respective controls.
# Full run used 122,880 targets, two-stage trial 12,288 and split 11/17.
SMALL_CHUNK_RSS_KIB = (7_633_244, 3_959_112, 4_097_796)
WIRE_BYTES = 12_593_024


def numeric(path):
    try:
        value = path.read_text().strip()
        return int(value) if value.isdecimal() else None
    except OSError:
        return None


def memory(proc=Path("/proc/meminfo"), cgroup=Path("/sys/fs/cgroup")):
    """Physical limit and conservative headroom, never count swap as RAM."""
    host = {}
    try:
        for line in proc.read_text().splitlines():
            key, _, value = line.partition(":")
            if key in ("MemTotal", "MemAvailable"):
                host[key] = int(value.split()[0]) * 1024
    except (OSError, ValueError):
        pass
    limits = [host["MemTotal"]] if "MemTotal" in host else []
    unused = [host["MemAvailable"]] if "MemAvailable" in host else []
    # The exposed cgroup root can differ from the process subdirectory.
    groups = [cgroup]
    if cgroup == Path("/sys/fs/cgroup"):
        try:
            for line in Path("/proc/self/cgroup").read_text().splitlines():
                if line.startswith("0::/"):
                    sub = Path(line[4:])
                    if not sub.is_absolute() and ".." not in sub.parts:
                        groups += [
                            cgroup.joinpath(*sub.parts[:n])
                            for n in range(1, len(sub.parts) + 1)
                        ]
        except OSError:
            pass
    for group in groups:
        limit = numeric(group / "memory.max")
        used = numeric(group / "memory.current")
        if limit is not None:
            limits.append(limit)
            if used is not None:
                unused.append(max(0, limit - used))
    maximum = min(limits, default=None)
    return maximum, min(unused + limits, default=None) if unused else None


def known_download():
    base = json.loads((ROOT / "parent.json").read_bytes())
    extra = json.loads((ROOT / "live-origin.json").read_bytes())
    return sum(p["bytes"] for p in base["parts"]) + extra["bytes"]


def describe(params, machines, capacity):
    weights = params * 2
    lines = [
        f"{params:,} פרמטרים ב־BF16 דורשים {weights / 1e9:.3f} GB שהם {weights / GIB:.3f} GiB למשקולות בלבד.",
        "האימון צריך מקום נוסף לתוצאות ביניים, לנגזרות ולעדכון המשקולות.",
    ]
    if capacity is not None:
        lines.append(
            f"ב־{machines} מחשבים זהים עם {capacity / GIB:.2f} GiB לכל מחשב, "
            f"לעותק מלא אחד עדיין זמינים לכל היותר {capacity / GIB:.2f} GiB."
        )
        if weights >= capacity:
            lines.append(
                "אין מקום בזיכרון לעותק מלא ולאימון. נדרשת חלוקה או שיטה אחרת."
            )
        elif weights >= 13 * GIB:
            lines.append(
                "המשקולות לבדן מגיעות לסף הניסוי המקומי של 13 GiB או עוברות אותו."
            )
        else:
            lines.append(
                "המשקולות לבדן נכנסות במגבלה. זו אינה בדיקת התאמה של האימון כולו."
            )
    if params == FULL:
        total, left, right = (x / 2**20 for x in RSS_KIB)
        compact, first, second = (x / 2**20 for x in SMALL_CHUNK_RSS_KIB)
        lines += [
            f"בצעד 1,891 נמדד שיא של {total:.2f} GiB בתהליך מלא.",
            f"כשפיצלנו את אותו צעד לשני תהליכים במחשב אחד, נמדדו {left:.2f} ו־{right:.2f} GiB.",
            f"בבדיקת 122,880 מטרות עם מקטעי שגיאה קטנים נמדד שיא של {compact:.2f} GiB לעותק מלא.",
            f"בניסוי עם 12,288 מטרות בחלוקת 11 ו־17 שכבות נמדדו {first:.2f} ו־{second:.2f} GiB לתהליך.",
            "יש להשאיר זיכרון נוסף למערכת, לטעינת המודל, לשחזור ולשמירות. שיא התהליך אינו דרישת המינימום למחשב.",
            f"בפיצול עברו {WIRE_BYTES:,} בתים לצעד לפני תקורה. בין שני מחשבים דרוש חיבור פרטי ישיר.",
            f"הורדת הבסיס ונקודת ההתחלה מ־GitHub דורשת {known_download() / 1e9:.3f} GB לפני תקורת הרשת.",
            "נדרש גם דיסק לשמירות. לפרויקט הנוכחי מומלצים כ־14 GiB פנויים מראש.",
            "התוצאות עשויות להשתנות, במיוחד בחישוב קבוצתי, בשמירה ובשחזור.",
        ]
    else:
        lines.append(
            "זהו תרחיש לחישוב גודל בלבד. מדידות האימון קיימות עבור המודל המקורי."
        )
    return lines


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--params", type=int, default=FULL)
    p.add_argument(
        "--machines", type=int, default=1, help="Number of identical machines"
    )
    p.add_argument(
        "--ram",
        type=float,
        help="Hypothetical GiB per host, instead of a local reading",
    )
    a = p.parse_args()
    if not 0 < a.params <= 10**15 or not 0 < a.machines <= 10**6:
        p.error("Specify a positive, bounded number of parameters and machines")
    if a.ram is None:
        capacity, unused = memory()
        if unused is not None:
            print(
                f"פנוי לפי אומדן שמרני כרגע, ללא שחרור מטמון, {unused / GIB:.2f} GiB."
            )
        if capacity is None:
            print("לא זוהתה מגבלת הזיכרון המקומית. אפשר להזין אותה באמצעות --ram.")
        print(
            f"שטח דיסק פנוי בתיקיית הפרויקט {shutil.disk_usage(ROOT).free / GIB:.2f} GiB."
        )
    else:
        if not 0 < a.ram <= 10**7:
            p.error("Specify finite positive GiB per host")
        capacity = int(a.ram * GIB)
    print(*describe(a.params, a.machines, capacity), sep="\n")


if __name__ == "__main__":
    main()
