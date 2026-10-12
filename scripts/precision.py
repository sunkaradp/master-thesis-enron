"""Precision of keyword search from the manually labeled sample (with 95% Wilson interval)."""
import csv
import math
from pathlib import Path

SAMPLE = Path("results/sun_devil_precision_sample.csv")
OUT = Path("results/sun_devil_precision.txt")
OUTSIDE_HITS = 112  # keyword hits in hyatt-k outside the sun_devil folder


def read_rows():
    raw = SAMPLE.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    first = text.splitlines()[0]
    delim = ";" if first.count(";") > first.count(",") else ","
    return list(csv.DictReader(text.splitlines(), delimiter=delim))


def wilson(k, n, z=1.96):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def main():
    rows = read_rows()
    labels = [r["is_sun_devil_y_n"].strip().lower() for r in rows]
    yes, no = labels.count("y"), labels.count("n")
    empty = len(labels) - yes - no
    if empty:
        print(f"{empty} rows still have no y/n label. Finish labeling first.")
        return
    n = yes + no
    lo, hi = wilson(yes, n)
    lines = [
        f"Labeled sample: {n} (y = {yes}, n = {no})",
        f"Precision of keyword hits outside the folder: {yes / n:.1%}",
        f"95% Wilson interval: {lo:.1%} - {hi:.1%}",
        f"Estimated real Sun Devil emails Hyatt did not file: "
        f"{round(yes / n * OUTSIDE_HITS)} of {OUTSIDE_HITS} "
        f"({round(lo * OUTSIDE_HITS)} - {round(hi * OUTSIDE_HITS)})",
    ]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
