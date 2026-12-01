"""Keyword-miss recall: how many folder emails WITHOUT a keyword hit does each method find?

Section 4.6 promises this as the fair comparison for methods that do not use the
project name. Also reports precision/recall/F1 per method and project, including
Method C ("llm") where it exists. Reads only existing files, no API calls.

Inputs:  data/gold.csv, data/universe.csv, data/predictions.csv
Output:  results/keyword_miss.csv, results/keyword_miss_summary.csv

Run from the repo root:
  python scripts/keyword_miss.py
"""
import math
from pathlib import Path

import pandas as pd


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def main():
    data, out = Path("data"), Path("results")
    gold = pd.read_csv(data / "gold.csv", dtype=str)
    universe = pd.read_csv(data / "universe.csv", dtype=str)
    preds = pd.read_csv(data / "predictions.csv", dtype=str)

    all_methods = set(preds.method) - {"llm"}
    rows = []
    for project, g in gold.groupby("project"):
        uni = set(universe[universe.project == project].message_id)
        G = set(g.message_id)
        kw = set(preds[(preds.project == project) & (preds.method == "keyword")].message_id) & uni
        miss = G - kw  # folder emails that keyword search does not find
        here = set(preds[preds.project == project].method)
        # A method that selected nothing on a project scored zero there; only Method C
        # ("llm") is limited to the projects where it was actually run.
        for method in sorted(all_methods | (here & {"llm"})):
            S = set(preds[(preds.project == project) & (preds.method == method)].message_id) & uni
            tp = len(S & G)
            prec = tp / len(S) if S else 0.0
            rec = tp / len(G) if G else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            k = len(S & miss)
            lo, hi = wilson(k, len(miss))
            rows.append(dict(project=project, method=method, n_set=len(S), n_gold=len(G),
                             n_keyword_miss=len(miss), found_miss=k,
                             miss_recall=k / len(miss) if miss else float("nan"),
                             miss_lo=lo, miss_hi=hi, precision=prec, recall=rec, f1=f1))

    res = pd.DataFrame(rows).sort_values(["project", "method"])
    out.mkdir(exist_ok=True)
    res.to_csv(out / "keyword_miss.csv", index=False, float_format="%.3f")

    # Macro over the projects where a method exists (Method C exists only for some).
    summary = (res.groupby("method")
               .agg(projects=("project", "nunique"), miss_recall=("miss_recall", "mean"),
                    found_miss=("found_miss", "sum"), n_keyword_miss=("n_keyword_miss", "sum"),
                    precision=("precision", "mean"), recall=("recall", "mean"), f1=("f1", "mean"))
               .reset_index())
    summary["pooled_miss_recall"] = summary.found_miss / summary.n_keyword_miss
    summary = summary.sort_values("miss_recall", ascending=False)
    summary.to_csv(out / "keyword_miss_summary.csv", index=False, float_format="%.3f")

    pd.set_option("display.width", 160)
    print(res.to_string(index=False, float_format="%.3f"))
    print("\nMacro over the projects where each method exists:")
    print(summary.to_string(index=False, float_format="%.3f"))
    print("\nsaved", out / "keyword_miss.csv", "and", out / "keyword_miss_summary.csv")


if __name__ == "__main__":
    main()
