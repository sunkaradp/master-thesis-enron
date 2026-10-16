"""95% bootstrap confidence intervals for the folder benchmark.

Resamples the emails of each mailbox (Poisson bootstrap, 1000 replicates) and
recomputes precision, recall and F1 per method. Also gives the paired difference
of each method to keyword search, so you can say whether a method is really
better or worse, and the macro F1 over all projects.

Run from the repo root after predict.py / predict_graph.py:
  python scripts/bootstrap_eval.py
Output: results/bootstrap_ci.csv, results/bootstrap_macro.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--baseline", default="keyword")
    args = ap.parse_args()

    data, out = Path(args.data), Path(args.out)
    gold = pd.read_csv(data / "gold.csv", dtype=str)
    universe = pd.read_csv(data / "universe.csv", dtype=str)
    preds = pd.read_csv(data / "predictions.csv", dtype=str)
    methods = sorted(preds.method.unique())
    rng = np.random.default_rng(args.seed)

    rows, macro = [], {m: [] for m in methods}
    for project, u in universe.groupby("project"):
        ids = u.message_id.drop_duplicates().to_numpy()
        index = {m: i for i, m in enumerate(ids)}
        g = np.zeros(len(ids))
        g[[index[m] for m in gold[gold.project == project].message_id if m in index]] = 1
        if g.sum() == 0:
            continue
        P = {}
        for m in methods:
            p = np.zeros(len(ids))
            sel = preds[(preds.project == project) & (preds.method == m)].message_id
            p[[index[x] for x in sel if x in index]] = 1
            P[m] = p

        f1 = {m: [] for m in methods}
        for start in range(0, args.reps, 100):
            w = rng.poisson(1.0, size=(min(100, args.reps - start), len(ids)))
            n_gold = w @ g
            for m in methods:
                tp, n_pred = w @ (g * P[m]), w @ P[m]
                f1[m].append(np.where(n_pred + n_gold > 0, 2 * tp / np.maximum(n_pred + n_gold, 1), 0))
        f1 = {m: np.concatenate(v) for m, v in f1.items()}

        for m in methods:
            point = 2 * (g * P[m]).sum() / (P[m].sum() + g.sum())
            lo, hi = np.percentile(f1[m], [2.5, 97.5])
            row = dict(project=project, method=m, f1=point, f1_lo=lo, f1_hi=hi)
            if args.baseline in f1 and m != args.baseline:
                d = f1[m] - f1[args.baseline]
                row.update(diff_vs_baseline=d.mean(), diff_lo=np.percentile(d, 2.5),
                           diff_hi=np.percentile(d, 97.5),
                           significant=bool(np.percentile(d, 2.5) > 0 or np.percentile(d, 97.5) < 0))
            rows.append(row)
            macro[m].append(f1[m])

    res = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "bootstrap_ci.csv", index=False, float_format="%.3f")

    mrows = []
    base = np.mean(macro[args.baseline], axis=0) if args.baseline in macro else None
    for m, v in macro.items():
        mf = np.mean(v, axis=0)
        row = dict(method=m, macro_f1=mf.mean(), lo=np.percentile(mf, 2.5), hi=np.percentile(mf, 97.5))
        if base is not None and m != args.baseline:
            d = mf - base
            row.update(diff_vs_baseline=d.mean(), diff_lo=np.percentile(d, 2.5), diff_hi=np.percentile(d, 97.5))
        mrows.append(row)
    mres = pd.DataFrame(mrows).sort_values("macro_f1", ascending=False)
    mres.to_csv(out / "bootstrap_macro.csv", index=False, float_format="%.3f")

    print(res.to_string(index=False, float_format="%.3f"))
    print("\nMacro F1 with 95% bootstrap interval:")
    print(mres.to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
