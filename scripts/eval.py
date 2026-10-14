import argparse
import random
from pathlib import Path

import pandas as pd


def prf(pred, gold):
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return tp, p, r, f1


def load_sets(path, keys):
    df = pd.read_csv(path, dtype=str)
    return {k: set(g["message_id"]) for k, g in df.groupby(keys)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gold = load_sets(data / "gold.csv", "project")
    universe = load_sets(data / "universe.csv", "project")
    preds = load_sets(data / "predictions.csv", ["method", "project"])

    rows = []
    for (method, project), pred in preds.items():
        if project not in gold:
            print(f"skip {method}/{project}: no gold set")
            continue
        g = gold[project]
        pred = pred & universe.get(project, pred)
        tp, p, r, f1 = prf(pred, g)
        rows.append(dict(method=method, project=project, n_pred=len(pred), n_gold=len(g),
                         tp=tp, precision=p, recall=r, f1=f1, f1_std=0.0))

    rng = random.Random(args.seed)
    for project, g in gold.items():
        pool = sorted(universe.get(project, set()))
        k = min(len(g), len(pool))
        if k == 0:
            continue
        s = pd.DataFrame([prf(set(rng.sample(pool, k)), g) for _ in range(args.runs)],
                         columns=["tp", "precision", "recall", "f1"])
        rows.append(dict(method="random", project=project, n_pred=k, n_gold=len(g),
                         tp=s.tp.mean(), precision=s.precision.mean(),
                         recall=s.recall.mean(), f1=s.f1.mean(), f1_std=s.f1.std()))

    res = pd.DataFrame(rows).sort_values(["project", "f1"], ascending=[True, False])
    res.to_csv(out / "benchmark_v1.csv", index=False, float_format="%.3f")
    summary = res.groupby("method")[["precision", "recall", "f1"]].mean().sort_values("f1", ascending=False)
    summary.to_csv(out / "benchmark_v1_summary.csv", float_format="%.3f")
    print(res.to_string(index=False, float_format="%.3f"))
    print("\nMacro average per method:")
    print(summary.to_string(float_format="%.3f"))


if __name__ == "__main__":
    main()
