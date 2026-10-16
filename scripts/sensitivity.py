"""Sensitivity analysis: how much do Methods A and B depend on their settings?

Method A: seed share (0.1, 0.2, 0.3, 0.5) x emails per cluster (50, 100, 200, which sets k)
Method B: seed share (0.1, 0.2, 0.3, 0.5) x Louvain resolution (0.5, 1.0, 2.0)
Each setting is scored with precision, recall and F1 against the employee folders.
Uses the cached embeddings from predict.py, so run predict.py once before.

Run from the repo root:
  python scripts/sensitivity.py
Output: results/sensitivity.csv, results/sensitivity_macro.csv
"""
import sqlite3
from pathlib import Path

import pandas as pd

from predict import PROJECTS, embed, keyword_hits, load_mailbox, seeded_clusters
from predict_graph import graph_select, load as load_graph

DB = Path("data/processed/enron.db")
SEED_SHARES = [0.1, 0.2, 0.3, 0.5]
PER_CLUSTER = [50, 100, 200]
RESOLUTIONS = [0.5, 1.0, 2.0]


def score(sel_hashes, mids, gold, universe):
    pred = {m for h in sel_hashes for m in mids[h]} & universe
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    return dict(n_pred=len(pred), precision=p, recall=r, f1=2 * p * r / (p + r) if p + r else 0.0)


def main():
    gold_df = pd.read_csv("data/gold.csv", dtype=str)
    uni_df = pd.read_csv("data/universe.csv", dtype=str)
    con = sqlite3.connect(DB)
    rows = []
    for project, (mailbox, query) in PROJECTS.items():
        if project not in set(gold_df.project):
            continue
        gold = set(gold_df[gold_df.project == project].message_id)
        universe = set(uni_df[uni_df.project == project].message_id)
        print(f"{project} ({mailbox})")

        emails, mids = load_mailbox(con, mailbox)
        kw = keyword_hits(con, mailbox, query) & set(emails)
        hashes, X = embed(mailbox, emails)
        for share in SEED_SHARES:
            for per in PER_CLUSTER:
                sel, k = seeded_clusters(hashes, X, kw, seed_share=share, per_cluster=per)
                rows.append(dict(project=project, method="A", seed_share=share, setting=f"per_cluster={per}", k=k,
                                 **score(sel, mids, gold, universe)))

        g_emails, g_mids = load_graph(con, mailbox)
        g_kw = kw & set(g_emails)
        for share in SEED_SHARES:
            for res in RESOLUTIONS:
                sel, _, _ = graph_select(g_emails, g_kw, seed_share=share, resolution=res)
                rows.append(dict(project=project, method="B", seed_share=share, setting=f"resolution={res}",
                                 **score(sel, g_mids, gold, universe)))
    con.close()

    res = pd.DataFrame(rows)
    out = Path("results")
    out.mkdir(exist_ok=True)
    res.to_csv(out / "sensitivity.csv", index=False, float_format="%.3f")
    macro = res.groupby(["method", "seed_share", "setting"])[["precision", "recall", "f1"]].mean().reset_index()
    macro.to_csv(out / "sensitivity_macro.csv", index=False, float_format="%.3f")
    print(macro.to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
