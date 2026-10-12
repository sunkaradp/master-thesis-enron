"""Idea 01: cluster Hyatt's mailbox with sentence embeddings, compare with the Sun Devil reference set."""
import csv
import sqlite3
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans

DB = Path("data/processed/enron.db")
REF = Path("results/sun_devil_reference.csv")
CACHE = Path("data/processed/hyatt-k_embeddings.npz")
OUT = Path("results/cluster_eval.csv")
MAILBOX = "hyatt-k"
MODEL = "all-MiniLM-L6-v2"
KS = [10, 20, 40]


def load():
    con = sqlite3.connect(DB)
    emails = {}
    for h, subject, body in con.execute(
            "SELECT body_hash, subject, body FROM emails WHERE mailbox = ? ORDER BY id", (MAILBOX,)):
        emails.setdefault(h, (subject or "", (body or "")[:2000]))
    with open(REF, encoding="utf-8") as f:
        ref_rows = list(csv.DictReader(f))
    ref, folder_only = set(), set()
    for r in ref_rows:
        (h,) = con.execute("SELECT body_hash FROM emails WHERE id = ?", (int(r["id"]),)).fetchone()
        ref.add(h)
        if r["in_folder"] == "True" and r["keyword_hit"] == "False":
            folder_only.add(h)
    con.close()
    return emails, ref, folder_only


def embed(emails):
    hashes = list(emails)
    if CACHE.exists():
        data = np.load(CACHE, allow_pickle=True)
        if list(data["hashes"]) == hashes:
            print("Using cached embeddings")
            return hashes, data["X"]
    texts = [f"{s}\n{b}" for s, b in emails.values()]
    model = SentenceTransformer(MODEL)
    X = model.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    np.savez(CACHE, hashes=np.array(hashes, dtype=object), X=X)
    return hashes, X


def main():
    emails, ref, folder_only = load()
    hashes, X = embed(emails)
    print(f"Emails: {len(hashes)} | reference: {len(ref)} | folder-only (keyword misses): {len(folder_only)}")
    results = []
    for k in KS:
        labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X)
        clusters = {}
        for h, c in zip(hashes, labels):
            clusters.setdefault(c, set()).add(h)
        selected = set()
        best = (0, None)
        for c, members in clusters.items():
            hit = len(members & ref)
            if hit / len(members) >= 0.5:
                selected |= members
            p, r = hit / len(members), hit / len(ref)
            f1 = 2 * p * r / (p + r) if p + r else 0
            if f1 > best[0]:
                best = (f1, c)
        tp = len(selected & ref)
        prec = tp / len(selected) if selected else 0
        rec = tp / len(ref)
        fo = len(selected & folder_only) / len(folder_only)
        results.append({"k": k, "selected_clusters_emails": len(selected), "precision": round(prec, 3),
                        "recall": round(rec, 3), "folder_only_recall": round(fo, 3),
                        "best_single_cluster_f1": round(best[0], 3)})
        print(f"\nk={k}: clusters with >=50% Sun Devil -> {len(selected)} emails | "
              f"precision {prec:.1%} | recall {rec:.1%} | keyword-miss recall {fo:.1%}")
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    print("\nSaved", OUT)


if __name__ == "__main__":
    main()
