"""Hybrid: keyword hits + Sun Devil clusters (k=20), compared with each method alone."""
import sqlite3
from pathlib import Path

from sklearn.cluster import KMeans

from cluster_eval import embed, load

DB = Path("data/processed/enron.db")
QUERY = '"sun devil" OR sundevil*'
K = 20


def main():
    emails, ref, folder_only = load()
    hashes, X = embed(emails)
    con = sqlite3.connect(DB)
    keyword = {h for (h,) in con.execute(
        "SELECT e.body_hash FROM emails_fts JOIN emails e ON e.id = emails_fts.rowid "
        "WHERE emails_fts MATCH ? AND e.mailbox = 'hyatt-k'", (QUERY,))}
    con.close()

    labels = KMeans(n_clusters=K, n_init=10, random_state=42).fit_predict(X)
    clusters = {}
    for h, c in zip(hashes, labels):
        clusters.setdefault(c, set()).add(h)
    cluster_sel = set()
    for members in clusters.values():
        if len(members & ref) / len(members) >= 0.5:
            cluster_sel |= members

    print(f"{'method':22} {'emails':>7} {'precision':>10} {'recall':>8} {'kw-miss recall':>15}")
    for name, s in [("keyword", keyword), (f"cluster k={K}", cluster_sel),
                    ("keyword + cluster", keyword | cluster_sel)]:
        tp = len(s & ref)
        print(f"{name:22} {len(s):7} {tp / len(s):10.1%} {tp / len(ref):8.1%} "
              f"{len(s & folder_only) / len(folder_only):15.1%}")

    print("\nCluster emails outside the reference set (check: real Sun Devil or not?):")
    for h in sorted(cluster_sel - ref, key=lambda h: emails[h][0])[:30]:
        print("  ", emails[h][0][:90])


if __name__ == "__main__":
    main()
