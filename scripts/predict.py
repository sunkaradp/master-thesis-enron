import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

DB = Path("data/processed/enron.db")
OUT = Path("data/predictions.csv")
MODEL = "all-MiniLM-L6-v2"
SEED_SHARE = 0.2

PROJECTS = {
    "sun_devil_hyatt":    ("hyatt-k",     '"sun devil" OR sundevil*'),
    "sun_devil_campbell": ("campbell-l",  '"sun devil" OR sundevil*'),
    "red_rock":           ("campbell-l",  '"red rock" OR redrock*'),
    "southern_trails":    ("mcconnell-m", '"southern trails" OR "southern trail"'),
    "portland_general":   ("hayslett-r",  '"portland general" OR PGE'),
    "project_stanley":    ("sanders-r",   'stanley'),
    "project_summer":     ("kean-s",      '"project summer"'),
}


def load_mailbox(con, mailbox):
    emails, mids = {}, {}
    for h, mid, subject, body in con.execute(
            "SELECT body_hash, message_id, subject, body FROM emails WHERE mailbox=? ORDER BY id",
            (mailbox,)):
        emails.setdefault(h, (subject or "", (body or "")[:2000]))
        mids.setdefault(h, set()).add(mid)
    return emails, mids


def embed(mailbox, emails):
    cache = Path(f"data/processed/{mailbox}_embeddings.npz")
    hashes = list(emails)
    if cache.exists():
        data = np.load(cache, allow_pickle=True)
        if list(data["hashes"]) == hashes:
            return hashes, data["X"]
    from sentence_transformers import SentenceTransformer
    print(f"  embedding {len(hashes)} emails (first time only, cached after)...")
    texts = [f"{s}\n{b}" for s, b in emails.values()]
    X = SentenceTransformer(MODEL).encode(texts, batch_size=64, show_progress_bar=True,
                                          normalize_embeddings=True)
    np.savez(cache, hashes=np.array(hashes, dtype=object), X=X)
    return hashes, X


def keyword_hits(con, mailbox, query):
    return {h for (h,) in con.execute(
        "SELECT e.body_hash FROM emails_fts JOIN emails e ON e.id = emails_fts.rowid "
        "WHERE emails_fts MATCH ? AND e.mailbox = ?", (query, mailbox))}


def seeded_clusters(hashes, X, seeds, seed_share=SEED_SHARE, per_cluster=100):
    k = int(np.clip(len(hashes) // per_cluster, 10, 300))
    labels = KMeans(n_clusters=k, n_init=3, random_state=42).fit_predict(X)
    selected = set()
    for c in np.unique(labels):
        members = {h for h, l in zip(hashes, labels) if l == c}
        if len(members & seeds) / len(members) >= seed_share:
            selected |= members
    return selected, k


def main():
    names = sys.argv[1:] or list(PROJECTS)
    con = sqlite3.connect(DB)
    rows = []
    for project in names:
        mailbox, query = PROJECTS[project]
        print(f"{project} ({mailbox})")
        emails, mids = load_mailbox(con, mailbox)
        kw = keyword_hits(con, mailbox, query) & set(emails)
        hashes, X = embed(mailbox, emails)
        cl, k = seeded_clusters(hashes, X, kw)
        print(f"  keyword={len(kw)}  cluster={len(cl)} (k={k})  union={len(kw | cl)}")
        for method, sel in [("keyword", kw), ("cluster", cl), ("keyword+cluster", kw | cl)]:
            rows += [(method, project, m) for h in sel for m in mids[h]]
    con.close()

    new = pd.DataFrame(rows, columns=["method", "project", "message_id"])
    if OUT.exists():
        old = pd.read_csv(OUT, dtype=str)
        new = pd.concat([old[~old.project.isin(names)], new])
    new.to_csv(OUT, index=False)
    print("saved", OUT)


if __name__ == "__main__":
    main()
