"""Method B: graph clustering over participants and time.

Per mailbox:
  1. group emails into threads (subject without RE:/FW:)
  2. people graph: two people are linked when they take part in the same thread
     (the mailbox owner is left out, because they are in every email)
  3. Louvain communities
  4. select communities where the people are mostly active in keyword-hit emails
     (same 20% seed rule as Method A, no labels used)
  5. select the emails of these people inside the time window of the keyword hits

Adds the methods "graph" and "keyword+graph" to data/predictions.csv.

Run from the repo root:
  python scripts/predict_graph.py                    # all projects
  python scripts/predict_graph.py sun_devil_hyatt    # one project
"""
import re
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timedelta
from itertools import combinations
from pathlib import Path

import networkx as nx
import pandas as pd

from predict import PROJECTS, keyword_hits

DB = Path("data/processed/enron.db")
OUT = Path("data/predictions.csv")
SEED_SHARE = 0.2
MAX_THREAD_PEOPLE = 25      # skip mass mails and newsletters
TIME_PAD_DAYS = 30


def addresses(*fields):
    out = set()
    for f in fields:
        for a in re.split(r"[,;\s]+", (f or "").lower()):
            if "@" in a:
                out.add(a.strip("<>'\""))
    return out


def thread_key(subject):
    s = (subject or "").lower()
    while True:
        t = re.sub(r"^\s*(re|fw|fwd|aw|wg)\s*:\s*", "", s)
        if t == s:
            return re.sub(r"\s+", " ", s).strip() or "(no subject)"
        s = t


def load(con, mailbox):
    emails, mids = {}, {}
    for h, mid, date, sender, to, cc, subject in con.execute(
            "SELECT body_hash, message_id, date_utc, sender, recipients_to, recipients_cc, subject "
            "FROM emails WHERE mailbox=? ORDER BY id", (mailbox,)):
        emails.setdefault(h, dict(date=date or "", people=addresses(sender, to, cc),
                                  thread=thread_key(subject)))
        mids.setdefault(h, set()).add(mid)
    return emails, mids


def graph_select(emails, seeds, seed_share=SEED_SHARE, resolution=1.0):
    owner = Counter(p for e in emails.values() for p in e["people"]).most_common(1)[0][0]
    threads = {}
    for e in emails.values():
        threads.setdefault(e["thread"], set()).update(e["people"] - {owner})

    G = nx.Graph()
    for people in threads.values():
        G.add_nodes_from(people)
        if len(people) > MAX_THREAD_PEOPLE:
            continue
        for a, b in combinations(sorted(people), 2):
            w = G[a][b]["weight"] + 1 if G.has_edge(a, b) else 1
            G.add_edge(a, b, weight=w)
    communities = nx.community.louvain_communities(G, weight="weight", seed=42,
                                                   resolution=resolution)

    active = Counter(p for e in emails.values() for p in e["people"] - {owner})
    seed_active = Counter(p for h in seeds for p in emails[h]["people"] - {owner})
    selected_people = set()
    for c in communities:
        total = sum(active[p] for p in c)
        if total and sum(seed_active[p] for p in c) / total >= seed_share:
            selected_people |= c

    dates = sorted(emails[h]["date"] for h in seeds if emails[h]["date"])
    if not dates or not selected_people:
        return set(), len(communities), 0
    lo = datetime.fromisoformat(dates[len(dates) // 20]) - timedelta(days=TIME_PAD_DAYS)
    hi = datetime.fromisoformat(dates[-1 - len(dates) // 20]) + timedelta(days=TIME_PAD_DAYS)
    sel = {h for h, e in emails.items()
           if e["date"] and lo <= datetime.fromisoformat(e["date"]) <= hi
           and (e["people"] - {owner}) & selected_people}
    return sel, len(communities), len(selected_people)


def main():
    names = sys.argv[1:] or list(PROJECTS)
    con = sqlite3.connect(DB)
    rows = []
    for project in names:
        mailbox, query = PROJECTS[project]
        emails, mids = load(con, mailbox)
        kw = keyword_hits(con, mailbox, query) & set(emails)
        gr, n_comm, n_people = graph_select(emails, kw)
        print(f"{project} ({mailbox}): keyword={len(kw)}  graph={len(gr)} "
              f"({n_people} people from {n_comm} communities)  union={len(kw | gr)}")
        for method, sel in [("graph", gr), ("keyword+graph", kw | gr)]:
            rows += [(method, project, m) for h in sel for m in mids[h]]
    con.close()

    new = pd.DataFrame(rows, columns=["method", "project", "message_id"])
    if OUT.exists():
        old = pd.read_csv(OUT, dtype=str)
        drop = old.project.isin(names) & old.method.isin(["graph", "keyword+graph"])
        new = pd.concat([old[~drop], new])
    new.to_csv(OUT, index=False)
    print("saved", OUT)


if __name__ == "__main__":
    main()
