"""Evaluate keyword search against human-filed project folders (recall + misses)."""
import csv
import sqlite3
from pathlib import Path

DB = Path("data/processed/enron.db")
OUT = Path("results/folder_eval.csv")
PROJECTS = [
    ("sun_devil", "hyatt-k", "projects/sun_devil", '"sun devil" OR sundevil*'),
    ("red_rock", "campbell-l", "redrock_mainline_expansion", '"red rock" OR redrock*'),
    ("southern_trails", "mcconnell-m", "tw_projects/southern_trails", '"southern trails"'),
]


def main():
    con = sqlite3.connect(DB)
    results = []
    for name, mailbox, folder, query in PROJECTS:
        folder_rows = {}
        for h, date, subject in con.execute(
                "SELECT body_hash, date_utc, subject FROM emails WHERE mailbox = ? AND folder = ?",
                (mailbox, folder)):
            folder_rows.setdefault(h, (date or "", subject or ""))
        hits_all = {h for (h,) in con.execute(
            "SELECT e.body_hash FROM emails_fts JOIN emails e ON e.id = emails_fts.rowid "
            "WHERE emails_fts MATCH ?", (query,))}
        hits_mb = {h for (h,) in con.execute(
            "SELECT e.body_hash FROM emails_fts JOIN emails e ON e.id = emails_fts.rowid "
            "WHERE emails_fts MATCH ? AND e.mailbox = ?", (query, mailbox))}

        found = set(folder_rows) & hits_all
        missed = set(folder_rows) - hits_all
        outside = hits_mb - set(folder_rows)
        recall = len(found) / len(folder_rows) if folder_rows else 0
        results.append({
            "project": name, "mailbox": mailbox, "folder": folder, "query": query,
            "folder_emails": len(folder_rows), "keyword_hits_corpus": len(hits_all),
            "found": len(found), "missed": len(missed), "recall": round(recall, 3),
            "keyword_hits_same_mailbox_outside_folder": len(outside),
        })

        print(f"\n=== {name} ({mailbox} / {folder}) ===")
        print(f"Folder emails: {len(folder_rows)} | keyword hits in corpus: {len(hits_all)}")
        print(f"Recall: {recall:.1%}  ({len(found)} found, {len(missed)} missed)")
        print(f"Keyword hits in {mailbox} but outside the folder: {len(outside)}")
        print("Missed emails (first 15):")
        for date, subject in sorted(folder_rows[h] for h in missed)[:15]:
            print(f"  {date[:10]}  {subject}")
    con.close()

    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    print("\nSaved", OUT)


if __name__ == "__main__":
    main()
