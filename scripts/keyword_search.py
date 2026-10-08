"""Keyword search over the Enron SQLite database (unique emails only)."""
import csv
import sqlite3
import sys
from pathlib import Path

DB = Path("data/processed/enron.db")
OUT = Path("results")


def search(con, query, limit=15):
    sql = """
        SELECT e.date_utc, e.sender, e.subject, e.mailbox, e.folder, e.path
        FROM emails_fts f JOIN emails e ON e.id = f.rowid
        WHERE emails_fts MATCH ?
        GROUP BY e.body_hash
        ORDER BY e.date_utc
    """
    rows = con.execute(sql, (query,)).fetchall()
    print(f"\n=== '{query}': {len(rows):,} unique emails ===")
    for r in rows[:limit]:
        print(f"{(r[0] or '')[:10]} | {r[1][:30]:30} | {r[2][:60]}")
    OUT.mkdir(exist_ok=True)
    name = "".join(c if c.isalnum() else "_" for c in query)[:40]
    with open(OUT / f"keyword_{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date_utc", "sender", "subject", "mailbox", "folder", "path"])
        w.writerows(rows)
    return len(rows)


def top_project_folders(con):
    sql = """
        SELECT folder, COUNT(*) AS n FROM emails
        WHERE folder LIKE '%project%'
        GROUP BY folder ORDER BY n DESC LIMIT 25
    """
    print("\n=== Folders with 'project' in the name ===")
    for folder, n in con.execute(sql):
        print(f"{n:6,} | {folder}")


if __name__ == "__main__":
    con = sqlite3.connect(DB)
    queries = sys.argv[1:] or ["project", "timeline", '"project plan"', "milestone", "deadline"]
    for q in queries:
        search(con, q)
    top_project_folders(con)
    con.close()
