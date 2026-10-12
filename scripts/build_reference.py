"""Build the Sun Devil reference set: Hyatt's folder + verified keyword hits in his mailbox."""
import csv
import sqlite3
from pathlib import Path

DB = Path("data/processed/enron.db")
OUT = Path("results/sun_devil_reference.csv")
MAILBOX, FOLDER = "hyatt-k", "projects/sun_devil"
QUERY = '"sun devil" OR sundevil*'


def main():
    con = sqlite3.connect(DB)
    emails = {}
    for id_, h, date, sender, subject, folder in con.execute(
            "SELECT id, body_hash, date_utc, sender, subject, folder FROM emails WHERE mailbox = ?",
            (MAILBOX,)):
        e = emails.setdefault(h, {"id": id_, "date": date or "", "sender": sender,
                                  "subject": subject, "in_folder": False, "keyword_hit": False})
        if folder == FOLDER:
            e["in_folder"] = True
    for (h,) in con.execute(
            "SELECT e.body_hash FROM emails_fts JOIN emails e ON e.id = emails_fts.rowid "
            "WHERE emails_fts MATCH ? AND e.mailbox = ?", (QUERY, MAILBOX)):
        emails[h]["keyword_hit"] = True
    con.close()

    ref = [e for e in emails.values() if e["in_folder"] or e["keyword_hit"]]
    ref.sort(key=lambda e: e["date"])
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "date", "sender", "subject", "in_folder", "keyword_hit"])
        w.writeheader()
        w.writerows(ref)

    both = sum(e["in_folder"] and e["keyword_hit"] for e in ref)
    folder_only = sum(e["in_folder"] and not e["keyword_hit"] for e in ref)
    kw_only = sum(e["keyword_hit"] and not e["in_folder"] for e in ref)
    print(f"Unique emails in {MAILBOX}: {len(emails)}")
    print(f"Reference set: {len(ref)}  (both: {both}, folder only: {folder_only}, keyword only: {kw_only})")
    print("Saved", OUT)


if __name__ == "__main__":
    main()
