import csv
import sqlite3

conn = sqlite3.connect("data/processed/enron.db")
rows = conn.execute(
    """
    SELECT date_utc, sender, recipients_to, recipients_cc, subject, folder, path, body
    FROM emails
    WHERE folder LIKE '%sun_devil%'
    ORDER BY date_utc
    """
).fetchall()

with open("results/sun_devil_emails.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["date_utc", "sender", "to", "cc", "subject", "folder", "path", "body"])
    w.writerows(rows)

print(f"exported {len(rows)} emails to results/sun_devil_emails.csv")
