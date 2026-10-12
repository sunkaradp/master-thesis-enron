"""Label the precision sample one email at a time in the terminal."""
import csv
import sqlite3
from pathlib import Path

SAMPLE = Path("results/sun_devil_precision_sample.csv")
con = sqlite3.connect("data/processed/enron.db")

with open(SAMPLE, encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
fields = list(rows[0])

for i, r in enumerate(rows, 1):
    if r["is_sun_devil_y_n"].strip().lower() in ("y", "n"):
        continue
    date, sender, subject, body = con.execute(
        "SELECT date_utc, sender, subject, body FROM emails WHERE id = ?", (int(r["id"]),)).fetchone()
    print("\n" + "=" * 80)
    print(f"[{i}/{len(rows)}]  {(date or '')[:10]}  |  {sender}")
    print(f"Subject: {subject}")
    print("-" * 80)
    print((body or "")[:1500])
    answer = ""
    while answer not in ("y", "n", "q"):
        answer = input("\nSun Devil project email? (y/n, q = save and quit): ").strip().lower()
    if answer == "q":
        break
    r["is_sun_devil_y_n"] = answer

with open(SAMPLE, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
print("\nSaved labels to", SAMPLE)
