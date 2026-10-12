"""Find attachment file names in Enron email bodies and flag project-plan-like ones."""
import csv
import re
import sqlite3
from collections import Counter
from pathlib import Path

DB = Path("data/processed/enron.db")
OUT_ALL = Path("results/attachments_all.csv")
OUT_PLAN = Path("results/attachments_plan_like.csv")

EXT = r"(?:mpp|xlsx?|docx?|pptx?|pdf)"
PATTERNS = [
    re.compile(r"<<\s*(?:File:\s*)?([^<>\n]{1,120}?\." + EXT + r")\s*>>", re.I),
    re.compile(r"^\s*-\s+([^\n]{1,120}?\." + EXT + r")\s*$", re.I | re.M),
]
PLAN_WORDS = re.compile(r"schedule|timeline|plan|gantt|milestone|project|status|sun\s*devil", re.I)
SUN_DEVIL = re.compile(r"sun\s*devil", re.I)
FIELDS = ["id", "date_utc", "mailbox", "folder", "sender", "subject",
          "attachment", "ext", "plan_like", "sun_devil"]


def main():
    con = sqlite3.connect(DB)
    query = """SELECT id, date_utc, mailbox, folder, sender, subject, body, body_hash
               FROM emails
               WHERE body LIKE '%.mpp%' OR body LIKE '%.xls%' OR body LIKE '%.doc%'
                  OR body LIKE '%.ppt%' OR body LIKE '%.pdf%'"""
    seen, rows = set(), []
    for id_, date, mailbox, folder, sender, subject, body, body_hash in con.execute(query):
        names = {m.strip() for p in PATTERNS for m in p.findall(body)}
        if not names:
            continue
        sun_devil = bool(SUN_DEVIL.search((subject or "") + " " + body))
        for name in names:
            key = (body_hash, name.lower())
            if key in seen:
                continue
            seen.add(key)
            rows.append({
                "id": id_, "date_utc": date, "mailbox": mailbox, "folder": folder,
                "sender": sender, "subject": subject, "attachment": name,
                "ext": name.rsplit(".", 1)[-1].lower(),
                "plan_like": bool(PLAN_WORDS.search(name)),
                "sun_devil": sun_devil,
            })
    con.close()

    OUT_ALL.parent.mkdir(parents=True, exist_ok=True)
    for path, data in [(OUT_ALL, rows), (OUT_PLAN, [r for r in rows if r["plan_like"]])]:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(data)

    plan = [r for r in rows if r["plan_like"]]
    print(f"Attachment mentions (deduplicated): {len(rows):,}")
    print(f"Unique file names: {len({r['attachment'].lower() for r in rows}):,}")
    print("By extension:", dict(Counter(r["ext"] for r in rows).most_common()))
    print(f"Plan-like mentions: {len(plan):,}")

    print("\n--- All .mpp files (MS Project) ---")
    for name, n in Counter(r["attachment"] for r in rows if r["ext"] == "mpp").most_common(30):
        print(f"{n:4}  {name}")

    print("\n--- Top 30 plan-like file names ---")
    for name, n in Counter(r["attachment"] for r in plan).most_common(30):
        print(f"{n:4}  {name}")

    print("\n--- Attachments in Sun Devil emails ---")
    for r in sorted((r for r in rows if r["sun_devil"]), key=lambda r: r["date_utc"] or ""):
        print(f"{(r['date_utc'] or '')[:10]}  {r['attachment']}  |  {r['subject']}")


if __name__ == "__main__":
    main()
