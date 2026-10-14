import argparse
import sqlite3
from pathlib import Path

import pandas as pd

DB = "data/processed/enron.db"


def ids(con, sql, params):
    return {r[0] for r in con.execute(sql, params) if r[0]}


def save(path, project, mids):
    new = pd.DataFrame({"project": project, "message_id": sorted(mids)})
    if path.exists():
        old = pd.read_csv(path, dtype=str)
        new = pd.concat([old[old.project != project], new])
    new.to_csv(path, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=DB)
    ap.add_argument("--find")
    ap.add_argument("--mailbox")
    ap.add_argument("--folder")
    ap.add_argument("--project")
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    con = sqlite3.connect(a.db)

    if a.find:
        rows = con.execute(
            "select mailbox, folder, count(distinct message_id) from emails "
            "where lower(folder) like ? group by mailbox, folder order by 3 desc",
            (f"%{a.find.lower()}%",)).fetchall()
        for m, f, n in rows:
            print(f"{n:6d}  mailbox={m!r:20} folder={f!r}")
        if not rows:
            print("nothing found")
        return

    if not (a.mailbox and a.folder and a.project):
        ap.error("need --mailbox, --folder and --project (or --find)")

    gold = ids(con, "select distinct message_id from emails where mailbox=? and folder=?",
               (a.mailbox, a.folder))
    universe = ids(con, "select distinct message_id from emails where mailbox=?", (a.mailbox,))
    if not gold:
        raise SystemExit("gold set is empty - check the exact folder name with --find")

    out = Path(a.out)
    out.mkdir(exist_ok=True)
    save(out / "gold.csv", a.project, gold)
    save(out / "universe.csv", a.project, universe)
    print(f"{a.project}: gold={len(gold)}  universe={len(universe)}  "
          f"base rate={len(gold) / len(universe):.2%}")


if __name__ == "__main__":
    main()
