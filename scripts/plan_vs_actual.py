"""Planned Sun Devil timeline (Gantt) vs. actual email activity per month."""
import csv
import sqlite3
from datetime import date
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt

PLAN = Path("results/sun_devil_plan.csv")
DB = Path("data/processed/enron.db")
COUNTS = Path("results/sun_devil_monthly_counts.csv")
OUTPUTS = [Path("results/sun_devil_plan_vs_actual.png"),
           Path("thesis/figures/sun_devil_plan_vs_actual.pdf")]
BANKRUPTCY = date(2001, 12, 2)
FIRST, LAST = "2001-06", "2002-07"  # x-axis range, LAST is exclusive


def month(text):
    year, mon = map(int, text.split("-"))
    return date(year, mon, 1)


def next_month(d):
    return date(d.year + d.month // 12, d.month % 12 + 1, 1)


def monthly_counts():
    con = sqlite3.connect(DB)
    project = dict(con.execute("""
        SELECT substr(e.date_utc, 1, 7) AS m, COUNT(DISTINCT e.body_hash)
        FROM emails_fts JOIN emails e ON e.id = emails_fts.rowid
        WHERE emails_fts MATCH '"sun devil" OR sundevil*'
          AND e.date_utc >= ? AND e.date_utc < ?
        GROUP BY m""", (FIRST, LAST)))
    total = dict(con.execute("""
        SELECT substr(date_utc, 1, 7) AS m, COUNT(DISTINCT body_hash)
        FROM emails WHERE date_utc >= ? AND date_utc < ?
        GROUP BY m""", (FIRST, LAST)))
    con.close()

    rows, d = [], month(FIRST)
    while d < month(LAST):
        key = d.strftime("%Y-%m")
        rows.append((d, project.get(key, 0), total.get(key, 0)))
        d = next_month(d)

    with open(COUNTS, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["month", "sun_devil_emails", "all_emails"])
        for d, p, t in rows:
            w.writerow([d.strftime("%Y-%m"), p, t])
    print("month    sun_devil  all_emails")
    for d, p, t in rows:
        print(f"{d:%Y-%m}  {p:9}  {t:10}")
    return rows


def main():
    with open(PLAN, encoding="utf-8-sig") as f:
        plan = list(csv.DictReader(f))
    counts = monthly_counts()

    fig, (ax, ax2) = plt.subplots(
        2, 1, sharex=True, figsize=(10, 0.45 * len(plan) + 4),
        gridspec_kw={"height_ratios": [3, 1]})

    for i, r in enumerate(plan):
        start = mdates.date2num(month(r["start"]))
        end = mdates.date2num(next_month(month(r["end"])))
        if r["type"] == "milestone":
            ax.plot(start + 14, i, marker="D", markersize=9, color="black")
        else:
            ax.barh(i, end - start, left=start, height=0.6, color="0.6", edgecolor="black")
    ax.set_yticks(range(len(plan)))
    ax.set_yticklabels([r["task"] for r in plan], fontsize=9)
    ax.invert_yaxis()
    ax.set_title("Sun Devil project - planned timeline vs. actual email activity", fontsize=10)

    ax2.bar([mdates.date2num(d) + 15 for d, _, _ in counts], [p for _, p, _ in counts],
            width=24, color="0.35")
    ax2.set_ylabel("Sun Devil emails", fontsize=9)
    ax3 = ax2.twinx()
    ax3.plot([mdates.date2num(d) + 15 for d, _, _ in counts],
             [1000 * p / t if t else 0 for _, p, t in counts],
             color="black", marker="o", markersize=4, linewidth=1)
    ax3.set_ylabel("per 1,000 emails (line)", fontsize=9)

    for a in (ax, ax2):
        a.axvline(mdates.date2num(BANKRUPTCY), color="black", linestyle="--", linewidth=1,
                  label="Enron bankruptcy filing (2 Dec 2001)")
        a.grid(axis="x", linestyle=":", color="0.7")
    ax.legend(loc="lower left", fontsize=8)

    ax2.set_xlim(mdates.date2num(month(FIRST)), mdates.date2num(month(LAST)))
    ax2.xaxis_date()
    ax2.xaxis.set_major_locator(mdates.MonthLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(ax2.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    fig.tight_layout()

    for out in OUTPUTS:
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=200)
        print("Saved", out)


if __name__ == "__main__":
    main()

