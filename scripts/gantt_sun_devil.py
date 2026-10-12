"""Draw the planned Sun Devil timeline (from Sun Devil Timeline.doc) as a Gantt chart."""
import csv
from datetime import date
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt

PLAN = Path("results/sun_devil_plan.csv")
OUTPUTS = [Path("results/sun_devil_gantt.png"), Path("thesis/figures/sun_devil_gantt.pdf")]
BANKRUPTCY = date(2001, 12, 2)


def month(text):
    year, mon = map(int, text.split("-"))
    return date(year, mon, 1)


def next_month(d):
    return date(d.year + d.month // 12, d.month % 12 + 1, 1)


def main():
    with open(PLAN, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    fig, ax = plt.subplots(figsize=(10, 0.45 * len(rows) + 1.5))
    for i, r in enumerate(rows):
        start = mdates.date2num(month(r["start"]))
        end = mdates.date2num(next_month(month(r["end"])))
        if r["type"] == "milestone":
            ax.plot(start + 14, i, marker="D", markersize=9, color="black")
        else:
            ax.barh(i, end - start, left=start, height=0.6, color="0.6", edgecolor="black")

    ax.axvline(mdates.date2num(BANKRUPTCY), color="black", linestyle="--", linewidth=1, label="Enron bankruptcy filing (2 Dec 2001)")
    ax.legend(loc="lower left", fontsize=8)

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r["task"] for r in rows], fontsize=9)
    ax.invert_yaxis()
    ax.xaxis_date()
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    ax.grid(axis="x", linestyle=":", color="0.7")
    ax.set_title("Sun Devil project - planned environmental timeline (Sep 2001 - Jun 2002)", fontsize=10)
    fig.tight_layout()

    for out in OUTPUTS:
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=200)
        print("Saved", out)


if __name__ == "__main__":
    main()
