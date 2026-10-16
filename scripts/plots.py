"""Figures for the Results chapter, written to thesis/figures/.

  methods_pr.pdf   - macro precision vs. recall of every method (benchmark v1)
  sensitivity.pdf  - F1 of Methods A and B over seed share and their second setting

Run from the repo root after eval.py and sensitivity.py:
  python scripts/plots.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path("thesis/figures")
INK, MUTED, GRID = "#1f2328", "#5b6470", "#d9dde3"
DOT = "#2a78d6"
RAMP = ["#86b6ef", "#2a78d6", "#104281"]   # one blue ramp, light -> dark = small -> large setting
NAMES = {"keyword": "Keyword", "cluster": "A (cluster)", "graph": "B (graph)",
         "keyword+cluster": "Keyword + A", "keyword+graph": "Keyword + B",
         "llm": "C (LLM)", "random": "Random"}

plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})


def methods_pr():
    s = pd.read_csv("results/benchmark_v1_summary.csv")
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.scatter(s.recall, s.precision, s=48, color=DOT, edgecolor="white", linewidth=1.5, zorder=3)
    for _, r in s.iterrows():
        ax.annotate(NAMES.get(r.method, r.method), (r.recall, r.precision), xytext=(6, 4),
                    textcoords="offset points", fontsize=9, color=INK)
    ax.set_xlabel("Macro recall against employee folders")
    ax.set_ylabel("Macro precision")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 0.4)
    fig.tight_layout()
    fig.savefig(OUT / "methods_pr.pdf")
    plt.close(fig)


def sensitivity():
    m = pd.read_csv("results/sensitivity_macro.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0), sharey=True)
    panels = [("A", "per_cluster=", "emails per cluster", [50, 100, 200], "lower left"),
              ("B", "resolution=", "resolution", [0.5, 1.0, 2.0], "upper right")]
    for ax, (method, prefix, label, values, where) in zip(axes, panels):
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for color, v in zip(RAMP, values):
            d = m[(m.method == method) & (m.setting == f"{prefix}{v}")].sort_values("seed_share")
            ax.plot(d.seed_share, d.f1, color=color, linewidth=2, marker="o", markersize=5,
                    markeredgecolor="white", label=f"{label} {v}")
        ax.set_title(f"Method {method}", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Seed share")
        ax.set_xticks([0.1, 0.2, 0.3, 0.5])
        ax.legend(frameon=False, fontsize=8, loc=where)
    axes[0].set_ylabel("Macro F1")
    axes[0].set_ylim(0, 0.35)
    fig.tight_layout()
    fig.savefig(OUT / "sensitivity.pdf")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    methods_pr()
    sensitivity()
    print("saved", OUT / "methods_pr.pdf", OUT / "sensitivity.pdf")
