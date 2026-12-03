"""Poster version of fig11 (right panel): watch heart-rate coverage by hour, by watch generation.

    python -m src.q0.poster_hr_by_generation

Reads the aggregate table results/q0/full/tables/06_hour_of_day_profiles.csv.
"""

from __future__ import annotations

import matplotlib
import pandas as pd

from src.q0.config import REPO_ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BASE = REPO_ROOT / "results" / "q0" / "full"
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
SERIES = [("HR Series 6+/SE/Ultra (2020+)", "Series 6+ (2020+)", "#00b894", 0),
          ("HR Series 4-5 (2018-19)", "Series 4–5 (2018–19)", "#f47230", 7),
          ("HR Gen 0-3 (2015-17)", "Gen 0–3 (2015–17)", "#257de0", -7)]


def main() -> None:
    d = pd.read_csv(BASE / "tables" / "06_hour_of_day_profiles.csv", index_col=0).sort_index() * 100
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for col, name, c, nudge in SERIES:
        ax.plot(d.index, d[col], color=c, lw=3, marker="o", ms=5, mec="white", mew=1)
        ax.annotate(name, (23, d[col].iloc[-1]), xytext=(9, nudge), textcoords="offset points",
                    va="center", fontsize=13, color=TEXT)
    ax.set_xticks([0, 6, 12, 18, 23])
    ax.set_xticklabels(["0:00", "6:00", "12:00", "18:00", "23:00"])
    ax.set_xlim(-0.5, 23.5)
    ax.set_ylim(25, 95)
    ax.set_xlabel("Hour of day", fontsize=14, color=MUTED, labelpad=4)
    ax.set_ylabel("% of worn days with HR\nin that hour", fontsize=14, color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=13)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Newer watches capture more of the night", fontsize=16, fontweight="bold", color=TEXT,
                 loc="left", pad=6)
    fig.tight_layout(pad=0.4)
    out = BASE / "writeup_figures" / "fig11_hr_by_generation_poster.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.05)
    print(out)


if __name__ == "__main__":
    main()
