"""Poster figure: model trained on everyone vs model trained only on each subgroup (age, linear,
untouched test data). Reads results/evaluation/subgroup_training.csv.

    python -m src.evaluate.subgroup_training_figure
"""

from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd

from src.evaluate.figures import GRID, MUTED, OUT, TEXT

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROWS = [("race_group", "Other races"), ("sleep_disorder", "Yes"), ("sex", "Female"),
        ("race_group", "White"), ("sleep_disorder", "No"), ("sex", "Male")]
NAMES = {"Other races": "Other races", "Yes": "Sleep disorder", "Female": "Women", "White": "White",
         "No": "No sleep disorder", "Male": "Men"}
POOL, OWN = "#9a9a9a", "#f47230"


def main() -> None:
    t = pd.read_csv(OUT / "subgroup_training.csv")
    t = t[(t.model == "Linear") & (t.condition == "T1_ref")].set_index(["variable", "level"])
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    y = np.arange(len(ROWS))[::-1]
    for yi, key in zip(y, ROWS):
        r = t.loc[key]
        ax.plot([r.r_pooled, r.r_group_only], [yi, yi], color="#cfcfcf", lw=3, zorder=1)
        ax.scatter(r.r_pooled, yi, s=110, color=POOL, zorder=2, ec="white", lw=1.2)
        ax.scatter(r.r_group_only, yi, s=110, color=OWN, zorder=3, ec="white", lw=1.2)
        sig = "*" if (r.diff_low > 0 or r.diff_high < 0) else ""
        ax.text(0.615, yi, f"{r['diff']:+.2f}{sig}", va="center", ha="left", fontsize=13,
                color=TEXT if abs(r["diff"]) >= 0.05 else MUTED)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{NAMES[k[1]]}  (train n = {int(t.loc[k].n_train)})" for k in ROWS], fontsize=12.5,
                       color=TEXT)
    ax.set_xlim(0.3, 0.67)
    ax.set_xticks([0.3, 0.4, 0.5, 0.6])
    ax.set_xlabel("Age prediction for that group (Pearson r)", fontsize=12.5, color=MUTED)
    ax.text(0.615, y[0] + 0.55, "change", fontsize=11.5, color=MUTED, ha="left")
    ax.tick_params(axis="x", colors=MUTED, labelsize=12)
    ax.tick_params(axis="y", left=False, labelcolor=TEXT)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.scatter([], [], s=90, color=POOL, label="Trained on everyone (n = 1,148)")
    ax.scatter([], [], s=90, color=OWN, label="Trained on that group only")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=11.5, loc="upper left", bbox_to_anchor=(0.0, 0.93), ncol=2,
               handletextpad=0.2, columnspacing=1.2)
    fig.suptitle("Training on a group alone doesn't help that group", fontsize=15, fontweight="bold",
                 color=TEXT, x=0.01, y=0.99, ha="left")
    fig.text(0.99, 0.005, "Linear model, untouched data. * 95% bootstrap CI of the change excludes 0;\n"
             "the larger drops for small groups have wide CIs (fewer people to learn from).",
             ha="right", fontsize=9.5, color=MUTED)
    fig.tight_layout(pad=0.4, rect=(0, 0.06, 1, 0.86))
    fig.savefig(OUT / "figures" / "subgroup_training.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


if __name__ == "__main__":
    main()
