"""Figures for the evaluation, from the aggregate CSVs in results/evaluation/.

    python -m src.evaluate.figures
"""

from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd

from src.q0.config import REPO_ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = REPO_ROOT / "results" / "evaluation"
COLORS = {"Linear": "#257de0", "XGBoost": "#f47230"}
LSM2_COLOR = "#00b894"
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
ORDER = ["T2_older", "T2a_charge", "T2b_nosleep", "T2c_sparsehr", "T3_16h", "T3_12h", "T3_8h", "T4_phone"]
LABELS = {"T1_ref": "T1 reference", "T2_older": "T2 older watch", "T2a_charge": "  charging gaps",
          "T2b_nosleep": "  no sleep", "T2c_sparsehr": "  sparse HR", "T3_16h": "T3 ~16 h wear",
          "T3_12h": "T3 ~12 h wear", "T3_8h": "T3 ~8 h wear", "T4_phone": "T4 phone only", "floor": "Demographics only"}
PANELS = [("age", "r", "Age (Pearson r)"), ("sleep_disorder", "AUPRC", "Sleep disorder (AUPRC)"),
          ("systolic_bp", "r", "Systolic BP (r), negative control")]


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def performance_by_tier(met: pd.DataFrame) -> None:
    """Absolute performance per condition, T1-trained models, with the demographics-only floor."""
    conds = ["T1_ref"] + ORDER
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    y = np.arange(len(conds))[::-1]
    for ax, (task, metric, title) in zip(axes, PANELS):
        d = met[(met.task == task) & (met.metric == metric) & (met.train == "T1")]
        for k, (model, c) in enumerate(COLORS.items()):
            s = d[d.model == model].set_index("condition")
            off = (k - 0.5) * 0.28
            v = s.reindex(conds)
            ax.errorbar(v.value, y + off, xerr=[v.value - v.ci_low, v.ci_high - v.value], fmt="o", ms=5,
                        color=c, ecolor=c, elinewidth=1.2, capsize=0, label=model)
            fl = s.loc["floor"]
            ax.axvline(fl.value, color=c, ls=":", lw=1.4)
        ax.set_title(title, fontsize=10.5, color=TEXT, loc="left")
        _style(ax)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([LABELS[c] for c in conds], fontsize=9, color=TEXT)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0.01, 0.0), ncol=2)
    fig.text(0.99, 0.02, "Dotted lines: same model with demographics only. Bars: 95% bootstrap CI. "
             "Trained on T1, tested on each tier (same test participants).", ha="right", fontsize=8, color=MUTED)
    fig.suptitle("Model performance on the same people as their data degrade", fontsize=12, color=TEXT,
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "figures" / "performance_by_tier.png", dpi=200)
    plt.close(fig)


def training_schemes(met: pd.DataFrame) -> None:
    """XGBoost on age and sleep: trained on T1 vs trained on the same degraded tier vs full split."""
    schemes = {"T1": ("Trained on T1 (main)", "#257de0"), "matched": ("Trained on the same tier", "#00b894"),
               "full_split": ("Trained on full split (real data)", "#6a4ce2")}
    conds = ["T1_ref"] + ORDER
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    y = np.arange(len(conds))[::-1]
    for ax, (task, metric, title) in zip(axes, PANELS[:2]):
        d = met[(met.task == task) & (met.metric == metric) & (met.model == "XGBoost")]
        for k, (train, (name, c)) in enumerate(schemes.items()):
            s = d[d.train == train].set_index("condition").reindex(conds)
            if train == "matched":
                s.loc["T1_ref"] = d[(d.train == "T1") & (d.condition == "T1_ref")].set_index("condition").iloc[0]
            off = (1 - k) * 0.25
            ax.errorbar(s.value, y + off, xerr=[s.value - s.ci_low, s.ci_high - s.value], fmt="o", ms=4.5,
                        color=c, ecolor=c, elinewidth=1.1, label=name)
        fl = d[d.condition == "floor"].value.iloc[0]
        ax.axvline(fl, color=MUTED, ls=":", lw=1.4)
        ax.set_title(f"{title}, XGBoost", fontsize=10.5, color=TEXT, loc="left")
        _style(ax)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([LABELS[c] for c in conds], fontsize=9, color=TEXT)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0.01, 0.0), ncol=3)
    fig.text(0.99, 0.02, "Dotted line: demographics only. Bars: 95% bootstrap CI.", ha="right", fontsize=8,
             color=MUTED)
    fig.suptitle("Is the gap lost information or unfamiliar data? Retraining on each tier", fontsize=12,
                 color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "figures" / "training_schemes.png", dpi=200)
    plt.close(fig)


def gap_lines(ax, xi, yv, color) -> None:
    """Connect points: solid between adjacent tiers, dashed across tiers that weren't run."""
    for a, b, ya, yb in zip(xi[:-1], xi[1:], yv[:-1], yv[1:]):
        ax.plot([a, b], [ya, yb], color=color, lw=2 if b - a == 1 else 1.6, ls="-" if b - a == 1 else (0, (3, 2)))


def tier_lines(met: pd.DataFrame, lsm2: pd.DataFrame | None = None) -> None:
    """Line chart: performance from untouched data to phone only, one line per model, T1-trained.

    If lsm2 (lsm2_metrics.csv) is given, LSM-2 is added on the tiers it was run on (untouched, ~8 h,
    phone only), with a dashed segment across the tiers it skipped and CI bars instead of a band.
    """
    conds = ["T1_ref", "T2_older", "T3_16h", "T3_12h", "T3_8h", "T4_phone"]
    xlab = ["Untouched", "Older\nwatch", "~16 h\nwear", "~12 h\nwear", "~8 h\nwear", "Phone\nonly"]
    x = np.arange(len(conds))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    for ax, (task, metric, title) in zip(axes, PANELS):
        d = met[(met.task == task) & (met.metric == metric) & (met.train == "T1")]
        ends = []
        for model, c in COLORS.items():
            s = d[d.model == model].set_index("condition")
            v = s.reindex(conds)
            ax.fill_between(x, v.ci_low, v.ci_high, color=c, alpha=0.12, lw=0)
            ax.plot(x, v.value, color=c, lw=2, marker="o", ms=6, mec="white", mew=1.5, label=model)
            ax.axhline(s.loc["floor"].value, color=c, ls=":", lw=1.3)
            ends.append([v.value.iloc[-1], model])
        if lsm2 is not None:
            s = lsm2[(lsm2.task == task) & (lsm2.metric == metric) & (lsm2.model == "LSM-2")].set_index("condition")
            lc = [c for c in conds if c in s.index]
            xi = np.array([conds.index(c) for c in lc])
            v = s.loc[lc]
            gap_lines(ax, xi, v.value.to_numpy(), LSM2_COLOR)
            ax.errorbar(xi, v.value, yerr=[v.value - v.ci_low, v.ci_high - v.value], fmt="o", ms=6,
                        color=LSM2_COLOR, mec="white", mew=1.5, elinewidth=1.2, capsize=0)
            ax.plot([], [], color=LSM2_COLOR, lw=2, marker="o", ms=6, mec="white", mew=1.5, label="LSM-2")
            ends.append([v.value.iloc[-1], "LSM-2"])
        ends.sort()
        lo, hi = ax.get_ylim()
        for i in range(1, len(ends)):  # nudge end labels apart
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + (hi - lo) * 0.06)
        for yv, model in ends:
            ax.annotate(model, (x[-1], yv), xytext=(8, 0), textcoords="offset points", va="center",
                        fontsize=8.5, color=TEXT)
        ax.set_xticks(x)
        ax.set_xticklabels(xlab, fontsize=8.5, color=TEXT)
        ax.set_xlim(-0.3, len(conds) - 0.2 if lsm2 is not None else len(conds) - 0.3)
        ax.set_title(title, fontsize=10.5, color=TEXT, loc="left")
        _style(ax)
        ax.grid(axis="x", visible=False)
        ax.grid(axis="y", color=GRID, lw=0.8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0.01, 0.0), ncol=3)
    note = "Shaded / bars: 95% bootstrap CI. Dotted lines: same model with demographics only."
    if lsm2 is not None:
        note += " LSM-2 dashed: tiers not run."
    fig.text(0.99, 0.02, note + "\nTrained on untouched data, tested on the same people at each tier.",
             ha="right", fontsize=8, color=MUTED)
    fig.suptitle("Model performance as device data degrade", fontsize=12, color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT / "figures" / "tier_lines.png", dpi=200)
    plt.close(fig)


def main() -> None:
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    met = pd.read_csv(OUT / "metrics.csv")
    performance_by_tier(met)
    training_schemes(met)
    lsm2 = pd.read_csv(OUT / "lsm2_metrics.csv") if (OUT / "lsm2_metrics.csv").exists() else None
    tier_lines(met, lsm2)


if __name__ == "__main__":
    main()
