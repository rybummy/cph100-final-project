"""Shared figure style for Q0 (static matplotlib; colors from the reference palette)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import pandas as pd

SERIES = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3 (validated all-pairs)
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
REF = "#9c9c9c"


def _level_key(level: str, is_ref: bool):
    """Reference first, then natural order (ages/years by number), 'Not reported' last."""
    import re
    lv = str(level)
    m = re.match(r"\D{0,8}?(\d+)", lv)
    num = (-1 if lv.startswith("<") else int(m.group(1))) if m else 10**9
    return (not is_ref, lv == "Not reported", num, lv)


def style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "text.color": TEXT,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    })


def group_panels(table: pd.DataFrame, xlabel: str, series_col: str | None = None,
                 labels: dict | None = None, ncols: int = 3, log: bool = False,
                 value: str = "mean", lo: str = "mean_ci_low", hi: str = "mean_ci_high"):
    """One panel per variable: group value with 95% CI, reference group dashed.

    Mirrors Hurwitz et al. Figs 2-3 (group means, Bonferroni stars vs. "Ref").
    `series_col` optionally splits each panel into 2-3 colored series (e.g. watch
    vs. phone); a legend is added in that case.
    """
    labels = labels or {}
    variables = list(dict.fromkeys(table["variable"]))
    nrows = int(np.ceil(len(variables) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 0.4 + 2.3 * nrows), squeeze=False)
    series = list(dict.fromkeys(table[series_col])) if series_col else [None]
    offsets = np.linspace(-0.18, 0.18, len(series)) if len(series) > 1 else [0.0]

    for ax, var in zip(axes.flat, variables):
        t = table[table.variable == var]
        refs = set(t.loc[t["is_ref"].astype(bool), "level"]) if "is_ref" in t else set()
        levels = sorted(dict.fromkeys(t["level"]), key=lambda lv: _level_key(lv, lv in refs))
        y = {lv: i for i, lv in enumerate(levels)}
        for k, s in enumerate(series):
            ts = t if s is None else t[t[series_col] == s]
            color = SERIES[k]
            for _, r in ts.iterrows():
                yy = y[r["level"]] + offsets[k]
                ax.plot([r[lo], r[hi]], [yy, yy], color=color, lw=2, solid_capstyle="round")
                face = "white" if r.get("is_ref", False) else color
                ax.plot(r[value], yy, "o", ms=6, mfc=face, mec=color, mew=1.5)
                if r.get("is_ref", False):
                    ax.axvline(r[value], color=REF, lw=1, ls="--", zorder=0)
                sig = r.get("sig")
                if isinstance(sig, str) and sig:
                    ax.annotate(sig, (r[hi], yy), xytext=(4, 0), textcoords="offset points",
                                va="center", fontsize=7, color=TEXT_2)
        ax.set_yticks(range(len(levels)))
        ax.set_yticklabels([f"{lv} (Ref)" if t.loc[t.level == lv, "is_ref"].any() else lv for lv in levels])
        ax.invert_yaxis()
        ax.set_title(labels.get(var, var), loc="left")
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", visible=False)
        if log:
            ax.set_xscale("log")
            lo_v, hi_v = ax.get_xlim()
            cand = (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20)
            if hi_v / max(lo_v, 1e-9) > 200:  # wide range: powers of ten only, so labels don't collide
                cand = (0.001, 0.01, 0.1, 1, 10, 100)
            ticks = [v for v in cand if lo_v <= v <= hi_v]
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    for ax in list(axes.flat)[len(variables):]:
        ax.set_visible(False)
    if series_col:
        handles = [Line2D([], [], color=SERIES[k], marker="o", lw=2, ms=6) for k in range(len(series))]
        fig.legend(handles, series, loc="upper right", ncol=len(series))
    fig.tight_layout()
    return fig


def odds_panels(table: pd.DataFrame, xlabel: str = "Odds ratio vs. reference (log scale)", **kw):
    """Same layout for logistic results: odds ratios with CI, reference at 1."""
    t = table.copy()
    t.loc[t.is_ref, ["estimate", "ci_low", "ci_high"]] = 1.0
    return group_panels(t, xlabel, value="estimate", lo="ci_low", hi="ci_high", log=True, **kw)


def diff_panels(table: pd.DataFrame, xlabel: str = "Difference vs. reference", **kw):
    """Regression estimates (difference from the reference group) with CI, reference at 0.

    Use with series_col="model" to show how a gap changes after adjustment.
    """
    t = table.copy()
    t.loc[t.is_ref, ["estimate", "ci_low", "ci_high"]] = 0.0
    t["sig"] = t["sig"].where(~t.is_ref, "")
    return group_panels(t, xlabel, value="estimate", lo="ci_low", hi="ci_high", **kw)


def lines(ax, x, series: dict, xlabel: str = "", ylabel: str = "", direct_labels: bool = True):
    """2-3 line series on one axis, palette order, legend plus direct end labels."""
    for k, (name, y) in enumerate(series.items()):
        ax.plot(x, y, color=SERIES[k], lw=2, label=name, marker="o", ms=4)
        if direct_labels:
            ax.annotate(name, (x[-1], y[-1]), xytext=(5, 0), textcoords="offset points",
                        va="center", fontsize=7, color=TEXT)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(loc="best", fontsize=7)
    return ax
