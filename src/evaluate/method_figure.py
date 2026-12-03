"""Poster schematic of the degradation design (illustrative; synthetic day, no participant data).

    python -m src.evaluate.method_figure
"""

from __future__ import annotations

import matplotlib
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from src.evaluate.figures import MUTED, OUT, TEXT

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

WATCH, PHONE, GONE, SLEEP = "#257de0", "#f47230", "#ececec", "#0b3f7a"
rng = np.random.default_rng(7)
SLEEP_H = [0, 1, 2, 3, 4, 5, 23]
BASE = np.ones(24, bool)
BASE[[6]] = False                     # e.g. shower / charging
PHONE_ON = np.zeros(24, bool)
PHONE_ON[7:23] = True


def drop(keep_n):
    w = BASE.copy()
    on = np.flatnonzero(w)
    w[rng.choice(on, len(on) - keep_n, replace=False)] = False
    return w


older = BASE.copy()
older[[19, 20]] = False               # daytime charging gap
TIERS = [
    ("Untouched (reference)", BASE, True),
    ("Older watch", older, False),
    ("~16 h wear", drop(16), True),
    ("~12 h wear", drop(12), True),
    ("~8 h wear", drop(8), True),
    ("Phone only", np.zeros(24, bool), True),
]
NOTES = ["", "charging gaps, no sleep,\nsparser heart rate", "hours removed at random", "", "", "all watch data removed"]


def strip(ax, x0, y0, watch, sleep_ok, cw=0.36, h=0.42):
    for i in range(24):
        c = (SLEEP if (i in SLEEP_H and sleep_ok) else WATCH) if watch[i] else GONE
        ax.add_patch(Rectangle((x0 + i * cw, y0), cw * 0.9, h, color=c, lw=0))
        ax.add_patch(Rectangle((x0 + i * cw, y0 - 0.2), cw * 0.9, 0.14, color=PHONE if PHONE_ON[i] else GONE, lw=0))


def box(ax, x, y, w, h, text, fc="#f6f8fb", size=12.5, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.18", fc=fc, ec="#c9d3e0", lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=TEXT, weight=weight,
            linespacing=1.35)


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=18, color=MUTED, lw=1.6))


def main() -> None:
    fig, ax = plt.subplots(figsize=(14, 5.6))
    ax.set_xlim(0, 29.6)
    ax.set_ylim(-0.9, 7.4)
    ax.axis("off")

    box(ax, 0.1, 2.3, 3.6, 2.6, "Same 1,971\npeople\n\nsame labels\n(age, sleep\ndisorder)", weight="bold", size=12.5)
    arrow(ax, (3.8, 3.6), (5.3, 3.6))

    x0 = 9.0
    ax.text(x0, 7.05, "One illustrative day (24 hours) under each tier", fontsize=12, color=MUTED, va="center")
    for k, (name, w, sleep_ok) in enumerate(TIERS):
        y = 5.9 - k * 1.12
        ax.text(x0 - 0.25, y + 0.15, name, ha="right", va="center", fontsize=12.5, color=TEXT,
                weight="bold" if k == 0 else "normal")
        strip(ax, x0, y, w, sleep_ok)
        if NOTES[k]:
            ax.text(x0 + 24 * 0.36 + 0.2, y + 0.15, NOTES[k], va="center", fontsize=10.5, color=MUTED)
    ax.plot([x0 - 3.6, x0 - 3.6], [-0.15, 6.5], color="#c9d3e0", lw=1.2)

    lx = x0
    for lab, c in [("watch", WATCH), ("watch sleep", SLEEP), ("phone", PHONE), ("missing", GONE)]:
        ax.add_patch(Rectangle((lx, -0.75), 0.35, 0.3, color=c, lw=0))
        ax.text(lx + 0.5, -0.6, lab, va="center", fontsize=10.5, color=TEXT)
        lx += 0.9 + 0.17 * len(lab)

    arrow(ax, (22.6, 3.6), (23.8, 3.6))
    box(ax, 23.9, 4.15, 5.6, 2.1, "Model trained once\non untouched data,\ntested on every tier", size=12)
    arrow(ax, (26.7, 4.1), (26.7, 3.55))
    box(ax, 23.9, 1.6, 5.6, 1.9, "Q1: performance drop\nvs untouched\n(same people, paired)", fc="#eef5fd", size=12)
    arrow(ax, (26.7, 1.55), (26.7, 1.0))
    box(ax, 23.9, -0.75, 5.6, 1.7, "Q2: same drop within\nsubgroups (sex, age,\nsleep disorder)", fc="#eef5fd", size=12)

    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / "figures" / "method_degradation.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


if __name__ == "__main__":
    main()
