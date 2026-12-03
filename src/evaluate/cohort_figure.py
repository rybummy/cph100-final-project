"""Poster figure: who is in each cohort, from all OpenMHC participants to the model cohort.

    MHC_VERSION=full python -m src.evaluate.cohort_figure

Composition (sex, age band, race) of three nested cohorts: all participants, those with a valid
age or sleep label, and the reference (model) cohort. Writes the aggregate table
results/evaluation/cohort_composition.csv (cells with n < 20 suppressed) and
figures/cohort_composition.png. Definitions match src/degrade/cohort.py.
"""

from __future__ import annotations

import json

import matplotlib
import numpy as np
import pandas as pd

from src.degrade.cohort import degraded_dir
from src.degrade.params import PARAMS_FILE
from src.evaluate.figures import MUTED, OUT, TEXT
from src.q0.cohort import add_age, build_participants
from src.q0.config import MIN_GROUP_N, get_config

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COHORTS = ["All OpenMHC", "Valid label", "Model cohort"]
VARS = {
    "Sex": (["Men", "Women", "Not reported"], ["#257de0", "#f47230", "#d4d4d4"]),
    "Age": (["< 30", "30–49", "50+"], ["#9ec5f4", "#257de0", "#0b3f7a"]),
    "Race": (["White", "Other races", "Not reported"], ["#00b894", "#6a4ce2", "#d4d4d4"]),
}


def cohorts() -> dict[str, pd.DataFrame]:
    cfg = get_config()
    rc = json.loads(PARAMS_FILE.read_text())["reference_cohort"]
    pdays = pd.read_parquet(cfg.person_days_file, columns=["user_id", "date"])
    p = add_age(build_participants(), pdays.groupby("user_id")["date"].min())
    valid = p[rc["valid_label_any_of"]].fillna(False).astype(bool).any(axis=1)
    ref_ids = pd.read_parquet(degraded_dir() / "reference_cohort.parquet").index
    return {"All OpenMHC": p, "Valid label": p[valid], "Model cohort": p.loc[p.index.intersection(ref_ids)]}


def categorize(p: pd.DataFrame) -> dict[str, pd.Series]:
    sex = p.sex.map({"Male": "Men", "Female": "Women"}).fillna("Not reported")
    a = p.age_at_start
    age = pd.Series(np.select([a < 30, a < 50, a >= 50], ["< 30", "30–49", "50+"], "Not reported"), index=p.index)
    race = p.race.where(p.race.isin(["White", "Not reported"]) | p.race.isna(), "Other races")
    race = race.fillna("Not reported")
    return {"Sex": sex, "Age": age, "Race": race}


def composition() -> pd.DataFrame:
    rows = []
    for name, p in cohorts().items():
        for var, s in categorize(p).items():
            counts = s.value_counts()
            for level in VARS[var][0]:
                n = int(counts.get(level, 0))
                rows.append({"cohort": name, "N": len(p), "variable": var, "level": level,
                             "n": n if n >= MIN_GROUP_N else np.nan,
                             "pct": round(100 * n / len(p), 1) if n >= MIN_GROUP_N else np.nan})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "cohort_composition.csv", index=False)
    return t


def figure(t: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 2.6), sharey=True)
    y = np.arange(len(COHORTS))[::-1]
    for ax, (var, (levels, colors)) in zip(axes, VARS.items()):
        left = np.zeros(len(COHORTS))
        for level, c in zip(levels, colors):
            v = np.array([t[(t.cohort == co) & (t.variable == var) & (t.level == level)].pct.fillna(0).iloc[0]
                          for co in COHORTS])
            ax.barh(y, v, left=left, color=c, height=0.72, edgecolor="white", linewidth=1.5, label=level)
            for yi, li, vi in zip(y, left, v):
                if vi >= 14:
                    ax.text(li + vi / 2, yi, f"{vi:.0f}%", ha="center", va="center", fontsize=11,
                            color="white" if c not in ("#d4d4d4", "#9ec5f4") else TEXT)
            left += v
        ax.set_xlim(0, 100)
        ax.set_title(var, fontsize=14, fontweight="bold", color=TEXT, loc="left", pad=4)
        ax.set_xticks([])
        ax.spines[["top", "right", "bottom", "left"]].set_visible(False)
        ax.tick_params(left=False)
        ax.legend(frameon=False, fontsize=10.5, loc="upper left", bbox_to_anchor=(0, 0.02), ncol=len(levels),
                  handlelength=1, handletextpad=0.4, columnspacing=0.8)
    ns = t.drop_duplicates("cohort").set_index("cohort").N
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{c}\n(n = {ns[c]:,})" for c in COHORTS], fontsize=12, color=TEXT)
    fig.tight_layout(pad=0.3, w_pad=1.2)
    fig.savefig(OUT / "figures" / "cohort_composition.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


if __name__ == "__main__":
    figure(composition())
    print(f"wrote {OUT / 'cohort_composition.csv'} and figures/cohort_composition.png")
