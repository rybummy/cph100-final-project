"""Subgroup figures: age r across tiers, one figure per grouping (sex, sleep disorder, age band).

    MHC_VERSION=full python -m src.evaluate.subgroup_figure [--recompute]

Computes within-group age r with 95% CIs from the cached predictions (same paired bootstrap as
run.py, B = 1000), writes the aggregate table results/evaluation/subgroup_metrics.csv (n >= 20 only),
and draws figures/subgroup_{sex,sleep,age,race}.png. LSM-2 (from the LSM-2 add-on's cached
predictions, if present) gets a third panel on the tiers it was run on.
"""

from __future__ import annotations

import sys

import matplotlib
import numpy as np
import pandas as pd

from src.evaluate.figures import GRID, MUTED, OUT, TEXT, _style, gap_lines

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CONDS = ["T1_ref", "T2_older", "T3_16h", "T3_12h", "T3_8h", "T4_phone"]
XLAB = ["Untouched", "Older\nwatch", "~16 h\nwear", "~12 h\nwear", "~8 h\nwear", "Phone\nonly"]
GROUP_COLORS = ["#00b894", "#6a4ce2"]
SHORT = {"Sleep disorder": "Disorder", "No sleep disorder": "None", "Other races": "Other"}  # end labels
FIGS = [("sex", "subgroup_sex", "women vs men", [("Female", "Women"), ("Male", "Men")]),
        ("sleep_disorder", "subgroup_sleep", "sleep disorder vs none",
         [("Yes", "Sleep disorder"), ("No", "No sleep disorder")]),
        ("age_50", "subgroup_age", "age 50+ vs under 50", [("50+", "Age 50+"), ("<50", "Age < 50")]),
        ("race_group", "subgroup_race", "White vs other races", [("White", "White"), ("Other races", "Other races")])]


def group_metrics(B: int = 1000) -> pd.DataFrame:
    from src.evaluate.features import eval_dir
    from src.evaluate.run import MIN_GROUP_N, bootstrap, load
    preds = pd.read_parquet(eval_dir() / "predictions.parquet")
    preds = preds[(preds.task == "age") & (preds.train == "T1") & preds.condition.isin(CONDS)]
    lf = eval_dir() / "lsm2" / "predictions.parquet"
    if lf.exists():
        lp = pd.read_parquet(lf)
        lp = lp[(lp.task == "age") & (lp.model == "LSM-2") & lp.condition.isin(CONDS)]
        preds = pd.concat([preds, lp], ignore_index=True)
    people = load()[0]
    te = people.loc[preds.user_id.unique()]
    sleep = te["y_sleep_disorder"].where(te["v_sleep_disorder"]).map({1.0: "Yes", 0.0: "No"})
    groups = {"all": pd.Series("all", index=te.index), "sex": te.sex_label, "sleep_disorder": sleep,
              "age_50": te.age_50, "race": te.race,
              "race_group": te.race.where(te.race.isin(["White", "Not reported"]) | te.race.isna(), "Other races")
              .replace("Not reported", np.nan)}
    out = []
    for var, ser in groups.items():
        ser = ser.dropna()
        for level, members in ser.groupby(ser):
            bt = bootstrap(preds, B, seed=1, users=members.index)
            if bt.empty or bt.n.iloc[0] < MIN_GROUP_N:
                continue
            for (model, cond), g in bt.groupby(["model", "condition"]):
                v = g[g.b > 0].r
                out.append({"task": "age", "metric": "r", "variable": var, "level": level, "n": g.n.iloc[0],
                            "model": model, "condition": cond, "value": g[g.b == 0].r.iloc[0],
                            "ci_low": v.quantile(.025), "ci_high": v.quantile(.975)})
    t = pd.DataFrame(out)
    t.round(4).to_csv(OUT / "subgroup_metrics.csv", index=False)
    return t


def one_figure(m: pd.DataFrame, var: str, fname: str, title: str, levels) -> None:
    x = np.arange(len(CONDS))
    models = [mo for mo in ["Linear", "XGBoost", "LSM-2"] if mo in set(m.model)]
    fig, axes = plt.subplots(1, len(models), figsize=(3.35 * len(models), 4.2), sharey=True)
    for ax, model in zip(axes, models):
        ends = []
        for (level, name), c in zip(levels, GROUP_COLORS):
            s = m[(m.model == model) & (m.variable == var) & (m.level == level)].set_index("condition").reindex(CONDS)
            n = int(s.n.dropna().iloc[0])
            ok = s.value.notna().to_numpy()
            if ok.all():
                ax.fill_between(x, s.ci_low, s.ci_high, color=c, alpha=0.13, lw=0)
                ax.plot(x, s.value, color=c, lw=2, marker="o", ms=6, mec="white", mew=1.5,
                        label=f"{name} (n = {n})")
            else:  # LSM-2: only some tiers run; dashed across the gap, CI bars instead of a band
                xi, v = x[ok], s[ok]
                gap_lines(ax, xi, v.value.to_numpy(), c)
                ax.errorbar(xi, v.value, yerr=[v.value - v.ci_low, v.ci_high - v.value], fmt="o", ms=6,
                            color=c, mec="white", mew=1.5, elinewidth=1.2, capsize=0)
            ends.append([s.value.iloc[-1], SHORT.get(name, name)])
        ends.sort()
        lo, hi = -0.05, 0.85
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + (hi - lo) * 0.06)
        for yv, name in ends:
            ax.annotate(name, (x[-1], yv), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=TEXT)
        ax.set_xticks(x)
        ax.set_xticklabels([t.replace("\n", " ") for t in XLAB], fontsize=8.5, color=TEXT, rotation=35,
                           ha="right", rotation_mode="anchor")
        ax.set_xlim(-0.25, len(CONDS) + 0.2)
        ax.set_title(model + ("  (dashed: tiers not run)" if model == "LSM-2" else ""), fontsize=10.5,
                     color=TEXT, loc="left")
        _style(ax)
        ax.grid(axis="x", visible=False)
        ax.grid(axis="y", color=GRID, lw=0.8)
    axes[0].set_ylabel("Age prediction, Pearson r", fontsize=9, color=MUTED)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0.005, 0.955), ncol=2)
    fig.text(0.995, 0.0, "Shaded / bars: 95% bootstrap CI within each group.\nModels trained on untouched data.",
             ha="right", fontsize=8, color=MUTED)
    fig.suptitle(f"Age prediction as data degrade: {title}", fontsize=12, color=TEXT, x=0.01, y=0.995, ha="left")
    fig.subplots_adjust(left=0.065, right=0.995, top=0.82, bottom=0.22, wspace=0.07)
    fig.savefig(OUT / "figures" / f"{fname}.png", dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def main() -> None:
    f = OUT / "subgroup_metrics.csv"
    m = pd.read_csv(f) if f.exists() and "--recompute" not in sys.argv else group_metrics()
    from src.evaluate.features import eval_dir
    want_lsm2 = (eval_dir() / "lsm2" / "predictions.parquet").exists()
    if not set(CONDS) <= set(m.condition) or "race_group" not in set(m.variable) or \
            (want_lsm2 and "LSM-2" not in set(m.model)):
        m = group_metrics()
    m["level"] = m.level.astype(str)
    for var, fname, title, levels in FIGS:
        one_figure(m, var, fname, title, levels)
    old = OUT / "figures" / "subgroup_drops.png"
    if old.exists():
        old.unlink()


if __name__ == "__main__":
    main()
