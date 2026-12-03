"""Phase 5: does the degraded data look like the real lower tiers? (plan section 9, Phase 5)

    MHC_VERSION=full python -m src.degrade.validate [--rebuild-check]

Writes aggregate outputs only (n >= 20) to results/degradation/:
  validation.csv     one row per check: measured, target, pass/fail/report
  loss_by_group.csv  heart-rate hours kept and days passing the 12 h filter, by condition x group
  figures/hour_profiles.png, figures/hours_per_day.png
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile

import h5py
import matplotlib
import numpy as np
import pandas as pd
from datasets import load_from_disk

from src.q0.config import MIN_GROUP_N, get_config

from . import build, ops
from .cohort import degraded_dir
from .params import OUT_DIR, PARAMS_FILE, Q0

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BITS = 1 << np.arange(24, dtype=np.int64)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def hour_profile(masks: pd.Series) -> np.ndarray:
    """Share of days with heart rate in each hour."""
    m = masks.to_numpy(np.int64)[:, None]
    return ((m & BITS) != 0).mean(0)


def load_spec() -> pd.DataFrame:
    t = pd.read_parquet(degraded_dir() / "spec.parquet")
    t["user_id"] = t["user_id"].astype(str)
    return t


# ---------------------------------------------------------------- checks

def checks(spec: pd.DataFrame, p: dict, rng: np.random.Generator) -> list[dict]:
    rows = []

    def add(check, condition, measured, target, ok, note=""):
        rows.append({"check": check, "condition": condition, "measured": measured, "target": target,
                     "result": {True: "pass", False: "FAIL", None: "report"}[ok], "note": note})

    by = {c: g.reset_index(drop=True) for c, g in spec.groupby("condition", observed=True)}
    t1 = by["T1_ref"]
    key = ["user_id", "date"]

    # Integrity ---------------------------------------------------------------
    n_days = len(t1)
    same_rows = all(len(g) == n_days and g[key].equals(t1[key]) for g in by.values())
    add("same (user, date) rows in every condition", "all", n_days, "identical", same_rows)
    phone_same = all((g.phone_step_hours.to_numpy() == t1.phone_step_hours.to_numpy()).all() for g in by.values())
    add("phone channels unchanged (phone step hours per day)", "all", "identical" if phone_same else "differs",
        "identical", phone_same)

    # load_day reproduces the spec metrics
    sample = t1.sample(150, random_state=1)[key]
    bad = 0
    for cond, g in by.items():
        gi = g.set_index(key)
        for uid, date in sample.itertuples(index=False):
            m = ops.day_metrics(build.load_day(uid, date, cond))
            r = gi.loc[(uid, date)]
            bad += any(int(r[k]) != m[k] for k in build.METRIC_COLS)
    add("load_day reproduces spec metrics", "all", f"{bad} mismatches / {150 * len(by)} day-conditions", "0",
        bad == 0)

    # spec pass is deterministic: rebuild one shard and compare
    tmp = tempfile.mkdtemp(dir=degraded_dir())
    try:
        part = pd.read_parquet(build._spec_shard(0, tmp))
    finally:
        shutil.rmtree(tmp)
    part["user_id"] = part["user_id"].astype(str)
    orig = spec[spec.user_id.isin(part.user_id.unique())]
    cols = ["condition", "user_id", "date"] + build.SPEC_COLS + build.METRIC_COLS
    a = part[cols].astype(str).sort_values(["condition", "user_id", "date"]).reset_index(drop=True)
    b = orig[cols].astype(str).sort_values(["condition", "user_id", "date"]).reset_index(drop=True)
    add("spec rebuild of shard 0 is identical", "all", f"{len(a):,} rows", "identical", a.equals(b))

    # Hourly export matches the released daily_hourly_hf exactly (T1_ref)
    if "T1_ref" in build.materialized():
        cfg = get_config()
        rel = load_from_disk(str(cfg.data_dir / "processed" / "daily_hourly_hf"))
        ours = load_from_disk(str(build.hourly_dir("T1_ref")))
        rel_ix = rel.select_columns(["user_id", "date"]).to_pandas()
        rel_ix["i"] = np.arange(len(rel_ix))
        ours_ix = ours.select_columns(["user_id", "date"]).to_pandas()
        ours_ix["j"] = np.arange(len(ours_ix))
        m = ours_ix.merge(rel_ix, on=["user_id", "date"], how="left")
        missing = int(m.i.isna().sum())
        pick = m.dropna().sample(20_000, random_state=2)
        r = rel.select(pick.i.astype(int).tolist()).with_format("numpy")[:]
        o = ours.select(pick.j.tolist()).with_format("numpy")[:]
        eq_v = np.isclose(r["values"], o["values"], rtol=1e-5, atol=1e-4).all(axis=(1, 2))
        eq_m = (r["mask"] == o["mask"]).all(axis=(1, 2))
        add("T1_ref hourly = released daily_hourly_hf (values)", "T1_ref", f"{eq_v.mean():.4%} of 20,000 rows",
            "100%", bool(eq_v.all()) and missing == 0, f"{missing} of our rows absent from release")
        add("T1_ref hourly = released daily_hourly_hf (mask)", "T1_ref", f"{eq_m.mean():.4%} of 20,000 rows",
            "100%", bool(eq_m.all()))

    # Recomputed non-wear on unchanged data (all released rows have stored non-wear <= 720)
    agree = (t1.nonwear_minutes <= 720).mean()
    add("recomputed non-wear <= 720 on T1_ref days (stored: all <= 720)", "T1_ref", f"{agree:.2%}", ">= 99%",
        agree >= 0.99)

    # Calibration -------------------------------------------------------------
    loss = t1.hr_hours.mean() - by["T2a_charge"].hr_hours.mean()
    target = p["charge_gap"]["expected_hr_hours_loss"]
    add("HR hours/day lost to charging gaps", "T2a_charge", round(loss, 2), f"{target} +/- 0.5",
        abs(loss - target) <= 0.5)

    prof = pd.read_csv(Q0 / "06_hour_of_day_profiles.csv", index_col=0)
    old = prof["HR Gen 0-3 (2015-17)"].to_numpy()
    new = prof["HR Series 6+/SE/Ultra (2020+)"].to_numpy()
    ratio_target = old / new
    ratio = hour_profile(by["T2a_charge"].hr_hmask) / hour_profile(t1.hr_hmask)
    r_ = np.corrcoef(ratio, ratio_target)[0, 1]
    add("hour-of-day HR kept share vs Gen 0-3 / Series 6+ ratio (corr.)", "T2a_charge", round(r_, 3), ">= 0.9",
        r_ >= 0.9, f"max |diff| {np.abs(ratio - ratio_target).max():.3f}")
    r2 = np.corrcoef(hour_profile(by["T2a_charge"].hr_hmask), old)[0, 1]
    add("hour-of-day HR profile vs real Gen 0-3 profile (corr.)", "T2a_charge", round(r2, 3), ">= 0.9", r2 >= 0.9)

    for cond in ("T2b_nosleep", "T2_older"):
        s = (by[cond].sleep_minutes > 0).mean()
        add("days with sleep data", cond, f"{s:.2%}", "0%", s == 0)

    for cond in ("T2c_sparsehr", "T2_older"):
        g = by[cond]
        dens = g.hr_minutes.sum() / g.hr_hours.sum()
        tgt = [d["median"] for d in p["sparse_hr"]["density_by_generation"] if d["gen"].startswith("Gen 0-3")][0]
        add("HR minutes per HR hour", cond, round(dens, 2), f"{tgt} +/- 5%", abs(dens / tgt - 1) <= 0.05,
            f"T1_ref {t1.hr_minutes.sum() / t1.hr_hours.sum():.2f}")

    lib = pd.read_csv(Q0 / "06_wear_mask_hour_profiles.csv", index_col=0)
    for cond, col, nominal in (("T3_16h", "~16 h", 16), ("T3_12h", "~12 h", 12), ("T3_8h", "~8 h", 8)):
        g = by[cond]
        r_ = np.corrcoef(hour_profile(g.hr_hmask), lib[col].to_numpy())[0, 1]
        add("hour-of-day HR profile vs real wear-mask library (corr.)", cond, round(r_, 3), ">= 0.9", r_ >= 0.9)
        add("achieved HR hours/day (nominal tier)", cond, round(g.hr_hours.mean(), 2), nominal, None,
            "remove-only: masks cannot add hours a person did not have")

    w = (by["T4_phone"][["hr_hours", "watch_any_hours", "sleep_minutes"]].to_numpy() > 0).any(1).mean()
    add("days with any watch-derived data", "T4_phone", f"{w:.2%}", "0%", w == 0)

    # Report-only: effect of the 12 h wear filter applied after degradation (plan section 6, option (a))
    for cond, g in by.items():
        kept = g.nonwear_minutes <= 720
        people = kept.groupby(g.user_id).any().mean()
        add("days passing <= 720 min non-wear after degradation", cond, f"{kept.mean():.1%}", "-", None,
            f"people with >= 1 such day: {people:.1%}")
    return rows


# ---------------------------------------------------------------- loss by group

def loss_by_group(spec: pd.DataFrame) -> pd.DataFrame:
    ref = pd.read_parquet(degraded_dir() / "reference_cohort.parquet")
    per = spec.groupby(["condition", "user_id"], observed=True).agg(
        hr_hours=("hr_hours", "mean"), pass_12h=("nonwear_minutes", lambda s: (s <= 720).mean()))
    per = per.reset_index().merge(ref.reset_index().rename(columns={"index": "user_id"}), on="user_id")
    base = per[per.condition == "T1_ref"].set_index("user_id").hr_hours
    per["hr_hours_lost"] = base.reindex(per.user_id).to_numpy() - per.hr_hours
    per["age_50"] = np.where(per.age_at_start >= 50, "50+", np.where(per.age_at_start.notna(), "<50", "Not reported"))
    vsd = per.valid_sleep_diagnosis1.fillna(False).astype(bool)
    per["sleep_disorder"] = np.where(vsd, per.label_sleep_disorder.map({True: "Yes", False: "No"}), None)
    per["all"] = "all"
    out = []
    for var in ["all", "sex", "age_50", "race", "sleep_disorder", "split"]:
        g = per.dropna(subset=[var]).groupby([var, "condition"], observed=True).agg(
            n=("user_id", "size"), hr_hours=("hr_hours", "mean"), hr_hours_lost=("hr_hours_lost", "mean"),
            pct_days_pass_12h=("pass_12h", "mean"))
        g = g[g.n >= MIN_GROUP_N].reset_index().rename(columns={var: "level"})
        g.insert(0, "variable", var)
        out.append(g)
    t = pd.concat(out, ignore_index=True)
    t["condition"] = pd.Categorical(t["condition"], categories=ops.CONDITIONS)
    t["pct_days_pass_12h"] *= 100
    return t.sort_values(["variable", "level", "condition"]).round(2)


# ---------------------------------------------------------------- figures

def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def figures(spec: pd.DataFrame) -> None:
    fd = OUT_DIR / "figures"
    fd.mkdir(exist_ok=True)
    prof = {c: hour_profile(g.hr_hmask) * 100 for c, g in spec.groupby("condition", observed=True)}
    real = pd.read_csv(Q0 / "06_hour_of_day_profiles.csv", index_col=0)

    # 1. Hour-of-day profiles: older watch vs real, and wear tiers
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    hrs = np.arange(24)
    ax = axes[0]
    series = [("Reference (T1)", prof["T1_ref"], COLORS[0], "-"),
              ("Charging gaps (T2a)", prof["T2a_charge"], COLORS[1], "-"),
              ("Real Series 6+", real["HR Series 6+/SE/Ultra (2020+)"] * 100, COLORS[0], ":"),
              ("Real Gen 0-3", real["HR Gen 0-3 (2015-17)"] * 100, COLORS[1], ":")]
    for name, y, c, ls in series:
        ax.plot(hrs, y, color=c, lw=2, ls=ls, label=name)
    ax.set_title("Older watch: simulated vs real", fontsize=11, color=TEXT, loc="left")
    ax.set_ylabel("% of days with heart rate in that hour", color=TEXT, fontsize=9)
    ax = axes[1]
    for name, cond, c in [("Reference (T1)", "T1_ref", COLORS[0]), ("~16 h (T3)", "T3_16h", COLORS[2]),
                          ("~12 h (T3)", "T3_12h", COLORS[3]), ("~8 h (T3)", "T3_8h", COLORS[4])]:
        ax.plot(hrs, prof[cond], color=c, lw=2, label=name)
    ax.set_title("Inconsistent wear: real low-wear masks", fontsize=11, color=TEXT, loc="left")
    for ax in axes:
        _style(ax)
        ax.set_xticks(range(0, 24, 3))
        ax.set_xlabel("Hour of day", color=TEXT, fontsize=9)
        ax.set_ylim(0, 100)
    for ax in axes:
        ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4)
    fig.suptitle("Heart-rate coverage by hour of day, reference cohort (n = 1,971)", fontsize=12, color=TEXT,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(fd / "hour_profiles.png", dpi=200)
    plt.close(fig)

    # 2. Hours per day and days passing the 12 h filter, by condition (two panels, one axis each)
    g = spec.groupby("condition", observed=True)
    hr = g.hr_hours.mean()
    keep = g.nonwear_minutes.apply(lambda s: (s <= 720).mean() * 100)
    labels = ["T1 reference", "T2 older watch", "T2a charging", "T2b no sleep", "T2c sparse HR",
              "T3 ~16 h", "T3 ~12 h", "T3 ~8 h", "T4 phone only"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    y = np.arange(len(labels))[::-1]
    for ax, vals, title, fmt in [(axes[0], hr, "Heart-rate hours per day (mean)", "{:.1f}"),
                                 (axes[1], keep, "% of days passing the 12 h wear filter", "{:.0f}%")]:
        ax.barh(y, vals.to_numpy(), color=COLORS[0], height=0.6)
        for yi, v in zip(y, vals.to_numpy()):
            ax.annotate(fmt.format(v), (v, yi), xytext=(3, 0), textcoords="offset points", fontsize=8,
                        color=TEXT, va="center")
        ax.set_title(title, fontsize=11, color=TEXT, loc="left")
        _style(ax)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=9, color=TEXT)
    axes[1].set_xlim(0, 110)
    fig.suptitle("Degraded data by condition, same 1,971 people and 1.05 M days", fontsize=12, color=TEXT,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(fd / "hours_per_day.png", dpi=200)
    plt.close(fig)


def rebuild_check() -> dict:
    """Evict and rebuild T1_ref's hourly dataset; content hash must be identical."""
    before = build.content_hash("T1_ref")
    build.evict("T1_ref")
    build.materialize("T1_ref", workers=min(6, (os.cpu_count() or 4) - 2))
    after = build.content_hash("T1_ref")
    return {"check": "evict + rebuild T1_ref hourly gives identical content", "condition": "T1_ref",
            "measured": after[:12], "target": before[:12], "result": "pass" if before == after else "FAIL",
            "note": "md5 over values, mask, ids, non-wear"}


def main(rebuild: bool) -> None:
    p = json.loads(PARAMS_FILE.read_text())
    spec = load_spec()
    rows = checks(spec, p, np.random.default_rng(0))
    if rebuild:
        rows.append(rebuild_check())
    v = pd.DataFrame(rows)
    v.to_csv(OUT_DIR / "validation.csv", index=False)
    loss_by_group(spec).to_csv(OUT_DIR / "loss_by_group.csv", index=False)
    figures(spec)
    with pd.option_context("display.width", 200, "display.max_colwidth", 70):
        print(v.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild-check", action="store_true")
    main(ap.parse_args().rebuild_check)
