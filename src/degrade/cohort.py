"""Phase 2: reference cohort (plan section 7).

    MHC_VERSION=full python -m src.degrade.cohort

Writes (person-level, cache only) degraded/reference_cohort.parquet and
degraded/retained_days.parquet, and (aggregate, repo)
results/degradation/reference_cohort_summary.csv.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from datasets import load_from_disk

from src.q0.cohort import add_age, build_participants
from src.q0.config import MIN_GROUP_N, get_config

from .params import OUT_DIR, PARAMS_FILE


def degraded_dir():
    d = get_config().cache_dir / "degraded"
    d.mkdir(parents=True, exist_ok=True)
    return d


def retained_days() -> pd.DataFrame:
    """(user_id, date) rows of the released hourly dataset = OpenMHC's retained days."""
    cfg = get_config()
    ds = load_from_disk(str(cfg.data_dir / "processed" / "daily_hourly_hf"))
    t = ds.select_columns(["user_id", "date"]).to_pandas()
    t["date"] = pd.to_datetime(t["date"])
    return t


def build() -> pd.DataFrame:
    cfg = get_config()
    rc = json.loads(PARAMS_FILE.read_text())["reference_cohort"]
    days = retained_days()
    pdays = pd.read_parquet(cfg.person_days_file, columns=["user_id", "date", "hr_hours", "phone_any"])
    d = days.merge(pdays, on=["user_id", "date"], how="left")
    if d.hr_hours.isna().any():
        raise RuntimeError(f"{int(d.hr_hours.isna().sum())} released days missing from person_days")
    per = d.groupby("user_id").agg(n_retained_days=("date", "size"), median_hr_hours=("hr_hours", "median"),
                                   phone_day_share=("phone_any", "mean"))

    p = build_participants()
    first = pdays.groupby("user_id")["date"].min()
    p = add_age(p, first)
    valid = p[rc["valid_label_any_of"]].fillna(False).astype(bool)
    p["valid_any"] = valid.any(axis=1)
    p = p.join(per, how="left")
    p["in_release_hourly"] = p.n_retained_days.notna()
    p["reference"] = (p.valid_any & (p.n_retained_days >= rc["min_retained_days"])
                      & (p.median_hr_hours >= rc["min_median_hr_hours"])
                      & (p.phone_day_share >= rc["min_phone_day_share"]))

    ref = p[p.reference].sort_index().copy()
    ref["shard"] = np.arange(len(ref)) // rc["shard_size"]
    keep_cols = ["split", "shard", "n_retained_days", "median_hr_hours", "phone_day_share",
                 "valid_age", "valid_sleep_diagnosis1", "label_age", "label_sleep_disorder",
                 "sex", "age_at_start", "race", "watch_gen"]
    out = degraded_dir()
    ref[keep_cols].to_parquet(out / "reference_cohort.parquet")
    rdays = d[d.user_id.isin(ref.index)][["user_id", "date"]].sort_values(["user_id", "date"])
    rdays.assign(date=rdays.date.dt.strftime("%Y-%m-%d")).to_parquet(out / "retained_days.parquet", index=False)

    summary(p).to_csv(OUT_DIR / "reference_cohort_summary.csv", index=False)
    print(f"reference: {len(ref)} people, {len(rdays):,} retained days, {ref.shard.nunique()} shards")
    for task in ["valid_age", "valid_sleep_diagnosis1"]:
        r = ref[ref[task].fillna(False).astype(bool)]
        print(f"  {task}: {len(r)} (test {int((r.split == 'test').sum())})")
    return ref


def summary(p: pd.DataFrame) -> pd.DataFrame:
    """Composition of the reference cohort vs everyone with a valid age or sleep label (n >= 20 only)."""
    p = p.copy()
    p["age_50"] = np.where(p.age_at_start >= 50, "50+", np.where(p.age_at_start.notna(), "<50", "Not reported"))
    p["sleep_disorder"] = p.label_sleep_disorder.astype("object").where(
        p.valid_sleep_diagnosis1.fillna(False).astype(bool)).map({True: "Yes", False: "No"})
    groups = {"valid-label cohort": p[p.valid_any], "reference cohort": p[p.reference]}
    rows = []
    for var in ["split", "sex", "age_50", "race", "watch_gen", "sleep_disorder"]:
        for gname, g in groups.items():
            counts = g[var].value_counts(dropna=True)
            total = counts.sum()
            for level, n in counts.items():
                rows.append({"variable": var, "level": level, "cohort": gname,
                             "n": int(n) if n >= MIN_GROUP_N else None,
                             "pct": round(100 * n / total, 1) if n >= MIN_GROUP_N else None})
    for gname, g in groups.items():
        rows.append({"variable": "total", "level": "all", "cohort": gname, "n": len(g), "pct": 100.0})
        rows.append({"variable": "mean age", "level": "all", "cohort": gname,
                     "n": int(g.age_at_start.notna().sum()), "pct": round(float(g.age_at_start.mean()), 1)})
    t = pd.DataFrame(rows)
    return t.pivot_table(index=["variable", "level"], columns="cohort", values=["n", "pct"], aggfunc="first") \
            .swaplevel(axis=1).sort_index(axis=1).reset_index() \
            .pipe(lambda d: d.set_axis([" ".join(c).strip() if isinstance(c, tuple) else c for c in d.columns], axis=1))


if __name__ == "__main__":
    build()
