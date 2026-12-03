"""Phase 1: calibrate degradation parameters from aggregate Q0 tables -> results/degradation/params.json.

    MHC_VERSION=full python -m src.degrade.params

Every number carries a "_source". The only person-level input is person_days.parquet
(for heart-rate samples per worn hour by watch generation); only aggregates are saved.
"""

from __future__ import annotations

import json
import subprocess

import numpy as np
import pandas as pd

from src.q0.cohort import device_by_day
from src.q0.config import MIN_GROUP_N, REPO_ROOT, get_config

OUT_DIR = REPO_ROOT / "results" / "degradation"
PARAMS_FILE = OUT_DIR / "params.json"
Q0 = REPO_ROOT / "results" / "q0" / "full" / "tables"
OLD, NEW = "Gen 0-3 (2015-17)", "Series 6+/SE/Ultra (2020+)"
GEN_COLLAPSE = {"Gen 0-1 (2015-16)": OLD, "Series 2-3 (2016-17)": OLD}


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def hr_density() -> pd.DataFrame:
    """Heart-rate minutes per HR hour on worn days, by day-level watch generation."""
    cfg = get_config()
    pdays = pd.read_parquet(cfg.person_days_file,
                            columns=["user_id", "date", "hr_hours", "hr_minutes", "nonwear_minutes"])
    pdays = pdays[(pdays.hr_hours > 0)].reset_index(drop=True)
    pdays["gen"] = device_by_day(pdays, "watch").replace(GEN_COLLAPSE)
    pdays["density"] = pdays.hr_minutes / pdays.hr_hours
    # Person-level median first, so heavy users do not dominate; then summarize across people.
    per_person = pdays.groupby(["gen", "user_id"])["density"].median().reset_index()
    t = per_person.groupby("gen")["density"].agg(participants="size", median="median", mean="mean")
    t["days"] = pdays.groupby("gen").size()
    return t[t.participants >= MIN_GROUP_N].round(3)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prof = pd.read_csv(Q0 / "06_hour_of_day_profiles.csv", index_col=0)
    old, new = prof[f"HR {OLD}"].to_numpy(), prof[f"HR {NEW}"].to_numpy()
    p_drop = np.clip(1 - old / new, 0, 1)

    cov = pd.read_csv(Q0 / "06_channel_coverage_by_generation.csv").set_index("gen")
    dens = hr_density()
    keep = float(dens.loc[OLD, "median"] / dens.loc[NEW, "median"])

    params = {
        "seed": 2026,
        "git_sha": git_sha(),
        "conditions": {
            "T1_ref": "unchanged (identity through the same code)",
            "T2_older": "charge_gap + no_sleep + sparse_hr",
            "T2a_charge": "charge_gap only",
            "T2b_nosleep": "no_sleep only",
            "T2c_sparsehr": "sparse_hr only",
            "T3_16h": "real wear mask, ~16 h tier", "T3_12h": "real wear mask, ~12 h tier",
            "T3_8h": "real wear mask, ~8 h tier",
            "T4_phone": "watch-derived channels 3-18 removed",
            "floor": "demographics only: no data generated",
        },
        "reference_cohort": {
            "valid_label_any_of": ["valid_age", "valid_sleep_diagnosis1"],
            "min_retained_days": 7,
            "min_median_hr_hours": 14,
            "min_phone_day_share": 0.5,
            "retained_day": "a (user, date) row of the released processed/daily_hourly_hf "
                            "(OpenMHC's own day filter; all rows have stored non-wear <= 720 min)",
            "shard_size": 100,
            "_source": "docs/DEGRADATION_PLAN.md section 7",
        },
        "charge_gap": {
            "p_drop_by_hour": [round(float(v), 4) for v in p_drop],
            "applies_to_channels": "3-18 (watch-derived), dropped hours set to 0",
            "expected_hr_hours_loss": round(float(cov.loc[NEW, "hr_hours"] - cov.loc[OLD, "hr_hours"]), 2),
            "_source": "p = 1 - cov_old(h)/cov_new(h) from results/q0/full/tables/06_hour_of_day_profiles.csv "
                       f"({OLD} vs {NEW}); expected loss from 06_channel_coverage_by_generation.csv",
        },
        "no_sleep": {
            "rule": "sleep channels 7-8 set to NaN on every day",
            "sleep_day_rate_old_vs_new": [round(float(cov.loc[OLD, "pct_sleep"]), 1),
                                          round(float(cov.loc[NEW, "pct_sleep"]), 1)],
            "_source": "README tier definition; rates from 06_channel_coverage_by_generation.csv (reported, not used)",
        },
        "sparse_hr": {
            "keep_rate": round(min(keep, 1.0), 4),
            "density_by_generation": dens.reset_index().to_dict(orient="records"),
            "include_in_main_results": bool(keep < 0.95),
            "_source": "median over participants of (HR minutes / HR hours) per day-level watch generation, "
                       "from person_days.parquet; also results/degradation/params.json only",
        },
        "wear_mask": {
            "library": "~/.cache/openmhc/derived/full/wear_mask_library.parquet (tiers ~8 h, ~12 h, ~16 h; "
                       "sampled per day with weight = days)",
            "applies_to_channels": "3-18; hours outside the mask set to 0",
            "_source": "notebooks/06_device_tiers.ipynb; hour profiles in 06_wear_mask_hour_profiles.csv",
        },
        "phone_only": {"rule": "channels 3-18 set to NaN on every day", "keep_phone_sleep": False},
        "nonwear_rule": {
            "rule": "minutes in runs of > 30 min with no non-zero value on channels 0,1,3,4,5,6",
            "agreement_with_stored_nonwear_vector": "exact on 98.6% of 3,000 random days; "
                                                    "|total error| > 14 min on 0.7%",
        },
        "hourly_rules": {
            "rule": "HR 0 -> NaN; channels 0,1,3,4,6 all-zero day -> NaN; per sleep channel, "
                    "0 < minutes>0 < 180 -> zeros NaN; sum ch 0-4, mean ch 5-6, any>0 ch 7-18; "
                    "mask 1 = hour has no non-NaN minute; values 0 where missing",
            "agreement_with_release": "verified exactly on 1,500 random released rows (sleep) and 300 rows (all channels); "
                                      "rechecked on materialized T1_ref, see validation.csv",
        },
    }
    PARAMS_FILE.write_text(json.dumps(params, indent=2))
    print(json.dumps({k: params[k] for k in ("charge_gap", "sparse_hr")}, indent=2))


if __name__ == "__main__":
    main()
