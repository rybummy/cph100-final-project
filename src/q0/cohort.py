"""Participant table: demographics, conditions, task labels and validity, devices, split.

One row per participant. Survey covariates keep "Not reported" as its own
category, following Hurwitz et al. (who kept "skip" groups).
"""

from __future__ import annotations

import json
import warnings
import re

import numpy as np
import pandas as pd

from .config import get_config

NR = "Not reported"

# Self-reported conditions used in analysis D (OpenMHC column -> short name)
CONDITIONS = {
    "sleep_diagnosis1": "Sleep disorder",
    "cardiovascular_disease": "Cardiovascular disease",
    "Hypertension": "Hypertension",
    "Diabetes": "Diabetes",
    "field_heartCondition": "Heart condition",
}

# Wellbeing items used in analysis C (instead of the paper's mood/anxiety items)
WELLBEING = {
    "satisfiedwith_life": "Life satisfaction",
    "feel_worthwhile1": "Feel worthwhile",
    "happiness_categories": "Happiness",
}

# Prediction tasks from the project README (label column -> validity column)
TASKS = {
    "sleep_diagnosis1": "valid_sleep_diagnosis1",
    "SystolicBloodPressure": "valid_SystolicBloodPressure",
    "age": "valid_age",
}

RACE_CODES = {"1": "White", "2": "Black", "3": "Asian", "4": "Other"}


def to_bool(x):
    """Labels mix real booleans and the strings 'True'/'False'/'1.0'/'0.0'."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return pd.NA
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    s = str(x).strip().lower()
    if s in {"true", "1", "1.0", "yes"}:
        return True
    if s in {"false", "0", "0.0", "no"}:
        return False
    return pd.NA


def _race(x) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return NR
    codes = re.findall(r"\d+", str(x))
    if not codes:
        return NR
    if len(set(codes)) > 1:
        return "Multiple"
    return RACE_CODES.get(codes[0], "Other")


def _hispanic(x) -> str:
    if pd.isna(x):
        return NR
    return "Not Hispanic" if int(x) == 1 else "Hispanic"


def _ruca(x) -> str:
    """RUCA primary codes: 1-3 metropolitan, 4-6 micropolitan, 7-10 small town/rural."""
    if pd.isna(x):
        return NR
    x = int(x)
    if x == 1:
        return "Metro core"
    if x <= 3:
        return "Metro other"
    return "Micropolitan/rural"


def _education(x) -> str:
    # Codes are undocumented (see docs/Q0_PLAN.md open items); keep the ordinal code.
    return NR if pd.isna(x) else f"Edu code {int(x)}"


def _country(x) -> str:
    if x is None or pd.isna(x):
        return NR
    return {"US": "US", "UK": "UK"}.get(str(x), "Other country")


def _bool_cat(x, yes="Yes", no="No") -> str:
    b = to_bool(x)
    return NR if b is pd.NA else (yes if b else no)


def _wellbeing(x) -> str:
    if x is None or pd.isna(x):
        return NR
    return "High/Very high" if str(x) in {"High", "Very High"} else "Low/Medium"


def _age_bin(a) -> str:
    if pd.isna(a):
        return NR
    edges = [(0, 20, "<20"), (20, 30, "20-29"), (30, 40, "30-39"), (40, 50, "40-49"),
             (50, 60, "50-59"), (60, 70, "60-69"), (70, 200, "70+")]
    for lo, hi, lab in edges:
        if lo <= a < hi:
            return lab
    return NR


# ---------------------------------------------------------------- devices

def watch_generation(model: str) -> str:
    m = model.lower()
    if "unknown" in m:
        return "Unknown"
    if re.search(r"\bwatch se\b", m) or "ultra" in m:
        return "Series 6+/SE/Ultra (2020+)"
    series = re.search(r"\bseries (\d+)\b", m)
    if "(1st gen)" in m or (series and series.group(1) == "1"):
        return "Gen 0-1 (2015-16)"
    if series and series.group(1) in {"2", "3"}:
        return "Series 2-3 (2016-17)"
    if series and series.group(1) in {"4", "5"}:
        return "Series 4-5 (2018-19)"
    if series:
        return "Series 6+/SE/Ultra (2020+)"
    return "Unknown"


def phone_generation(model: str) -> str:
    m = model.lower().replace("iphone", "").strip()
    if "unknown" in m:
        return "Unknown"
    if m in {"5s", "6", "6 plus", "6s", "6s plus", "se"}:
        return "iPhone <=2015"
    if m in {"7", "7 plus", "8", "8 plus", "x"}:
        return "iPhone 2016-17"
    if m in {"4", "4s", "5", "5c"}:
        return "iPhone <=2015"
    if m.startswith(("xr", "xs", "11")):
        return "iPhone 2018-19"
    if re.match(r"^(1[2-9]|[2-9]\d)(\b|e\b)", m) or m.startswith("se (2nd") or m.startswith("se (3rd"):
        return "iPhone 2020+"
    # Unrecognized names (possible in the full release) must not fall into a real tier.
    warnings.warn(f"Unrecognized iPhone model {model!r}; classed as Unknown")
    return "Unknown"


def device_intervals() -> pd.DataFrame:
    """Long table of device intervals: user_id, kind, start, end, model, generation."""
    cfg = get_config()
    raw = json.loads((cfg.labels_dir / "user_device_info.json").read_text())
    rows = []
    for uid, kinds in raw.items():
        for kind in ("phone", "watch"):
            for start, end, model in kinds.get(kind, []):
                gen = watch_generation(model) if kind == "watch" else phone_generation(model)
                rows.append((uid, kind, pd.Timestamp(start), pd.Timestamp(end), model, gen))
    df = pd.DataFrame(rows, columns=["user_id", "kind", "start", "end", "model", "generation"])
    df["days"] = (df["end"] - df["start"]).dt.days + 1
    return df


def _primary_generation(dev: pd.DataFrame, kind: str) -> pd.Series:
    """Generation the person used for the most days (known models preferred)."""
    d = dev[dev.kind == kind].copy()
    d["known"] = d.generation != "Unknown"
    d = d.sort_values(["user_id", "known", "days"], ascending=[True, False, False])
    return d.groupby("user_id")["generation"].first()


# ---------------------------------------------------------------- main table

def build_participants() -> pd.DataFrame:
    cfg = get_config()
    lab = pd.read_parquet(cfg.labels_dir / "labels_wide.parquet").set_index("user_id")
    val = pd.read_parquet(cfg.labels_dir / "label_validity.parquet").set_index("user_id")
    enr = pd.DataFrame(json.loads((cfg.labels_dir / "enrollment_info.json").read_text())).T
    split = json.loads(cfg.split_file.read_text())

    p = pd.DataFrame(index=lab.index)
    p["split"] = pd.Series({u: s for s, us in split.items() for u in us})
    p["birth_year"] = pd.to_numeric(enr["birth_year"], errors="coerce")
    p["enrolled"] = pd.to_datetime(enr["createdOn"], errors="coerce", utc=True).dt.tz_localize(None)

    p["sex"] = lab["BiologicalSex"].fillna(NR)
    p["race"] = lab["field_race"].map(_race)
    p["hispanic"] = lab["field_ethnicity"].map(_hispanic)
    p["education"] = lab["field_education"].map(_education)
    p["education_code"] = lab["field_education"]
    p["rurality"] = lab["field_ruca_primary_mean"].map(_ruca)
    p["country"] = lab["field_country"].map(_country)
    p["smoking"] = lab["field_smokingHistory"].map(_bool_cat)
    # Coarser groupings for small samples (XS). Education codes are ordinal but unlabeled.
    p["race_group"] = p["race"].where(p["race"].isin(["White", NR]), "Not White")
    p["education_group"] = pd.cut(lab["field_education"], [0, 4.5, 5.5, 99],
                                  labels=["Codes 1-4", "Code 5", "Codes 6-7"]).astype(str).replace("nan", NR)
    survey_cols = ["field_race", "field_ethnicity", "field_education"]
    p["answered_demographics"] = lab[survey_cols].notna().any(axis=1)

    for col, name in WELLBEING.items():
        p[name] = lab[col].map(_wellbeing)
    for col, name in CONDITIONS.items():
        p[name] = lab[col].map(to_bool).astype("boolean")
    cond = p[list(CONDITIONS.values())]
    # "No condition" = answered at least one and reported none (paper: healthy controls)
    p["any_condition"] = cond.any(axis=1, skipna=True).where(cond.notna().any(axis=1))

    # Task labels and OpenMHC validity flags
    p["label_sleep_disorder"] = lab["sleep_diagnosis1"].map(to_bool).astype("boolean")
    p["label_sbp"] = pd.to_numeric(lab["SystolicBloodPressure"], errors="coerce")
    p["label_age"] = pd.to_numeric(lab["age"], errors="coerce")
    for col, vcol in TASKS.items():
        p[vcol] = val[vcol].astype("boolean") if vcol in val else pd.NA

    dev = device_intervals()
    p["has_watch"] = p.index.isin(dev.loc[dev.kind == "watch", "user_id"])
    p["watch_gen"] = _primary_generation(dev, "watch").reindex(p.index).fillna("No watch")
    p["phone_gen"] = _primary_generation(dev, "phone").reindex(p.index).fillna("Unknown")
    p["n_watch_models"] = (
        dev[(dev.kind == "watch") & (dev.generation != "Unknown")]
        .groupby("user_id")["model"].nunique().reindex(p.index).fillna(0).astype(int)
    )
    return p


def add_age(p: pd.DataFrame, first_date: pd.Series) -> pd.DataFrame:
    """Age at first data day (paper: age at the reference date) and 10-year bins."""
    p = p.copy()
    p["first_year"] = first_date.reindex(p.index).dt.year
    p["age_at_start"] = p["first_year"] - p["birth_year"]
    p["age_group"] = p["age_at_start"].map(_age_bin)
    # Coarser bins for small samples (XS); the full release uses the paper's 10-year bins.
    p["age_group_wide"] = pd.cut(p["age_at_start"], [0, 30, 40, 50, 200], right=False,
                                 labels=["<30", "30-39", "40-49", "50+"]).astype(str).replace("nan", NR)
    return p


def collapse_small(s: pd.Series, min_n: int, other: str = "Other", keep=(NR,)) -> pd.Series:
    """Merge categories with fewer than `min_n` people into `other`."""
    counts = s.value_counts()
    small = [c for c in counts.index if counts[c] < min_n and c not in keep]
    return s.where(~s.isin(small), other)


def device_by_day(pdays: pd.DataFrame, kind: str = "watch") -> pd.Series:
    """Generation of the `kind` device in use on each person-day ("Unknown" if none matches).

    Device dates in user_device_info.json use the same per-participant date shift
    as the sensor data, so they can be matched by date. Returns a Series aligned
    to pdays.index.
    """
    dev = device_intervals()
    dev = dev[dev.kind == kind][["user_id", "start", "end", "generation"]]
    d = pdays[["user_id", "date"]].reset_index().merge(dev, on="user_id", how="left")
    hit = d[(d.date >= d.start) & (d.date <= d.end)]
    # Prefer a known generation if intervals touch on a boundary day.
    hit = hit.assign(known=hit.generation != "Unknown").sort_values(["index", "known"], ascending=[True, False])
    gen = hit.drop_duplicates("index").set_index("index")["generation"]
    return gen.reindex(pdays.index).fillna("Unknown")
