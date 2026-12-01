"""Covariate groupings shared by every Q0 notebook.

XS is too small for the paper's groups (the XS watch cohort has 2 Black and
3 Hispanic participants), so XS uses coarser groups. MHC_VERSION=full switches
to the paper's 10-year age bins and full race categories.
"""

from __future__ import annotations

import pandas as pd

from .cohort import NR


def demographic_groups(version: str) -> dict[str, str]:
    """Covariate column -> reference level (paper references where possible)."""
    full = version == "full"
    return {
        ("age_group" if full else "age_group_wide"): ("60-69" if full else "30-39"),
        "sex": "Female",
        ("race" if full else "race_group"): "White",
        "hispanic": "Not Hispanic",
        ("education" if full else "education_group"): ("Edu code 5" if full else "Code 5"),
        "rurality": "Metro core",
        "country": "US",
    }


LABELS = {
    "age_group": "Age", "age_group_wide": "Age", "sex": "Sex", "race": "Race", "race_group": "Race",
    "hispanic": "Hispanic ethnicity", "education": "Education (code)", "education_group": "Education (code)",
    "rurality": "Rurality (RUCA)", "country": "Country", "answered_demographics": "Demographics survey",
    "watch_gen_group": "Watch generation", "phone_gen": "iPhone generation", "first_year_group": "First data year",
    "Life satisfaction": "Life satisfaction", "Feel worthwhile": "Feel worthwhile", "Happiness": "Happiness",
    "Sleep disorder": "Sleep disorder", "Cardiovascular disease": "Cardiovascular disease",
    "Hypertension": "Hypertension", "Diabetes": "Diabetes", "Heart condition": "Heart condition",
    "any_condition_cat": "Any condition",
}

OUTCOMES = {
    "watch_pct_days_worn": "Watch: % of days worn",
    "watch_wear_hours": "Watch: wear hours/day (steps)",
    "hr_wear_hours": "Watch: hours/day with heart rate",
    "phone_pct_days_worn": "Phone: % of days carried",
    "phone_wear_hours": "Phone: carry hours/day (steps)",
}
WATCH_OUTCOMES = ["watch_pct_days_worn", "watch_wear_hours", "hr_wear_hours"]
PHONE_OUTCOMES = ["phone_pct_days_worn", "phone_wear_hours"]


def yes_no(s: pd.Series) -> pd.Series:
    """Nullable boolean -> 'Yes' / 'No' / 'Not reported'."""
    return s.map(lambda b: NR if pd.isna(b) else ("Yes" if b else "No"))


def add_analysis_columns(p: pd.DataFrame) -> pd.DataFrame:
    """Categorical versions of device, era and condition columns used as groups."""
    p = p.copy()
    p["answered_demographics"] = p["answered_demographics"].map(
        lambda b: b if isinstance(b, str) else ("Answered" if b else "Skipped"))
    # Gen 0-1 and Series 2-3 are small: merge into one "2015-17" group.
    p["watch_gen_group"] = p["watch_gen"].replace({
        "Gen 0-1 (2015-16)": "Gen 0-3 (2015-17)", "Series 2-3 (2016-17)": "Gen 0-3 (2015-17)"})
    p["first_year_group"] = pd.cut(p["first_year"], [0, 2015.5, 2016.5, 2017.5, 9999],
                                   labels=["2014-15", "2016", "2017", "2018+"]).astype(str).replace("nan", NR)
    for c in ["Sleep disorder", "Cardiovascular disease", "Hypertension", "Diabetes", "Heart condition"]:
        p[c] = yes_no(p[c])  # boolean sleep disorder stays in label_sleep_disorder
    p["any_condition_cat"] = yes_no(p["any_condition"].astype("boolean"))
    return p
