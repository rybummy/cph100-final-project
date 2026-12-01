"""Person-level wear metrics (Hurwitz et al. 2026 definitions, plus additions).

Paper definitions, applied per device:
  pct_days_worn  = days with any step data / days from first to last day with any
                   data from that device (inclusive) x 100
  wear_hours     = mean over days with step data of hours with non-zero steps
  eligible       = at least 30 days of step data

Additions: heart-rate wear hours (catches sedentary wear), overnight coverage,
and the dataset's own non-wear estimate as a sensitivity metric.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import COMPLIANT_HOURS, MIN_STEP_DAYS

NIGHT_HOURS = range(0, 6)  # 00:00-05:59, when charging gaps are expected
_NIGHT_BITS = sum(1 << h for h in NIGHT_HOURS)


def _device_metrics(pdays: pd.DataFrame, prefix: str, any_col: str, hours_col: str) -> pd.DataFrame:
    d = pdays[["user_id", "date", any_col, hours_col]]
    active = d[d[any_col]]
    first = active.groupby("user_id")["date"].min()
    last = active.groupby("user_id")["date"].max()
    span = (last - first).dt.days + 1

    stepped = d[d[hours_col] > 0]
    n_step_days = stepped.groupby("user_id").size()
    wear_hours = stepped.groupby("user_id")[hours_col].mean()
    compliant = stepped.assign(c=stepped[hours_col] >= COMPLIANT_HOURS).groupby("user_id")["c"].mean()

    out = pd.DataFrame({
        f"{prefix}_first": first,
        f"{prefix}_last": last,
        f"{prefix}_span_days": span,
        f"{prefix}_step_days": n_step_days,
    })
    out[f"{prefix}_step_days"] = out[f"{prefix}_step_days"].fillna(0).astype(int)
    out[f"{prefix}_pct_days_worn"] = 100 * out[f"{prefix}_step_days"] / out[f"{prefix}_span_days"]
    out[f"{prefix}_wear_hours"] = wear_hours
    out[f"{prefix}_pct_compliant_days"] = 100 * compliant
    out[f"{prefix}_eligible"] = out[f"{prefix}_step_days"] >= MIN_STEP_DAYS
    return out


def person_metrics(pdays: pd.DataFrame) -> pd.DataFrame:
    """One row per participant with watch, phone and sensitivity metrics."""
    watch = _device_metrics(pdays, "watch", "watch_any", "watch_step_hours")
    phone = _device_metrics(pdays, "phone", "phone_any", "phone_step_hours")
    m = watch.join(phone, how="outer")

    w = pdays[pdays.watch_any]
    night = (w["hr_hmask"].to_numpy(np.int64) & _NIGHT_BITS) != 0
    extra = pd.DataFrame({
        # Heart-rate wear: hours with any HR sample, on days the watch recorded anything
        "hr_wear_hours": w.groupby("user_id")["hr_hours"].mean(),
        # Share of watch days with any overnight HR (proxy for wearing it to bed)
        "pct_watch_days_overnight_hr": 100 * pd.Series(night, index=w.index).groupby(w["user_id"]).mean(),
        "pct_watch_days_sleep": 100 * w.groupby("user_id")["sleep_recorded"].mean(),
        # Dataset non-wear estimate (any sensor), as data-presence hours
        "data_presence_hours": (1440 - pdays["nonwear_minutes"]).groupby(pdays["user_id"]).mean() / 60,
        "first_date": pdays.groupby("user_id")["date"].min(),
        "last_date": pdays.groupby("user_id")["date"].max(),
        "n_days": pdays.groupby("user_id").size(),
    })
    m = m.join(extra, how="outer")
    m["span_days"] = (m["last_date"] - m["first_date"]).dt.days + 1
    return m


def watch_days(pdays: pd.DataFrame) -> pd.DataFrame:
    """Person-days with any watch step data (the unit for compliance filters)."""
    return pdays[pdays.watch_step_hours > 0].copy()
