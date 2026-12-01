"""One-call loaders used by the notebooks."""

from __future__ import annotations

import pandas as pd

from . import cohort, extract, groups, metrics


def load_analysis_table() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (participants, person_days).

    participants: one row per participant with covariates, labels, validity,
    devices and wear metrics. person_days: the cached HDF5 summary table.
    """
    pdays = extract.load_person_days()
    p = cohort.build_participants()
    m = metrics.person_metrics(pdays)
    p = cohort.add_age(p, m["first_date"]).join(m)
    # Participants with no data from a device are simply not eligible for it.
    for col in ("watch_eligible", "phone_eligible"):
        p[col] = p[col].astype("boolean").fillna(False).astype(bool)
    for col in ("watch_step_days", "phone_step_days"):
        p[col] = p[col].fillna(0).astype(int)
    return groups.add_analysis_columns(p), pdays
