"""Build the person-day table from the per-participant HDF5 files.

Each HDF5 file holds one dataset per calendar day (19 channels x 1,440 minutes).
A day only exists in the file if some sensor recorded something that day.
Step, distance, heart-rate and energy minutes with no data are stored as 0;
sleep minutes with no data are NaN.

Output: one row per participant-day with hour-level wear summaries. Hour-of-day
patterns are kept as 24-bit masks (bit h set = data in hour h), which keeps the
table small enough for the full release.

Run once per dataset version:

    python -m src.q0.extract            # uses MHC_VERSION / MHC_DATA_DIR
    python -m src.q0.extract --force    # rebuild the cache
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from .config import CHANNELS, PHONE_CH, SLEEP_CH, WATCH_CH, WORKOUT_CH, get_config

_BITS = (1 << np.arange(24, dtype=np.int64))


def _hour_mask(hour_flags: np.ndarray) -> int:
    """24 booleans -> int with bit h set when hour h has data."""
    return int((hour_flags.astype(np.int64) * _BITS).sum())


def _hours(x: np.ndarray) -> np.ndarray:
    """(1440,) minute vector -> (24, 60)."""
    return x.reshape(24, 60)


def summarize_day(x: np.ndarray, attrs) -> dict:
    """Summaries for one (19, 1440) day array."""
    pos = np.nan_to_num(x, nan=0.0) > 0  # minute has a positive value

    phone_steps_h = _hours(pos[0]).any(1)
    watch_steps_h = _hours(pos[3]).any(1)
    hr_h = _hours(pos[5]).any(1)
    watch_any_h = _hours(pos[WATCH_CH].any(0)).any(1)
    phone_any_h = _hours(pos[PHONE_CH].any(0)).any(1)
    sleep_obs = ~np.isnan(x[SLEEP_CH]).all(0)  # sleep is NaN when not recorded

    row = {
        "phone_steps": float(np.nansum(x[0])),
        "watch_steps": float(np.nansum(x[3])),
        "phone_step_hours": int(phone_steps_h.sum()),
        "watch_step_hours": int(watch_steps_h.sum()),
        "hr_hours": int(hr_h.sum()),
        "hr_minutes": int(pos[5].sum()),
        "watch_any_hours": int(watch_any_h.sum()),
        "phone_any": bool(phone_any_h.any()),
        "watch_any": bool(watch_any_h.any()),
        "sleep_recorded": bool(sleep_obs.any()),
        "asleep_minutes": int(np.nan_to_num(x[7]).sum()),
        "workout_any": bool(pos[WORKOUT_CH].any()),
        "phone_step_hmask": _hour_mask(phone_steps_h),
        "watch_step_hmask": _hour_mask(watch_steps_h),
        "hr_hmask": _hour_mask(hr_h),
        "sleep_hmask": _hour_mask(_hours(sleep_obs).any(1)),
    }
    # Dataset-provided non-wear estimate (undocumented; counts any sensor).
    nw = attrs.get("total_nonwear_minutes")
    row["nonwear_minutes"] = float(nw) if nw is not None else np.nan
    return row


def summarize_file(path: Path) -> pd.DataFrame:
    rows = []
    with h5py.File(path, "r") as f:
        names = [str(c) for c in f.attrs["channel_names"]]
        if names != CHANNELS:
            raise ValueError(f"Unexpected channel order in {path.name}")
        user_id = str(f.attrs["user_id"])
        for day in f:
            ds = f[day]
            row = summarize_day(ds[()], ds.attrs)
            row["date"] = day
            rows.append(row)
    df = pd.DataFrame(rows)
    df.insert(0, "user_id", user_id)
    return df


def build_person_days(force: bool = False, workers: int | None = None) -> pd.DataFrame:
    cfg = get_config()
    out = cfg.person_days_file
    if out.exists() and not force:
        return pd.read_parquet(out)

    files = sorted(cfg.hdf5_dir.glob("*.h5"))
    if not files:
        raise FileNotFoundError(f"No HDF5 files in {cfg.hdf5_dir}; extract the hdf5 archive first.")
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    print(f"[extract] {len(files)} participants, {workers} workers -> {out}")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(summarize_file, files, chunksize=8))
    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["user_id", "date"]).reset_index(drop=True)
    df.to_parquet(out, index=False)
    print(f"[extract] wrote {len(df):,} person-days for {df.user_id.nunique()} participants")
    return df


def load_person_days() -> pd.DataFrame:
    """Load the cached person-day table, building it if needed."""
    return build_person_days(force=False)


def hour_profile(masks: pd.Series) -> np.ndarray:
    """Share of rows with data in each hour of day (length-24 array)."""
    m = masks.to_numpy(dtype=np.int64)[:, None]
    return ((m >> np.arange(24)) & 1).mean(0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="rebuild even if cached")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    build_person_days(force=a.force, workers=a.workers)
