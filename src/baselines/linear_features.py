"""OpenMHC "Linear" baseline features (Schuetz et al. 2026, Appendix D.3 and E.2.1).

Per participant: the mean and SD of each of the 19 channels over the hours of a
retained day, averaged across all retained days (38 features). A retained day
has <= 720 non-wear minutes and passes the low-variance filter.

Steps follow the paper:
  1. Wear filter: total_nonwear_minutes <= 720.
  2. Low-variance filter: drop a day if a monitored channel has non-zero values but
     within-day variance below its threshold (1.0 for phone/watch steps and distance
     and watch energy; 1e-4 for heart rate; flights excluded).
  3. Zero-to-NaN: heart rate 0 -> NaN; steps, distance and energy all-zero for the
     day -> NaN for that day; sleep zeros -> NaN when total sleep < 3 h.
  4. Hourly aggregation: count channels summed, heart rate averaged, sleep and
     workout channels OR'ed; an hour with no observed minutes is missing.
  5. Per day: mean and SD of each channel over its observed hours. Then average over days.

Run once per dataset version:

    python -m src.baselines.linear_features [--force]
"""

from __future__ import annotations

import argparse
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from src.q0.config import CHANNELS, get_config

SUM_CH = [0, 1, 2, 3, 4, 6]        # steps, distance, flights, watch steps, distance, energy
HR_CH = 5
BIN_CH = list(range(7, 19))        # sleep and workouts
ALLZERO_NAN_CH = [0, 1, 3, 4, 6]   # whole day -> NaN if all zero
LOWVAR = {0: 1.0, 1: 1.0, 3: 1.0, 4: 1.0, 6: 1.0, 5: 1e-4}
SHORT = ["phone_steps", "phone_dist", "phone_flights", "watch_steps", "watch_dist", "hr", "energy",
         "asleep", "inbed", "wo_walk", "wo_cycle", "wo_run", "wo_other", "wo_mixed", "wo_strength",
         "wo_elliptical", "wo_hiit", "wo_functional", "wo_yoga"]
FEATURES = [f"{s}_{k}" for s in SHORT for k in ("mean", "sd")]


def _low_variance(x: np.ndarray) -> bool:
    for ch, thr in LOWVAR.items():
        v = x[ch][~np.isnan(x[ch])]
        if v.size >= 2 and (v > 0).any() and v.var() < thr:
            return True
    return False


def day_features(x: np.ndarray) -> np.ndarray:
    """(19, 1440) retained day -> (38,) mean/SD per channel over hours."""
    x = x.astype(np.float64).copy()
    x[HR_CH][x[HR_CH] == 0] = np.nan
    for ch in ALLZERO_NAN_CH:
        if np.nansum(np.abs(x[ch])) == 0:
            x[ch] = np.nan
    if np.nansum(x[7] > 0) < 180:  # < 3 h asleep: zeros in sleep channels become NaN
        for ch in (7, 8):
            x[ch][x[ch] == 0] = np.nan
    h = x.reshape(19, 24, 60)
    observed = ~np.isnan(h).all(2)                      # (19, 24)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        hourly = np.empty((19, 24))
        hourly[SUM_CH] = np.nansum(h[SUM_CH], 2)
        hourly[HR_CH] = np.nanmean(h[HR_CH], 1)
        hourly[BIN_CH] = (np.nan_to_num(h[BIN_CH]) > 0).any(2).astype(float)
        hourly[~observed] = np.nan
        mean = np.nanmean(hourly, 1)
        sd = np.nanstd(hourly, 1)
    return np.stack([mean, sd], 1).ravel()             # ch0_mean, ch0_sd, ch1_mean, ...


def participant_features(path: Path) -> dict:
    with h5py.File(path, "r") as f:
        if [str(c) for c in f.attrs["channel_names"]] != CHANNELS:
            raise ValueError(f"Unexpected channel order in {path.name}")
        rows, n_days = [], 0
        for day in f:
            ds = f[day]
            n_days += 1
            if float(ds.attrs.get("total_nonwear_minutes", 1440)) > 720:
                continue
            x = ds[()]
            if _low_variance(x):
                continue
            rows.append(day_features(x))
        uid = str(f.attrs["user_id"])
    out = {"user_id": uid, "n_days": n_days, "n_retained_days": len(rows)}
    if rows:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out.update(dict(zip(FEATURES, np.nanmean(np.vstack(rows), 0))))
    return out


def build(force: bool = False, workers: int | None = None) -> pd.DataFrame:
    cfg = get_config()
    out = cfg.cache_dir / "linear_features.parquet"
    if out.exists() and not force:
        return pd.read_parquet(out)
    files = sorted(cfg.hdf5_dir.glob("*.h5"))
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    print(f"[linear_features] {len(files)} participants, {workers} workers -> {out}")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(participant_features, files, chunksize=8))
    df = pd.DataFrame(rows).set_index("user_id")
    df.to_parquet(out)
    print(f"[linear_features] {int((df.n_retained_days > 0).sum())} participants with >=1 retained day")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    build(force=a.force, workers=a.workers)
