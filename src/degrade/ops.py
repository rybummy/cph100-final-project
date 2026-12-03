"""Pure degradation operations on one OpenMHC day (no I/O).

A day is a (19, 1440) float array in the HDF5 encoding, which was checked on the
full release:
  * a channel whose source recorded nothing that day is NaN for all 1,440 minutes;
  * otherwise it has no NaNs, and minutes without a reading are 0.

Degradation therefore writes the same "missing" codes a real lower-tier device
would produce:
  * hours removed inside a day      -> 0 (only where the value was not already NaN)
  * channels removed for the day    -> NaN for all minutes
Values are never created or changed in any other way (remove-only).

A condition is described by a small spec row (see `draw`):
  drop_hours     24-bit int, bit h set = hour h removed from watch-derived channels 3-18
  sleep_removed  sleep channels 7-8 removed for the day
  watch_removed  channels 3-18 removed for the day (phone only)
  hr_keep        probability of keeping each non-zero heart-rate minute (1.0 = no thinning)
`apply` turns (day, spec row) into the degraded day. The heart-rate thinning draws
come from a generator seeded by (seed, condition, user, date), so the spec row plus
those identifiers reproduce the day exactly.
"""

from __future__ import annotations

import warnings
import zlib
from datetime import date as _date

import numpy as np

HR = 5
WATCH_DERIVED = list(range(3, 19))    # watch steps/distance/HR/energy, sleep, workouts
SLEEP = [7, 8]
NONWEAR_CH = [0, 1, 3, 4, 5, 6]       # channels whose activity counts as wear (verified)
NONWEAR_MIN_RUN = 30                  # inactive runs longer than this are non-wear (verified)
FULL_DAY = (1 << 24) - 1
_BITS = 1 << np.arange(24, dtype=np.int64)

CONDITIONS = ["T1_ref", "T2_older", "T2a_charge", "T2b_nosleep", "T2c_sparsehr",
              "T3_16h", "T3_12h", "T3_8h", "T4_phone"]
COND_ID = {c: i for i, c in enumerate(CONDITIONS)}


# ---------------------------------------------------------------- randomness

def rng_for(seed: int, condition: str, user_id: str, date: str, stream: int) -> np.random.Generator:
    """Deterministic generator per (seed, condition, user, date, stream)."""
    key = [seed, COND_ID[condition], zlib.crc32(user_id.encode()), _date.fromisoformat(date).toordinal(), stream]
    return np.random.default_rng(key)


def bits_to_hours(mask: int) -> np.ndarray:
    return ((int(mask) & _BITS) != 0)


def hours_to_bits(flags: np.ndarray) -> int:
    return int((np.asarray(flags, dtype=np.int64) * _BITS).sum())


# ---------------------------------------------------------------- spec drawing

def draw(condition: str, rng: np.random.Generator, params: dict, mask_library=None) -> dict:
    """Draw the spec row for one day. `mask_library` = (masks int64[], probs float[]) per T3 tier."""
    row = dict(drop_hours=0, sleep_removed=False, watch_removed=False, hr_keep=1.0)
    if condition in ("T2_older", "T2a_charge"):
        p = np.asarray(params["charge_gap"]["p_drop_by_hour"])
        row["drop_hours"] = hours_to_bits(rng.random(24) < p)
    if condition in ("T2_older", "T2b_nosleep"):
        row["sleep_removed"] = True
    if condition in ("T2_older", "T2c_sparsehr"):
        row["hr_keep"] = float(params["sparse_hr"]["keep_rate"])
    if condition.startswith("T3_"):
        masks, probs = mask_library[condition]
        worn = int(masks[rng.choice(len(masks), p=probs)])
        row["drop_hours"] = FULL_DAY & ~worn
    if condition == "T4_phone":
        row["watch_removed"] = True
    return row


# ---------------------------------------------------------------- application

def apply(x: np.ndarray, row: dict, thin_rng: np.random.Generator | None = None) -> np.ndarray:
    """Return the degraded copy of day `x` (19, 1440). Input is not modified."""
    y = np.array(x, dtype=np.float32, copy=True)
    if row["watch_removed"]:
        y[WATCH_DERIVED] = np.nan
        return y
    drop = bits_to_hours(row["drop_hours"])
    if drop.any():
        minute_drop = np.repeat(drop, 60)
        block = y[WATCH_DERIVED][:, minute_drop]
        y[np.ix_(WATCH_DERIVED, np.where(minute_drop)[0])] = np.where(np.isnan(block), np.nan, 0.0)
    if row["sleep_removed"]:
        y[SLEEP] = np.nan
    if row["hr_keep"] < 1.0:
        hr = y[HR]
        on = np.where(~np.isnan(hr) & (hr != 0))[0]
        if on.size:
            gen = thin_rng if thin_rng is not None else np.random.default_rng(0)
            hr[on[gen.random(on.size) >= row["hr_keep"]]] = 0.0
    return y


# ---------------------------------------------------------------- derived attributes

def nonwear_vector(x: np.ndarray) -> np.ndarray:
    """OpenMHC non-wear: minutes inside runs of > 30 min with no non-zero value on
    channels 0,1,3,4,5,6. Reproduces the stored `nonwear_vector` exactly on 98.6% of
    sampled days (mean |error| 0.2 min); see results/degradation/params.json."""
    sub = x[NONWEAR_CH]
    inactive = ~((~np.isnan(sub)) & (sub != 0)).any(0)
    padded = np.concatenate([[False], inactive, [False]]).astype(np.int8)
    d = np.diff(padded)
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    out = np.zeros(x.shape[1], dtype=bool)
    for s, e in zip(starts, ends):
        if e - s > NONWEAR_MIN_RUN:
            out[s:e] = True
    return out


def to_hourly(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(19, 1440) day -> (values, mask), each (19, 24) float32, in the encoding of the
    released `processed/daily_hourly_hf` (mask 1 = missing, values 0 where missing).

    Rules (verified to reproduce the release exactly on random days):
      HR minutes equal to 0 -> NaN; channels 0,1,3,4,6 all-zero for the day -> NaN;
      sleep channel with 0 < (minutes > 0) < 180 -> its zeros become NaN (per channel);
      hourly: sum for 0-4, mean for HR (5) and energy (6), any > 0 for 7-18;
      an hour with no non-NaN minute is missing."""
    x = x.astype(np.float64, copy=True)
    hr = x[HR]
    hr[hr == 0] = np.nan
    for ch in (0, 1, 3, 4, 6):
        if np.nansum(np.abs(x[ch])) == 0:
            x[ch] = np.nan
    for ch in SLEEP:
        n = np.nansum(x[ch] > 0)
        if 0 < n < 180:
            c = x[ch]
            c[c == 0] = np.nan
    h = x.reshape(19, 24, 60)
    observed = ~np.isnan(h).all(2)
    vals = np.zeros((19, 24))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        vals[0:5] = np.nansum(h[0:5], 2)
        vals[5:7] = np.nanmean(h[5:7], 2)
        vals[7:] = (np.nan_to_num(h[7:]) > 0).any(2)
    vals[~observed] = 0.0
    return vals.astype(np.float32), (~observed).astype(np.float32)


def day_metrics(x: np.ndarray) -> dict:
    """Wear summaries of one day (raw or degraded) used for validation."""
    def nz(ch):
        v = x[ch]
        return (~np.isnan(v)) & (v != 0)
    hr_on = nz(HR)
    hr_hours = hr_on.reshape(24, 60).any(1)
    watch_any = np.stack([nz(c) for c in (3, 4, 5, 6)]).any(0).reshape(24, 60).any(1)
    return dict(
        hr_hours=int(hr_hours.sum()),
        hr_minutes=int(hr_on.sum()),
        hr_hmask=hours_to_bits(hr_hours),
        watch_step_hours=int(nz(3).reshape(24, 60).any(1).sum()),
        watch_any_hours=int(watch_any.sum()),
        phone_step_hours=int(nz(0).reshape(24, 60).any(1).sum()),
        sleep_minutes=int(nz(7).sum()),
        nonwear_minutes=int(nonwear_vector(x).sum()),
    )
