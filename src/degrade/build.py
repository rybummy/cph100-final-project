"""Phases 3-4: build degradation specs, load degraded days, materialize hourly datasets.

    MHC_VERSION=full python -m src.degrade.build spec [--workers 6] [--force]
    MHC_VERSION=full python -m src.degrade.build materialize --condition T4_phone
    MHC_VERSION=full python -m src.degrade.build evict --condition T4_phone
    MHC_VERSION=full python -m src.degrade.build status

Outputs (all under ~/.cache/openmhc/derived/full/degraded/, never in the repo):
  spec.parquet          PERMANENT. One row per (condition, user_id, date): the spec row
                        (drop_hours, sleep_removed, watch_removed, hr_keep) plus wear
                        metrics of the degraded day. Small; the source of truth.
  hourly/<condition>/   TEMPORARY. HF dataset with the schema of processed/daily_hourly_hf
                        plus `nonwear_minutes` (recomputed on the degraded day). At most
                        MAX_MATERIALIZED at a time; rebuilt from spec.parquet on demand.

Python API for minute-level consumers (e.g. src/baselines/linear_features.py, LSM-2):
  load_day(user_id, date, condition) -> (19, 1440) float32
  iter_person(user_id, condition)    -> yields (date, day)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache

import h5py
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.q0.config import get_config

from . import ops
from .cohort import degraded_dir
from .params import PARAMS_FILE

MAX_MATERIALIZED = 2
MIN_FREE_GB = 5
SPEC_COLS = ["drop_hours", "sleep_removed", "watch_removed", "hr_keep"]
METRIC_COLS = ["hr_hours", "hr_minutes", "hr_hmask", "watch_step_hours", "watch_any_hours",
               "phone_step_hours", "sleep_minutes", "nonwear_minutes"]


# ---------------------------------------------------------------- shared helpers

@lru_cache(maxsize=1)
def params() -> dict:
    return json.loads(PARAMS_FILE.read_text())


@lru_cache(maxsize=1)
def mask_library() -> dict:
    lib = pd.read_parquet(get_config().cache_dir / "wear_mask_library.parquet")
    out = {}
    for cond, tier in (("T3_16h", "~16 h"), ("T3_12h", "~12 h"), ("T3_8h", "~8 h")):
        t = lib[lib.tier == tier]
        out[cond] = (t["mask"].to_numpy(np.int64), (t["days"] / t["days"].sum()).to_numpy())
    return out


def h5_path(user_id: str):
    return get_config().hdf5_dir / f"{user_id}.h5"


def free_gb() -> float:
    return shutil.disk_usage(get_config().cache_dir).free / 1e9


def degrade_day(x, user_id, date, condition, row=None):
    """Spec row (drawn if not given) and degraded day for one condition."""
    p = params()
    if row is None:
        row = ops.draw(condition, ops.rng_for(p["seed"], condition, user_id, date, 0), p, mask_library())
    thin = ops.rng_for(p["seed"], condition, user_id, date, 1)
    return row, ops.apply(x, row, thin)


# ---------------------------------------------------------------- spec pass

def _spec_shard(shard: int, tmp: str) -> str:
    out = os.path.join(tmp, f"spec-{shard:03d}.parquet")
    if os.path.exists(out):
        return out
    days = pd.read_parquet(degraded_dir() / "retained_days.parquet")
    ref = pd.read_parquet(degraded_dir() / "reference_cohort.parquet")
    users = ref.index[ref.shard == shard]
    cols = {k: [] for k in ["condition", "user_id", "date"] + SPEC_COLS + METRIC_COLS}
    for uid in users:
        with h5py.File(h5_path(uid), "r") as f:
            for date in days.loc[days.user_id == uid, "date"]:
                x = f[date][()]
                for cond in ops.CONDITIONS:
                    row, y = degrade_day(x, uid, date, cond)
                    m = ops.day_metrics(y)
                    cols["condition"].append(cond)
                    cols["user_id"].append(uid)
                    cols["date"].append(date)
                    for k in SPEC_COLS:
                        cols[k].append(row[k])
                    for k in METRIC_COLS:
                        cols[k].append(m[k])
    t = pd.DataFrame(cols)
    for k, dt in [("drop_hours", "int32"), ("hr_keep", "float32"), ("hr_hmask", "int32"), ("hr_minutes", "int16"),
                  ("sleep_minutes", "int16"), ("nonwear_minutes", "int16")]:
        t[k] = t[k].astype(dt)
    for k in ["hr_hours", "watch_step_hours", "watch_any_hours", "phone_step_hours"]:
        t[k] = t[k].astype("int8")
    t.to_parquet(out + ".tmp", index=False)
    os.replace(out + ".tmp", out)
    return out


def build_spec(workers: int, force: bool = False) -> None:
    d = degraded_dir()
    final = d / "spec.parquet"
    if final.exists() and not force:
        print(f"{final} exists (use --force to rebuild)")
        return
    tmp = d / "_tmp_spec"
    if force and tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(exist_ok=True)
    shards = sorted(pd.read_parquet(d / "reference_cohort.parquet").shard.unique())
    print(f"spec: {len(shards)} shards x {len(ops.CONDITIONS)} conditions, {workers} workers, "
          f"free disk {free_gb():.1f} GB")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_spec_shard, int(s), str(tmp)): s for s in shards}
        for i, fut in enumerate(as_completed(futs), 1):
            fut.result()
            print(f"  shard {futs[fut]:>3} done ({i}/{len(shards)}, {time.time() - t0:.0f}s)", flush=True)
    parts = sorted(tmp.glob("spec-*.parquet"))
    t = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    t["condition"] = pd.Categorical(t["condition"], categories=ops.CONDITIONS)
    t["user_id"] = t["user_id"].astype("category")
    t.sort_values(["condition", "user_id", "date"]).to_parquet(final, index=False, row_group_size=500_000)
    shutil.rmtree(tmp)
    (d / "params.json").write_text(PARAMS_FILE.read_text())
    print(f"wrote {final} ({final.stat().st_size / 1e6:.0f} MB, {len(t):,} rows) in {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- loading API

@lru_cache(maxsize=4)
def _spec_for(condition: str) -> pd.DataFrame:
    t = pq.read_table(degraded_dir() / "spec.parquet", filters=[("condition", "=", condition)],
                      columns=["user_id", "date"] + SPEC_COLS + ["nonwear_minutes"]).to_pandas()
    t["user_id"] = t["user_id"].astype(str)
    return t.set_index(["user_id", "date"]).sort_index()


def _row(spec: pd.DataFrame, user_id: str, date: str) -> dict:
    r = spec.loc[(user_id, date)]
    return {"drop_hours": int(r.drop_hours), "sleep_removed": bool(r.sleep_removed),
            "watch_removed": bool(r.watch_removed), "hr_keep": float(r.hr_keep)}


def load_day(user_id: str, date: str, condition: str) -> np.ndarray:
    """Degraded (19, 1440) day, identical to what the spec pass measured."""
    spec = _spec_for(condition)
    with h5py.File(h5_path(user_id), "r") as f:
        x = f[date][()]
    return degrade_day(x, user_id, date, condition, _row(spec, user_id, date))[1]


def iter_person(user_id: str, condition: str):
    """Yield (date, degraded day) for every retained day of one reference participant."""
    spec = _spec_for(condition)
    dates = spec.loc[user_id].index
    with h5py.File(h5_path(user_id), "r") as f:
        for date in dates:
            yield date, degrade_day(f[date][()], user_id, date, condition, _row(spec, user_id, date))[1]


# ---------------------------------------------------------------- hourly materialization

def _hourly_gen(shards, condition):
    ref = pd.read_parquet(degraded_dir() / "reference_cohort.parquet")
    for s in shards:
        for uid in ref.index[ref.shard == s]:
            for date, y in iter_person(uid, condition):
                v, m = ops.to_hourly(y)
                yield {"values": v, "mask": m, "user_id": uid, "date": date, "n_valid_hours": 24,
                       "nonwear_minutes": int(_spec_for(condition).loc[(uid, date), "nonwear_minutes"])}


def hourly_dir(condition: str):
    return degraded_dir() / "hourly" / condition


def materialized() -> list[str]:
    root = degraded_dir() / "hourly"
    return sorted(p.name for p in root.iterdir() if (p / "dataset_info.json").exists()) if root.exists() else []


def materialize(condition: str, workers: int) -> None:
    from datasets import Array2D, Dataset, Features, Value

    if condition not in ops.CONDITIONS:
        raise SystemExit(f"unknown condition {condition!r}")
    out = hourly_dir(condition)
    if out.exists():
        print(f"{condition} already materialized at {out}")
        return
    have = materialized()
    if len(have) >= MAX_MATERIALIZED:
        raise SystemExit(f"{have} already materialized (max {MAX_MATERIALIZED}); evict one first")
    n_rows = len(_spec_for(condition))
    need_gb = 2 * n_rows * (2 * 19 * 24 * 4 + 64) / 1e9    # generator cache + saved copy
    if free_gb() - need_gb < MIN_FREE_GB:
        raise SystemExit(f"need ~{need_gb:.1f} GB, free {free_gb():.1f} GB (guard {MIN_FREE_GB} GB)")
    print(f"materialize {condition}: {n_rows:,} rows, est. peak {need_gb:.1f} GB, free {free_gb():.1f} GB")
    feats = Features({"values": Array2D((19, 24), "float32"), "mask": Array2D((19, 24), "float32"),
                      "user_id": Value("string"), "date": Value("string"), "n_valid_hours": Value("int32"),
                      "nonwear_minutes": Value("int32")})
    shards = sorted(pd.read_parquet(degraded_dir() / "reference_cohort.parquet").shard.unique().tolist())
    cache = degraded_dir() / "_tmp_hf_cache"
    t0 = time.time()
    try:
        ds = Dataset.from_generator(_hourly_gen, features=feats, cache_dir=str(cache), num_proc=workers,
                                    gen_kwargs={"shards": shards, "condition": condition})
        ds.save_to_disk(str(out))
    finally:
        shutil.rmtree(cache, ignore_errors=True)
    size = sum(p.stat().st_size for p in out.rglob("*")) / 1e9
    print(f"wrote {out}: {len(ds):,} rows, {size:.2f} GB in {time.time() - t0:.0f}s; free {free_gb():.1f} GB")


def evict(condition: str) -> None:
    out = hourly_dir(condition)
    if out.exists():
        shutil.rmtree(out)
        print(f"evicted {out} (spec.parquet kept); free {free_gb():.1f} GB")
    else:
        print(f"{condition} is not materialized")


def content_hash(condition: str) -> str:
    """md5 over values, mask, ids and non-wear of a materialized condition (order-sensitive)."""
    from datasets import load_from_disk
    ds = load_from_disk(str(hourly_dir(condition))).with_format("numpy")
    h = hashlib.md5()
    for b in ds.iter(batch_size=50_000):
        for k in ("values", "mask", "nonwear_minutes"):
            h.update(np.ascontiguousarray(b[k]).tobytes())
        h.update("".join(map(str, b["user_id"])).encode() + "".join(map(str, b["date"])).encode())
    return h.hexdigest()


def status() -> None:
    d = degraded_dir()
    spec = d / "spec.parquet"
    print(f"degraded dir: {d}")
    print(f"spec.parquet: {'%.0f MB' % (spec.stat().st_size / 1e6) if spec.exists() else 'missing'}")
    for c in materialized():
        size = sum(p.stat().st_size for p in hourly_dir(c).rglob('*')) / 1e9
        print(f"hourly/{c}: {size:.2f} GB")
    print(f"free disk: {free_gb():.1f} GB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["spec", "materialize", "evict", "status", "hash"])
    ap.add_argument("--condition")
    ap.add_argument("--workers", type=int, default=min(6, (os.cpu_count() or 4) - 2))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.cmd == "spec":
        build_spec(a.workers, a.force)
    elif a.cmd == "materialize":
        materialize(a.condition, a.workers)
    elif a.cmd == "evict":
        evict(a.condition)
    elif a.cmd == "hash":
        print(content_hash(a.condition))
    else:
        status()
