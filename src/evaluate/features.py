"""Per-participant model features for every condition, using Manal's hourly feature set.

    MHC_VERSION=full python -m src.evaluate.features [--workers 6] [--force]

One pass over the reference cohort's HDF5 files: each retained day is degraded per
condition (src/degrade/build.py), converted to the released hourly encoding
(src/degrade/ops.to_hourly, verified identical to processed/daily_hourly_hf), and
summarized with pipeline.hourly_features. No hourly dataset has to be materialized.

Also builds the same features from the released hourly dataset for every participant
("real" data), used for the train-on-the-full-split sensitivity analysis.

Outputs (person-level, cache only): ~/.cache/openmhc/derived/full/evaluation/
  features_degraded.parquet   index (condition, user_id)
  features_real.parquet       index user_id
"""

from __future__ import annotations

import argparse
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import h5py
import numpy as np
import pandas as pd

from pipeline import hourly_features
from src.degrade import build, ops
from src.degrade.cohort import degraded_dir
from src.q0.config import get_config

CH = [f"ch{i}" for i in range(19)]


def eval_dir():
    d = get_config().cache_dir / "evaluation"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _hourly_nan(y: np.ndarray) -> np.ndarray:
    v, m = ops.to_hourly(y)
    return np.where(m > 0.5, np.nan, v).astype(np.float32)


def _shard(shard: int, tmp: str) -> str:
    out = os.path.join(tmp, f"feat-{shard:03d}.parquet")
    if os.path.exists(out):
        return out
    import pyarrow.parquet as pq
    ref = pd.read_parquet(degraded_dir() / "reference_cohort.parquet")
    users = list(ref.index[ref.shard == shard])
    spec = pq.read_table(degraded_dir() / "spec.parquet", filters=[("user_id", "in", users)],
                         columns=["condition", "user_id", "date"] + build.SPEC_COLS).to_pandas()
    spec["user_id"] = spec["user_id"].astype(str)
    spec["condition"] = spec["condition"].astype(str)
    spec = spec.set_index(["user_id", "condition", "date"]).sort_index()
    frames = []
    for uid in users:
        su = spec.loc[uid]
        specs = {c: su.loc[c] for c in ops.CONDITIONS}
        dates = specs["T1_ref"].index
        arrs = {c: np.empty((len(dates), 19, 24), np.float32) for c in ops.CONDITIONS}
        with h5py.File(build.h5_path(uid), "r") as f:
            for i, date in enumerate(dates):
                x = f[date][()]
                for c in ops.CONDITIONS:
                    r = specs[c].loc[date]
                    row = {"drop_hours": int(r.drop_hours), "sleep_removed": bool(r.sleep_removed),
                           "watch_removed": bool(r.watch_removed), "hr_keep": float(r.hr_keep)}
                    arrs[c][i] = _hourly_nan(build.degrade_day(x, uid, date, c, row)[1])
        for c in ops.CONDITIONS:
            feat = hourly_features(arrs[c], np.full(len(dates), uid), CH)
            feat.insert(0, "condition", c)
            frames.append(feat)
    t = pd.concat(frames)
    t.index.name = "user_id"
    t.to_parquet(out + ".tmp")
    os.replace(out + ".tmp", out)
    return out


def build_degraded(workers: int, force: bool) -> None:
    final = eval_dir() / "features_degraded.parquet"
    if final.exists() and not force:
        print(f"{final} exists")
        return
    tmp = eval_dir() / "_tmp_feat"
    if force and tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(exist_ok=True)
    shards = sorted(pd.read_parquet(degraded_dir() / "reference_cohort.parquet").shard.unique())
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_shard, int(s), str(tmp)): s for s in shards}
        for i, fut in enumerate(as_completed(futs), 1):
            fut.result()
            print(f"  shard {futs[fut]:>3} done ({i}/{len(shards)}, {time.time() - t0:.0f}s)", flush=True)
    t = pd.concat([pd.read_parquet(p) for p in sorted(tmp.glob("feat-*.parquet"))])
    t = t.reset_index().set_index(["condition", "user_id"]).sort_index()
    t.to_parquet(final)
    shutil.rmtree(tmp)
    print(f"wrote {final}: {t.shape} in {time.time() - t0:.0f}s")


def build_real(force: bool) -> None:
    """Features from the released hourly data for everyone in it (real, undegraded)."""
    from datasets import load_from_disk
    final = eval_dir() / "features_real.parquet"
    if final.exists() and not force:
        print(f"{final} exists")
        return
    ds = load_from_disk(str(get_config().data_dir / "processed" / "daily_hourly_hf")).with_format("numpy")
    uid = np.asarray(ds["user_id"][:]).astype(str)
    order = np.argsort(uid, kind="stable")
    bounds = np.flatnonzero(np.r_[True, uid[order][1:] != uid[order][:-1], True])
    frames = []
    step = 400_000  # rows per chunk, cut at participant boundaries to bound memory
    starts = [bounds[0]]
    for b in bounds[1:]:
        if b - starts[-1] >= step:
            starts.append(b)
    if starts[-1] != bounds[-1]:
        starts.append(bounds[-1])
    for a, b in zip(starts[:-1], starts[1:]):
        idx = np.sort(order[a:b])
        part = ds.select(idx)[:]
        V = np.where(part["mask"] > 0.5, np.nan, part["values"]).astype(np.float32)
        frames.append(hourly_features(V, uid[idx], CH))
        print(f"  real features: {b:,}/{len(uid):,} rows", flush=True)
    t = pd.concat(frames).sort_index()
    t.index.name = "user_id"
    t.to_parquet(final)
    print(f"wrote {final}: {t.shape}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=min(6, (os.cpu_count() or 4) - 2))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    build_degraded(a.workers, a.force)
    build_real(a.force)
