"""LSM-2 add-on: frozen OpenMHC LSM-2 daily encoder on degraded data, then a linear probe.

Runs in the `openmhc-lsm2` conda env (the `openmhc` env plus torch, pytorch-lightning and
the public OpenMHC package; see docs/LSM2_RESULTS.md).

    MHC_VERSION=full python -m src.evaluate.lsm2 bench            # load + time ~100 days
    MHC_VERSION=full python -m src.evaluate.lsm2 embed            # per-person embeddings (resumable)
    MHC_VERSION=full python -m src.evaluate.lsm2 evaluate         # probe + paired bootstrap + figure

Input contract (mirrors OpenMHC src/downstream_evaluation/models/lsm2/model.py):
  raw (19, 1440) day -> NaN->0 (daily_hf stores zero-filled values) -> ZeroToNaNTransform
  -> z-score channels 0-6 with the global minute-level priors -> inherited patch mask
  (patch 10 min, 19 x 144 = 2736 tokens) -> dense encoder -> mean of the non-masked tokens
  (384-d per day) -> mean over the person's sampled days (384-d per person).

Person-level outputs stay in ~/.cache/openmhc/derived/full/evaluation/lsm2/.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import h5py
import numpy as np
import pandas as pd

from src.degrade import build, ops
from src.degrade.cohort import degraded_dir
from src.q0.config import get_config

CHECKPOINT = ("hf://MyHeartCounts/openmhc-lsm2-daily@aacb09cf634ad78977b8263e49cb70ebb677751f"
              "#loss=0.2706.ckpt")
CONDITIONS = ["T1_ref", "T3_8h", "T4_phone"]   # first run; more can be added with `embed --conditions`
ALL_ORDER = ["T1_ref", "T2_older", "T3_16h", "T3_12h", "T3_8h", "T4_phone"]
DAYS_PER_PERSON = 30
SEED = 2026
N_CONT = 7


def lsm2_dir():
    d = get_config().cache_dir / "evaluation" / "lsm2"
    d.mkdir(parents=True, exist_ok=True)
    return d


def device():
    import torch
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_model(dev):
    from openmhc.models.lsm2.modules import LSM2Module
    from utils.checkpoints import resolve_checkpoint_path
    import torch
    path = resolve_checkpoint_path(CHECKPOINT)
    # The checkpoint names Lightning's CLI instantiator (needs jsonargparse); build the
    # module from its saved hyperparameters directly instead, then load the weights strictly.
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    hp = {k: v for k, v in ck["hyper_parameters"].items() if not k.startswith("_")}
    module = LSM2Module(**hp)
    module.load_state_dict(ck["state_dict"], strict=True)
    model = module.model
    model = model.to(dev).eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def transforms():
    import torch
    from data.normalization import load_global_normalization_stats
    from data.transforms.nan_transforms import HybridNaNAwareNormalize, ZeroToNaNTransform
    stats = load_global_normalization_stats(get_config().data_dir / "processed" / "normalization_stats.json")
    mean, std = torch.zeros(19), torch.ones(19)
    for ch in range(N_CONT):
        mean[ch], std[ch] = float(stats.means[ch]), float(stats.stds[ch])
    return [ZeroToNaNTransform(),
            HybridNaNAwareNormalize(mean_prior=mean, std_prior=std, channels=list(range(N_CONT)),
                                    prior_count=1e12)]


def embed_days(model, tfs, days: np.ndarray, dev, batch: int = 32) -> np.ndarray:
    """(n, 19, 1440) raw days -> (n, 384) day embeddings (NaN row if every token is masked)."""
    import torch
    from openmhc.models.lsm2.utils import create_inherited_mask
    out = np.full((len(days), model.embed_dim if hasattr(model, "embed_dim") else 384), np.nan, np.float32)
    with torch.no_grad():
        for s in range(0, len(days), batch):
            xs = []
            for v in days[s:s + batch]:
                X = torch.as_tensor(np.nan_to_num(v, nan=0.0)).float()
                for t in tfs:
                    X = t(X)
                xs.append(X)
            Xb = torch.stack(xs)
            inh = create_inherited_mask(Xb, patch_size=model.patch_size)
            lat, m = model.forward_encoder_dense(Xb.to(dev), inh.to(dev))
            obs = (m == 0).float().unsqueeze(-1)
            pooled = (lat * obs).sum(1) / obs.sum(1).clamp(min=1)
            pooled = pooled.cpu().numpy()
            empty = (m == 0).sum(1).cpu().numpy() == 0
            pooled[empty] = np.nan
            out[s:s + len(xs)] = pooled
    return out


def sampled_days() -> pd.DataFrame:
    """Up to DAYS_PER_PERSON retained days per reference participant (fixed seed, same for every condition)."""
    days = pd.read_parquet(degraded_dir() / "retained_days.parquet")
    rng = np.random.default_rng(SEED)
    keep = days.groupby("user_id", group_keys=False).apply(
        lambda g: g.iloc[np.sort(rng.choice(len(g), min(len(g), DAYS_PER_PERSON), replace=False))])
    return keep.reset_index(drop=True)


def spec_rows(users) -> pd.DataFrame:
    import pyarrow.parquet as pq
    t = pq.read_table(degraded_dir() / "spec.parquet", filters=[("user_id", "in", list(users)),
                                                              ("condition", "in", CONDITIONS)],
                      columns=["condition", "user_id", "date"] + build.SPEC_COLS).to_pandas()
    for c in ["user_id", "condition"]:
        t[c] = t[c].astype(str)
    return t.set_index(["user_id", "condition", "date"]).sort_index()


def person_days(uid: str, dates, spec: pd.DataFrame) -> dict[str, np.ndarray]:
    """Degraded raw days for one person, per condition, using the stored spec rows."""
    out = {c: np.empty((len(dates), 19, 1440), np.float32) for c in CONDITIONS}
    with h5py.File(build.h5_path(uid), "r") as f:
        for i, d in enumerate(dates):
            x = f[d][()]
            for c in CONDITIONS:
                r = spec.loc[(uid, c, d)]
                row = {"drop_hours": int(r.drop_hours), "sleep_removed": bool(r.sleep_removed),
                       "watch_removed": bool(r.watch_removed), "hr_keep": float(r.hr_keep)}
                out[c][i] = build.degrade_day(x, uid, d, c, row)[1]
    return out


# ---------------------------------------------------------------- commands

def bench(n_people: int = 4) -> None:
    import torch
    dev = device()
    t0 = time.time()
    model = load_model(dev)
    tfs = transforms()
    print(f"loaded on {dev} in {time.time() - t0:.1f}s; params "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M; patches {model.num_patches}")
    sd = sampled_days()
    users = sd.user_id.drop_duplicates().iloc[:n_people]
    spec = spec_rows(users)
    allx = {c: [] for c in CONDITIONS}
    for u in users:
        dd = person_days(u, list(sd.date[sd.user_id == u]), spec)
        for c in CONDITIONS:
            allx[c].append(dd[c])
    allx = {c: np.concatenate(v) for c, v in allx.items()}
    n = len(allx["T1_ref"])
    embed_days(model, tfs, allx["T1_ref"][:8], dev)  # warm-up
    if dev.type == "mps":
        torch.mps.synchronize()
    res = {}
    for c in CONDITIONS:
        t1 = time.time()
        res[c] = embed_days(model, tfs, allx[c], dev)
        if dev.type == "mps":
            torch.mps.synchronize()
        dt = time.time() - t1
        print(f"{c}: {n} days in {dt:.1f}s ({n / dt:.1f} days/s); NaN rows {np.isnan(res[c]).any(1).sum()}")
    e = res["T1_ref"]
    print("T1 embedding: per-dim SD mean", float(np.nanstd(e, 0).mean()), "| mean |x|", float(np.nanmean(np.abs(e))))
    cos = lambda a, b: float((a * b).sum() / np.linalg.norm(a) / np.linalg.norm(b))
    print("cos(day0, day1)", cos(e[0], e[1]), "| cos(T1 day0, T4 day0)", cos(e[0], res["T4_phone"][0]))
    total = len(sd) * len(CONDITIONS)
    print(f"sampled days: {len(sd):,} across {sd.user_id.nunique():,} people; x{len(CONDITIONS)} conditions = {total:,}")


def _embed_shard(model, tfs, dev, uids, sd, out_path):
    spec = spec_rows(uids)
    rows = []
    for u in uids:
        dates = list(sd.date[sd.user_id == u])
        dd = person_days(u, dates, spec)
        for c in CONDITIONS:
            e = embed_days(model, tfs, dd[c], dev)
            ok = ~np.isnan(e).any(1)
            rows.append({"user_id": u, "condition": c, "n_days": int(ok.sum()),
                         **{f"e{k}": v for k, v in enumerate(e[ok].mean(0) if ok.any() else np.full(e.shape[1], np.nan))}})
    pd.DataFrame(rows).to_parquet(str(out_path) + ".tmp")
    os.replace(str(out_path) + ".tmp", out_path)


def embed(shard_size: int = 50, extra: list[str] | None = None) -> None:
    """Embed CONDITIONS (first run), or with `extra`, embed only those conditions on the same sampled
    days and merge them into embeddings.parquet."""
    global CONDITIONS
    final = lsm2_dir() / "embeddings.parquet"
    if extra:
        have = set(pd.read_parquet(final, columns=["condition"]).condition) if final.exists() else set()
        extra = [c for c in extra if c not in have]
        if not extra:
            print("all requested conditions already embedded")
            return
        CONDITIONS = extra
    elif final.exists():
        print(f"{final} exists")
        return
    dev = device()
    model, tfs = load_model(dev), transforms()
    sdf = lsm2_dir() / "sampled_days.parquet"
    if sdf.exists():
        sd = pd.read_parquet(sdf)  # the exact days the earlier conditions used
    else:
        sd = sampled_days()
        sd.to_parquet(sdf)
    users = sorted(sd.user_id.unique())
    tmp = lsm2_dir() / ("_shards" if not extra else "_shards_" + "-".join(extra))
    tmp.mkdir(exist_ok=True)
    shards = [users[i:i + shard_size] for i in range(0, len(users), shard_size)]
    t0 = time.time()
    for i, uids in enumerate(shards):
        p = tmp / f"emb-{i:03d}.parquet"
        if p.exists():
            continue
        _embed_shard(model, tfs, dev, uids, sd, p)
        el = time.time() - t0
        print(f"  shard {i + 1}/{len(shards)} done ({el / 60:.1f} min elapsed)", flush=True)
    t = pd.concat([pd.read_parquet(p) for p in sorted(tmp.glob("emb-*.parquet"))])
    if extra:
        old = pd.read_parquet(final)
        old.to_parquet(lsm2_dir() / "embeddings_before_merge.parquet")
        t = pd.concat([old, t], ignore_index=True)
    t.to_parquet(final)
    print(f"wrote {final}: {t.shape}; conditions {sorted(t.condition.unique())}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["bench", "embed", "evaluate"])
    ap.add_argument("--conditions", nargs="*", help="embed only these extra conditions, e.g. T2_older")
    a = ap.parse_args()
    if a.cmd == "bench":
        bench()
    elif a.cmd == "embed":
        embed(extra=a.conditions)
    else:
        from src.evaluate.lsm2_eval import main
        main()
