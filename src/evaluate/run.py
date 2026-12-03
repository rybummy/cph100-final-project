"""Q1-Q3: train on the reference tier, score on every degraded tier (same test people).

    MHC_VERSION=full python -m src.evaluate.run [--boot 1000]

Design (agreed 2026-12-01; see docs/EVAL_RESULTS.md):
  * Official OpenMHC split restricted to the reference cohort. Train = train split (T1 data),
    test = test split under each condition. The validation split is unused (no tuning:
    model settings are Manal's, from pipeline.build_model).
  * Tasks: age (main; Pearson r), sleep disorder (AUPRC), systolic BP (negative control; r).
  * Models: linear (ridge / logistic) and XGBoost on demographics + Manal's hourly wear
    features; "floor" = the same model on demographics only (age, sex, BMI minus the target).
  * Secondary: matched training (train and test on the same degraded tier) and
    full-split training (all official-train participants with real data).
  * Uncertainty: paired participant bootstrap of the test set (same resamples for every
    model and condition), B = 1,000.

Outputs: results/evaluation/ (aggregate, n >= 20), predictions in the local cache.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from pipeline import build_model, gradient_boosting_backend
from src.degrade import ops
from src.degrade.cohort import degraded_dir
from src.q0.cohort import to_bool
from src.q0.config import MIN_GROUP_N, REPO_ROOT, get_config

from .features import eval_dir

OUT = REPO_ROOT / "results" / "evaluation"
TASKS = {
    "age": dict(label="age", valid="valid_age", kind="continuous", covars=["sex", "bmi"], metric="r"),
    "sleep_disorder": dict(label="sleep_diagnosis1", valid="valid_sleep_diagnosis1", kind="binary",
                           covars=["age", "sex", "bmi"], metric="AUPRC"),
    "systolic_bp": dict(label="SystolicBloodPressure", valid="valid_SystolicBloodPressure", kind="continuous",
                        covars=["age", "sex", "bmi"], metric="r"),
}
MODELS = ["linear", "xgboost"]
HIGHER_BETTER = {"r": True, "AUPRC": True, "AUROC": True, "MAE": False}


# ---------------------------------------------------------------- data

def load():
    cfg = get_config()
    lab = pd.read_parquet(cfg.labels_dir / "labels_wide.parquet").set_index("user_id")
    val = pd.read_parquet(cfg.labels_dir / "label_validity.parquet").set_index("user_id")
    split = json.loads(cfg.split_file.read_text())
    people = pd.DataFrame(index=lab.index)
    people["split"] = pd.Series({u: s for s, us in split.items() for u in us})
    people["age"] = pd.to_numeric(lab["age"], errors="coerce")
    people["sex"] = lab["BiologicalSex"].map({"Male": 1.0, "Female": 0.0})
    people["bmi"] = pd.to_numeric(lab["BMI_values"], errors="coerce")
    for t, spec in TASKS.items():
        y = lab[spec["label"]]
        people[f"y_{t}"] = (y.map(to_bool).map({True: 1.0, False: 0.0}).astype(float) if spec["kind"] == "binary"
                            else pd.to_numeric(y, errors="coerce"))
        people[f"v_{t}"] = val[spec["valid"]].astype("boolean").fillna(False).astype(bool)
    ref = pd.read_parquet(degraded_dir() / "reference_cohort.parquet")
    people["reference"] = people.index.isin(ref.index)
    people["age_50"] = ref.age_at_start.map(lambda a: "50+" if a >= 50 else ("<50" if a == a else None))
    people["sex_label"] = ref["sex"]
    people["race"] = ref["race"]
    deg = pd.read_parquet(eval_dir() / "features_degraded.parquet")
    real = pd.read_parquet(eval_dir() / "features_real.parquet")
    return people, deg, real


def check_features(deg: pd.DataFrame, real: pd.DataFrame) -> float:
    """T1 features from the degradation pass must equal features from the released hourly data."""
    t1 = deg.loc["T1_ref"]
    r = real.reindex(t1.index)[t1.columns]
    a, b = t1.to_numpy(float), r.to_numpy(float)
    ok = np.isclose(a, b, rtol=1e-4, atol=1e-4, equal_nan=True)
    return float(ok.mean())


def design(people, feats, users, covars, with_wear):
    X = people.loc[users, covars].copy()
    if with_wear:
        X = X.join(feats.reindex(users))
    return X.to_numpy(float), list(X.columns)


# ---------------------------------------------------------------- fitting

def fit_predict(kind, name, gb, Xtr, ytr, Xte):
    m = build_model(kind, name, gb, ytr.mean() if kind == "binary" else None)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1] if kind == "binary" else m.predict(Xte)


def all_predictions(people, deg, real, gb) -> pd.DataFrame:
    rows = []
    for task, spec in TASKS.items():
        kind, cov = spec["kind"], spec["covars"]
        lab = people[people[f"v_{task}"] & people[f"y_{task}"].notna()]
        tr = lab.index[lab.reference & (lab.split == "train")]
        te = lab.index[lab.reference & (lab.split == "test")]
        full_tr = lab.index[(lab.split == "train") & lab.index.isin(real.index)]
        ytr, yte = people.loc[tr, f"y_{task}"].to_numpy(), people.loc[te, f"y_{task}"].to_numpy()
        yfull = people.loc[full_tr, f"y_{task}"].to_numpy()
        print(f"{task}: train {len(tr)}, test {len(te)}, full-split train {len(full_tr)}", flush=True)

        def emit(model, train, cond, pred):
            rows.append(pd.DataFrame({"task": task, "model": model, "train": train, "condition": cond,
                                      "user_id": te, "y": yte, "pred": pred}))

        for name in MODELS:
            label = "XGBoost" if name == "xgboost" else "Linear"
            Xtr, _ = design(people, None, tr, cov, False)
            Xte, _ = design(people, None, te, cov, False)
            emit(label, "T1", "floor", fit_predict(kind, name, gb, Xtr, ytr, Xte))
            # main: train on T1, test on every condition
            Xtr, _ = design(people, deg.loc["T1_ref"], tr, cov, True)
            m = build_model(kind, name, gb, ytr.mean() if kind == "binary" else None).fit(Xtr, ytr)
            for c in ops.CONDITIONS:
                Xte, _ = design(people, deg.loc[c], te, cov, True)
                emit(label, "T1", c, m.predict_proba(Xte)[:, 1] if kind == "binary" else m.predict(Xte))
            # secondary 1: matched training (train and test on the same tier)
            for c in ops.CONDITIONS[1:]:
                Xtr_c, _ = design(people, deg.loc[c], tr, cov, True)
                Xte, _ = design(people, deg.loc[c], te, cov, True)
                emit(label, "matched", c, fit_predict(kind, name, gb, Xtr_c, ytr, Xte))
            # secondary 2: train on the full official train split (real, mixed-quality data)
            Xf, _ = design(people, real, full_tr, cov, True)
            mf = build_model(kind, name, gb, yfull.mean() if kind == "binary" else None).fit(Xf, yfull)
            for c in ops.CONDITIONS:
                Xte, _ = design(people, deg.loc[c], te, cov, True)
                emit(label, "full_split", c, mf.predict_proba(Xte)[:, 1] if kind == "binary" else mf.predict(Xte))
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------- metrics

def metrics(kind, y, p) -> dict:
    if kind == "binary":
        if len(np.unique(y)) < 2:
            return {"AUPRC": np.nan, "AUROC": np.nan, "mean_pred": float(np.mean(p))}
        return {"AUPRC": average_precision_score(y, p), "AUROC": roc_auc_score(y, p), "mean_pred": float(np.mean(p))}
    r = np.corrcoef(y, p)[0, 1] if np.std(p) > 0 else np.nan
    return {"r": r, "MAE": float(np.mean(np.abs(p - y))), "bias": float(np.mean(p - y))}


def bootstrap(preds: pd.DataFrame, B: int, seed: int = 0, users=None) -> pd.DataFrame:
    """Point estimates and B paired resamples for every (task, model, train, condition)."""
    out = []
    rng = np.random.default_rng(seed)
    for task, d in preds.groupby("task", sort=False):
        kind = TASKS[task]["kind"]
        if users is not None:
            d = d[d.user_id.isin(users)]
        ids = d.user_id.unique()
        n = len(ids)
        if n == 0:
            continue
        pos = {u: i for i, u in enumerate(ids)}
        samples = [np.arange(n)] + [rng.integers(0, n, n) for _ in range(B)]
        for key, g in d.groupby(["model", "train", "condition"], sort=False):
            order = g.user_id.map(pos).to_numpy()
            y = np.empty(n)
            p = np.empty(n)
            y[order], p[order] = g.y.to_numpy(), g.pred.to_numpy()
            for b, s in enumerate(samples):
                out.append({"task": task, "model": key[0], "train": key[1], "condition": key[2], "b": b, "n": n,
                            **metrics(kind, y[s], p[s])})
    return pd.DataFrame(out)


def summarize(boot: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """metrics table, drops vs T1 (and share of wearable value), linear-vs-XGBoost comparison."""
    keys = ["task", "model", "train", "condition"]
    mcols = [c for c in ["r", "MAE", "bias", "AUPRC", "AUROC", "mean_pred"] if c in boot]
    long = boot.melt(id_vars=keys + ["b", "n"], value_vars=mcols, var_name="metric").dropna(subset=["value"])

    def ci(g):
        v = g[g.b > 0].value
        return pd.Series({"n": g.n.iloc[0], "value": g[g.b == 0].value.iloc[0],
                          "ci_low": v.quantile(0.025), "ci_high": v.quantile(0.975)})

    met = long.groupby(keys + ["metric"], sort=False).apply(ci, include_groups=False).reset_index()

    # drop vs T1 (same model): positive = worse
    w = long.pivot_table(index=["task", "model", "train", "metric", "b"], columns="condition", values="value")
    t1_main = long[(long.train == "T1") & (long.condition == "T1_ref")] \
        .set_index(["task", "model", "metric", "b"]).value
    floor = long[long.condition == "floor"].set_index(["task", "model", "metric", "b"]).value
    rows = []
    for (task, model, train, metric), g in w.groupby(level=[0, 1, 2, 3]):
        if metric in ("bias", "mean_pred"):
            continue
        sign = 1 if HIGHER_BETTER[metric] else -1
        g = g.droplevel([0, 1, 2, 3])
        base = t1_main.loc[(task, model, metric)].reindex(g.index)
        fl = floor.loc[(task, model, metric)].reindex(g.index)
        value_added = sign * (base - fl)
        for cond in g.columns:
            if cond == "floor" or (train == "T1" and cond == "T1_ref"):
                continue
            drop = sign * (base - g[cond])
            # The share is only meaningful when wearables clearly add value (bootstrap CI of T1 - floor > 0).
            va_low, va_high = value_added[1:].quantile(.025), value_added[1:].quantile(.975)
            share = drop / value_added.where(value_added.abs() > 1e-9)
            ok = va_low > 0
            rows.append({"task": task, "model": model, "train": train, "condition": cond, "metric": metric,
                         "drop": drop.loc[0], "drop_low": drop[1:].quantile(.025), "drop_high": drop[1:].quantile(.975),
                         "wearable_value_added": value_added.loc[0], "value_added_low": va_low,
                         "value_added_high": va_high,
                         "share_of_value_lost": share.loc[0] if ok else np.nan,
                         "share_low": share[1:].quantile(.025) if ok else np.nan,
                         "share_high": share[1:].quantile(.975) if ok else np.nan})
    gaps = pd.DataFrame(rows)

    # Q3: linear drop minus XGBoost drop (main training), paired
    q3 = []
    main = w.xs("T1", level="train")
    for (task, metric), g in main.groupby(level=[0, 2]):
        if metric in ("bias", "mean_pred"):
            continue
        sign = 1 if HIGHER_BETTER[metric] else -1
        lin = g.xs("Linear", level="model").droplevel([0, 1])
        xgb = g.xs("XGBoost", level="model").droplevel([0, 1])
        for cond in ops.CONDITIONS[1:]:
            d = sign * (lin["T1_ref"] - lin[cond]) - sign * (xgb["T1_ref"] - xgb[cond])
            q3.append({"task": task, "metric": metric, "condition": cond, "linear_drop_minus_xgb_drop": d.loc[0],
                       "ci_low": d[1:].quantile(.025), "ci_high": d[1:].quantile(.975)})
    return met, gaps, pd.DataFrame(q3)


def subgroups(preds, people, B) -> pd.DataFrame:
    """Drops vs T1 within subgroups of the test set (main training only), n >= 20."""
    main = preds[preds.train == "T1"]
    te = people.loc[main.user_id.unique()]
    sleep = te["y_sleep_disorder"].where(te["v_sleep_disorder"]).map({1.0: "Yes", 0.0: "No"})
    groups = {"sex": te.sex_label, "age_50": te.age_50, "race": te.race, "sleep_disorder": sleep}
    out = []
    for var, s in groups.items():
        for level, members in s.dropna().groupby(s.dropna()):
            users = members.index
            boot = bootstrap(main, B, seed=1, users=users)
            if boot.empty:
                continue
            for task, bt in boot.groupby("task"):
                kind = TASKS[task]["kind"]
                n = bt.n.iloc[0]
                if n < MIN_GROUP_N:
                    continue
                if kind == "binary":
                    yy = people.loc[people.index.isin(users), "y_sleep_disorder"]
                    if task == "sleep_disorder" and var == "sleep_disorder":
                        continue
                    if min(yy.sum(), (1 - yy).sum()) < 10:
                        continue
                metric = TASKS[task]["metric"]
                sign = 1 if HIGHER_BETTER[metric] else -1
                pv = bt.pivot_table(index=["model", "b"], columns="condition", values=metric)
                for model, g in pv.groupby(level=0):
                    g = g.droplevel(0)
                    for cond in ops.CONDITIONS[1:]:
                        drop = sign * (g["T1_ref"] - g[cond])
                        out.append({"task": task, "metric": metric, "variable": var, "level": level, "n": n,
                                    "model": model, "condition": cond, "T1_value": g["T1_ref"].loc[0],
                                    "drop": drop.loc[0], "drop_low": drop[1:].quantile(.025),
                                    "drop_high": drop[1:].quantile(.975)})
    return pd.DataFrame(out)


def main(B: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    gb, err = gradient_boosting_backend()
    if gb != "XGBoost":
        raise SystemExit(f"XGBoost failed to load ({err}); install the OpenMP runtime (see docs/PIPELINE_CHANGES.md)")
    people, deg, real = load()
    agree = check_features(deg, real)
    print(f"T1 features vs released-data features: {agree:.4%} of values identical")
    preds = all_predictions(people, deg, real, gb)
    preds.to_parquet(eval_dir() / "predictions.parquet")
    print(f"predictions done ({time.time() - t0:.0f}s); bootstrapping B={B}", flush=True)
    boot = bootstrap(preds, B)
    met, gaps, q3 = summarize(boot)
    met.round(4).to_csv(OUT / "metrics.csv", index=False)
    gaps.round(4).to_csv(OUT / "gaps.csv", index=False)
    q3.round(4).to_csv(OUT / "model_comparison.csv", index=False)
    sub = subgroups(preds, people, B)
    sub.round(4).to_csv(OUT / "subgroup_gaps.csv", index=False)
    (OUT / "run_info.json").write_text(json.dumps({
        "bootstrap_B": B, "t1_feature_agreement_with_release": round(agree, 6),
        "n_train": preds[preds.train == "T1"].groupby("task").size().to_dict(),
        "gradient_boosting": gb, "seconds": round(time.time() - t0)}, indent=2))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    main(ap.parse_args().boot)
