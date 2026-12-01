"""Does wearable data add anything over demographics? Linear models on the official split.

The OpenMHC paper's "Linear" baseline combines age, sex and BMI covariates with 38
wearable summary features, but the paper never fits the covariates alone. This
script fits three linear models per task, trains on the train split, and scores
them on the test split:

  Demographics only     age, sex, BMI (minus any that define the target)
  Wearable only         the 38 Linear features
  Demographics + wear   both (= the paper's Linear)

Cohort: participants whose label passes OpenMHC's validity check (the paper's
inclusion rule) and who have >= 1 retained day. Metrics: AUPRC and AUROC (binary),
Pearson r and MAE (continuous). 95% CIs come from a participant-level bootstrap
of the test set (B = 1,000), and the differences use the same paired resamples.

    python -m src.baselines.demo_vs_wear
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.q0.cohort import to_bool
from src.q0.config import REPO_ROOT, get_config

from .linear_features import FEATURES, build

TASKS = {
    "Sleep disorder": dict(label="sleep_diagnosis1", valid="valid_sleep_diagnosis1", kind="binary", drop=[]),
    "Systolic BP": dict(label="SystolicBloodPressure", valid="valid_SystolicBloodPressure", kind="continuous", drop=[]),
    "Age": dict(label="age", valid="valid_age", kind="continuous", drop=["age"]),
}
COVARIATES = ["age", "sex", "bmi"]
PAPER_LINEAR = {"Sleep disorder": 0.267, "Systolic BP": 0.162, "Age": 0.284}  # Table 16, test split
B = 1000


def load() -> tuple[pd.DataFrame, dict]:
    cfg = get_config()
    lab = pd.read_parquet(cfg.labels_dir / "labels_wide.parquet").set_index("user_id")
    val = pd.read_parquet(cfg.labels_dir / "label_validity.parquet").set_index("user_id")
    split = json.loads(cfg.split_file.read_text())
    feats = build()
    d = feats.join(pd.DataFrame({
        "age": pd.to_numeric(lab["age"], errors="coerce"),
        "sex": lab["BiologicalSex"],
        "bmi": pd.to_numeric(lab["BMI_values"], errors="coerce"),
    }), how="left")
    d["split"] = pd.Series({u: s for s, us in split.items() for u in us})
    return d, {"lab": lab, "val": val, "cfg": cfg}


class Clip(BaseEstimator, TransformerMixin):
    """Clip each column to its training 0.5-99.5 percentile range.

    Unregularized OLS otherwise extrapolates wildly on rare extreme feature values
    (e.g. a test participant with an unusual workout channel).
    """

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_, self.hi_ = np.nanpercentile(X, 0.5, 0), np.nanpercentile(X, 99.5, 0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)


def model(kind: str, num: list[str], cat: list[str]):
    pre = ColumnTransformer([
        ("num", make_pipeline(Clip(), SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num),
        ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                              OneHotEncoder(handle_unknown="ignore")), cat),
    ])
    head = LogisticRegression(max_iter=5000) if kind == "binary" else Ridge(alpha=1.0)  # tiny penalty: plain OLS is unstable on near-collinear features
    return make_pipeline(pre, head)


def score(kind, y, p) -> dict:
    if kind == "binary":
        return {"auprc": average_precision_score(y, p), "auroc": roc_auc_score(y, p)}
    return {"pearson_r": pearsonr(y, p)[0], "mae": mean_absolute_error(y, p)}


def run() -> pd.DataFrame:
    d, ctx = load()
    lab, val, cfg = ctx["lab"], ctx["val"], ctx["cfg"]
    rng = np.random.default_rng(0)
    rows, diffs = [], []
    for task, t in TASKS.items():
        y_raw = lab[t["label"]]
        y = y_raw.map(to_bool).astype("boolean").astype("Float64").astype(float) if t["kind"] == "binary" else pd.to_numeric(y_raw, errors="coerce")
        ok = val[t["valid"]].astype("boolean").fillna(False).astype(bool)
        dt = d.assign(y=y).loc[lambda x: x.y.notna() & ok.reindex(x.index, fill_value=False) & (x.n_retained_days > 0)]
        tr, te = dt[dt.split == "train"], dt[dt.split == "test"]
        cov = [c for c in COVARIATES if c not in t["drop"]]
        sets = {
            "Demographics only": cov,
            "Wearable only": FEATURES,
            "Demographics + wear (paper Linear)": cov + FEATURES,
        }
        preds = {}
        for name, cols in sets.items():
            num = [c for c in cols if c != "sex"]
            cat = [c for c in cols if c == "sex"]
            m = model(t["kind"], num, cat).fit(tr[cols], tr.y)
            preds[name] = m.predict_proba(te[cols])[:, 1] if t["kind"] == "binary" else m.predict(te[cols])
        # Paired bootstrap over test participants
        yt = te.y.to_numpy()
        idx = [rng.integers(0, len(yt), len(yt)) for _ in range(B)]
        boot = {name: pd.DataFrame([score(t["kind"], yt[i], p[i]) for i in idx]) for name, p in preds.items()}
        for name, p in preds.items():
            s = score(t["kind"], yt, p)
            row = {"task": task, "features": name, "n_train": len(tr), "n_test": len(te),
                   "prevalence_test": yt.mean() if t["kind"] == "binary" else np.nan,
                   "covariates": ", ".join(cov) if name != "Wearable only" else ""}
            for k, v in s.items():
                row[k] = v
                row[f"{k}_lo"], row[f"{k}_hi"] = np.percentile(boot[name][k], [2.5, 97.5])
            rows.append(row)
        primary = "auprc" if t["kind"] == "binary" else "pearson_r"
        base = boot["Demographics only"][primary]
        for name in ["Wearable only", "Demographics + wear (paper Linear)"]:
            delta = boot[name][primary] - base
            diffs.append({"task": task, "comparison": f"{name} minus demographics only", "metric": primary,
                          "difference": score(t["kind"], yt, preds[name])[primary] - score(t["kind"], yt, preds["Demographics only"])[primary],
                          "ci_lo": np.percentile(delta, 2.5), "ci_hi": np.percentile(delta, 97.5),
                          "share_boot_le_0": float((delta <= 0).mean())})
    res, dif = pd.DataFrame(rows), pd.DataFrame(diffs)
    outdir = REPO_ROOT / "results" / "baselines" / cfg.version
    outdir.mkdir(parents=True, exist_ok=True)
    res.to_csv(outdir / "demo_vs_wear_linear.csv", index=False)
    dif.to_csv(outdir / "demo_vs_wear_linear_differences.csv", index=False)
    return res, dif


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    res, dif = run()
    cols = ["task", "features", "n_train", "n_test", "auprc", "auprc_lo", "auprc_hi", "auroc", "pearson_r", "pearson_r_lo", "pearson_r_hi", "mae"]
    print(res[[c for c in cols if c in res]].round(3).to_string(index=False))
    print(dif.round(3).to_string(index=False))
    print("Paper Linear (test split):", PAPER_LINEAR)
