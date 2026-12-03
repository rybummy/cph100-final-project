"""LSM-2 add-on, evaluation: linear probe on frozen LSM-2 embeddings, same design as run.py.

    MHC_VERSION=full python -m src.evaluate.lsm2 evaluate

* Same participants, splits, tasks, labels and covariates as src/evaluate/run.py.
* Main model "LSM-2": demographics (same covariates as the Linear model) + PCA-50 of the
  person-level LSM-2 embedding (PCA fit on train-split T1 embeddings), fed to Manal's linear
  model (pipeline.build_model("linear"): median impute, scale, RidgeCV / balanced
  LogisticRegressionCV). Trained on T1, tested on every embedded condition
  (T1 / older watch / ~8 h / phone only).
* Secondary "LSM-2 probe": OpenMHC's own benchmark head (openmhc.LinearProbe: PCA-50 + OLS /
  logistic, embeddings only, no demographics), for comparability with the paper.
* The cached Linear and XGBoost predictions (run.py, train = T1) are bootstrapped together
  with the LSM-2 predictions, so every model shares the same paired resamples (B = 1,000).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from pipeline import build_model
from src.q0.config import REPO_ROOT

from .features import eval_dir
from .lsm2 import ALL_ORDER, lsm2_dir

CONDITIONS: list[str] = []  # set in main() from the embedded conditions
from .run import TASKS, bootstrap, load, summarize

OUT = REPO_ROOT / "results" / "evaluation"
B = 1000


def embeddings() -> dict[str, pd.DataFrame]:
    t = pd.read_parquet(lsm2_dir() / "embeddings.parquet")
    cols = [c for c in t.columns if c.startswith("e") and c[1:].isdigit()]
    return {c: g.set_index("user_id")[cols] for c, g in t.groupby("condition")}, t


def predictions(people, emb) -> pd.DataFrame:
    import openmhc
    rows = []
    for task, spec in TASKS.items():
        kind, cov = spec["kind"], spec["covars"]
        lab = people[people[f"v_{task}"] & people[f"y_{task}"].notna()]
        tr = lab.index[lab.reference & (lab.split == "train")]
        te = lab.index[lab.reference & (lab.split == "test")]
        ytr, yte = people.loc[tr, f"y_{task}"].to_numpy(), people.loc[te, f"y_{task}"].to_numpy()
        Etr = emb["T1_ref"].reindex(tr).to_numpy(float)
        ok = np.isfinite(Etr).all(1)
        pca = PCA(n_components=50, random_state=42).fit(Etr[ok])
        Ztr = np.full((len(tr), 50), np.nan)
        Ztr[ok] = pca.transform(Etr[ok])
        Xtr = np.column_stack([people.loc[tr, cov].to_numpy(float), Ztr])
        m = build_model(kind, "linear", None, ytr.mean() if kind == "binary" else None).fit(Xtr, ytr)
        probe = openmhc.LinearProbe("binary" if kind == "binary" else "regression", seed=42).fit(Etr, ytr)
        for c in CONDITIONS:
            Ete = emb[c].reindex(te).to_numpy(float)
            okte = np.isfinite(Ete).all(1)
            Zte = np.full((len(te), 50), np.nan)
            Zte[okte] = pca.transform(Ete[okte])
            Xte = np.column_stack([people.loc[te, cov].to_numpy(float), Zte])
            p = m.predict_proba(Xte)[:, 1] if kind == "binary" else m.predict(Xte)
            q = probe.predict(Ete)
            for model, pred in [("LSM-2", p), ("LSM-2 probe", q)]:
                rows.append(pd.DataFrame({"task": task, "model": model, "train": "T1", "condition": c,
                                          "user_id": te, "y": yte, "pred": pred}))
        print(f"{task}: train {len(tr)}, test {len(te)}; test people without a T1 embedding: "
              f"{int((~np.isfinite(emb['T1_ref'].reindex(te).to_numpy(float)).all(1)).sum())}", flush=True)
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    global CONDITIONS
    people, _, _ = load()
    emb, raw = embeddings()
    CONDITIONS = [c for c in ALL_ORDER if c in emb]
    lp = predictions(people, emb)
    base = pd.read_parquet(eval_dir() / "predictions.parquet")
    base = base[(base.train == "T1") & base.condition.isin(CONDITIONS + ["floor"])]
    # The LSM-2 head is the Linear model, so its demographics-only floor is the Linear floor.
    fl = base[(base.model == "Linear") & (base.condition == "floor")]
    floors = [fl.assign(model=m) for m in ["LSM-2", "LSM-2 probe"]]
    allp = pd.concat([base, lp, *floors], ignore_index=True)
    # every model/condition must be scored on the same people per task
    chk = allp.groupby(["task", "model", "condition"]).user_id.apply(frozenset).groupby("task").nunique()
    assert (chk == 1).all(), chk
    allp.to_parquet(lsm2_dir() / "predictions.parquet")
    boot = bootstrap(allp, B)
    from src.degrade import ops
    ops.CONDITIONS = list(CONDITIONS)  # summarize() iterates the computed conditions only (this process only)
    met, gaps, _ = summarize(boot)
    met.round(4).to_csv(OUT / "lsm2_metrics.csv", index=False)
    gaps[gaps.train == "T1"].round(4).to_csv(OUT / "lsm2_gaps.csv", index=False)
    info = {"checkpoint": "hf://MyHeartCounts/openmhc-lsm2-daily@aacb09cf634ad78977b8263e49cb70ebb677751f",
            "conditions": CONDITIONS, "bootstrap_B": B,
            "days_per_person_cap": 30,
            "people_embedded": int(raw.user_id.nunique()),
            "median_days_per_person": float(raw[raw.condition == "T1_ref"].n_days.median()),
            "min_days_per_person": int(raw[raw.condition == "T1_ref"].n_days.min())}
    (OUT / "lsm2_run_info.json").write_text(json.dumps(info, indent=2))
    from .figures import tier_lines
    tier_lines(pd.read_csv(OUT / "metrics.csv"), met)
    print(met[(met.metric.isin(["r", "MAE", "bias", "AUPRC"])) & (met.task != "systolic_bp")]
          .pivot_table(index=["task", "metric", "model"], columns="condition", values="value").round(3).to_string())
