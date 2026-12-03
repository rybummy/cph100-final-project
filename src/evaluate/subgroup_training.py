"""Does training on a subgroup only help that subgroup? (age task)

    MHC_VERSION=full python -m src.evaluate.subgroup_training

For each subgroup g: the pooled model (trained on all train-split T1 data; predictions cached by
run.py) vs a model trained only on g's train-split T1 data. Both are scored on g's test members
under untouched, ~8 h and phone-only data. Paired participant bootstrap (B = 1,000) of the
difference in r. Output: results/evaluation/subgroup_training.csv (aggregate, n >= 20).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline import build_model, gradient_boosting_backend
from src.q0.config import MIN_GROUP_N

from .features import eval_dir
from .run import OUT, TASKS, design, load

CONDS = ["T1_ref", "T3_8h", "T4_phone"]
B = 1000


def groups(people: pd.DataFrame) -> dict[str, pd.Series]:
    sleep = people["y_sleep_disorder"].where(people["v_sleep_disorder"]).map({1.0: "Yes", 0.0: "No"})
    race = people.race.where(people.race.isin(["White", "Not reported"]) | people.race.isna(), "Other races")
    return {"sex": people.sex_label, "sleep_disorder": sleep, "age_50": people.age_50,
            "race_group": race.replace("Not reported", np.nan)}


def r(y, p):
    return np.corrcoef(y, p)[0, 1]


def main() -> None:
    gb, _ = gradient_boosting_backend()
    people, deg, _ = load()
    spec = TASKS["age"]
    preds = pd.read_parquet(eval_dir() / "predictions.parquet")
    preds = preds[(preds.task == "age") & (preds.train == "T1")]
    lab = people[people.v_age & people.y_age.notna() & people.reference]
    rng = np.random.default_rng(3)
    out = []
    for var, ser in groups(lab).items():
        for level in ser.dropna().unique():
            members = ser.index[ser == level]
            tr = members[lab.loc[members, "split"] == "train"]
            te = members[lab.loc[members, "split"] == "test"]
            if len(te) < MIN_GROUP_N or len(tr) < MIN_GROUP_N:
                continue
            ytr, yte = lab.loc[tr, "y_age"].to_numpy(), lab.loc[te, "y_age"].to_numpy()
            samples = [rng.integers(0, len(te), len(te)) for _ in range(B)]
            for name, label in [("linear", "Linear"), ("xgboost", "XGBoost")]:
                Xtr, _ = design(people, deg.loc["T1_ref"], tr, spec["covars"], True)
                m = build_model("continuous", name, gb, None).fit(Xtr, ytr)
                for c in CONDS:
                    Xte, _ = design(people, deg.loc[c], te, spec["covars"], True)
                    p_own = m.predict(Xte)
                    pp = preds[(preds.model == label) & (preds.condition == c)].set_index("user_id").pred
                    p_pool = pp.reindex(te).to_numpy()
                    d = np.array([r(yte[s], p_own[s]) - r(yte[s], p_pool[s]) for s in samples])
                    out.append({"variable": var, "level": level, "n_train": len(tr), "n_test": len(te),
                                "model": label, "condition": c, "r_pooled": r(yte, p_pool),
                                "r_group_only": r(yte, p_own), "diff": r(yte, p_own) - r(yte, p_pool),
                                "diff_low": np.nanquantile(d, .025), "diff_high": np.nanquantile(d, .975),
                                "MAE_pooled": np.mean(np.abs(p_pool - yte)),
                                "MAE_group_only": np.mean(np.abs(p_own - yte))})
    t = pd.DataFrame(out).round(4)
    t.to_csv(OUT / "subgroup_training.csv", index=False)
    print(t.to_string())


if __name__ == "__main__":
    main()
