"""
CPH100 final project — Manal's pipeline (v2)
"Evaluating Device-Driven Inequity in Wearable Health Prediction"
Runs LOCALLY. Writes ONLY aggregate results.

    python pipeline.py                      # OpenMHC-XS (default), results in ./results/   (as before)
    MHC_VERSION=full python pipeline.py     # full release, results in ./results/pipeline/full/

Changes made for the full release (2026-12-01) are logged in docs/PIPELINE_CHANGES.md.
`hourly_features` and `build_model` are importable (used by src/evaluate/).
"""
import os, re, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(42)
VERSION = os.environ.get("MHC_VERSION", "xs").lower()
DATA = Path(os.environ.get("MHC_DATA_DIR", f"~/.cache/openmhc/data-{VERSION}")).expanduser()
REPO = Path(__file__).resolve().parent
OUT = REPO / "results" if VERSION == "xs" else REPO / "results" / "pipeline" / VERSION
# suppress any group with fewer people than this (privacy). Project rule is n >= 20 (docs/DATA_ACCESS.md);
# XS keeps the original 5 so its published outputs stay reproducible.
MIN_CELL = 5 if VERSION == "xs" else 20
MIN_DAYS = 3  # a participant needs >= this many days to be modelled


def split_file(data_dir):
    """XS names the split file with an "_xs" suffix; the full release has no suffix."""
    for name in (f"sharable_users_seed42_2026_{VERSION}.json", "sharable_users_seed42_2026.json"):
        if (data_dir / "splits" / name).exists():
            return data_dir / "splits" / name
    raise FileNotFoundError(f"no split file in {data_dir / 'splits'}")


def hourly_features(V, uid, CH):
    """Per-participant features from hourly day arrays V (days, channels, 24) with NaN = missing.

    Per channel: mean over days of the daily mean, SD across days of the daily mean (_dayvar),
    mean of the daily max, and the mean of four 6-hour blocks. Adds n_days.
    """
    with np.errstate(all="ignore"):
        day_mean = np.nanmean(V, axis=2)
        day_max = np.nanmax(V, axis=2)
        blocks = np.stack([np.nanmean(V[:, :, b * 6:(b + 1) * 6], axis=2) for b in range(4)], axis=2)
    cols = {}
    for i, c in enumerate(CH):
        cols[f"{c}_mean"] = day_mean[:, i]
        cols[f"{c}_dayvar"] = day_mean[:, i]
        cols[f"{c}_max"] = day_max[:, i]
        for b in range(4):
            cols[f"{c}_blk{b}"] = blocks[:, i, b]
    F = pd.DataFrame(cols)
    F["user_id"] = uid
    out = F.groupby("user_id").agg({k: ("std" if k.endswith("_dayvar") else "mean") for k in cols})
    out["n_days"] = F.groupby("user_id").size()
    return out


def gradient_boosting_backend():
    """("XGBoost", None) if xgboost loads, else ("HistGradientBoosting", reason)."""
    try:
        from xgboost import XGBClassifier  # noqa: F401
        return "XGBoost", None
    except Exception as e:
        return "HistGradientBoosting", type(e).__name__


def build_model(kind, name, gb, pos_rate=None):
    """Model settings used throughout the project (unchanged from v2)."""
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegressionCV, RidgeCV
    imp = SimpleImputer(strategy="median", keep_empty_features=True)
    if name == "linear":
        m = (LogisticRegressionCV(Cs=10, cv=5, max_iter=5000, class_weight="balanced", scoring="roc_auc")
             if kind == "binary" else RidgeCV(alphas=np.logspace(-2, 4, 25)))
        return make_pipeline(imp, StandardScaler(), m)
    if gb == "XGBoost":
        from xgboost import XGBClassifier, XGBRegressor
        kw = dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                  min_child_weight=3, reg_lambda=1.0, random_state=42, n_jobs=-1)
        if kind == "binary":
            return XGBClassifier(eval_metric="logloss", scale_pos_weight=(1 - pos_rate) / max(pos_rate, 1e-6), **kw)
        return XGBRegressor(**kw)
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    kw = dict(max_depth=3, learning_rate=0.05, max_iter=300, random_state=42)
    return HistGradientBoostingClassifier(class_weight="balanced", **kw) if kind == "binary" \
        else HistGradientBoostingRegressor(**kw)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    _log = open(OUT / "summary.txt", "w")

    def say(*a):
        s = " ".join(str(x) for x in a)
        print(s)
        _log.write(s + "\n")
        _log.flush()

    def section(t):
        say("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)

    # ---------------------------------------------------------------- 1. LOAD
    section("1. LOADING DATA")
    from datasets import load_from_disk

    ds = load_from_disk(str(DATA / "processed" / "daily_hourly_hf")).with_format("numpy")
    uid = np.asarray(ds["user_id"][:]).astype(str)
    date = pd.to_datetime(pd.Series(np.asarray(ds["date"][:]).astype(str)), errors="coerce").values
    nvh = np.asarray(ds["n_valid_hours"][:]).astype(float)


    def to_arr(col):
        x = ds[col]
        if hasattr(x, "__getitem__") and not isinstance(x, (np.ndarray, list)):
            x = x[:]  # datasets >= 3 returns a lazy Column; [:] gives the whole array at once
        if isinstance(x, np.ndarray) and x.dtype != object:
            return x.astype(np.float32)
        return np.stack([np.asarray(r, dtype=np.float32) for r in x])


    V = to_arr("values")
    M = to_arr("mask")
    if V.shape[-1] != 24 and V.shape[1] == 24:
        V, M = V.transpose(0, 2, 1), M.transpose(0, 2, 1)
    N, NC, H = V.shape
    say(f"day-rows N={N}, channels C={NC}, hours={H}, participants={len(set(uid))}")
    say("NOTE: n_valid_hours values:", np.unique(nvh)[:5],
        "(constant 24 => OpenMHC pre-filtered days; wear is measured from channel availability)")

    L = pd.read_parquet(DATA / "labels" / "labels_wide.parquet")
    L["user_id"] = L["user_id"].astype(str)
    L = L.set_index("user_id")
    split = json.load(open(split_file(DATA)))
    split_of = {str(u): k for k, us in split.items() for u in us}

    # ---------------------------------------------------------------- 2. DEVICE TIERS
    section("2. DEVICE TIERS")
    dev = json.load(open(DATA / "labels" / "user_device_info.json"))
    DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


    def flat(x):
        if x is None:
            return ""
        if isinstance(x, (list, tuple, set)):
            return " | ".join(flat(i) for i in x)
        if isinstance(x, dict):
            return " ".join(flat(v) for v in x.values())
        s = str(x)
        return "" if s.strip().lower() in {"", "none", "nan", "null", "[]", "{}"} else s


    def watch_models(x):
        """Watch model names for one participant, dates stripped."""
        items = x if isinstance(x, (list, tuple)) else [x]
        out = []
        for it in items:
            s_ = DATE_RE.sub("", flat(it))
            out += [m.strip() for m in s_.split("|") if m.strip()]
        return out


    def series_num(name):
        m = re.search(r"Series\s?(\d+)", name, re.I)
        if m:
            return int(m.group(1))
        if re.search(r"Ultra", name, re.I):
            return 8
        if re.search(r"\bSE\b", name):
            return 6
        return np.nan


    rows, all_models = [], []
    for u, d in dev.items():
        ms = watch_models(d.get("watch") if isinstance(d, dict) else None)
        all_models += sorted(set(ms))
        gens = [g for g in (series_num(m) for m in ms) if not np.isnan(g)]
        rows.append({"user_id": str(u), "has_watch": bool(ms), "watch_gen": max(gens) if gens else np.nan})
    D = pd.DataFrame(rows).set_index("user_id")
    vc = pd.Series(all_models).value_counts()
    say("watch model names (participants listing each, n>=5):", vc[vc >= MIN_CELL].to_dict())

    Ds = D.reindex(pd.Index(sorted(set(uid))))
    Ds["has_watch"] = Ds["has_watch"].fillna(False).astype(bool)
    g = Ds.loc[Ds.has_watch, "watch_gen"]
    say(f"watch users (with sensor data) whose watch series is known: {int(g.notna().sum())} / {len(g)}")
    if g.notna().mean() >= 0.6 and g.dropna().nunique() > 1 and \
            min((g <= g.median()).sum(), (g > g.median()).sum()) >= 15:
        med = g.median()
        Ds["tier"] = np.where(~Ds.has_watch, "T0 phone-only",
                              np.where(Ds.watch_gen > med, "T2 newer watch", "T1 older watch"))
        say(f"tier rule: phone-only / watch series <= {med:.0f} / > {med:.0f}")
    else:
        Ds["tier"] = np.where(Ds.has_watch, "T1 Apple Watch", "T0 phone-only")
        say("tier rule: phone-only vs Apple Watch (model mostly unknown -> no generation split)")
    TIERS = sorted(Ds["tier"].unique())
    short = lambda t: t.split(" ", 1)[1] if " " in t else t
    say("participants per tier:", Ds["tier"].value_counts().to_dict())

    # Mask orientation: phone-only participants physically cannot have watch-only signals.
    tier_row = Ds.reindex(uid)["tier"].values
    is_ph = tier_row == "T0 phone-only"


    def watch_only_channels(obs):
        ph = obs[is_ph].mean(axis=(0, 2)) if is_ph.any() else np.zeros(NC)
        wa = obs[~is_ph].mean(axis=(0, 2))
        return [i for i in range(NC) if ph[i] < 0.05 and wa[i] > 0.5], ph, wa


    cand = {"1 = observed": M > 0.5, "1 = missing": M <= 0.5}
    best = max(cand, key=lambda k: len(watch_only_channels(cand[k])[0]))
    OBS = cand[best]
    WATCH_CH, ph_rate, wa_rate = watch_only_channels(OBS)
    if not WATCH_CH:
        WATCH_CH = [int(np.argmax(wa_rate - ph_rate))]
    V = np.where(OBS, V, np.nan)
    CH = [f"ch{i}" for i in range(NC)]
    say("mask convention used:", best)
    say("watch-derived channels (absent for phone-only, >50% for watch users):", [CH[i] for i in WATCH_CH])

    # ---------------------------------------------------------------- 3. Q0
    section("3. Q0 — DATA QUALITY BY DEVICE TIER AND DEMOGRAPHICS")
    watch_hours = OBS[:, WATCH_CH, :].any(axis=1).sum(axis=1)
    cov = OBS.mean(axis=(1, 2)) * 100
    n_ch = (OBS.mean(axis=2) > 0).sum(axis=1)

    day = pd.DataFrame({"user_id": uid, "date": date, "watch_h": watch_hours, "cov": cov, "n_ch": n_ch})
    gb = day.groupby("user_id")
    span = gb["date"].agg(lambda s_: (s_.max() - s_.min()).days + 1)
    U = pd.DataFrame({
        "n_days": gb.size(),
        "pct_span_with_data": 100 * gb.size() / span.clip(lower=1),
        "pct_channel_hours_obs": gb["cov"].mean(),
        "channels_per_day": gb["n_ch"].mean(),
        "watch_hours_per_day": gb["watch_h"].mean(),
    }).join(Ds[["tier"]])


    def agegrp(a):
        return np.nan if pd.isna(a) else ("<40" if a < 40 else "40-59" if a < 60 else "60+")


    Lu = L.reindex(U.index)
    U["sex"] = Lu["BiologicalSex"]
    U["age_group"] = Lu["age"].map(agegrp)
    U["bmi_cat"] = Lu["BMI_categories"]
    edu = pd.to_numeric(Lu["field_education"], errors="coerce")
    U["education"] = pd.Series(np.where(edu >= 6, "college grad+", "< college grad"), index=U.index).where(edu.notna())
    U["country"] = Lu["field_country"]

    metrics = ["n_days", "pct_span_with_data", "pct_channel_hours_obs", "channels_per_day", "watch_hours_per_day"]
    q0 = []
    for grp in ["tier", "sex", "age_group", "bmi_cat", "education", "country"]:
        t = U.groupby(grp)[metrics].median().round(1)
        t.insert(0, "n", U.groupby(grp).size())
        t = t[t.n >= MIN_CELL]
        say(f"\n-- medians by {grp} --")
        say(t.to_string())
        t.insert(0, "grouping", grp)
        q0.append(t.reset_index().rename(columns={grp: "group"}))
    pd.concat(q0).to_csv(OUT / "q0_by_group_medians.csv", index=False)

    say("\n-- who is in each tier? (% of tier, among those with the variable) --")
    comp = []
    for v in ["sex", "age_group", "education", "bmi_cat"]:
        ct = pd.crosstab(U[v], U["tier"])
        ct = ct.loc[:, ct.sum() >= MIN_CELL]
        pct = (100 * ct / ct.sum()).round(1)
        try:
            from scipy.stats import chi2_contingency
            p_txt = f"chi2 p={chi2_contingency(ct.values)[1]:.3f}"
        except Exception:
            p_txt = ""
        say(f"\n{v}  ({p_txt})")
        say(pct.to_string())
        pct.insert(0, "variable", v)
        comp.append(pct.reset_index().rename(columns={v: "level"}))
    pd.concat(comp).to_csv(OUT / "q0_tier_composition.csv", index=False)

    from scipy import stats
    say("\n-- Mann-Whitney / Kruskal-Wallis across tiers --")
    for m in metrics:
        grs = [x for x in (U.loc[U.tier == t, m].dropna() for t in TIERS) if len(x) >= MIN_CELL]
        if len(grs) >= 2 and np.std(np.concatenate(grs)) > 0:
            h, p = stats.kruskal(*grs)
            say(f"{m:24s} H={h:.2f}  p={p:.4g}")

    try:
        import statsmodels.formula.api as smf
        say("\n-- OLS (robust SE): log(days of data) and coverage ~ tier + sex + age_group + education --")
        reg = []
        U["log_n_days"] = np.log(U["n_days"])
        for m in ["log_n_days", "pct_span_with_data", "pct_channel_hours_obs"]:
            d = U[[m, "tier", "sex", "age_group", "education"]].dropna()
            if len(d) < 30 or d[m].std() == 0:
                continue
            fit = smf.ols(f"{m} ~ C(tier) + C(sex) + C(age_group) + C(education)", data=d).fit(cov_type="HC3")
            tab = pd.DataFrame({"coef": fit.params, "ci_low": fit.conf_int()[0], "ci_high": fit.conf_int()[1],
                                "p": fit.pvalues}).round(3)
            say(f"\n{m}  (n={len(d)}, R2={fit.rsquared:.3f})")
            say(tab.to_string())
            tab["outcome"], tab["n"] = m, len(d)
            reg.append(tab.reset_index().rename(columns={"index": "term"}))
        if reg:
            pd.concat(reg).to_csv(OUT / "q0_regressions.csv", index=False)
    except ImportError:
        say("statsmodels not installed: skipping regressions")

    say("\n-- retention under wear-time filters (a common cleaning step) --")
    rules = {"keep all days": day.watch_h >= 0,
             ">=10 watch-hours/day": day.watch_h >= 10,
             ">=16 watch-hours/day": day.watch_h >= 16}
    dt = day.join(Ds["tier"], on="user_id")
    ret = []
    for rname, keep in rules.items():
        k = dt[keep]
        kept_users = k.groupby("user_id").size()
        kept_users = kept_users[kept_users >= MIN_DAYS].index
        for t in TIERS:
            ret.append({"rule": rname, "tier": t,
                        "pct_days_kept": round(100 * (k.tier == t).sum() / max((dt.tier == t).sum(), 1), 1),
                        f"pct_participants_kept(>={MIN_DAYS} days)":
                            round(100 * (Ds.loc[kept_users, "tier"] == t).sum() / max((Ds.tier == t).sum(), 1), 1)})
    RET = pd.DataFrame(ret)
    say(RET.to_string(index=False))
    RET.to_csv(OUT / "q0_filter_retention.csv", index=False)

    k10 = dt[rules[">=10 watch-hours/day"]].groupby("user_id").size()
    U["kept_10h"] = U.index.isin(k10[k10 >= MIN_DAYS].index)
    U["kept_all"] = U["n_days"] >= MIN_DAYS
    say("\n-- % of participants kept (>= 3 days), all days vs >=10 watch-hours rule, by group --")
    kr = []
    for grp in ["sex", "age_group", "education", "bmi_cat"]:
        t = U.groupby(grp)[["kept_all", "kept_10h"]].mean().mul(100).round(1)
        t.insert(0, "n", U.groupby(grp).size())
        t = t[t.n >= MIN_CELL]
        say(f"\n{grp}\n" + t.to_string())
        t.insert(0, "grouping", grp)
        kr.append(t.reset_index().rename(columns={grp: "group"}))
    pd.concat(kr).to_csv(OUT / "q0_retention_by_demographic.csv", index=False)

    say("\n-- % of hours observed per channel, by tier --")
    ch_tier = pd.DataFrame({t: OBS[dt.tier.values == t].mean(axis=(0, 2)) * 100 for t in TIERS}, index=CH).round(1)
    say(ch_tier.to_string())
    ch_tier.to_csv(OUT / "q0_channel_availability_by_tier.csv")

    # ---------------------------------------------------------------- 4. FEATURES
    section("4. FEATURES")


    def user_features(day_keep):
        idx = np.where(day_keep)[0]
        return hourly_features(V[idx], uid[idx], CH)


    FEATS = {"all_days": user_features(np.ones(N, bool)),
             "ge10_watch_hours": user_features(watch_hours >= 10)}
    for k, f in FEATS.items():
        f.drop(index=f.index[f.n_days < MIN_DAYS], inplace=True)
        say(f"feature set '{k}': {f.shape[0]} participants x {f.shape[1]} features | by tier:",
            Ds.reindex(f.index)["tier"].value_counts().to_dict())

    # ---------------------------------------------------------------- 5. MODELS
    section("5. MODELS (Q1): PERFORMANCE OVERALL AND BY DEVICE TIER")
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegressionCV, RidgeCV
    from sklearn.metrics import roc_auc_score, mean_absolute_error, average_precision_score
    from sklearn.model_selection import StratifiedKFold, KFold

    GB, gb_error = gradient_boosting_backend()
    if gb_error:
        say("XGBoost could not load -> using sklearn HistGradientBoosting instead. Reason:", gb_error)
    say("gradient-boosting model:", GB)
    say("evaluation: pooled out-of-fold predictions from 5-fold CV (stratified for binary), repeated x3")

    TASKS = {
        "sleep_disorder": ("binary", pd.to_numeric(L["sleep_diagnosis1"], errors="coerce")),
        "age": ("continuous", pd.to_numeric(L["age"], errors="coerce")),
        "systolic_bp": ("continuous", pd.to_numeric(L["SystolicBloodPressure"], errors="coerce")),
    }


    def make_model(kind, name, pos_rate=None):
        return build_model(kind, name, GB, pos_rate)


    def metric(kind, y, p):
        if kind == "binary":
            return roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan
        return mean_absolute_error(y, p)


    def boot_ci(kind, y, p, B=1000):
        vals = []
        for _ in range(B):
            i = RNG.integers(0, len(y), len(y))
            if kind == "binary" and len(np.unique(y[i])) < 2:
                continue
            vals.append(metric(kind, y[i], p[i]))
        return (np.nanpercentile(vals, 2.5), np.nanpercentile(vals, 97.5)) if vals else (np.nan, np.nan)


    def boot_gap(kind, y, p, g, a, b, B=1000):
        ia, ib = np.where(g == a)[0], np.where(g == b)[0]
        vals = []
        for _ in range(B):
            sa, sb = RNG.choice(ia, len(ia)), RNG.choice(ib, len(ib))
            if kind == "binary" and (len(np.unique(y[sa])) < 2 or len(np.unique(y[sb])) < 2):
                continue
            vals.append(metric(kind, y[sb], p[sb]) - metric(kind, y[sa], p[sa]))
        return (np.nanpercentile(vals, 2.5), np.nanpercentile(vals, 97.5)) if vals else (np.nan, np.nan)


    results, gaps = [], []
    for fs_name, X_all in FEATS.items():
        for task, (kind, y_all) in TASKS.items():
            users = np.array(sorted(X_all.index.intersection(y_all.dropna().index)))
            if len(users) < 20:
                say(f"skip {task}/{fs_name}: only {len(users)} participants")
                continue
            yy = y_all.loc[users].values.astype(float)
            X = X_all.loc[users].values
            tiers_eval = Ds.reindex(users)["tier"].values
            for mname in ["linear", "xgboost"]:
                preds = []
                for rep in range(3):
                    kf = (StratifiedKFold(5, shuffle=True, random_state=rep) if kind == "binary"
                          else KFold(5, shuffle=True, random_state=rep))
                    pred = np.zeros(len(users))
                    for a, b in kf.split(X, yy if kind == "binary" else None):
                        mdl = make_model(kind, mname, yy[a].mean() if kind == "binary" else None)
                        mdl.fit(X[a], yy[a])
                        pred[b] = mdl.predict_proba(X[b])[:, 1] if kind == "binary" else mdl.predict(X[b])
                    preds.append(pred)
                p_eval = np.mean(preds, axis=0)
                label = "Logistic/Linear" if mname == "linear" else GB
                for gname, gm in [("ALL", np.ones(len(users), bool))] + [(t, tiers_eval == t) for t in TIERS]:
                    n = int(gm.sum())
                    base = {"features": fs_name, "task": task, "model": label, "group": gname, "n": n,
                            "metric": "AUROC" if kind == "binary" else "MAE"}
                    if n < MIN_CELL or (kind == "binary" and len(np.unique(yy[gm])) < 2):
                        results.append({**base, "note": "too few participants/cases"})
                        continue
                    lo, hi = boot_ci(kind, yy[gm], p_eval[gm])
                    row = {**base, "value": round(metric(kind, yy[gm], p_eval[gm]), 3),
                           "ci_low": round(lo, 3), "ci_high": round(hi, 3)}
                    if kind == "binary":
                        row["n_cases"] = int(yy[gm].sum())
                        row["AUPRC"] = round(average_precision_score(yy[gm], p_eval[gm]), 3)
                    else:
                        row["bias(pred-true)"] = round(float(np.mean(p_eval[gm] - yy[gm])), 2)
                    results.append(row)
                if "T0 phone-only" in TIERS and len(TIERS) > 1:
                    for t in TIERS[1:]:
                        if all((tiers_eval == x).sum() >= MIN_CELL for x in ("T0 phone-only", t)):
                            lo, hi = boot_gap(kind, yy, p_eval, tiers_eval, "T0 phone-only", t)
                            d = metric(kind, yy[tiers_eval == t], p_eval[tiers_eval == t]) - \
                                metric(kind, yy[tiers_eval == "T0 phone-only"], p_eval[tiers_eval == "T0 phone-only"])
                            gaps.append({"features": fs_name, "task": task, "model": label,
                                         "comparison": f"{short(t)} minus phone-only", "diff": round(d, 3),
                                         "ci_low": round(lo, 3), "ci_high": round(hi, 3)})

    RES = pd.DataFrame(results)
    RES.to_csv(OUT / "q1_model_results.csv", index=False)
    for (fs, task), t in RES.groupby(["features", "task"], sort=False):
        say(f"\n-- {task}  |  features: {fs} --")
        say(t.drop(columns=["features", "task"]).to_string(index=False))
    if gaps:
        G = pd.DataFrame(gaps)
        G.to_csv(OUT / "q1_tier_gaps.csv", index=False)
        say("\n-- tier performance gaps (AUROC: + = watch better; MAE: - = watch better), bootstrap 95% CI --")
        say(G.to_string(index=False))

    say("\n-- baselines --")
    for task, (kind, y_all) in TASKS.items():
        y = y_all.reindex(FEATS["all_days"].index).dropna()
        if kind == "continuous" and len(y):
            say(f"{task}: predicting the mean gives MAE = {np.mean(np.abs(y - y.mean())):.2f} (n={len(y)})")
        elif len(y):
            say(f"{task}: prevalence = {y.mean():.3f} (n={len(y)}); random AUROC = 0.5")

    # ---------------------------------------------------------------- 6. FIGURES
    section("6. FIGURES")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    COL = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, m, lab, logy in zip(axes, ["n_days", "pct_channel_hours_obs", "channels_per_day"],
                                ["Days of data per participant", "% of sensor channel-hours observed",
                                 "Sensor channels with data per day"], [True, False, False]):
        bp = ax.boxplot([U.loc[U.tier == t, m].dropna() for t in TIERS], patch_artist=True, showfliers=False)
        ax.set_xticks(range(1, len(TIERS) + 1))
        ax.set_xticklabels([short(t) for t in TIERS])
        for p, c in zip(bp["boxes"], COL):
            p.set_facecolor(c); p.set_alpha(0.6)
        if logy:
            ax.set_yscale("log")
        ax.set_title(lab, fontsize=11)
    fig.suptitle("Q0: Data quantity and richness by device tier", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "fig1_data_quality_by_tier.png", dpi=200)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    w = 0.8 / len(TIERS)
    rn = list(rules)
    col = f"pct_participants_kept(>={MIN_DAYS} days)"
    for j, t in enumerate(TIERS):
        vals = [RET[(RET.rule == r) & (RET.tier == t)][col].iloc[0] for r in rn]
        ax.bar(np.arange(len(rn)) + j * w, vals, w, label=short(t), color=COL[j])
    ax.set_xticks(np.arange(len(rn)) + w * (len(TIERS) - 1) / 2)
    ax.set_xticklabels(rn)
    ax.set_ylabel("% of participants still usable")
    ax.set_title("Q0: Who survives a standard wear-time filter?", fontweight="bold", fontsize=11)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_filter_retention.png", dpi=200)

    for task, (kind, _) in TASKS.items():
        t = RES[(RES.task == task) & (RES.features == "all_days")]
        if "value" not in t or t["value"].notna().sum() == 0:
            continue
        t = t[t["value"].notna()]
        fig, ax = plt.subplots(figsize=(7, 4.2))
        grps = [g for g in ["ALL"] + TIERS if g in t.group.values]
        for j, mname in enumerate(["Logistic/Linear", GB]):
            s = t[t.model == mname].set_index("group").reindex(grps)
            x = np.arange(len(grps)) + (j - 0.5) * 0.35
            ax.bar(x, s["value"], 0.35, label=mname, color=COL[j])
            ax.errorbar(x, s["value"], yerr=[s["value"] - s.ci_low, s.ci_high - s["value"]], fmt="none", ecolor="k", capsize=3)
        ax.set_xticks(np.arange(len(grps)))
        ax.set_xticklabels([g if g == "ALL" else short(g) + f"\n(n={int(t[t.group == g].n.iloc[0])})" for g in grps])
        ax.set_ylabel(t.metric.iloc[0] + (" (higher = better)" if kind == "binary" else " (lower = better)"))
        if kind == "binary":
            ax.axhline(0.5, ls="--", c="gray", lw=1)
        ax.set_title(f"Q1: {task.replace('_', ' ')} prediction by device tier", fontweight="bold", fontsize=11)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(OUT / f"fig3_{task}_by_tier.png", dpi=200)

    say("\nFiles written to ./results/:")
    for p in sorted(OUT.iterdir()):
        say("  ", p.name)
    say("\nDONE. Send results/summary.txt back to Claude.")
    say(f"\nversion: {VERSION}; results in {OUT}")


if __name__ == "__main__":
    main()
