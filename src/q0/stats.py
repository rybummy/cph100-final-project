"""Group-comparison models in the style of Hurwitz et al. (2026).

For each covariate the paper fits a linear regression of the wear metric on the
group (against a reference level), reports the estimate with a 95% CI, and
applies a Bonferroni correction across the non-reference levels. Group means
with 95% CIs are shown alongside. These helpers reproduce that table, with
optional adjustment covariates.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from .config import ALPHA, MIN_GROUP_N


def _q(name: str) -> str:
    return f"Q('{name}')"


def _stars(p: float) -> str:
    if pd.isna(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def group_means(df: pd.DataFrame, y: str, group: str) -> pd.DataFrame:
    g = df.groupby(group, observed=True)[y]
    out = pd.DataFrame({"n": g.size(), "mean": g.mean(), "sd": g.std()})
    se = out["sd"] / np.sqrt(out["n"])
    out["ci_low"] = out["mean"] - 1.96 * se
    out["ci_high"] = out["mean"] + 1.96 * se
    return out


def compare_groups(
    df: pd.DataFrame,
    y: str,
    group: str,
    ref: str,
    covariates: list[str] | None = None,
    min_n: int = MIN_GROUP_N,
    family: str = "ols",
) -> pd.DataFrame:
    """Regress `y` on `group` (reference `ref`) plus optional covariates.

    Levels with fewer than `min_n` people are dropped (not estimated), as in the
    paper's small-group rule. family="logit" fits a logistic model and reports
    odds ratios.
    """
    covariates = [c for c in (covariates or []) if c != group]
    d = df[[y, group, *covariates]].dropna()
    counts = d[group].value_counts()
    keep = counts[counts >= min_n].index
    d = d[d[group].isin(keep)]
    if ref not in keep or d[group].nunique() < 2:
        return pd.DataFrame()

    terms = [f"C({_q(group)}, Treatment(reference={ref!r}))"]
    for c in covariates:
        if d[c].dtype.kind in "biuf" and d[c].nunique() > 2:
            terms.append(_q(c))
        else:
            terms.append(f"C({_q(c)})")
    formula = f"{_q(y)} ~ " + " + ".join(terms)

    try:
        if family == "logit":
            d = d.assign(**{y: d[y].astype(float)})
            fit = smf.logit(formula, data=d).fit(disp=False, maxiter=200)
        else:
            fit = smf.ols(formula, data=d).fit()
    except Exception as e:  # e.g. perfect separation in a small group
        warnings.warn(f"{y} ~ {group}: model not fit ({type(e).__name__}: {e})")
        return pd.DataFrame()

    prefix = terms[0]
    rows = []
    levels = [lv for lv in d[group].unique() if lv != ref]
    k = len(levels)
    ci = fit.conf_int()
    for lv in levels:
        term = f"{prefix}[T.{lv}]"
        if term not in fit.params:
            continue
        est, lo, hi, p = fit.params[term], ci.loc[term, 0], ci.loc[term, 1], fit.pvalues[term]
        if family == "logit":
            est, lo, hi = np.exp([est, lo, hi])
        p_bonf = min(1.0, p * k)
        rows.append({"level": lv, "estimate": est, "ci_low": lo, "ci_high": hi,
                     "p": p, "p_bonf": p_bonf, "sig": _stars(p_bonf)})
    res = pd.DataFrame(rows)
    means = group_means(d, y, group)
    res = means.reset_index().rename(columns={group: "level", "ci_low": "mean_ci_low", "ci_high": "mean_ci_high"}) \
        .merge(res, on="level", how="left")
    res.insert(0, "variable", group)
    res.insert(1, "outcome", y)
    res["is_ref"] = res["level"] == ref
    res["adjusted_for"] = ", ".join(covariates) if covariates else "none"
    res["n_model"] = int(fit.nobs)
    return res


def compare_many(df, y, groups: dict[str, str], covariates=None, **kw) -> pd.DataFrame:
    """Run compare_groups for several covariates. `groups` maps column -> reference."""
    parts = [compare_groups(df, y, g, ref, covariates, **kw) for g, ref in groups.items()]
    parts = [p for p in parts if not p.empty]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def suppress_small(table: pd.DataFrame, n_col: str = "n", min_n: int = MIN_GROUP_N) -> pd.DataFrame:
    """Blank out rows describing fewer than `min_n` participants before saving."""
    t = table.copy()
    small = t[n_col] < min_n
    for c in t.columns:
        if c not in {"variable", "level", "outcome"}:
            t.loc[small, c] = np.nan
    t.loc[small, n_col] = f"<{min_n}" if t[n_col].dtype == object else np.nan
    return t
