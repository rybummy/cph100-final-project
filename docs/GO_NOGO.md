# Go/no-go: do wearables add anything over demographics? (full release, 2026-11-30)

The OpenMHC paper's `Linear` baseline combines age, sex and BMI with 38 wearable summary features, the mean and SD of each of the 19 channels per retained day. The paper never fits the covariates alone. We did, using the same split, cohort and feature recipe.

- Code: `src/baselines/linear_features.py` (features) and `src/baselines/demo_vs_wear.py` (models).
- Run: `MHC_VERSION=full python -m src.baselines.demo_vs_wear`.
- Output: `results/baselines/full/`.

**Setup**
- Train on the official train split and score on the test split.
- Cohort: participants whose label passes OpenMHC's validity check and who have at least 1 retained day. A retained day has ≥12 h of wear and passes the low-variance filter.
- Models: logistic regression (default L2) for sleep disorder; ridge regression with α = 1 for the continuous tasks, because plain OLS was numerically unstable.
- Features are clipped to the 0.5–99.5 percentile range of the training data.
- Uncertainty: 95% CIs from a paired participant-level bootstrap of the test set (B = 1,000).

| Task (test n) | Demographics only | Wearable only | Demographics + wear (paper Linear) | Wear adds over demographics | Paper: Linear → best |
| --- | --- | --- | --- | --- | --- |
| Sleep disorder, AUPRC (1,310; base rate 0.155) | **0.333** (0.28–0.40) | 0.228 | 0.338 | +0.005 (−0.025 to +0.035) | 0.267 → 0.343 (LSM-2) |
| Systolic BP, Pearson r (452) | **0.335** (0.26–0.41) | 0.181 | 0.297 | −0.037 (−0.088 to +0.013) | 0.162 → 0.260 (LSM-2) |
| Age, Pearson r (1,711) | 0.094 (sex + BMI) | **0.454** | 0.455 | +0.361 (+0.31 to +0.42) | 0.284 → 0.585 (XGBoost) |

**BMI drives the demographics result.** For sleep disorder, BMI alone gives an AUPRC of 0.288 and age + BMI gives 0.338. For systolic BP, BMI alone gives r = 0.28.

## What this means

- **Sleep disorder and systolic BP:** the wearable summaries add nothing measurable over age, sex and BMI. A demographics-only logistic regression (0.333) matches the paper's best model, LSM-2 (0.343). For systolic BP, demographics alone (r = 0.335) beat every model in the paper (best 0.260).
- **Age:** wearables carry nearly all the signal (r 0.09 → 0.45). Age is the task where degrading device data can meaningfully hurt performance.
- **Our Linear scores higher than the paper's Linear** (0.338 vs 0.267, 0.297 vs 0.162, 0.455 vs 0.284). Likely causes are implementation details: regularization, clipping, imputation and missing-value indicators. If anything, our version gives wearables a better chance.
- **Caveat:** these are linear summaries. Richer models (XGBoost, LSM-2) might pull out sleep-disorder signal that the summaries miss. The paper's LSM-2 gain over its own Linear, 0.267 → 0.343, is about the same size as the gain from adding BMI.

## Implications for Q1–Q3

- Make **age the main task for measuring tier gaps**, since that's where wearable signal exists to lose.
- Keep **sleep disorder as the clinical case**, and report every tier against the demographics-only floor. If the floor is about as good as the full model, a tier gap for sleep disorder measures lost wearable signal that was barely there in the first place.
- **Drop systolic BP**, or report it only as a negative control.
