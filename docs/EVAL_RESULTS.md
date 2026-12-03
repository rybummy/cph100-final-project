# Evaluation Results: Model Performance Across Simulated Device Tiers (Q1–Q3)

**Run 2026-12-01** on the full release.
- Degraded data: [`DEGRADATION_RESULTS.md`](DEGRADATION_RESULTS.md).
- Changes made to Manal's pipeline: [`PIPELINE_CHANGES.md`](PIPELINE_CHANGES.md).

**Rerun** (about 20 min; uses the `openmhc` conda env):

```bash
export MHC_VERSION=full
python -m src.evaluate.features   # features for 9 conditions + real data (~15 min, cache only)
python -m src.evaluate.run        # models, predictions, paired bootstrap (~2.5 min)
python -m src.evaluate.figures            # tier_lines (with LSM-2 if lsm2_metrics.csv exists), performance_by_tier, training_schemes
python -m src.evaluate.subgroup_figure    # subgroup_metrics.csv + subgroup_{sex,sleep,age,race}.png
python -m src.evaluate.subgroup_training  # subgroup_training.csv (~1 min)
python -m src.evaluate.subgroup_training_figure
python -m src.evaluate.cohort_figure      # cohort_composition.csv/.png
python -m src.evaluate.method_figure      # method schematic (synthetic, no participant data)
```

**Outputs in `results/evaluation/`** (aggregate only; groups with fewer than 20 people suppressed):

| File | Contents |
| --- | --- |
| `metrics.csv` | Every task × model × training scheme × condition, with 95% CI |
| `gaps.csv` | Drop vs T1, and share of the wearable value lost |
| `model_comparison.csv` | Q3: linear vs XGBoost drops |
| `subgroup_gaps.csv` | Drops within subgroups |
| `subgroup_metrics.csv` | Age r within subgroups per tier, with 95% CI (incl. LSM-2) |
| `subgroup_training.csv` | Group-only model vs pooled model, per subgroup |
| `cohort_composition.csv` | Sex / age band / race of all participants → valid label → model cohort |
| `run_info.json` | Run settings |
| **Poster tables** (assembled by hand from the files above) | |
| `q1_table.csv` | Age r and share of wearable value lost per tier, three models |
| `q1_ablation.csv` | Same, ablation layout, with older-watch components |
| `age_drop_table.csv` | Age: drop in r (95% CI), value lost and MAE increase per tier, three models |
| `task_summary.csv` | Demographics only vs with wearables, three tasks |
| `cohort_table.csv` | Cohort sizes, composition and splits |
| **Figures** (`figures/`) | |
| `tier_lines.png` | Performance across tiers, three tasks, all models |
| `subgroup_{sex,sleep,age,race}.png` | Age r across tiers within subgroups |
| `subgroup_training.png` | Group-only vs pooled training |
| `cohort_composition.png`, `method_degradation.png` | Cohort and method (poster) |
| `performance_by_tier.png`, `training_schemes.png` | Detailed versions, incl. older-watch components and retraining |

Person-level predictions stay in `~/.cache/openmhc/derived/full/evaluation/`.

## Setup

- **Data:** the reference cohort (1,971 people) on the official OpenMHC split.
- **Training:** models are trained on the train split's T1 (undegraded) data. They are tested on the same test-split people under all 9 conditions.

  | Task | Train | Test |
  | --- | --- | --- |
  | Age | 1,148 | 614 |
  | Sleep disorder | 872 | 482 |
  | Systolic BP | 424 | 236 |

- **Features:**
  - Manal's hourly feature set: per channel, the mean, day-to-day SD, max and four 6-hour blocks (134 features).
  - Plus age, sex and BMI. Age is dropped for the age task.
- **Feature check:** the T1 features equal features built from OpenMHC's released hourly file on **100% of values**.
- **Models:** Manal's settings (`pipeline.build_model`).
  - Linear: ridge regression, or logistic regression with balanced class weights. Missing features are filled with the training median.
  - XGBoost: 300 trees, depth 3. It handles missing values natively.
- **Floor:** the same model on demographics only.
- **Uncertainty:** paired participant bootstrap of the test set, B = 1,000. Every model and condition uses the same resamples, so differences between them have valid CIs.
- **Share of wearable value lost:** (T1 − tier) / (T1 − floor). It's only reported when the CI of (T1 − floor) excludes 0. In practice that means **age only**.

## Headline results

![Performance by tier, line chart](../results/evaluation/figures/tier_lines.png)

![Performance by tier](../results/evaluation/figures/performance_by_tier.png)

### Q1: How big is the gap?

**Age is the only task with wearable signal to lose.** Demographics alone give r ≈ 0 (linear −0.02, XGBoost 0.07). Adding wear features gives r = 0.55 (linear) and 0.58 (XGBoost). Drops vs T1 (Pearson r):

| Tier | Linear: drop (95% CI) | Linear: share of wearable value | XGBoost: drop (95% CI) | XGBoost: share of wearable value |
| --- | --- | --- | --- | --- |
| T2 older watch | 0.008 (−0.002, 0.020) | 1% | 0.011 (−0.003, 0.026) | 2% |
| T3 ~16 h | 0.008 (−0.005, 0.022) | 1% | 0.013 (−0.006, 0.032) | 3% |
| T3 ~12 h | 0.027 (0.001, 0.052) | 5% | 0.033 (0.007, 0.062) | 7% |
| **T3 ~8 h** | **0.037 (0.012, 0.062)** | **7% (2–12%)** | **0.063 (0.030, 0.100)** | **12% (6–20%)** |
| **T4 phone only** | **0.194 (0.141, 0.254)** | **34% (25–45%)** | **0.238 (0.174, 0.302)** | **47% (35–61%)** |

Age MAE tells the same story:

| Model | T1 | T4 phone only | Demographics only |
| --- | --- | --- | --- |
| Linear | 10.6 y | 12.6 y | 13.3 y |
| XGBoost | 10.2 y | **15.6 y** (worse than demographics) | 13.3 y |

**Sleep disorder:**
- Wearables add nothing over demographics. Demographics only gives AUPRC 0.381 / 0.372 (linear / XGBoost) vs 0.388 / 0.368 with wear data. The base rate is 0.20.
- No tier changes linear performance; every CI covers 0.
- The one real drop is **XGBoost on phone only: AUPRC 0.368 → 0.258** (drop 0.110, CI 0.032–0.198). That is **below the demographics-only floor**.

**Systolic BP (negative control):**
- Demographics only (linear r = 0.34) beats every wearable model (T1: 0.24 / 0.26).
- Degraded tiers move around within noise, and some go up. That's what a task with no wearable signal should do.
- It confirms that the age and sleep results aren't an artifact of the pipeline.

### Q2: What drives the gap?

- **Losing watch data entirely (phone only) dominates.** For age it costs a third to a half of what wearables add.
- **Wear time matters only at the low end.**
  - ~16 h: no detectable loss.
  - ~12 h: about 5–7% of the wearable value.
  - ~8 h: about 7–12%.
- **The older-watch components barely matter for these models.**
  - Charging gaps and sparse HR: drop ≈ 0.
  - No sleep: 0.004 / 0.010, the XGBoost value just excluding 0.
  - As predicted in the degradation results, hourly-mean features hardly react to these changes.

### Q3: Do models differ?

- **XGBoost loses more than linear in every degraded tier**, although most CIs overlap. Age, linear drop minus XGBoost drop: T4 −0.044 (−0.098, 0.016); T3 ~8 h −0.026 (−0.067, 0.014).
- **The one significant difference** is sleep disorder on phone only: −0.110 (−0.205, −0.025).
- **The cause is how each model handles data it never saw in training:**
  - XGBoost trained on complete data sends missing features down whatever default branch each tree learned. That produces **systematic bias, not just noise**: on phone-only data it predicts age **13.1 years too young** (CI 11.9–14.3), and its average predicted sleep-disorder risk drops from 0.27 to **0.02**, so almost no one is flagged.
  - Linear fills missing features with the training median, so it slides toward the demographics-only answer (bias +0.5 y).
- **Implication for fairness:** people without a watch would systematically get "younger and healthier" predictions from the tree model. That's worse than ignoring wearables altogether.

### Is the gap lost information or unfamiliar data?

![Training schemes](../results/evaluation/figures/training_schemes.png)

Retraining on each tier (`matched` in the CSVs) separates the two:

| Tier | Trained on T1 | Retrained on the same tier |
| --- | --- | --- |
| XGBoost, T3 ~8 h (age r) | 0.515 | **0.559** (T1: 0.577) |
| XGBoost, T4 phone only (age r) | 0.340 | **0.458** |

- **~8 h wear:** the gap is almost entirely unfamiliar data, not lost information.
- **Phone only:** about half the gap closes with retraining. The other half (about 0.12 r, roughly a quarter of the wearable value) is information the phone doesn't have.
- **Sleep disorder, phone only:** retraining XGBoost restores the floor level (0.367).

**Training on the full official split** (3,429 / 2,596 / 890 people with real, mixed-quality data):
- **No change for age:** T4 still 0.35. That training data has few phone-only rows with age signal.
- **It fixes the sleep-disorder collapse:** XGBoost on phone only gives 0.384. That model had seen real missing watch data.

## Subgroups (`subgroup_gaps.csv`, descriptive)

Age-task drop in r vs T1 (* = 95% CI excludes 0):

| Group | Linear: ~8 h wear | Linear: phone only | XGBoost: ~8 h wear | XGBoost: phone only |
| --- | --- | --- | --- | --- |
| Women (n = 160) | 0.04 | 0.24* | 0.08* | 0.35* |
| Men (n = 421) | 0.03* | 0.17* | 0.05* | 0.18* |
| Sleep disorder (n = 97) | 0.01 | 0.26* | 0.10* | 0.30* |
| No sleep disorder (n = 385) | 0.03 | 0.15* | 0.05* | 0.20* |

- On phone only, women and people with a sleep disorder lose more, but **the CIs overlap between groups**. Treat these as hypotheses, not findings.
- At ~8 h wear the groups are similar, except that XGBoost loses about twice as much for people with a sleep disorder (0.10 vs 0.05). That group shows a significant XGBoost drop at every tier, even the older watch (0.04) and ~16 h (0.06). All tiers are in `subgroup_gaps.csv`.
- Correlations within age bands (under 50: T1 r ≈ 0.27; 50+: ≈ 0.43) are restricted by the narrow age range, so they aren't comparable with the overall r.
- **Race:** only White (n = 361), Asian (n = 32) and Not reported reach n ≥ 20 in the test set, so single races can't be assessed. Pooled as White vs other races (n = 69), linear r goes 0.55 → 0.35 vs 0.50 → 0.45 on phone only, with wide CIs for the smaller group.
- Figures: `subgroup_sex.png`, `subgroup_sleep.png`, `subgroup_age.png`, `subgroup_race.png` (all tiers, with LSM-2 as a third panel).

![Women vs men](../results/evaluation/figures/subgroup_sex.png)

## Training on a subgroup alone (`subgroup_training.csv`)

Does a model trained only on a group's own train-split data predict age better for that group than the model trained on everyone (n = 1,148)? Untouched test data, paired bootstrap of the r difference.

| Group (train n) | Linear: pooled → own | XGBoost: pooled → own |
| --- | --- | --- |
| Women (274) | 0.55 → 0.54 | 0.51 → 0.42 |
| Men (813) | 0.55 → 0.52* | 0.59 → 0.57 |
| Sleep disorder (189) | 0.54 → 0.47 | 0.52 → 0.58 |
| No sleep disorder (681) | 0.54 → 0.52* | 0.57 → 0.53* |
| White (676) | 0.55 → 0.55 | 0.56 → 0.53 |
| Other races (109) | 0.50 → 0.34 | 0.49 → 0.42 |

\* 95% CI of the change excludes 0.
- **No group benefits.** The pooled model is as good or better; the small groups lose the most, but with wide CIs.
- Age bands are left out: a group-only model there predicts within a restricted age range, so its r isn't comparable.

![Subgroup training](../results/evaluation/figures/subgroup_training.png)

## Caveats

- **Absolute numbers aren't comparable with the paper or GO_NOGO.md.** The cohort is our high-quality reference cohort, and the features are Manal's hourly set, not the 38 "Linear" features. Age r 0.55–0.58 here vs 0.45 in go/no-go reflects that.
- **Linear sleep models use balanced class weights**, so their predicted probabilities are inflated (mean ≈ 0.44 vs a base rate of 0.20). Use AUPRC and AUROC for ranking, not calibration. XGBoost's T1 mean prediction (0.27) is closer to the base rate.
- **Training on the degraded tier is an upper bound.** A real deployment wouldn't have labeled degraded training data from the same people.
- **The validation split was unused**, since there's no tuning. All settings were fixed in advance.
- **The degradation limitations still apply:**
  - degradation removes data at random rather than following health-driven missingness;
  - the reference cohort is selected for high-quality data;
  - the older-watch tier is likely an upper bound for the hardware effect.
- **Days:** all retained days are used (plan option (b)). The 12 h filter applied after degradation (option (a)) wasn't run.

## LSM-2 add-on

The same evaluation was rerun with OpenMHC's pretrained LSM-2 foundation model (frozen embeddings + a linear head) on T1, older watch, ~8 h wear and phone only. See [`LSM2_RESULTS.md`](LSM2_RESULTS.md).
- It's the best age model on untouched data: r 0.64, MAE 9.6 y.
- Older watch costs it about as little as the other models (3% of the wearable value; r 0.64 → 0.63).
- It has the largest phone-only gap: r 0.19, MAE 15.2 y, bias −9 y. That's 68% of the wearable value lost.
- So it widens the device gap rather than closing it. The Linear and XGBoost results in this document are unchanged.
- LSM-2 is also drawn in `tier_lines.png` (4 tiers; dashed where tiers weren't run), as a third panel in the `subgroup_*.png` figures, and as columns in `q1_table.csv`, `task_summary.csv` and `age_drop_table.csv` (drop per tier, all three models).
- **Within subgroups (age r, untouched → phone only):** women 0.61 → 0.23 vs men 0.66 → 0.17; sleep disorder 0.52 → 0.22 vs none 0.65 → 0.16; White 0.63 → 0.18 vs other races (n = 69) 0.59 → 0.07; 50+ 0.45 → 0.20 vs under 50 0.37 → −0.03.
  - LSM-2 collapses on phone-only data for every group, so the women-vs-men gap seen with XGBoost doesn't appear here. All within-group CIs are wide.
