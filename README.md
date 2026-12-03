# Evaluating Device-Driven Inequity in Wearable Health Prediction

**CPH 100 Final Project** · Ryan Xu & Manal Ali · Fall 2026

> Wearable health models are built on data from the best-equipped users but used by everyone. We measure how much prediction performance drops when the *same people* have lower-quality device data, and what drives that drop.

**Status (Nov 30, 2026):** Q0 complete on the full OpenMHC release ([results](docs/Q0_RESULTS.md)); go/no-go baseline done ([demographics vs wearables](docs/GO_NOGO.md)); Q1–Q3 in progress. See [Timeline](#timeline) for upcoming milestones and [`docs/ASSIGNMENT.md`](docs/ASSIGNMENT.md) for the course assignment.

---

## Research question

**How does wearable health prediction depend on device and data quality, and how much inequity does that create across machine learning prediction tasks?**

| | Question |
| --- | --- |
| **Q0** | Before any model is trained: how does data quality (wear time, missingness, sensor coverage) differ across device types and demographic groups? Do OpenMHC's Apple users replicate the wear-time disparities [Hurwitz et al.](https://www.medrxiv.org/content/10.64898/2026.03.06.26347799v1) found in All of Us Fitbit users? |
| **Q1** | How large is the performance gap between high- and low-quality device tiers, and in which tasks is it largest? |
| **Q2** | What drives the gap: missing watch channels, battery-driven gaps, or fewer hours worn? |
| **Q3** | Do some models have narrower or wider performance gaps than others? |

### Why it matters

- People with older devices, no smartwatch, or irregular wear may differ in demographics and socioeconomic status. A model that degrades on their data can widen existing health disparities.
- **Comparing real device groups confounds data quality with who owns which device.** To separate the two, we **hold people fixed and degrade their data** to simulate lower device tiers.
- **What's new:** prior work tested robustness one dimension at a time ([JMIR Cardio](https://doi.org/10.2196/40524)) or only against the model's own predecessor ([LSM-2](https://arxiv.org/html/2506.05321v1)). We add realistic device tiers, strong baselines, and evaluation on a newly released dataset.

## Data

**[OpenMHC](https://arxiv.org/html/2607.16235v2)** (Schuetz et al., published July 2026)

- 11,894 participants
- Minute-level iPhone and Apple Watch data, with phone and watch recorded as separate streams
- 19 sensor channels across 92 device models
- Inputs follow OpenMHC's per-task windows around each label date

> ⚠️ Access requires a data use agreement. Raw data is **not** stored in this repository.

### Prediction tasks

| Task | Participants | Role in study | Published performance (linear → best) |
| --- | --- | --- | --- |
| **Sleep disorder diagnosis** | 4,364 (15.7% positive) | **Main task.** Clinically useful and depends on overnight watch data | AUPRC 0.27 → 0.34 |
| **Systolic blood pressure** | 1,507 | **Contrast.** Weak wearable signal | r 0.16 → 0.26 |
| **Age** | 5,767 | **Positive control.** Exact label, strong signal | r 0.28 → 0.59 |

## Method

### Q0: Data quality before modeling

We describe data quality across the real OpenMHC population before training any model. This tests whether the users behind lower-quality data are a different population, which is the premise of the inequity concern.

- **Metrics:** for comparability with Hurwitz et al. we use the same definitions. **Percent of days worn** is days with step data divided by days between the first and last record. **Daily wear hours** counts hours with non-zero steps. Participants need at least 30 days of data. We also measure what OpenMHC adds: watch vs. phone-only coverage, per-channel missingness, and overnight (charging) gaps.
- **Groups:** device model and generation, crossed with age, sex, race/ethnicity, and income and education where OpenMHC reports them.
- **Analysis:** regress each metric on demographics and device. Then check whether standard compliance filters (≥10 h of wear per day) drop more data from some groups than others, as Hurwitz et al. found for depression.
- **Link to Q1–Q3:** the real device-group differences measured here also set the degradation parameters for the simulated tiers below.

### Simulated device tiers

We start from a high-quality reference group (recent Apple Watch, high wear time) and degrade its data into lower tiers. The degradation parameters are measured from OpenMHC's real device groups.

| Tier | What changes |
| --- | --- |
| **1. Recent watch** (reference) | Nothing |
| **2. Older watch** | Battery-driven charging gaps (often overnight), no sleep tracking, sparser heart rate |
| **3. Inconsistent wear** | Real wear masks from low-wear users: 16, 12, and 8 hours/day |
| **4. Phone only** | Watch channels removed; the person's real iPhone data is kept |
| **Floor** | Demographics only |

For **Q2**, each Tier 2–4 change is also applied **on its own** to isolate its contribution.

### Models

| Model | Notes |
| --- | --- |
| Logistic / linear regression | Baseline |
| XGBoost | Uses the OpenMHC feature pipeline |
| Frozen LSM-2 embeddings + linear probe | Foundation-model approach. Needs a GPU (Google Cloud credits or Colab/Kaggle) |
| *Gemini zero-shot (optional)* | On summary statistics, with a demographics-only control. Only if the data agreement allows it and the core analysis is done |

### Training and evaluation

- **Training:** train on Tier 1, then test on every tier. If time allows, also retrain on degraded tiers.
- **Metrics:**
  - Sleep disorder: AUPRC, AUROC, and calibration
  - Blood pressure and age: Pearson *r* and MAE
  - All tasks: mean error by tier, to detect systematic bias
- **Uncertainty:** 95% participant-level bootstrap confidence intervals. 5-fold cross-validation for blood pressure, which has the smallest sample.
- **Inequity measure:** the Tier 1 → lower-tier performance gap, expressed as a **share of what wearables add over demographics alone**.

## Timeline

| Dates | Milestone |
| --- | --- |
| Nov 1–6 | Request OpenMHC access; submit progress report |
| Nov 7–16 | Reproduce published baselines; **go/no-go check** (full vs. phone-only vs. demographics-only on sleep disorder) |
| Nov 17–26 | Q0 data-quality analysis and device-tier profiling; run all tiers × tasks × models; compute LSM-2 embeddings |
| Nov 27–Dec 2 | Figures and write-up; Gemini only if the core analysis is done |
| **Dec 3** | Final write-up due (6 pages max) |
| **Dec 4** | In-class poster session |

## Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| Delay in getting data access | Applied early. Fallback: [Homekit2020](https://proceedings.mlr.press/v209/merrill23b.html), a large mobile sensing dataset with lab-tested influenza ground truth, for a study of wear time only |
| Wearables add little over demographics | The go/no-go check catches this early. Report the gap relative to the value wearables add |
| Self-reported labels, Apple-only data, simulated degradation, random masks that ignore health-driven missingness | Stated as limitations in the write-up |

## Repository structure

```
.
├── README.md                 # This file: project overview
├── docs/
│   ├── ASSIGNMENT.md         # CPH 100 assignment and grading criteria
│   ├── DATA_ACCESS.md        # How to get OpenMHC; data-use rules
│   ├── Q0_PLAN.md            # Q0 methods
│   ├── Q0_RESULTS.md         # Q0 findings (full release)
│   ├── DEGRADATION_PLAN.md   # Simulated device tiers: plan
│   ├── DEGRADATION_RESULTS.md # Simulated device tiers: results and ML hand-off
│   ├── EVAL_RESULTS.md       # Q1-Q3: model performance across tiers
│   ├── PIPELINE_CHANGES.md   # Log of edits to Manal's pipeline.py
│   ├── LSM2_RESULTS.md       # LSM-2 foundation-model add-on across tiers
│   └── GO_NOGO.md            # Demographics-only vs wearable baselines
├── src/
│   ├── q0/                   # Q0 pipeline: config, HDF5 extraction, cohort, metrics, stats, plots
│   ├── baselines/            # OpenMHC Linear features + demographics-vs-wearable comparison
│   ├── degrade/              # Simulated device tiers (degradation pipeline)
│   └── evaluate/             # Q1-Q3 evaluation (uses pipeline.py features and models); lsm2*.py = LSM-2 add-on
├── notebooks/                # Q0 analyses 01-07 (outputs from the full release)
└── results/                  # Aggregate tables and figures only (no participant-level data)
    ├── q0/full/              # Full release: tables/, figures/, writeup_figures/
    ├── q0/xs/                # XS pilot
    ├── baselines/full/       # Go/no-go results
    ├── degradation/          # Degradation parameters, validation, figures
    ├── evaluation/           # Q1-Q3 metrics, gaps, figures
    └── pipeline/full/        # Manal's pipeline on the full release
```

**Reproducing:** install OpenMHC per `docs/DATA_ACCESS.md`, then `MHC_VERSION=full python -m src.q0.extract`, execute `notebooks/01`–`07`, and run `MHC_VERSION=full python -m src.baselines.demo_vs_wear`. Data paths come from `MHC_DATA_DIR` / `MHC_VERSION`; participant-level data stays in `~/.cache/openmhc/` and is never committed.
