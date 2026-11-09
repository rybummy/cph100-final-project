# Evaluating Device-Driven Inequity in Wearable Health Prediction

**CPH 100 Final Project** · Ryan Xu & Manal Ali · Fall 2026

> Wearable health models are built on data from the best-equipped users but used by everyone. We measure how much prediction performance drops when the *same people* have lower-quality device data, and what drives that drop.

**Status:** Proposal stage (draft dated Nov 1, 2026). See [Timeline](#timeline) for upcoming milestones and [`docs/ASSIGNMENT.md`](docs/ASSIGNMENT.md) for the course assignment.

---

## Research question

**How does wearable health prediction depend on device and data quality, and how much inequity does that create across machine learning prediction tasks?**

| | Question |
| --- | --- |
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
| Nov 17–26 | Profile device tiers; run all tiers × tasks × models; compute LSM-2 embeddings |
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
├── README.md            # This file: project overview
└── docs/
    └── ASSIGNMENT.md    # CPH 100 final project assignment and grading criteria
```

*Planned additions as the project progresses: `src/` (degradation and modeling code), `notebooks/` (exploration and figures), `results/`.*

## References

1. Schuetz et al. [OpenMHC](https://arxiv.org/html/2607.16235v2). 2026.
2. Xu et al. [LSM-2](https://arxiv.org/html/2506.05321v1). 2025.
3. [Data Quality Degradation on Prediction Models](https://doi.org/10.2196/40524). *JMIR Cardio*.
4. Luan et al. [Wearable Missingness as a Behavioral Signal](https://openreview.net/forum?id=ElrHD8t4I4). ICML SD4H 2026.
5. Merrill et al. [Homekit2020](https://proceedings.mlr.press/v209/merrill23b.html). *(fallback dataset)*
