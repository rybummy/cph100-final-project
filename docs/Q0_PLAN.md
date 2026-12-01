# Q0 Plan: Data Quality and Wear-Time Inequity in OpenMHC

**Goal:** Before training any model, describe how wearable data quality (wear time, missingness, sensor coverage) differs across devices and demographic groups. Replicate [Hurwitz et al. (2026)](https://www.medrxiv.org/content/10.64898/2026.03.06.26347799v1) (All of Us Fitbit users) in OpenMHC (iPhone + Apple Watch), and add the analyses OpenMHC's device mix makes possible.

**Status (2026-11-30):** All analyses (0, A–G) are implemented as notebooks `01`–`07` and run end-to-end on OpenMHC-XS (593 participants) in about a minute. XS is for development only, so XS results are a pilot; see [`Q0_RESULTS.md`](Q0_RESULTS.md). The stretch goal (five wear-handling methods) is not started. Switching to the full release changes one setting (see [Switching datasets](#switching-from-xs-to-full)).

---

## 1. Wear-time metrics

| Metric | Paper (Fitbit) | OpenMHC version |
| --- | --- | --- |
| **% of days worn** | Days with any step data ÷ days between first and last day with any Fitbit data | Same, using **Watch steps**. Window = first to last day with any watch data. |
| **Daily wear hours** | Hours with non-zero steps, averaged per person | Same, using hourly Watch steps, averaged over days with any watch steps |
| **Inclusion** | ≥30 days of step data | Same, applied separately to watch and phone |
| **Phone carry** *(added)* | — | Both metrics above, computed from **iPhone steps**. Phone-only users have only this metric. |
| **Heart-rate wear** *(sensitivity)* | — | Hours with any heart-rate sample. Captures wear while sitting still, which steps miss. |
| **Dataset non-wear flag** *(sensitivity)* | — | 1,440 − `total_nonwear_minutes`. Undocumented, and it counts *any* sensor including the phone, so it is a data-presence measure, not watch wear. |

**Why phone and watch stay separate:** the paper had one wrist device. Here, phone steps mean the phone was carried, and watch steps mean the watch was on the wrist and the wearer was moving. Combining them would mix two behaviors.

## 2. Analyses

Each analysis is one notebook. **"±device"** means every model is fit twice, with and without adjusting for watch generation and first-data year, and both results are reported. The change between them shows how much of a demographic gap is due to hardware.

| Step | Paper section | Our analysis | Notebook |
| --- | --- | --- | --- |
| **0** *(new)* | — | **Who owns a watch?** Logistic regression of watch ownership on demographics. 343/593 (58%) ever had a watch in XS. | `01_cohort` |
| **A** | Table 2, Fig 1 | Cohort flow (593 → has watch → ≥30 watch days), demographics table. Exclusions counted separately for phone and watch. | `01_cohort` |
| **A2** *(new)* | — | **Who skips the demographics survey?** About 40% have no race or education recorded. Compare wear metrics between people who answered and people who didn't. | `01_cohort` |
| **B** | Figs 2–3 | Wear metrics by age, sex, race, Hispanic ethnicity, education, RUCA rurality, country, smoking. One OLS per covariate against a reference group, Bonferroni-corrected, plus one mutually adjusted model. ±device. | `02_demographics` |
| **C** | Figs 4–5 | Wellbeing (life satisfaction, feel worthwhile, happiness: Low/Medium vs High/Very High) instead of the paper's depression and anxiety measures, which OpenMHC lacks. Adjusted for demographics. ±device. | `03_wellbeing_conditions` |
| **D** | Figs 6–7 | Self-reported sleep disorder, cardiovascular disease, hypertension, diabetes, heart condition vs. those reporting none. One measurement per person, so OLS. **Dropped:** the paper's before/after-diagnosis analysis (OpenMHC has no diagnosis dates). | `03_wellbeing_conditions` |
| **E** | Table 3, Fig 8 | **Compliance-filter bias.** % of days removed by the ≥10 h/day filter, by group (sleep disorder vs. none first). Adaptive thresholds of 1–10 h: days retained by group, with a Wilcoxon test of residual wear differences. | `04_compliance_filters` |
| **E2** *(new, core)* | — | **OpenMHC task eligibility as a compliance filter.** For sleep disorder, systolic BP and age, compare who passes `label_validity` (enough wearable data near the label date) with who fails it, by demographics, device and sleep-disorder status. | `04_compliance_filters` |
| **E3** *(new)* | — | **Dropout.** Kaplan–Meier retention (first → last watch day) by group and device, plus a Cox model. Also, who the ≥30-day rule excludes. | `05_dropout` |
| **F** *(new)* | — | **Device and missingness for the simulated tiers.** Wear by watch generation and phone vs. watch ownership. Per-channel missingness on worn days. Missingness by hour of day (overnight charging gaps). Before/after an upgrade for the same person (person-level mixed model). Real wear masks from low-wear users at ~8, 12 and 16 h/day for Tier 3. | `06_device_tiers` |
| **G** *(new)* | — | **Is missingness informative?** Predict sleep disorder and age from wear features only vs. from demographics only. If wear patterns predict the label, tier degradation removes signal as well as quality, and Q1 must separate the two. | `07_informative_missingness` |

**Stretch goal:** the paper's five-way comparison of wear-handling methods (compliance filter, covariate adjustment, steps/hour normalization, propensity matching, adaptive threshold) on daily steps for sleep disorder vs. none. Propensity matching is lowest priority, since the paper's own run lost 93% of its data.

### Covariates: paper vs. OpenMHC

| Paper | OpenMHC | Notes |
| --- | --- | --- |
| Age, sex | `enrollment_info.birth_year`, `BiologicalSex` | Age at first data date |
| Race/ethnicity | `field_race` (multi-select), `field_ethnicity` (Hispanic) | Multi-race → "Multiple" |
| Income, insurance | **Not available** | RUCA rurality (`field_ruca_primary_mean`) as nearest SES proxy |
| Education | `field_education` | ⚠️ Integer codes 1–7 are undocumented in the release and public repo. Treated as ordinal codes until the mapping is found |
| Smoking, alcohol | `field_smokingHistory`, `field_alcohol` | Alcohol n=37 in XS, so smoking only |
| Depression/anxiety (COPE, EHR) | Wellbeing survey items | Different construct; stated as a limitation |
| EHR diagnoses with dates | Self-reported conditions, no dates | Cross-sectional only |
| Device | `user_device_info.json` (dated model intervals) | New. ~2/3 of watch intervals are "Unknown Model", kept as their own category |

## 3. Methods conventions

- **Models:** OLS (statsmodels) for one-row-per-person outcomes, mixed models with a per-person random intercept when a person contributes several rows (device periods, person-days). Significance at α = 0.05 with Bonferroni correction within each comparison, as in the paper.
- **"Not reported" kept as its own category** for every survey covariate, as the paper did with "skip".
- **Small cells:** groups under 20 participants are merged into "Other" or suppressed in outputs. This follows the paper's rule and keeps outputs safe under the data use agreement.
- **Dates** are shifted per participant (<1 year), so calendar year is approximate and cross-person date comparisons are not exact.

## 4. Implementation

```
src/q0/
  config.py      # dataset root, version, cache and results paths (one place to switch XS → full)
  extract.py     # HDF5 → person-day table (parallel; cached as parquet)
  cohort.py      # participant table: demographics, labels, validity, devices, split
  metrics.py     # person-level wear metrics (paper definitions + additions)
  stats.py       # group-comparison regressions, Bonferroni, small-cell rules
  groups.py      # covariate groupings and reference levels (coarse for XS, paper's for full)
  plots.py       # shared figure style and panel plots
  tables.py      # one-call loader used by every notebook
notebooks/
  01_cohort.ipynb ... 07_informative_missingness.ipynb
results/q0/<version>/   # aggregate tables and figures only
```

- **Heavy work in modules, analysis in notebooks.** Reading ~12,000 HDF5 files for the full release is too slow and fragile for notebook cells. `extract.py` runs once and caches the person-day table. Notebooks load the cache and run quickly.
- **Data stays out of the repo.** The dataset lives in `~/.cache/openmhc/data-<version>/` (see [`DATA_ACCESS.md`](DATA_ACCESS.md)). Person-level derived tables are cached in `~/.cache/openmhc/derived/<version>/`. Only aggregate results go in `results/`.

### Switching from XS to full

```bash
export MHC_VERSION=full                          # default: xs
export MHC_DATA_DIR=~/.cache/openmhc/data-full   # default: ~/.cache/openmhc/data-$MHC_VERSION
python -m src.q0.extract                         # rebuild the person-day cache (parallel)
jupyter lab                                      # rerun notebooks; outputs go to results/q0/full/
```

`config.py` checks `dataset_version.json` against `MHC_VERSION` and stops if they disagree.

**Q0 needs only** `hdf5/`, `labels/`, `splits/` and `processed/*.parquet`. The 15 GB `daily_hf` and 26 GB `minute_trajectory` stores are not used.

## 5. Open items

- [ ] Education code labels (`field_education` 1–7). Not in `ordinal_dictionary.json`, `label_types.json` or the label README (checked 2026-11-30). Ask the OpenMHC team or find the MHC survey codebook.
- [ ] Watch generation for "Unknown Model" intervals. In XS, unknown-model owners have a median of 5 watch step days, so "Unknown" mostly marks people who barely used the watch rather than a hardware tier. Hardware comparisons use the day-level generation and within-person upgrades instead.
- [ ] Confirm what `nonwear_vector` measures with the OpenMHC team before reporting it.

## 6. Limitations to state in the write-up

- XS sample sizes are small (sleep disorder: 79 positive of 496), so XS results are a pilot.
- Wellbeing items are not depression or anxiety measures, and conditions are self-reported without dates.
- Step-based wear undercounts wear while sedentary. The heart-rate sensitivity metric checks this.
- Saved tables suppress groups under 20 people, but executed notebooks display some smaller counts (for example, the condition counts in `03`). Clear notebook outputs before sharing them outside the team.
- Dropout censoring is approximate: dates are shifted by up to a year per participant, so anyone whose last watch day is within 365 days of the end of the release is treated as still wearing.
- The cohort is Apple-only and self-enrolled (77% male, 82% white in the full cohort), so it is not representative of the general population.
