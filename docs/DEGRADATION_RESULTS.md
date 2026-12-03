# Degradation Pipeline Results (Q1–Q2 data)

**Built 2026-12-01** on the full OpenMHC release, following [`DEGRADATION_PLAN.md`](DEGRADATION_PLAN.md). **All 19 validation checks pass.** The degraded data are ready for Manal's ML pipeline (§6).

| What | Where |
| --- | --- |
| Code | `src/degrade/`: `params.py` → `cohort.py` → `build.py` → `validate.py`; `ops.py` holds the pure operations. Tests: `tests/test_degrade_ops.py` (synthetic data only). |
| Aggregate results (repo) | `results/degradation/`: `params.json`, `validation.csv`, `reference_cohort_summary.csv`, `loss_by_group.csv`, `figures/` |
| Degraded data (local only) | `~/.cache/openmhc/derived/full/degraded/` (§5) |

**To rerun everything** (about 15 min on a laptop, using the `openmhc` conda env):

```bash
export MHC_VERSION=full
python -m src.degrade.params                       # Phase 1  calibration -> params.json
python -m src.degrade.cohort                       # Phase 2  reference cohort
python -m src.degrade.build spec                   # Phase 3  specs for all conditions (~7 min)
python -m src.degrade.build materialize --condition T1_ref   # Phase 4  hourly dataset (~2.5 min)
python -m src.degrade.validate --rebuild-check     # Phase 5  checks + figures
python -m tests.test_degrade_ops                   # unit tests
```

## 1. Conditions

The same **1,971 people and 1,049,422 days** appear in every condition. Means are per participant.

| Condition | What changes | HR hours/day | HR hours lost | Days passing 12 h filter* |
| --- | --- | --- | --- | --- |
| `T1_ref` | Nothing | 16.8 | 0 | 99.7% |
| `T2_older` | Charging gaps + no sleep + sparser HR | 14.7 | 2.1 | 90.1% |
| `T2a_charge` | Overnight hours dropped (up to 43% at 03:00–04:00) | 14.7 | 2.0 | 90.4% |
| `T2b_nosleep` | Sleep channels removed | 16.8 | 0 | 99.7% |
| `T2c_sparsehr` | 81% of HR minutes kept | 16.7 | 0.1 | 99.5% |
| `T3_16h` | Real ~16 h/day wear masks | 12.6 | 4.2 | 78.6% |
| `T3_12h` | Real ~12 h/day wear masks | 9.6 | 7.2 | 50.7% |
| `T3_8h` | Real ~8 h/day wear masks | 6.2 | 10.6 | 18.1% |
| `T4_phone` | All watch channels removed; phone kept | 0 | 16.8 | 4.0% |
| `floor` | Demographics only (no data; the ML pipeline drops wearable features) | — | — | — |

\*Share of a person's days with recomputed non-wear ≤ 720 min, averaged over people. This only matters if the filter is applied **after** degradation (§6, D1).

Day-weighted means, as plotted in `figures/hours_per_day.png`, are slightly higher (T1 18.2 h) because people with many days wear the watch longer.

The plan said 10 data conditions. There are 9; the plan miscounted.

## 2. Validation (`results/degradation/validation.csv`)

**Integrity (all pass):**
- Every condition has identical (user, date) rows.
- Phone channels are unchanged in every condition.
- `load_day` reproduces the stored spec metrics on 1,350 sampled day-conditions.
- Rebuilding a batch of the spec, and evicting and rebuilding the hourly dataset, both give identical output (md5 `8316a704…`).
- **Our `T1_ref` hourly export equals the released `daily_hourly_hf` exactly** on 20,000 sampled rows (values and mask), and every row we wrote exists in the release.

**Calibration against real device tiers (all pass):**

| Check | Measured | Target |
| --- | --- | --- |
| HR hours/day lost to charging gaps (T2a, day-weighted) | 2.26 h | 2.43 ± 0.5 h (Gen 0–3 vs Series 6+) |
| Hour-of-day HR profile vs real Gen 0–3 | r = 1.00 | ≥ 0.9 |
| HR minutes per HR hour (T2c, T2) | 10.0 | 10.02 ± 5% (real Gen 0–3; reference is 12.3) |
| Hour-of-day profile vs real wear-mask library (T3 16/12/8 h) | r = 0.993 / 0.999 / 0.996 | ≥ 0.9 |
| Days with sleep (T2b, T2) / with watch data (T4) | 0% / 0% | 0% |

The T2a profile match is close to true by construction, because the drop probabilities come from those same profiles. It confirms the implementation, not the realism of the model.

**Achieved wear in T3 is below the nominal tier** (13.5 / 10.3 / 6.6 h vs 16 / 12 / 8 h, day-weighted). That's because degradation only removes data: a mask can't restore an hour the person didn't wear. Report tiers by their achieved hours.

![Hour-of-day profiles](../results/degradation/figures/hour_profiles.png)

## 3. Reference cohort (`reference_cohort_summary.csv`)

**Who's included:** participants with a valid age or sleep-disorder label, at least 7 retained days, a median of at least 14 HR hours/day, and phone data on at least half of their days. A **retained day** is a row of OpenMHC's released hourly dataset, which applies OpenMHC's own day filter. That dataset covers only 5,941 users, so the cohort is limited to them.

| | Reference | All valid-label |
| --- | --- | --- |
| People | 1,971 | 5,780 |
| Age task (test split) | 1,969 (614) | — |
| Sleep task (test split) | 1,494 (482) | — |
| Mean age | 45.2 | 41.7 |
| Female | 24.5% | 19.7% |
| Sleep disorder prevalence | **21.2%** | 15.7% |
| Known watch generation | 65% | 28% |

**The reference cohort is not a random sample.** It is older, has more women, and has more people with a sleep disorder. People with sleep disorders wear the watch overnight more (Q0 finding 7), so they are more likely to pass the HR ≥ 14 h cut. Evaluations should compare tiers within this cohort, which is the point of the design, and not compare it with the paper's numbers.

## 4. Findings worth knowing before modeling

1. **T2b and T2c barely change the hourly data.**
   - Hourly HR is a mean over the minutes that have readings, so thinning HR minutes (T2c) only matters when a whole hour empties: −0.1 h/day.
   - Removing sleep (T2b) leaves HR untouched.
   - Expect T2 ≈ T2a for hourly models. T2b and T2c effects can only show up in features that use sleep or minute-level HR (e.g. LSM-2).
2. **If the 12 h wear filter is applied after degradation, it drops days unequally.** Under `T3_8h`:
   - women keep 12.5% of days vs 19.6% for men;
   - people aged 50+ keep 14.3% vs 20.4% for under 50;
   - people with a sleep disorder keep 15.1% vs 18.4% for those without.

   The cause: OpenMHC's non-wear rule counts phone activity as wear, and men and younger people carry their phones more (Q0 finding 3). The loss of HR hours itself is nearly identical across groups (10.4–11.1 h). See `loss_by_group.csv`.
3. **Under `T4_phone`, only 55% of people keep at least one day that passes the 12 h filter** (4% of days). With the filter applied after degradation, phone-only evaluation loses almost half the cohort.

## 5. Storage (measured)

| Path under `~/.cache/openmhc/derived/full/degraded/` | Size | Lifetime |
| --- | --- | --- |
| `spec.parquet` (9,444,798 rows: all conditions × days) | 91 MB | Permanent; the source of truth |
| `reference_cohort.parquet`, `retained_days.parquet`, `params.json` | 2 MB | Permanent |
| `hourly/T1_ref/` | 4.06 GB | Temporary; currently materialized |

- Each condition's hourly dataset is **about 4.1 GB** (the plan estimated 2–3.9 GB) and takes about 2.5 min to build. At most 2 are kept at once (`build materialize` refuses a third).
- Free disk after the build is 62 GB.
- Also extracted for this step: the released `processed/daily_hourly_hf` (4.4 GB), used as the format template and for the equality check.

## 6. Hand-off to the ML pipeline

**Per condition:**

```bash
python -m src.degrade.build materialize --condition T3_8h    # writes degraded/hourly/T3_8h
python -m src.degrade.build status                           # what is materialized, free disk
python -m src.degrade.build evict --condition T3_8h          # after the ML run
```

- **Hourly consumers** (`pipeline.py`): `datasets.load_from_disk(".../degraded/hourly/<C>")` has the release schema (`values`, `mask` (19×24, mask 1 = missing), `user_id`, `date`, `n_valid_hours`) plus `nonwear_minutes`, which is recomputed on the degraded day.
- **Minute-level consumers** (`src/baselines/linear_features.py`, LSM-2): `from src.degrade.build import load_day, iter_person`.
- **Participant universe:** `degraded/reference_cohort.parquet`, which includes split, label validity, and demographics for subgroup reporting.

**Decisions and adapter work for the ML owner:**
- **D1: when to apply the wear filter.** Every row is a day OpenMHC already retained on the original data, so using all rows = plan option (b), the recommended main analysis. Filtering `nonwear_minutes <= 720` = option (a), a sensitivity analysis, which removes days unequally (§4.2).
- **`pipeline.py` needs edits for full data:**
  - it hard-codes the XS split file `sharable_users_seed42_2026_xs.json`;
  - it uses `MIN_CELL = 5`, but the project rule is n ≥ 20;
  - it infers watch channels from phone-only users, which don't exist in the reference cohort. Use `src/q0/config.py` `WATCH_CH` instead.
- **`linear_features.py`:**
  - set `MHC_CACHE_DIR` per condition, or switch it to `iter_person`;
  - its sleep zero→NaN rule (joint, asleep < 180 min) differs slightly from OpenMHC's per-channel rule (0 < minutes < 180), which `ops.to_hourly` reproduces exactly. This is pre-existing and minor.
- **Floor:** demographics-only features, with no data needed.

## 7. Defaults used (plan §11)

| Decision | Default used |
| --- | --- |
| D2: older watch sleep | All sleep removed |
| D3: phone-only sleep | Removed |
| D4: reference strictness | HR ≥ 14 h (the ≥ 16 h sensitivity analysis was not built) |

Missing data use the native HDF5 codes: hours dropped inside a day become 0, and channels removed for the whole day become NaN. This is how real lower-tier days are stored, so OpenMHC's processing treats them identically.

**Limitations (from the plan):**
- L1: wear masks are drawn independently per day;
- L2: random degradation ignores health-driven missingness;
- L3: the reference tier is defined by data quality, not hardware;
- L4: degradation changes data availability, not sensor accuracy;
- new: charging gaps are drawn hour by hour, so they aren't contiguous blocks.
