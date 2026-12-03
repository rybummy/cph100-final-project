# Degradation Pipeline Plan (Q1–Q2 data)

**Status:** executed 2026-12-01. Results, deviations and hand-off: [`DEGRADATION_RESULTS.md`](DEGRADATION_RESULTS.md) · **Written:** 2026-12-01 · **Owner:** Ryan (pipeline) → Manal (ML)
**Deadline pressure:** write-up due 2026-12-03. Phases are ordered so that a usable subset of conditions exists after Phase 3, even if later phases slip.

## 1. Goal and scope

Produce **degraded copies of the same people's wearable data** for each simulated device tier. Manal's ML pipeline (`pipeline.py`, plus `src/baselines/`) will consume them unchanged or with a thin loader swap.

**In scope:**
- choosing the reference cohort
- calibrating degradation parameters from Q0
- applying the degradations
- writing the degraded data in formats the ML code already reads
- validating that the degraded data look like the real lower tiers

**Out of scope:** feature extraction for models, training, evaluation, bootstrap CIs, and the Q3 model comparison. Those belong to Manal's pipeline. The hand-off contract is in §8.

Why this design: comparing real device groups confounds data quality with who owns which device (Q0 finding 1). Holding people fixed and degrading their data isolates the effect of data quality.

## 2. Ground rules (apply to every task)

| Rule | Concretely |
| --- | --- |
| Data never enters the repo | Degraded data go to `~/.cache/openmhc/derived/full/degraded/`. Only aggregate tables and figures go to `results/degradation/`. |
| Small-cell suppression | Any saved table suppresses groups with n < 20 (`MIN_GROUP_N` in `src/q0/config.py`). |
| No outside APIs or LLMs | Everything runs locally. See `docs/DATA_ACCESS.md`. |
| Paths from env | Code uses `get_config()` (`MHC_VERSION`, `MHC_DATA_DIR`, `MHC_CACHE_DIR`). No hard-coded paths. |
| Remove, never add | Degradation only turns observed values into missing (NaN). It never invents data. If a person's real day already has less data than the target, it stays as is, and the achieved level is logged. |
| Deterministic | Every random draw is seeded from `(GLOBAL_SEED=2026, condition, user_id, date)`. Re-running gives byte-identical output. |
| Disk budget | **Only about 28 GB is free** (measured 2026-12-01). Copying the full data for every condition doesn't fit. See §6 for the storage design and §6.1 for batching. |

## 3. Inputs (verified on disk, 2026-12-01)

| Input | Location | Notes |
| --- | --- | --- |
| Minute-level data | `$MHC_DATA_DIR/hdf5/<user_id>.h5` | One dataset per day, shape `(19, 1440)` float32, with NaN for missing. Day attrs: `total_nonwear_minutes`, `nonwear_vector` (1440 uint8), `has_any_data` (19 bool), `minutes_nonzero_or_nan`, `missing_intervals`, `nonwear_intervals`. |
| Channel order | `src/q0/config.py` | `PHONE_CH=[0,1,2]`, `WATCH_CH=[3,4,5,6]` (steps, distance, **HR=5**, energy), `SLEEP_CH=[7,8]`, `WORKOUT_CH=9..18` |
| Person-day summary | `~/.cache/openmhc/derived/full/person_days.parquet` | Per day: `hr_hours`, `hr_minutes`, `*_hmask` (24-bit hour masks), `nonwear_minutes`, `sleep_recorded`, … |
| Real wear masks | `~/.cache/openmhc/derived/full/wear_mask_library.parquet` | 28,690 distinct 24-bit HR hour masks with columns `tier` (~8/12/16 h) and `days` (count). **There is no user_id**, so it is a distribution, not a person link. |
| Labels / validity / split | `$MHC_DATA_DIR/labels/labels_wide.parquet`, `label_validity.parquet`, `splits/sharable_users_seed42_2026.json` | Official split: 7,136 / 1,189 / 3,569 |
| Hourly HF dataset (Manal's format) | **Covers only 5,941 of 11,894 users** (release README), so it is used only as a **schema template**. Our hourly output is built from HDF5 for every reference participant. **Not yet extracted.** Archive at `~/Desktop/cph100data/full_data/archives/daily_hourly_hf_full.tar.gz` | `pipeline.py` reads `processed/daily_hourly_hf`, which has `values`/`mask` `(N, 19, 24)`, `user_id`, `date` and `n_valid_hours`. |
| Calibration targets | `results/q0/full/tables/06_*.csv` | See §5 |

## 4. Conditions to generate

| ID | Tier / factor | Operation (on each retained day of a reference participant) | Q |
| --- | --- | --- | --- |
| `T1_ref` | Recent watch (reference) | None (identity pass through the same code, as a control for pipeline artifacts) | Q1 |
| `T2_older` | Older watch, all three changes | `charge_gap` + `no_sleep` + `sparse_hr` | Q1 |
| `T2a_charge` | Charging gaps only | Remove watch-derived channels in sampled overnight hours (§5.1) | Q2 |
| `T2b_nosleep` | No sleep tracking only | Sleep channels 7–8 → NaN on all days | Q2 |
| `T2c_sparsehr` | Sparser HR only | Thin HR minute samples within worn hours (§5.3) | Q2 |
| `T3_16h` / `T3_12h` / `T3_8h` | Inconsistent wear | Apply a real wear mask from the library tier (§5.4) | Q1, Q2 |
| `T4_phone` | Phone only | Watch channels 3–6, sleep 7–8 and workouts 9–18 → NaN. Phone channels 0–2 kept. | Q1, Q2 |
| `floor` | Demographics only | **No data generated.** The ML pipeline simply drops wearable features. Listed so the hand-off is complete. | Q1 |

In total there are 10 data conditions plus the floor. The Q2 "each factor alone" design is covered: T2a/b/c isolate the older-watch components, and the T3 levels and T4 are single-factor by construction.

**Priority order if time runs short:** `T1_ref` → `T4_phone` → `T3_12h`, `T3_8h` → `T2_older` → the rest. Age is the main task (GO_NOGO.md), and T3 and T4 hit it hardest.

## 5. Calibration: where each parameter comes from

All targets come from aggregate Q0 tables. Phase 1 writes the final numbers to `results/degradation/params.json`, and the code reads only that file, never constants inlined in code.

### 5.1 `charge_gap` (older watch)
- **Target:** the hour-of-day HR coverage of **Gen 0–3** relative to **Series 6+** (`06_hour_of_day_profiles.csv`, columns `HR Gen 0-3` vs `HR Series 6+`). Example: at 00:00 the values are 0.42 vs 0.60.
- **Operation:** for each hour h, drop that hour with probability `p_h = 1 − cov_old(h) / cov_new(h)`, clipped to [0, 1]. Draws are per day, and an hour is dropped across all watch-derived channels together (3–6, 7–8, 9–18), because a watch on the charger records nothing.
- **Sanity target:** mean watch HR hours/day for the reference cohort should fall by about the Gen 0–3 vs Series 6+ gap: 15.8 vs 18.2 h/day in `06_channel_coverage_by_generation.csv`, about −2.4 h.

### 5.2 `no_sleep`
- **Default:** remove sleep channels 7–8 on all days. Older watches lacked native sleep tracking, which matches the README wording "no sleep tracking".
- **Alternative (parameter `sleep_keep_rate`):** keep sleep on a random 43/78 ≈ 55% of the days where it exists, matching real Gen 0–3 vs Series 6+ sleep-day rates (42.9% vs 77.7%). Implement it behind a flag; the default stays at full removal.

### 5.3 `sparse_hr`
- **Target:** HR samples per worn hour by generation. **This is not in the Q0 tables yet.** Phase 1 computes the median `hr_minutes / hr_hours` by watch generation from `person_days.parquet` joined with the day-level generation (`src/q0/cohort.py: device_by_day`). The overall median is 11.3 HR minutes per HR hour.
- **Operation:** within each observed HR hour, keep each observed HR minute with probability `r = density_old / density_new`. If r ≥ 0.95, report "no measurable HR sparsity difference" and drop `T2c` from the main results.
- Only channel 5 changes. Hourly HR means stay unbiased in expectation, which is the point: this tests resolution, not coverage.

### 5.4 `wear_mask` (inconsistent wear)
- **Source:** `wear_mask_library.parquet`, sampled within a `tier` with weight `days`.
- **Operation:** per day, draw a mask M (24 bits). For every hour where M=0, set watch-derived channels (3–6, 7–8, 9–18) to NaN. Phone channels 0–2 are untouched, because phone carry is independent of watch wear (Q0 finding 3).
- **Effective mask** = M AND the person's real observed hours. Log achieved worn hours per day. Expect achieved hours to sit somewhat below the nominal 16/12/8.
- **Why real masks:** they reproduce the finding that low-wear users lose overnight hours first (Q0 "For Q1": "drop overnight hours first"). `06_wear_mask_hour_profiles.csv` is the validation target.
- **Known limitation:** masks are drawn independently per day, because the library has no user link. Real low-wear users have person-level habits. State this in the write-up.

### 5.5 `phone_only`
- Remove channels 3–18 entirely.
- **Decision flagged:** in real data, sleep appears on 21.7% of phone-only days (iPhone bedtime or third-party apps), and workouts on 4.2%. Default: remove them, since the source can't be determined and it is the conservative choice. Optional flag `phone_keep_sleep=True` keeps sleep on a random 21.7% of nights. Record which setting each run used.

## 6. Output design (storage-aware)

### Measured sizes (2026-12-01, default reference cohort)

| Item | Size | Fits? |
| --- | --- | --- |
| Reference cohort | 1,982 people · 1.06 M retained days (1.95 M days in total) · largest person 3,911 days | — |
| Their original HDF5 (already on disk, read-only) | 19.3 GB | Already present |
| Free disk | **28 GB** | — |
| Released hourly dataset, all 11,894 people (`daily_hourly_hf`, step 0.1) | 4.4 GB extracted | Yes, once |
| One condition as a minute-level HDF5 copy (retained days) | ≈ 10 GB | **No**, not for 10 conditions |
| One condition as an hourly dataset, uncompressed Arrow | ≈ 2–3.9 GB (upper bound = 1.06 M days × 19 × 24 × float32 × values+mask) | 2–3 at a time |
| All 10 conditions hourly at once | ≈ 20–39 GB | **No** |
| One condition's `spec.parquet` | ≈ 20–60 MB (1.06 M rows of a few integer columns) | Yes, all 10 (< 1 GB) |

Hence the rule: **specs are permanent, and the large formats are temporary.**

### Layout

```
~/.cache/openmhc/derived/full/degraded/
├── reference_cohort.parquet          # user_id, split, task validity flags, inclusion metrics
├── params.json                       # copy of results/degradation/params.json used for this build
└── <condition>/
    ├── spec/part-<shard>.parquet     # PERMANENT. One row per (user_id, date): drop-hour masks per channel group,
    │                                 #   HR thinning seed, achieved watch hours, nonwear original/recomputed
    ├── _SUCCESS                      # written only after every shard of this condition finishes
    └── hourly/                       # TEMPORARY. HF dataset, same schema as processed/daily_hourly_hf.
                                      #   Built for at most 2 conditions at a time, deleted after the ML run
```

- **`spec/`** is the source of truth. Applying it to the original HDF5 reproduces each degraded day exactly, so any large format can be deleted and rebuilt within minutes.
- **`src/degrade/io.py: load_day(user_id, date, condition) -> (x[19,1440], attrs)`** applies the spec on the fly. `src/baselines/linear_features.py` already reads one person at a time, so it should switch to `load_day`. **No minute-level copies are written** (the earlier `linear_ready/` tree is dropped).
- **`hourly/`** is Manal's interface. Workflow: `materialize C` → Manal runs the ML on C → `evict C` → next condition. Use `float32` values. If the released schema allows a `bool`/`uint8` mask, use it: that halves the size.

### 6.1 Batching and resource limits

The machine has 25.8 GB of RAM and 10 cores. The largest person's full minute array is about 430 MB, so whole-cohort or whole-person arrays must never be loaded at once.

| Concern | Rule |
| --- | --- |
| **Unit of work** | One **shard** = about 100 participants (around 20 shards), with a fixed assignment stored in `reference_cohort.parquet` (`shard` column). Each worker processes one shard and writes `spec/part-<shard>.parquet` (or an hourly shard). |
| **Memory** | Inside a shard, read **one day at a time** (`f[date][()]`, as `linear_features.py` already does). Never stack a person's days in minute resolution. Buffer output rows and flush every 50k rows. Target < 1.5 GB per worker. |
| **Workers** | `min(6, cores − 2)`. 6 × 1.5 GB stays well below RAM and leaves headroom for the OS and the IDE. Configurable with `--workers`. |
| **Disk guard** | Before each shard: estimate the shard's output size (rows × bytes/row) and check free space. **Abort the condition if free space after writing would drop below 5 GB.** Log free space at the start and end of each condition. |
| **Atomic writes** | Write to `part-<shard>.parquet.tmp`, then rename. `_SUCCESS` is written only after all shards finish. |
| **Resume** | Re-running skips shards whose final file exists. `--force` rebuilds. A crash or Ctrl-C costs at most one shard per worker. |
| **I/O** | HDF5 files are opened read-only, one per worker at a time. Never open the same file in two processes for writing (none are written). |
| **Hourly export** | Build per shard (`hourly/shard-<k>/` via `Dataset.from_generator`), then `concatenate_datasets` once at the end, or hand Manal the shard list. Peak disk during export = one condition. |

### 6.2 Disk housekeeping

- **2026-12-01:** deleted `minute_trajectory_full.*` (19 GB; only used for forecasting tasks, and can be downloaded again). Free disk is now **≈ 46 GB**. The 28 GB budget figures above are therefore conservative. The ≤ 2-conditions-materialized rule still holds: LSM-2 will need room later.
- **Keep `daily_hf_full.*` (8.2 GB compressed).** It is reserved for the later LSM-2 step, which likely needs minute-level input in this format. It expands to about 100–500 GB, so it can't be extracted on this laptop; plan to extract it on the GPU machine. Degraded minute-level input for LSM-2 would come from `load_day` (§6), not from `daily_hf`.
- **The pipeline never deletes anything outside `degraded/`.**

### Recomputed attributes

### 6.3 Recomputed attributes
After degradation, the attrs `total_nonwear_minutes`, `nonwear_vector`, `has_any_data` and `minutes_nonzero_or_nan` **must be recomputed**. Otherwise downstream wear filters see the original wear.
- **Blocking check:** first reverse-engineer OpenMHC's nonwear definition. On undegraded days, the recomputed `total_nonwear_minutes` must equal the stored value on ≥ 99% of days, or the plan documents the residual.
- Store both `nonwear_original` and `nonwear_degraded` in `spec.parquet`.

> ⚠️ **Hand-off issue for Manal:** the OpenMHC Linear cohort keeps only days with nonwear ≤ 720 min (≥ 12 h wear). Under `T3_8h` almost every degraded day fails that filter, so participants end up with **0 retained days**. Two valid evaluation choices:
> - **(a)** apply the filter to degraded data, so losing days is part of the tier effect;
> - **(b)** select days on the *original* nonwear, then degrade, so it measures quality loss at fixed days.
>
> The spec supports both. **Recommend reporting (b) as the main result and (a) as a sensitivity analysis.** This is the ML owner's call; flag it in the hand-off message.

## 7. Reference cohort

**Definition (default; thresholds live in `params.json`):** participants who meet all of the following:
1. have a valid label for age **or** sleep disorder (`label_validity.parquet`)
2. have ≥ 7 retained days (nonwear ≤ 720)
3. have median HR hours ≥ 14 on retained days
4. carry a phone on ≥ 50% of retained days, so `T4_phone` has phone data to keep

| Variant | Age valid (test n) | Sleep valid (test n) |
| --- | --- | --- |
| **Default:** ≥7 days, HR median ≥14 h | **1,980 (621)** | **1,505 (489)** |
| Stricter: HR median ≥16 h | 1,218 (383) | 911 (296) |
| Strictest: HR ≥16 h and sleep on ≥50% of days | 698 (223) | 516 (173) |

These counts were checked 2026-12-01 on full data. The phone ≥50% criterion is applied in all rows.

- **Why the default is lenient:** the sleep-disorder base rate is about 15.7%, so the strictest variant leaves about 27 positive cases in test, too few for AUPRC CIs. A 14 h cut-off matches the mean HR hours/day of real Series 4–5 owners (14.4 h; `06_wear_by_watch_generation.csv`). Series 6+ owners average 17.0 h. Report the stricter variant as a sensitivity analysis if time allows.
- **Why "recent watch" is not a filter:** 70% of watch owners have "Unknown Model" (Q0 finding 8), so a generation filter would leave a few hundred people. Data quality is the operational definition of the reference tier. Say this in the write-up.
- **All splits are degraded** (train/val/test). This supports the README plan of training on T1 and testing on every tier, and optionally retraining on degraded tiers.
- **Save:** `reference_cohort.parquet` (person-level, stays in the cache). Also save `results/degradation/reference_cohort_summary.csv` with aggregate demographics vs the full valid-label cohort, by sex, age <50/50+, race (n≥20 only), and split.

## 8. Hand-off contract to the ML pipeline

What Manal's code receives, per condition `c`:

| Artifact | Contract |
| --- | --- |
| `degraded/<c>/hourly/` | **Exists only while materialized** (§6, at most 2 at a time). Loads with `datasets.load_from_disk`. Same columns, dtypes and shapes as `processed/daily_hourly_hf`, and the same `user_id`/`date` rows as `T1_ref`. Rows are removed only if option (a) filtering is applied at load time, never during the build. |
| `degraded/reference_cohort.parquet` | The participant universe for every condition. **All conditions share exactly the same `user_id` set.** |
| `load_day(...)` | For minute-level consumers such as `src/baselines/linear_features.py`. |
| `results/degradation/params.json` | Parameters and the code git SHA, cited in the write-up |

Known adapter work on the ML side (Manal's, listed so it isn't forgotten):
- `pipeline.py` hard-codes the XS split filename (`..._xs.json`) and `MIN_CELL=5`. Both need updating for full data and the n≥20 rule.
- Floor condition = demographics-only features.
- `linear_features.build()` caches to `cfg.cache_dir/linear_features.parquet`. **Set `MHC_CACHE_DIR` per condition**, or every condition will silently reuse T1's cached features.

## 9. Phases and tasks

Each task lists **Do / Output / Done when**. Tasks are meant to be executed in order; ones marked ∥ can run in parallel.

### Phase 0: Setup (≈30 min)
- **0.1 Extract the hourly HF dataset.**
  - Do: `tar -xzf ~/Desktop/cph100data/full_data/archives/daily_hourly_hf_full.tar.gz` into `~/.cache/openmhc/data-full/processed/`. Check free disk first.
  - Output: `processed/daily_hourly_hf/`.
  - Done when: it loads, and the schema (column names, `values` shape, mask convention 1=observed vs 1=missing) is written into the header docstring of `src/degrade/hourly.py`.
- **0.2 Skeleton.**
  - Do: create `src/degrade/{__init__,params,cohort,ops,spec,io,hourly,validate}.py` and `tests/test_degrade_ops.py`.
  - Done when: `python -m pytest tests/test_degrade_ops.py` runs. Tests use **synthetic** arrays only, never real data.

### Phase 1: Calibration (≈1.5 h)
- **1.1 Nonwear definition (blocking).**
  - Do: implement `recompute_attrs(x) -> attrs` and compare against stored attrs on about 2,000 random real days.
  - Done when: it matches on ≥ 99% of days, or the mismatch is documented in `params.json["nonwear_note"]`.
- **1.2 HR density by generation** ∥.
  - Do: compute `hr_minutes/hr_hours` by day-level watch generation (n≥20).
  - Output: `results/degradation/hr_density_by_generation.csv`.
- **1.3 Write `params.json`** with:
  - the per-hour `p_h` (§5.1)
  - the HR keep rate r (§5.3)
  - mask library tier weights (§5.4)
  - cohort thresholds (§7)
  - `GLOBAL_SEED`
  - flags `sleep_keep_rate`, `phone_keep_sleep`
  - Done when: every number cites its source table in an adjacent `"_source"` key.

### Phase 2: Reference cohort (≈30 min)
- **2.1** Do: implement `cohort.build_reference()` (§7). Output: `reference_cohort.parquet` and `results/degradation/reference_cohort_summary.csv`. Done when: the counts match §7's table within ±1% (if not, explain why).

### Phase 3: Degradation ops and specs (≈2 h)
- **3.1 Pure ops** in `ops.py`: `charge_gap`, `no_sleep`, `sparse_hr`, `wear_mask`, `phone_only`, and `compose`.
  - Signature: `(x: float32[19,1440], rng, params) -> (x_degraded, log: dict)`. No I/O.
  - Unit tests check that:
    - (i) the output NaN set ⊇ the input NaN set (remove-only);
    - (ii) phone channels are unchanged in every op except none;
    - (iii) the same seed gives identical output;
    - (iv) `T1` is the identity;
    - (v) `wear_mask` worn hours ≤ the mask's hours;
    - (vi) `sparse_hr` with r=1 is the identity.
- **3.2 Spec builder.**
  - Do: implement `spec.build(condition)` with the shards, workers, day-at-a-time reads, atomic writes and resume from §6.1. It writes `<c>/spec/part-*.parquet` and then `_SUCCESS`.
  - Test resume: kill a run mid-way, re-run, and confirm the result matches a clean build.
  - Done when: all 10 specs exist and `load_day` for `T1_ref` returns arrays bitwise equal to the original HDF5.

### Phase 4: Materialize, one condition at a time (≈1–2 h, mostly compute)
- **4.1** `python -m src.degrade.hourly materialize --condition C`.
  - Writes `<c>/hourly/` in Manal's schema, shard by shard (§6.1).
  - Refuses if two conditions are already materialized, or if the disk guard fails.
  - Start with `T1_ref` and **record the actual size per condition** in `results/degradation/storage.csv`. This replaces the 2–3.9 GB estimate in §6.
- **4.2** `python -m src.degrade.hourly evict --condition C` deletes `<c>/hourly/` only and never touches `spec/`.
  - Cycle: materialize → ML run → evict, following the priority list in §4.
- **4.3** Rebuild check: evict `T1_ref`, materialize it again and confirm a byte-identical checksum. This proves eviction is safe.

### Phase 5: Validation (≈1.5 h): does degraded data look like the real lower tier?
Recompute Q0-style metrics on each degraded condition and compare against the real-tier target:

| Check | Degraded condition | Real target (Q0 table) | Pass if |
| --- | --- | --- | --- |
| HR hours/day | `T2a_charge` | Gen 0–3 mean, `06_channel_coverage_by_generation` | Within ±0.5 h of (reference − 2.4 h) |
| Hour-of-day HR coverage | `T2a_charge` | `06_hour_of_day_profiles` Gen 0–3 shape | Correlation ≥ 0.9 across 24 hours |
| Sleep-day rate | `T2b_nosleep` | 0% (default) | Exact |
| HR min/hour | `T2c_sparsehr` | Gen 0–3 density from 1.2 | Within ±5% |
| Hour profile of worn hours | `T3_*` | `06_wear_mask_hour_profiles` | Correlation ≥ 0.9; report achieved mean h/day |
| Watch channels present | `T4_phone` | 0% | Exact |
| Phone channels | All | Identical to `T1_ref` | Exact |
| Retained days under ≤720 filter | All | — | Report only (feeds the §6 hand-off decision) |
| Who loses most data | All | — | Achieved-data loss by sex, age <50/50+, race (n≥20) — Q0 "For Q1" asks for these groups |

- Output: `results/degradation/validation.csv` and `results/degradation/figures/{hour_profiles,hours_per_day_by_condition}.png`.
- Done when: every row has a pass/fail and failures are either fixed or explained in §11.

### Phase 6: Hand-off (≈30 min)
- Do: write `docs/DEGRADATION_RESULTS.md` with the conditions built, validation table, cohort summary, storage paths, the §6 filtering decision, and the known adapter work from §8. Message Manal.
- Done when: Manal can run one condition end-to-end by changing only the data path and `MHC_CACHE_DIR`.

**Total ≈ 8 h of work.** If Dec 2 runs out, ship Phases 0–4 for the priority conditions (T1, T4, T3_12h, T3_8h), plus the validation rows for those conditions.

## 10. Agent execution notes

- Execute phases in order. Within a phase, run tasks marked ∥ in parallel.
- **Never** print, log or save person-level rows to the terminal or the repo. Print only aggregates with n≥20.
- Before writing anything over 1 GB, print the estimated size and the free disk space.
- On any "Done when" failure, stop and report the failure and the measured numbers. Don't loosen thresholds silently.
- Run with: `MHC_VERSION=full python -m src.degrade.<module> [--condition C] [--force]`. Every module should be idempotent: skip existing outputs unless `--force` is passed.
- Record the git SHA and `params.json` hash in every output's metadata.

## 11. Open decisions and limitations

| # | Item | Default | Who decides |
| --- | --- | --- | --- |
| D1 | Wear filter applied before or after degradation (§6) | Report both; (b) is the main result | Manal / joint |
| D2 | Older watch removes all sleep vs 55% of nights | All | Ryan |
| D3 | Phone-only keeps phone-sourced sleep (21.7%) | Remove | Ryan |
| D4 | Reference strictness (HR ≥14 vs ≥16 h) | ≥14 main, ≥16 sensitivity | Ryan |
| L1 | Wear masks are drawn per day, independently; there are no person-level habits | — | Write-up limitation |
| L2 | Random masks ignore health-driven missingness. Q0 finding 7: sleep-disorder participants wear the watch overnight more, so degradation also removes some label signal | — | Write-up limitation |
| L3 | The reference tier is defined by data quality, not hardware (70% unknown model) | — | Write-up limitation |
| L4 | Degradation simulates the data of older or no watches, not their sensor accuracy | — | Write-up limitation |
