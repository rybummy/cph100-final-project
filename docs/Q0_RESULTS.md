# Q0 Results: OpenMHC Full Release

**Dataset:** OpenMHC full release: 11,894 participants and 2,822,500 person-days (revision 2026-11-01). The XS pilot (593 participants, all of them included in the full release) is summarized at the end. Its findings were checked against the 11,301 full-release participants who are **not** in XS.

Methods: [`Q0_PLAN.md`](Q0_PLAN.md). Tables and figures: `results/q0/full/` (write-up candidates in `results/q0/full/writeup_figures/`). Notebooks `notebooks/01`–`07` show full-release outputs. To rerun: `MHC_VERSION=full python -m src.q0.extract`, then execute the notebooks with `MHC_VERSION=full` (`MHC_VERSION=xs` runs the same code on the XS pilot).

**Reading the tests.** Every comparison is a group against its covariate's reference group:

- Age: 60–69
- Sex: female
- Race: White
- Education: code 5
- Rurality: metro core
- Country: US

p_bonf is Bonferroni-corrected within that covariate, as in Hurwitz et al. Notebook 02 runs 387 tests: 110 pass p_bonf < 0.05 and 113 pass a Benjamini–Hochberg FDR < 0.05 across all of them (`q_fdr` column in `02_demographics_wear.csv`).

## Data check (2026-11-30)

- All 53 release files we use match their Dataverse MD5 checksums. This covers the 5 HDF5 archive parts, labels, splits, processed files, metadata and the hourly archives. Minute-level and daily_hf archives were downloaded but are not used by Q0.
- There are 11,894 HDF5 files. The same 11,894 IDs appear in `labels_wide.parquet`, `label_validity.parquet`, `enrollment_info.json`, `user_device_info.json` and the split file.
- The split is 7,136 / 1,189 / 3,569, the same as the OpenMHC paper.
- Device names: one model, "iPhone 16e", was unrecognized and is now classed as 2020+.
- **70% of watch owners (6,485 people) have only "Apple Watch Unknown Model".** Generation results below describe the minority with a known model (see finding 8).

## Headline findings

1. **The biggest inequity is in who gets into the cohort, and it has two stages that pull in opposite directions.**
   - Only 2,359 of 11,894 participants (20%) reach the analytic watch cohort (≥30 days of watch steps). 62% ever had a watch.
   - *Ownership:*
     - Men are more likely than women to own a watch (69% vs 56%, OR 1.76).
     - People aged 20–49 are more likely to own one than people aged 60–69 (OR 1.5–1.7).
     - Asian participants are less likely than White participants (OR 0.77). The estimate for Black participants is not significant (OR 1.37, 95% CI 0.99–1.90).
     - Education code 7 is less likely than code 5 (OR 0.70).
   - *Among owners, reaching 30 days:*
     - Men are *less* likely than women (OR 0.56).
     - Younger owners are far less likely than those aged 60–69 (OR 0.20 for 20–29, 0.28 for 30–39).
     - Education code 7 is *more* likely (OR 1.64).
   - The groups most likely to own a watch are the least likely to keep using it.
2. **Inside the watch cohort, demographic wear gaps are small, but some are real.**
   - *Age:* people aged 30–59 log 0.7–0.9 fewer h/day of watch steps and 1.2–1.4 fewer h/day of heart rate than people aged 60–69 (p_bonf < 0.05). After adjusting for watch generation and first-data year, the step-hour gap remains only for ages 50–59 (−0.76 h, p_bonf 0.006). The heart-rate gaps remain for ages 30–59.
   - *Sex:* men and women log the same hours per day (+0.2 h, ns), but men wear the watch on 3.6 points fewer days (p_bonf 0.02, still 0.04 after device adjustment).
   - *Race and ethnicity:* no significant difference.
     - Black participants wore the watch on 8.4 points fewer days (p_bonf 0.25 unadjusted, 0.05 after device adjustment), but only 47 Black participants are in the cohort. Treat this as underpowered, not as no effect.
     - Asian participants: −0.6 h/day, ns. Hispanic participants: +0.1 h/day, ns.
   - *Rurality and education:* no significant difference.
   - *Survey non-response:* people who didn't answer a demographic item wear the watch *more* (+0.5 to +2.2 h/day). Most of this goes away after device and era adjustment, so it reflects which era and device people enrolled with.
3. **Phone carry gaps are larger and survive adjustment, and they replicate the XS pilot on held-out participants.**
   - In the 11,301 non-XS participants, men carry their phone +0.62 h/day longer than women (95% CI 0.38–0.86; +0.30 after device and era adjustment).
   - People aged 50+ carry it 1.12 h/day *less* (CI −1.33 to −0.91; −1.07 after adjustment).
   - Phone and watch disagree. Older people log *more* watch heart rate and *less* phone carry; men carry the phone longer but wear the watch on fewer days. Which device a model is trained on changes who looks "compliant".
4. **Retention.**
   - 49% of watch owners are still recording at day 30 and 24% at day 365. Phone retention is nearly the same.
   - Cox model hazard ratios:
     - age 50+: 0.69 (0.65–0.73)
     - skipped the demographics survey: 1.62
     - each later first-data year: 1.14
     - Sex was not significant after adjustment (HR 1.03).
   - People with a sleep disorder stay longer: 48% are still recording at day 90, vs 37% of those without.
5. **The label-validity filter decides who is in the prediction cohort, but on full data it barely shifts the labels.**
   - It keeps 44% of sleep-disorder labels, 41% of systolic BP labels and 48% of age labels.
   - It removes:
     - people without a watch (OR 0.06)
     - people with sex not reported (OR 0.19)
     - survey skippers (OR 0.43)
     - Asian participants (OR 0.77)
     - owners of an unknown-model watch (OR 0.28)
   - Valid-label cohorts are 90% watch owners (vs 37% for invalid labels) and 76% male (vs 62%).
   - Label shifts are small:
     - Sleep-disorder prevalence is 15.7% valid vs 14.3% invalid (p = 0.06).
     - Systolic BP doesn't differ (120.7 vs 120.9 mmHg).
     - Mean age is 43.0 vs 40.9 (p < 0.001).
   - The XS label shifts (prevalence 16→20%, BP 119→116) **did not replicate**.
6. **The ≥10 h/day filter is not differential for sleep disorder.**
   - It removes about 40% of a typical participant's watch days: 38.9% for people with a sleep disorder vs 41.7% without, and 40.7% for men vs 41.6% for women.
   - Pooled over all days, it removes 18.6%. That figure is lower because people with many days, who tend to wear the watch longer, dominate it.
   - Either way, the result matches XS. With adaptive thresholds of 1–10 h, people with a sleep disorder keep a slightly higher share of wear hours (median +0.15 to +0.59 h; p 0.03–0.10, none significant after correcting for 10 thresholds). There was no difference by sex or age 50+.
7. **Missingness is informative, but less than XS suggested.**
   - After adjusting for age and sex, people with a sleep disorder have overnight heart rate on +7.8 points more watch days and sleep data on +8.0 points more days (both p_bonf < 0.001). How much they wear the watch doesn't differ.
   - Wear features alone (when and how much data exist, with no sensor values) give:
     - sleep disorder: AUROC 0.57 on all labels and 0.60 on valid labels (shuffled baseline 0.51). XS gave 0.68, which was optimistic.
     - age: R² 0.09–0.12.
   - Adding wear features to demographics raises age R² from 0.09 to 0.16–0.19. Overnight wear and sleep tracking carry the sleep-disorder signal.
   - Degrading wear in Q1 removes a small amount of label signal as well as data quality.
8. **Hardware.**
   - The same people log watch steps for 11.0 h/day but phone steps for 8.6 h/day.
   - Overnight heart-rate coverage bottoms out at 40% of worn days at 03:00, vs a peak of 83%.
   - Within person (677 participants with ≥2 known generations), a Series 6+ logs +1.15 h/day of heart rate and +0.42 h/day of steps compared with a Series 4–5.
     - These come from a random-intercept model on daily data, so the confidence intervals are too narrow. Read them as effect sizes, not exact precision.
   - "Unknown model" owners are mostly short-term users: Cox HR 9.9 for stopping and 23% still recording at day 90, vs about 90% for any known model. "Unknown" marks how much data someone has, not a hardware tier. Results by watch generation describe long-term users only.

## XS pilot vs full release

| XS finding | Full release |
| --- | --- |
| Men own watches more often (OR 2.0) | Replicated (OR 1.76) |
| Age 50+ less likely to own a watch, but far more likely to reach 30 days and stay | Replicated (30-day OR 0.20–0.36 for under 50 vs 60–69; Cox HR 0.69) |
| Survey skippers drop out faster (HR 1.44) | Replicated (HR 1.62) |
| No demographic watch-wear gaps in the cohort | Partly overturned: age (30–59) and sex (% of days) gaps appear with more power. Race is still not significant but underpowered for Black and Asian groups |
| Phone: men carry longer, age 50+ less | Replicated on held-out participants (+0.62 h and −1.12 h) |
| Validity filter shifts labels (sleep prevalence +4 points, SBP −3 mmHg) | **Not replicated** (prevalence +1.4 points, p = 0.06; SBP no difference) |
| 10 h filter not differential for sleep disorder | Replicated |
| Sleep disorder → more overnight wear and sleep tracking | Replicated (+8 points each) |
| Wear-only AUROC 0.68 for sleep disorder | Smaller: 0.57–0.60 |
| Newer watches record more | Replicated within person (+1.15 h heart rate) |

## For Q1

- The wear-mask library is at `~/.cache/openmhc/derived/full/wear_mask_library.parquet`. It holds real heart-rate hour masks at about 8 h (82k days), 12 h (155k days) and 16 h (341k days) per day, from about 2,300 participants. It stays outside the repo because it is derived from participant data. Hour profiles are in `results/q0/full/tables/06_wear_mask_hour_profiles.csv`.
- Low-wear tiers should drop overnight hours first, as the real masks do.
- Report Q1 results by sex, age (under 50 / 50+), and watch ownership or validity status. Those are where the selection gaps are.
- Watch and phone give different "compliant" populations, so say which device defines compliance.

## Limitations

- Education codes are undocumented, so we can only say codes differ, not which levels they are.
- Device generation is known for only 30% of watch owners.
- Dropout censoring is approximate: people whose last day falls within 365 days of the release end are censored.
- The analytic cohort follows Hurwitz et al. (≥30 days of step data). The OpenMHC benchmark cohort (≥12 h days within the label window) is closer to the label-validity cohort in finding 5.
