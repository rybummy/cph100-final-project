# Q0 figures for the write-up (OpenMHC full release)

Candidates to choose from. All are aggregate; groups under 20 people are not shown. ★ = recommended for a 6-page write-up.

| File | What it shows | Use for |
| --- | --- | --- |
| ★ `fig1_two_stage_selection.png` | Odds of owning a watch vs odds of an owner reaching 30 days, by group | Headline: groups that adopt watches (men, under 50) are less likely to keep wearing them |
| `fig2_cohort_flow.png` | 11,894 → 7,338 owners → 2,359 in the watch cohort | Cohort definition, selection |
| ★ `fig3_retention_by_group.png` | Kaplan–Meier watch retention by sex, age, survey response, generation, first year, sleep disorder | Dropout gaps; age 50+ and sleep disorder stay longer |
| ★ `fig4_watch_wear_hours_by_demographic.png` | Watch wear hours/day by group (Hurwitz-style) | Direct replication figure; ages 30–59 wear less |
| `fig5_watch_pct_days_worn_by_demographic.png` | % of days worn by group | Sex gap (men −3.6 points) |
| `fig6_phone_carry_hours_by_demographic.png` | Phone carry hours/day by group | Phone gaps by sex and age are larger than watch gaps |
| `fig7_device_adjustment_watch_wear_hours.png` | Group gaps unadjusted vs + demographics vs + device & era | How much of a gap is hardware or enrollment era |
| ★ `fig8_label_validity_simple.png` | Kept vs excluded by the validity rule (sleep-disorder task): % watch owners, male, survey responders, and label prevalence | Validity rule selects watch owners and men but barely shifts the label |
| `fig8_label_validity_by_group.png` (detailed, appendix) | Odds that a label passes OpenMHC's validity check, by group, per task | Who the prediction cohort excludes (non-owners, survey skippers) |
| ★ `fig9_10h_filter_simple.png` | Average % of a participant's watch days under 10 h of wear, by sleep disorder and sex | 10 h filter not differential (contrast with Hurwitz depression result) |
| `fig9_10h_filter_days_removed.png` (detailed, appendix) | % of each person's watch days removed by the ≥10 h filter | Filter not differential for sleep disorder (Hurwitz comparison) |
| ★ `fig10_overnight_wear_sleep_disorder_simple.png` | Overnight HR and sleep-data days, sleep disorder vs not (+7.8 / +8.0 points after age & sex) | Health-linked missingness |
| `fig10_overnight_wear_by_group.png` (detailed, appendix) | % of watch days with overnight heart rate, by group | Sleep disorder +8 points: health-linked missingness |
| `fig11_hour_of_day_coverage.png` | Coverage by hour, by channel and by watch generation | Overnight gaps; newer watches cover more nights |
| ★ `fig12_informative_missingness_simple.png` | Sleep-disorder AUROC: wear patterns only 0.60 vs demographics 0.64 vs both 0.66 (chance 0.51) | Missingness carries label signal |
| `fig12_informative_missingness.png` (detailed, appendix) | Wear-only vs demographics vs both, predicting sleep disorder and age | Missingness carries label signal |
| `fig13_wear_mask_profiles_for_Q1.png` | Hour profiles of real wear masks at 8, 12 and 16 h/day | Links Q0 to Q1 tier design |

Sources: `notebooks/01`–`07` run with `MHC_VERSION=full`; fig1 is drawn from `tables/01_watch_ownership_or.csv` and `tables/01_30day_rule_or.csv`.
