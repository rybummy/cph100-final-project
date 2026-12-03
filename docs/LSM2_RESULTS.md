# LSM-2 Add-on: A Foundation Model Across Simulated Device Tiers

**Run 2026-12-02** on the full release. This adds a third model to the evaluation in [`EVAL_RESULTS.md`](EVAL_RESULTS.md). Everything else is the same: participants, splits, tasks, training on T1 and the paired bootstrap.

**Headline:**
- **On full data, LSM-2 is the best age model:** r 0.64 vs 0.58 (XGBoost) and 0.55 (linear); MAE 9.6 y vs 10.2 / 10.6.
- **It loses the most when the watch is gone.**
  - On phone-only data its age r falls to 0.19, below both other models.
  - Its MAE (15.2 y) is worse than demographics alone (13.3 y), and it predicts people about 9 years too young.
- **The foundation model widens the device gap rather than closing it.** It drops about 68% of the wearable value on phone-only data, vs 34% (linear) and 47% (XGBoost).
- **Older watch (added later the same day): LSM-2 is not more sensitive to older hardware.** Age r 0.643 → 0.627, a drop of 0.017 (0.006–0.029), or 3% of the wearable value (1–5%). That's statistically detectable but no different from Linear's or XGBoost's drop (difference +0.008, −0.008 to 0.024, and +0.006, −0.012 to 0.023). It remains the best age model on older-watch data: +0.08 r over Linear, +0.06 over XGBoost. MAE +0.2 y, bias −0.4 y.

![LSM-2 vs hand-built features](../results/evaluation/figures/tier_lines.png)

**Rerun** (`openmhc-lsm2` conda env, about 7.5 h on an M5 laptop GPU):

```bash
export MHC_VERSION=full
python -m src.evaluate.lsm2 bench      # load the checkpoint and time ~120 days (1 min)
python -m src.evaluate.lsm2 embed      # day embeddings, pooled per person (resumable, ~7 h)
python -m src.evaluate.lsm2 embed --conditions T2_older   # add a tier on the same days (~2 h)
python -m src.evaluate.lsm2 evaluate   # probe, paired bootstrap, figure (~3 min)
```

**Outputs in `results/evaluation/`** (aggregate only):

| File | Contents |
| --- | --- |
| `lsm2_metrics.csv` | LSM-2, LSM-2 probe, Linear and XGBoost on T1 / older watch / ~8 h / phone only / floor, with 95% CI |
| `lsm2_gaps.csv` | Drop vs T1 and share of the wearable value lost |
| `lsm2_model_comparison.csv` | Age: paired LSM-2 vs Linear/XGBoost differences, in score and in drop (assembled from the bootstrap by hand; not written by `evaluate`) |
| `lsm2_run_info.json` | Run settings |
| `figures/tier_lines.png` (above), `figures/subgroup_*.png` | Main evaluation figures, with LSM-2 added (`src/evaluate/figures.py`, `subgroup_figure.py`) |
| `subgroup_metrics.csv` | Within-group age r, now including LSM-2 rows |

Embeddings and predictions stay in `~/.cache/openmhc/derived/full/evaluation/lsm2/`.

## Setup

- **Model:** OpenMHC's public LSM-2 daily checkpoint, `MyHeartCounts/openmhc-lsm2-daily`, pinned at revision `aacb09cf`.
  - It's OpenMHC's adaptation of Google's LSM-2: a masked-autoencoder vision transformer, self-supervised on OpenMHC minute-level days. 24.6 M parameters.
  - License: OpenRAIL-M (research use; no medical advice).
  - The model runs **frozen and locally** (on the Mac's GPU). No data left the machine.
- **Input** follows OpenMHC's own `lsm2` method exactly (`src/downstream_evaluation/models/lsm2/model.py`):
  - one raw (19 × 1,440) minute-level day;
  - zero-filled like `daily_hf`, then OpenMHC's zero-to-missing rule;
  - z-score channels 0–6 with the released minute-level statistics;
  - 10-minute patches give 19 × 144 = 2,736 tokens, and missing patches are masked from attention;
  - mean of the unmasked tokens gives a 384-d day embedding.
  - Degraded days come from the same spec rows as the main evaluation (`src/degrade/build.py`). Our raw minute arrays use the same units as the release (for example, HR in beats per second). We checked this against the released normalization statistics.
- **Person embedding:** the mean of the day embeddings.
- **Models** (trained on train-split T1 embeddings, tested on the same test people under each condition):
  - **LSM-2 (main):** demographics (the same covariates as Linear) + PCA-50 of the embedding, fed to Manal's linear model (`pipeline.build_model("linear")`). The PCA is fit on train T1 only. This makes the only difference from **Linear** the feature source: LSM-2 embeddings instead of hourly summaries. Its demographics-only floor is the Linear floor.
  - **LSM-2 probe (secondary):** OpenMHC's benchmark head (`openmhc.LinearProbe`: PCA-50 + OLS / logistic, embeddings only). It gives nearly the same results as the main model (see `lsm2_metrics.csv`).
- **Uncertainty:** LSM-2 predictions are bootstrapped *together with* the cached Linear and XGBoost predictions. All models share the same 1,000 paired resamples, so the comparisons between models are paired.

### Decisions and deviations

| Decision | Why |
| --- | --- |
| **Up to 30 retained days per person** (random, seed 2026; the same dates in every condition). Median 30, minimum 7; 50,781 days per condition. | A day takes about 0.1 s on the laptop GPU. All 1.05 M days × 3 conditions would take about 90 h. |
| **4 conditions:** T1, older watch, ~8 h wear, phone only. | ~8 h and phone only are the tiers with clear gaps in the main evaluation; older watch was added afterwards (`embed --conditions T2_older`, about 2 h) because LSM-2 sees minute-level HR and sleep. ~16 h and ~12 h were not run. |
| **New conda env `openmhc-lsm2`** (a clone of `openmhc` + torch 2.14, pytorch-lightning 2.6, the OpenMHC package). | Leaves the working env untouched. |
| **Checkpoint loaded from its saved hyperparameters** with a strict weight load, instead of Lightning's `load_from_checkpoint`. | The checkpoint names Lightning's CLI instantiator, which needs an extra package (`jsonargparse`). The weights and architecture are identical. |
| The OpenMHC repo was cloned to `~/.cache/openmhc/tools/OpenMHC` (commit `3308f61`). The checkpoint (295 MB) is in `~/.cache/mhc-benchmark/`. | Code and weights stay out of the repo. |

### Pretraining leakage

- **Probably none, but not fully verifiable.** The checkpoint's saved data settings point to the canonical split file `sharable_users_seed42_2026.json`, the same one we use, and it reports a *validation* loss. That implies it was pretrained on the train split, so our test participants weren't seen.
- OpenMHC's sibling WBM model states "pretrained on the MHC training split".
- The pretraining code itself (`MAEDailyDataModule`) isn't public, so this can't be confirmed directly.
- Pretraining is self-supervised (no labels), so even if test days had been seen, labels couldn't leak.

## Results

### Age (main task)

| | Untouched | ~8 h wear | Phone only | Demographics only |
| --- | --- | --- | --- | --- |
| **r**, Linear | 0.551 | 0.514 | 0.357 | −0.019 |
| **r**, XGBoost | 0.577 | 0.515 | 0.340 | 0.071 |
| **r**, LSM-2 | **0.643** (0.587–0.696) | 0.560 | **0.191** (0.105–0.268) | −0.019 |
| **MAE** (y), Linear | 10.6 | 11.2 | 12.6 | 13.3 |
| **MAE** (y), XGBoost | 10.2 | 11.8 | 15.6 | 13.3 |
| **MAE** (y), LSM-2 | **9.6** | 10.8 | **15.2** | 13.3 |
| **Bias** (y), LSM-2 | +0.2 | −2.1 | **−9.1** (−10.3 to −7.8) | +0.8 |

**Share of the wearable value lost (age r):**

| Tier | Linear | XGBoost | LSM-2 |
| --- | --- | --- | --- |
| ~8 h wear | 7% | 12% | 13% (8–18%) |
| Phone only | 34% | 47% | **68% (55–85%)** |

**Paired comparisons** (`lsm2_model_comparison.csv`, 95% CI):
- **Untouched:** LSM-2 beats Linear by 0.092 r (0.043–0.144) and XGBoost by 0.066 (0.024–0.111). Its MAE is 1.0 y and 0.7 y lower.
- **Phone only:** LSM-2 is *worse* than Linear by 0.166 r (0.060–0.270) and than XGBoost by 0.149 (0.033–0.268).
- **Drop on phone only:** LSM-2's drop exceeds Linear's by 0.258 r (0.161–0.364) and XGBoost's by 0.215 (0.105–0.335).
- **Drop at ~8 h:** larger than Linear's (0.046, CI 0.008–0.082), and similar to XGBoost's.

### Sleep disorder and BP

- **Sleep disorder (AUPRC):** LSM-2 is 0.401 on untouched data vs the 0.381 floor, so still no real wearable value.
  - On phone only it falls to 0.334 (drop 0.067, CI −0.002 to 0.132).
  - The embedding-only probe falls further: 0.388 → 0.293, a significant drop.
- **Systolic BP (negative control):** LSM-2 r is 0.32 untouched and 0.15 on phone only, both within or below the demographics-only floor of 0.34. There's no wearable signal, as in the main evaluation.

## Interpretation

- **The richer representation captures more age signal, and depends more heavily on the watch.**
  - On a phone-only day, OpenMHC's missing-data rules mask every watch-sensor and sleep token (channels 3–8). The day embedding is then built from phone and (empty) workout tokens alone.
  - That embedding falls in a region the probe never saw in training, and predictions shift **younger** (−9 y), as XGBoost's did (−13 y).
- **This repeats the main finding and makes it stronger:** more flexible models gain more from complete data and lose more, in a biased direction, without it.
  - The simple linear model on hourly summaries is the most *equitable* of the three: smallest gap, no bias.
  - It's also the least accurate for people with full data.
- **For the write-up:** "A wearable foundation model improves age prediction for full-data users but widens the device gap. For phone-only users it does worse than ignoring wearables."

## Caveats

- **Days differ from the main evaluation.** LSM-2 uses at most 30 days per person; Linear and XGBoost use all retained days. Averaging fewer days could slightly favor or hurt LSM-2. The comparison is still paired on the same people and conditions.
- **Frozen embeddings + a linear head**, matching OpenMHC's benchmark protocol. Fine-tuning, or retraining the head on degraded embeddings, might close part of the phone-only gap, as retraining did for XGBoost. That wasn't run.
- **4 of 6 tiers.** ~16 h and ~12 h wear were not run; the older-watch components (charging, sleep, sparse HR) were not run separately.
- **All the degradation limitations from `EVAL_RESULTS.md` apply.**
