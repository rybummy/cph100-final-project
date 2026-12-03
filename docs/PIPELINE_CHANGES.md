# Changes to Manal's `pipeline.py`

Log of every edit to `pipeline.py` (originally committed in `56b0765`). **The analysis logic is unchanged.** The edits make it run on the full release, and make its feature and model code reusable by `src/evaluate/`.

## 2026-12-01: full-release support (Ryan, with Claude)

| # | Change | Why |
| --- | --- | --- |
| 1 | `MHC_VERSION` selects the dataset (`xs` default, `full`). `MHC_DATA_DIR` still overrides the path. | The data path used to be hard-coded to XS. |
| 2 | The split file is found under either name (`sharable_users_seed42_2026_xs.json` or `sharable_users_seed42_2026.json`). | The full release has no `_xs` suffix. |
| 3 | Output folder: XS still writes to `results/` (unchanged). Full writes to `results/pipeline/full/`. | Avoids overwriting the committed XS outputs. |
| 4 | `MIN_CELL` is 20 for full and stays 5 for XS. | The project's small-cell rule is n ≥ 20 (`docs/DATA_ACCESS.md`). XS keeps 5 so its published outputs reproduce. |
| 5 | Array columns are read with `ds[col][:]`. | `datasets` ≥ 3 returns a lazy `Column`, so the original fell back to stacking 1.1 M rows one by one. Results are identical. |
| 6 | The feature code moved to a module-level `hourly_features(V, uid, CH)`, and the model settings to `build_model(kind, name, gb, pos_rate)` and `gradient_boosting_backend()`. The in-script `user_features` / `make_model` now call them. | Lets `src/evaluate/` use exactly the same features and model settings. |
| 7 | The script body is wrapped in `main()` with `if __name__ == "__main__":`. | Importing `pipeline` no longer runs the whole analysis. |
| 8 | The last line of `summary.txt` reports the version and output folder. | Traceability. |

**Not changed:**
- the mask-convention and watch-channel detection (on full data it chose `1 = missing` and `ch3`–`ch6`, both correct);
- tiers, features, models, CV scheme, bootstrap, metrics and figures.

### Verification
- **XS:** the original and edited scripts were run side by side in the same environment. All 13 CSV/PNG outputs are byte-identical, and `summary.txt` differs only by the new last line (#8).
- **Full:** `MHC_VERSION=full python pipeline.py` finishes in 85 s with 7.3 GB peak memory and writes to `results/pipeline/full/`.

### Environment notes
- **XGBoost needed an OpenMP runtime.** In the `openmhc` conda env, XGBoost failed to load (`libomp.dylib` missing), and the pipeline silently fell back to sklearn's `HistGradientBoosting`. Fixed with `conda install -n openmhc -c conda-forge llvm-openmp`. Check the `gradient-boosting model:` line in `summary.txt`: it should say `XGBoost`.
- **The committed XS outputs in `results/` don't reproduce exactly** with the current library versions, even with XGBoost. Small differences in scipy's Kruskal–Wallis and sklearn's `LogisticRegressionCV` change some AUROCs by about 0.03. They weren't regenerated, to keep Manal's committed run as is.
