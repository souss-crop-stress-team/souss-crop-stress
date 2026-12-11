# Modelling notes: baselines, deep learning and validation

Crop water-stress early warning, Sebt El Guerdane / Souss region (`souss-crop-stress`).
This note summarizes what was tried in `models/`, the results, what they mean, and (section 5) the
validation work that tests whether the model generalizes to new places and new seasons.

## 1. Task and protocol

- **Task:** for one parcel and one week `t`, predict the stress label at `t + 3 weeks` (`y`).
- **Data:** 24 parcels, weekly rows (443 per parcel, 2017 to 2025), from `data/processed/features.parquet`.
- **Splits (temporal, all parcels in every split):** train up to 2022, val 2023, test 2024 to 2025.
  The last 3 weeks of train and of val are purged, because their targets fall in the next period.
- **Headline metric:** PR-AUC on **onset rows** (`onset_row == 1`). The "all rows" scores are inflated
  because the stress rate drifts from about 5% (2017 to 2018) to about 70% (2024 to 2025).
- **Base rate on test onset rows:** 0.206 (158 positives out of 767). A random model scores about this value.
- **Seeds:** deep models use 3 seeds (0, 1, 2). Seed spread is about 0.01 to 0.03 on val.
  Gaps smaller than that are treated as ties.
- **Test set:** used once, for the final model only.
- **Strict protocol (added, section 5):** the final reported metrics come only from the strict split
  (held-out parcel blocks and the future test period together). The temporal-only split above is
  kept as a comparison row.

## 2. Baselines (`baselines/`)

Test set, onset rows, trained on the train split, threshold chosen on val:

| Model | PR-AUC | ROC-AUC | Precision | Recall |
|---|---|---|---|---|
| persistence | 0.322 | 0.655 | 0.473 | 0.437 |
| ndvi_rule (`-z_raw`) | 0.424 | 0.759 | 0.448 | 0.165 |
| random forest | 0.474 | 0.814 | 0.487 | 0.614 |
| HistGradientBoosting | 0.510 | 0.824 | 0.521 | 0.462 |
| logistic regression | **0.538** | 0.824 | 0.497 | 0.456 |

Expanding window (test years 2023, 2024, 2025), mean PR-AUC: logreg 0.509, hgb 0.497, rf 0.468,
ndvi_rule 0.440, persistence 0.303 (mean base rate 0.185). The best model changes from year to year,
so the differences between logreg, rf and hgb are within noise.

## 3. Diagnostics on the baselines (`diagnostics.py`)

Mean PR-AUC over 2023 to 2025, onset rows:

| Experiment | logreg | rf | hgb |
|---|---|---|---|
| Reference | 0.509 | 0.468 | 0.497 |
| Without the z-anomaly features | 0.247 | 0.228 | 0.234 |
| Spatial block CV (proxy blocks) | 0.469 | 0.417 | 0.434 |
| Without weather | 0.500 | 0.464 | 0.471 |
| Training on the last 3 years only | 0.501 | 0.471 | 0.486 |
| Without parcel 24 (low NDVI) | 0.522 | 0.476 | 0.503 |

Findings:

1. **The label is almost a threshold on the current anomaly.** `z_raw < -1` reproduces the current label
   92% of the time. Without the z features every model falls to about 0.23 to 0.25, near the base rate.
   Most of the signal is the current anomaly.
2. **Spatial leakage is real.** Under leave-one-block-out, scores drop by 0.04 to 0.06 and `ndvi_rule` (0.44)
   beats rf and hgb. The blocks here are a proxy (clusters of correlated parcels), not geographic blocks.
   Section 5 repeats the check for the CNN with real geographic blocks and confirms the drop.
3. **Weather adds little.** All weather columns have one value per date (single ERA5 point).
4. **Drift is not fixed by a shorter training window.**
5. **Parcel 24** looks like bare soil (mean NDVI 0.18 vs median 0.49). Dropping it changes PR-AUC by about +0.01
   and ROC-AUC by about -0.01, so the effect is ambiguous. Decide from a visual check.
6. Simple trend baselines on z (extrapolation, AR-style logreg) did not beat `ndvi_rule`
   (PR-AUC 0.30 and 0.43 vs 0.44).

## 4. Deep learning (`deep_learning_models/`)

Inputs: windows of `T` weekly rows of one parcel. Target: `y` of the window's last row.
Features are scaled with train statistics only. Loss: `BCEWithLogitsLoss` with `pos_weight` = negatives / positives.
Optimizer: AdamW, batch size 64, gradient clipping at 1.0, early stopping on val onset PR-AUC (patience 10, max 100 epochs).

### Window length (val 2023, mean of 3 seeds)

| T (weeks) | CNN | GRU | LSTM |
|---|---|---|---|
| 8 | 0.465 | 0.491 | 0.499 |
| 12 | 0.485 | 0.484 | 0.482 |
| 16 | 0.528 | 0.483 | 0.486 |
| 24 | 0.530 | 0.488 | 0.480 |
| 30 | 0.510 | 0.510 | 0.476 |

- GRU and LSTM are tied with each other and do not depend on T (seed spread about 0.03).
- The 1D CNN improves with longer windows (+0.04 from T=12 to T=16 and 24). T=16 and T=24 tie, so T=16 was kept.

### Learning rate and weather (T=16, val, mean of 3 seeds)

| Run | CNN | GRU | LSTM |
|---|---|---|---|
| lr 1e-2 (first runs) | 0.528 | 0.483 | 0.486 |
| lr 1e-3 | 0.521 | 0.504 | 0.496 |
| lr 1e-3, without weather | 0.525 | 0.455 | 0.474 |

The learning rate does not change the conclusions. The CNN does not need the weather columns
(the recurrent models are noisier without them), so the simpler no-weather CNN was chosen.

### Final model

1D CNN, T=16, features `ndvi, ndmi, z_raw, woy_sin, woy_cos` (no weather), 2 conv layers (32 and 64 channels,
kernel 3, dilations 1 and 2), global max pooling, dropout 0.3, AdamW (lr 1e-3, weight decay 1e-4).

**Test result (3 seeds), onset rows, temporal split only:**

| Model | PR-AUC | ROC-AUC |
|---|---|---|
| CNN (final) | **0.568** (0.564 to 0.570) | 0.837 |
| logistic regression | 0.538 | 0.824 |
| HistGradientBoosting | 0.510 | 0.824 |

The temporal-only CNN result was reproduced in the validation work (PR-AUC 0.570, ROC-AUC 0.839).

## 5. Validation: new places and new seasons (`validation/`)

**Goal:** show that the CNN generalizes to parcels it has never seen and to a season it has never seen.
**Done when:** no neighboring parcels across train/test, and the final metrics come from the strict splits only.
Both are met (the assert passes in every fold; the strict split is the only source of final numbers).

### 5.1 Parcel geometry and neighbor table

- Six parcel files were uploaded (geojson, json, parquet, shapefile zip and two raw geojsons).
  `parcels.parquet` was chosen: 24 parcels, already in UTM 29N (EPSG:32629, meters, correct for Sebt El Guerdane),
  with `parcel_id`, `crop`, `area_ha`. `parcels.json` is a byte-for-byte copy of `parcels.geojson`
  (lat/lon). The shapefile has no `crop` or `area_ha`. `parcels_raw23.geojson` is an older 24-parcel version
  and `parcels_raw.geojson` has only 5 parcels.
- Parcel area: median about 24 ha, range 3.5 to 169 ha (mean 47.5 ha).
- Edge-to-edge distance to the nearest other parcel: median 311 m, range 22 m to 1.19 km, quartiles 54 m and 520 m.
  No two parcels touch.
- The neighbor table (`data/parcels/parcel_neighbors.csv`) links two parcels if their edges are within `D` meters.
  It is stored symmetric (`a, b, dist_m, touching`).

Choice of `D` (24 parcels):

| D (m) | avg neighbors | isolated parcels | connected clusters |
|---|---|---|---|
| 100 | 0.3 | 16 | 20 |
| 250 | 0.5 | 14 | 18 |
| **500** | 1.3 | 7 | 12 |
| 1000 | 2.8 | 1 | 4 (one cluster of 17 parcels) |
| 2000 | 6.2 | 0 | 1 |

`D = 500 m` is the main setting: it is about one typical parcel width, and below it almost nothing is linked
(the no-neighbor check would pass without proving anything). `D = 1000 m` is the robustness check.
At 2000 m everything is one cluster and no split is possible.

### 5.2 Splits

All schemes use the same CNN, features, window length (T=16), seeds (0, 1, 2) and metrics.

- **Spatial blocks (spatial block CV):** KMeans (5 blocks, seed 42) on parcel centroids, then `GroupKFold`
  with the block as the group, which is leave-one-block-out. Test parcels per fold: 7, 6, 4, 4, 3.
- **Buffer:** train parcels within `D` of any test parcel are dropped. At D = 500 the buffer removed nothing
  (train + test = 24 parcels in every fold), because the blocks already keep neighbors together.
- **Temporal split:** train on the past, validate on the next period, test on the future, with the
  3-week purge at the end of train and val (same as in section 1).
- **Strict split = spatial + temporal together:** train and val use the training parcels in the train and val
  periods; test uses only the held-out parcels in the test period (2024 to 2025). Final metrics come from this split.
- **Temporal-only baseline:** one fold where train parcels = test parcels = all 24 parcels (what section 4 did).
- **Random split baseline (leaky on purpose):** rows shuffled 60 / 20 / 20, ignoring parcels and dates.

Leakage controls inside every fold:
- the scaler is fitted on the training parcels' train windows only;
- the model is rebuilt and re-seeded for every fold and seed;
- early stopping uses the validation period of the training parcels, never the test parcels;
- the alarm threshold (section 5.9) is chosen on validation, never on test.

### 5.3 Results by split (onset rows, CNN)

| Split | ROC-AUC | PR-AUC | Base rate | PR-AUC / base rate |
|---|---|---|---|---|
| random (leaky) | 0.902 (std 0.024 over seeds) | 0.597 | 0.126 | 4.7x |
| temporal only | 0.839 (one fold) | 0.570 | 0.206 | 2.8x |
| **strict, D = 500 m** | **0.786 +/- 0.094** | **0.572 +/- 0.090** | 0.259 | **2.2x** |
| strict, D = 1000 m | 0.781 +/- 0.098 | 0.570 +/- 0.090 | 0.259 | 2.2x |

Mean over seeds first, then mean and std over folds. **The final reported metrics are the strict D = 500 row.**

Strict split, per fold (D = 500 m, mean of 3 seeds):

| Fold | Test parcels | Test rows | Onset rows | Base rate | PR-AUC | ROC-AUC |
|---|---|---|---|---|---|---|
| 0 | 7 | 679 | 56 | 0.446 | 0.643 | 0.743 |
| 1 | 6 | 582 | 290 | 0.166 | 0.614 | 0.869 |
| 2 | 4 | 388 | 79 | 0.342 | 0.555 | 0.693 |
| 3 | 4 | 388 | 163 | 0.184 | 0.423 | 0.720 |
| 4 | 3 | 291 | 179 | 0.156 | 0.628 | 0.904 |

PR-AUC is 1.4x to 4.0x the fold base rate in every fold. Fold 3 is the weakest in PR-AUC (2.3x), fold 2 in ROC-AUC.
Seed spread inside a fold is about 0.03 to 0.06; the spread across folds (0.09) is larger, so the folds drive the uncertainty.

### 5.4 Leakage

- ROC-AUC falls from 0.90 (random) to 0.84 (temporal) to 0.79 (strict). About 0.06 of the drop is time leakage
  and about 0.05 is spatial leakage. This matches the 0.04 to 0.06 drop seen for the baselines (section 3).
- **Raw PR-AUC looks flat (0.60, 0.57, 0.57) but this is misleading.** The base rate differs between schemes
  (0.13, 0.21, 0.26), and PR-AUC depends on it. Use PR-AUC divided by the base rate (4.7x, 2.8x, 2.2x), or ROC-AUC,
  to compare schemes.
- The random and temporal rows only demonstrate leakage and are not reported as results.
- The scheme test sets are not identical (random mixes all years; strict tests held-out parcels in 2024 to 2025),
  so the leakage numbers are indicative, not exact.

### 5.5 Robustness to D

D = 1000 m gives ROC-AUC 0.781 and PR-AUC 0.570, within 0.005 of D = 500 m, and the per-fold test sets are the same size.
The result does not depend on D. The buffer has little effect here because the KMeans blocks already separate nearby parcels.

### 5.6 CNN vs tabular baseline on the same strict folds

The tabular baseline is HistGradientBoosting on window summaries (section 6), trained on the same folds and seeds.

| Model | PR-AUC | ROC-AUC |
|---|---|---|
| CNN | 0.572 | 0.786 |
| HistGradientBoosting (window summaries) | 0.530 | 0.762 |

Per fold, CNN minus tabular: PR-AUC +0.117, +0.151, -0.100, -0.003, +0.049 (mean +0.043, better in 3 of 5 folds);
ROC-AUC +0.091, +0.025, -0.025, +0.009, +0.019 (mean +0.024, better in 4 of 5 folds).
The gap is smaller than the fold-to-fold spread (0.09 to 0.10), so the models are comparable, with the CNN slightly ahead.

### 5.7 Warning lead time and alert quality (strict split, D = 500 m)

Definitions (`leadtime.py`):
- `y = 1` on an at-risk row means stress at `t + 3 weeks`, so `HORIZON_WEEKS = 3`.
- Episode: a run of consecutive weekly `y == 1` rows (at-risk rows only) in one parcel. Its onset is the first
  `y == 1` date plus 3 weeks.
- Alarm: predicted probability at or above a threshold. The threshold maximizes F1 on the validation period
  of the training parcels (fold thresholds 0.45 to 0.60), never on test.
- Lead time: onset minus the first alarm in `[first y==1 date - LOOKBACK_WEEKS, onset)`.
- False-alarm rate: share of at-risk rows with `y == 0` where an alarm fired.

Results (mean of fold means, 3 seeds, 83 episodes per seed):

| Metric | Mean | Std across folds |
|---|---|---|
| Episode detection rate | 0.77 | 0.20 |
| False-alarm rate | 0.25 | 0.20 |
| Median lead time (weeks) | 3.0 | 0.0 |
| Mean lead time (weeks) | 2.88 | 0.05 |

| Fold | Threshold | Detection | False alarms | Episodes |
|---|---|---|---|---|
| 0 | 0.48 | 0.98 | 0.46 | 14 |
| 1 | 0.53 | 0.67 | 0.10 | 26 |
| 2 | 0.45 | 0.82 | 0.49 | 15 |
| 3 | 0.60 | 0.47 | 0.09 | 15 |
| 4 | 0.53 | 0.90 | 0.12 | 13 |

Reading the results:
- **The 3.0-week lead time is a ceiling, not a finding.** With `LOOKBACK_WEEKS = 0` the earliest allowed alarm is
  the start of the label window. 170 of the 186 detected episodes (fold x seed) have a lead of exactly 3 weeks, 8 have 2 and 8 have 1.
  It only shows that the model fires at the first week it is allowed to. Rerun with `LOOKBACK_WEEKS = 4` to measure real lead.
- **A threshold chosen on training parcels does not transfer evenly to new parcels.** Fold 3 is too cautious
  (detects 47%, 9% false alarms); folds 0 and 2 raise many false alarms (46% and 49%).
- Average `y == 1` run length per episode is 1.9 rows, below the 3 expected from the label definition.
  The likely cause is fragmented episodes (the label is nearly a threshold on the anomaly and flickers). This is not yet verified.

## 6. Code map: files, functions, features added for validation

Run from the validation folder (same level as `data/` and `src/`). Only `run_validation.py` and `run_leadtime.py` are entry points.

| File | Role | Main functions |
|---|---|---|
| `neighbors.py` | Parcel geometry and neighbor table | `load_parcels` (parquet, UTM 29N, centroid, area), `nearest_distances`, `build_neighbors(gdf, D)` |
| `spatial_split.py` | Spatial folds and the leakage check | `make_blocks` (KMeans, 5 blocks), `spatial_folds` (GroupKFold plus buffer), `assert_no_leak` |
| `cnn_cv.py` | Run the CNN through any list of folds | `fold_data` (parcel-level masks, purge, train-only scaler), `make_loaders`, `evaluate_safe` (NaN instead of a crash on one-class folds), `run_cv`, `random_data`, `run_random_cv` |
| `tabular_cv.py` | Tabular baseline on the same folds | `summarize_window`, `run_tabular_cv` |
| `leadtime.py` | Alert quality | `pick_threshold` (F1 on validation), `lead_times`, `summarize_leadtime`; constants `HORIZON_WEEKS = 3`, `LOOKBACK_WEEKS = 0` |
| `make_report.py` | Builds `reports/validation_report.md` from the CSVs | |
| `run_validation.py` | Runs the four split schemes and the summary table | |
| `run_leadtime.py` | Strict rerun that keeps predictions, then lead time, tabular baseline and the report | |

They reuse `make_windows`, `make_model`, `fit`, `predict`, `set_seed` from `DL_lib.py` unchanged.

Features and inputs added on top of the five CNN features (`ndvi, ndmi, z_raw, woy_sin, woy_cos`):
- parcel neighbor graph (`parcel_neighbors.csv`) and a spatial block id per parcel (KMeans on centroids);
- window summary features for the tabular baseline, computed per feature over the 16-week window:
  last value, mean, min, max and last minus first (25 inputs);
- validation predictions saved per fold and seed (used to pick the alarm threshold);
- bug fix in `fold_data`: the boolean mask is copied before the in-place update (fails on newer pandas otherwise).

Data and output files:
- inputs: `data/parcels/parcels.parquet`, `data/parcels/parcel_neighbors.csv`, `data/processed/features.parquet`;
- `reports/cnn_spatial.csv` (strict D=500), `cnn_spatial_D1000.csv`, `cnn_temporal.csv`, `cnn_random.csv`,
  `scores_by_split.csv`, `tabular_spatial.csv`, `lead_time_by_fold.csv`, `lead_time_episodes.csv`,
  `lead_time_summary.csv`, `validation_report.md`.

## 7. Conclusions

- The CNN **generalizes to unseen parcels in an unseen season**: strict ROC-AUC 0.79 +/- 0.09 and onset PR-AUC
  0.57 +/- 0.09, which is 2.2x the base rate. This is lower than the temporal-only numbers (ROC-AUC 0.84, 2.8x) and much lower than
  a random split (ROC-AUC 0.90, 4.7x), so earlier numbers were optimistic by about 0.05 ROC-AUC for time and 0.05 for space.
  Quote the strict numbers only.
- The result does not depend on the buffer distance (D = 500 m vs 1000 m).
- The CNN is **on par with or slightly above** the best tabular baseline. On the temporal split it is +0.03 PR-AUC over
  logreg; on the strict folds it is +0.04 PR-AUC and +0.02 ROC-AUC over HistGradientBoosting.
  Both gaps are within the test-set and fold-to-fold uncertainty, so this is not a clear win.
- GRU and LSTM do not beat the baselines on val. GRU is preferred over LSTM for being smaller, but the data
  cannot separate them.
- At a validation-chosen threshold the model catches about 77% of onsets with about 25% false-alarm weeks,
  but this varies strongly by fold (detection 0.47 to 0.98).
- Performance is limited by the data (24 correlated parcels) and by the label, which is nearly a
  threshold on the current anomaly. A PR-AUC around 0.5 may be close to what this data supports.

## 8. Limitations and known issues

- **Small spatial folds:** 24 parcels, 5 KMeans blocks, 3 to 7 test parcels per fold. Single-fold scores are noisy;
  report mean and std over folds. The blocks are not independent geographic regions, and the buffer removed no parcels at D = 500.
- **Lead time is capped** at the 3-week label window (`LOOKBACK_WEEKS = 0`); rerun with a lookback to measure real lead.
  The 1.9-row average episode length is not yet explained.
- **Alarm thresholds do not transfer evenly across parcels** (false-alarm rate 0.09 to 0.49 across folds).
- The random and temporal-only rows have different test sets from the strict rows; leakage gaps are indicative.
- Base rates differ between folds (0.16 to 0.45) because stress drifts upward over time; compare PR-AUC to the base rate.
- The tabular baseline on strict folds uses window summaries, not the tuned baselines of section 2.
- **To fix:** in `eval_expanding.py` and `diagnostics.py` the purge uses `K` days, but the horizon is `K` weeks
  (21 days). A few training targets can overlap the start of the test year. (`cnn_cv.py` uses weeks, so the strict split is not affected.)
- `expanding_results.csv` was produced by an older version of the script. Persistence now gives 0.303, not 0.25.
- Val scores are slightly optimistic because T, the epoch and the feature set were chosen on val.