# Modelling notes: baselines and deep learning

Crop water-stress early warning, Souss region (`souss-crop-stress`).
This note summarizes what was tried in `models/`, the results, and what they mean.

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
   beats rf and hgb. The blocks are a proxy (clusters of correlated parcels), not geographic blocks.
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

**Test result (3 seeds), onset rows:**

| Model | PR-AUC | ROC-AUC |
|---|---|---|
| CNN (final) | **0.568** (0.564 to 0.570) | 0.837 |
| logistic regression | 0.538 | 0.824 |
| HistGradientBoosting | 0.510 | 0.824 |

## 5. Conclusions

- The CNN is **on par with or slightly above** the best tabular baseline (+0.03 PR-AUC over logreg).
  With only 158 positive test windows, this gap is within the test-set uncertainty, so it is not a clear win.
- GRU and LSTM do not beat the baselines on val. GRU is preferred over LSTM for being smaller, but the data
  cannot separate them.
- Performance is limited by the data (24 correlated parcels) and by the label, which is nearly a
  threshold on the current anomaly. A PR-AUC around 0.5 may be close to what this data supports.

## 6. Limitations and known issues

- **No spatial split yet for the deep models.** All parcels appear in train, val and test.
  Baselines lose 0.04 to 0.06 under spatial block CV. This is the main missing check (needs parcel coordinates).
- Alert quality (precision and recall at a threshold) is not yet measured for the CNN.
- The deep models were evaluated on one temporal test split, and baseline rankings change from year to year.
- **To fix:** in `eval_expanding.py` and `diagnostics.py` the purge uses `K` days, but the horizon is `K` weeks
  (21 days). A few training targets can overlap the start of the test year.
- `expanding_results.csv` was produced by an older version of the script. Persistence now gives 0.303, not 0.25.
- Val scores are slightly optimistic because T, the epoch and the feature set were chosen on val.

## 7. Next steps

1. Spatial block CV with real parcel coordinates, for baselines and CNN.
2. Precision and recall of the CNN at an alert threshold chosen on val.
3. More parcels and seasons, and per-parcel inputs (for example Sentinel-1 radar).