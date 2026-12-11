# Validation report: generalization to new places and new seasons

## Setup

- Spatial blocks: KMeans on parcel centroids (5 blocks), whole blocks held out per fold.
- Buffer: train parcels within D of any test parcel are dropped (D=500 m main, 1000 m check); an assert verifies no neighboring parcel pair crosses train/test.
- Temporal: train on the past, validate on the next period, test on the future (K-week purge gap between periods).
- Strict split = spatial + temporal together. Final metrics come only from the strict split.
- Metrics are computed on at-risk (onset) rows. Mean over seeds, then mean/std over folds.

## Scores under each split

| index | ROC_AUC | ROC_std | PR_AUC | PR_std | base_rate | PR_lift |
|---|---|---|---|---|---|---|
| random | 0.902 | 0.024 | 0.597 | 0.073 | 0.126 | 4.728 |
| temporal | 0.839 | n/a | 0.57 | n/a | 0.206 | 2.767 |
| strict D=500 | 0.786 | 0.094 | 0.572 | 0.09 | 0.259 | 2.212 |
| strict D=1000 | 0.781 | 0.098 | 0.57 | 0.09 | 0.259 | 2.204 |

### Leakage

ROC-AUC falls from 0.90 (random split) to 0.84 (temporal) to 0.79 (strict). About 0.06 of the drop is time leakage and 0.05 is spatial leakage. Raw PR-AUC is not comparable across splits because the base rate differs (see PR_lift = PR-AUC / base rate). The random and temporal rows are shown only to demonstrate leakage and are not reported as results.

Strict results at D=1000 m (ROC 0.78) match D=500 m (ROC 0.79), so the conclusion does not depend on D. The buffer removed few or no parcels because the spatial blocks already keep nearby parcels together.

## Strict split, per fold

| fold | PR_AUC_onset | ROC_AUC_onset | base_onset | n_test_parcels |
|---|---|---|---|---|
| 0 | 0.643 | 0.743 | 0.446 | 7.0 |
| 1 | 0.614 | 0.869 | 0.166 | 6.0 |
| 2 | 0.555 | 0.693 | 0.342 | 4.0 |
| 3 | 0.423 | 0.72 | 0.184 | 4.0 |
| 4 | 0.628 | 0.904 | 0.156 | 3.0 |

Folds have 3 to 7 test parcels, so single-fold scores are noisy; quote the mean and std.

## Warning lead time (strict split)

Alarm = probability above a threshold chosen on the validation period. Lead time = onset minus the first alarm before onset (weeks).

| metric | mean | std |
|---|---|---|
| detection_rate | 0.77 | 0.2 |
| median_lead_weeks | 3.0 | 0.0 |
| mean_lead_weeks | 2.88 | 0.05 |
| false_alarm_rate | 0.25 | 0.2 |
| rows_per_episode | 1.92 | 0.16 |
| n_episodes | 16.6 | 5.32 |

## CNN vs tabular baseline (same strict folds)

| index | PR_AUC | ROC_AUC | ROC_std |
|---|---|---|---|
| CNN | 0.572 | 0.786 | 0.094 |
| tabular (HistGB) | 0.53 | 0.762 | 0.098 |
