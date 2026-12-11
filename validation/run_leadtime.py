"""Strict D=500 rerun (keeps val/test predictions) -> lead time + tabular baseline -> report."""
from pathlib import Path
import pandas as pd
from neighbors import load_parcels
from spatial_split import make_blocks, spatial_folds, assert_no_leak
from cnn_cv import run_cv
from tabular_cv import run_tabular_cv
from leadtime import summarize_leadtime, HORIZON_WEEKS, LOOKBACK_WEEKS

Path("reports").mkdir(exist_ok=True)

gdf = load_parcels()
nb = pd.read_csv("data/parcels/parcel_neighbors.csv")
df = pd.read_parquet("data/processed/features.parquet")
gdf["parcel_id"] = gdf["parcel_id"].astype(str)
df["parcel_id"] = df["parcel_id"].astype(str)
nb["a"] = nb["a"].astype(str)
nb["b"] = nb["b"].astype(str)

blocks = make_blocks(gdf, n_blocks=5)
folds = list(spatial_folds(blocks, nb))
for tr, te in folds:
    assert_no_leak(tr, te, nb)

# CNN on the strict folds (overwrites reports/cnn_spatial.csv with this run; same seeds)
res_cnn, preds = run_cv(df, folds)
res_cnn.to_csv("reports/cnn_spatial.csv", index=False)

# lead time
lt, eps = summarize_leadtime(preds, HORIZON_WEEKS, LOOKBACK_WEEKS)
lt.to_csv("reports/lead_time_by_fold.csv", index=False)
eps.to_csv("reports/lead_time_episodes.csv", index=False)
cols = ["detection_rate", "median_lead_weeks", "mean_lead_weeks",
        "false_alarm_rate", "rows_per_episode", "n_episodes"]
per_fold = lt.groupby("fold")[cols].mean()
per_fold.agg(["mean", "std"]).T.to_csv("reports/lead_time_summary.csv")
print(per_fold.round(2))
print("rows_per_episode should be ~", HORIZON_WEEKS)

# tabular baseline, same folds
run_tabular_cv(df, folds).to_csv("reports/tabular_spatial.csv", index=False)

import make_report  # writes reports/validation_report.md
