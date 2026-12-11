from pathlib import Path
import pandas as pd
from neighbors import load_parcels, build_neighbors
from spatial_split import make_blocks, spatial_folds, assert_no_leak
from cnn_cv import run_cv, run_random_cv

Path("reports").mkdir(exist_ok=True)

gdf = load_parcels()
nb = pd.read_csv("data/parcels/parcel_neighbors.csv")
df = pd.read_parquet("data/processed/features.parquet")

gdf["parcel_id"] = gdf["parcel_id"].astype(str)
df["parcel_id"] = df["parcel_id"].astype(str)
nb["a"] = nb["a"].astype(str)
nb["b"] = nb["b"].astype(str)

blocks = make_blocks(gdf, n_blocks=5)
all_ids = sorted(df["parcel_id"].unique())


def checked_folds(blocks, nb):
    folds = list(spatial_folds(blocks, nb))
    for k, (train_ids, test_ids) in enumerate(folds):
        assert_no_leak(train_ids, test_ids, nb)
        print(f"fold {k}: train={len(train_ids)} parcels, test={len(test_ids)} parcels")
    return folds


# 1. strict, D=500 (the final metrics come from this one)
res_strict, preds_strict = run_cv(df, checked_folds(blocks, nb))
res_strict.to_csv("reports/cnn_spatial.csv", index=False)

# 2. strict, D=1000 (robustness to D)
nb1000 = build_neighbors(gdf, 1000)
res_1000, _ = run_cv(df, checked_folds(blocks, nb1000))
res_1000.to_csv("reports/cnn_spatial_D1000.csv", index=False)

# 3. temporal only: all parcels on both sides (what run_DL.py does)
res_temporal, _ = run_cv(df, [(all_ids, all_ids)])
res_temporal.to_csv("reports/cnn_temporal.csv", index=False)

# 4. random split: rows shuffled (leaky baseline)
res_random = run_random_cv(df)
res_random.to_csv("reports/cnn_random.csv", index=False)

# summary: mean over seeds first, then over folds
cols = ["PR_AUC_onset", "ROC_AUC_onset"]
def summ(r):
    g = r.groupby("fold")[cols].mean() if "fold" in r else r[cols]
    return g.mean().round(3)

table = pd.DataFrame({"random": summ(res_random), "temporal": summ(res_temporal),
                      "strict D=500": summ(res_strict),
                      "strict D=1000": summ(res_1000)}).T
print(table)
table.to_csv("reports/scores_by_split.csv")
