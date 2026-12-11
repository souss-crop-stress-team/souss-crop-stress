import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold

def make_blocks(gdf, n_blocks=5, seed=42):
    """Cluster parcel centroids into spatial blocks."""
    xy = np.c_[gdf.geometry.centroid.x, gdf.geometry.centroid.y]
    labels = KMeans(n_blocks, n_init=10, random_state=seed).fit_predict(xy)
    return pd.Series(labels, index=gdf["parcel_id"].values, name="block")

def spatial_folds(blocks, nb, n_splits=5):
    """Yield (train_ids, test_ids). Whole blocks go to test; train parcels
    within D of any test parcel are dropped (the buffer)."""
    ids = blocks.index.to_numpy()
    nbrs = nb.groupby("a")["b"].apply(set).to_dict()
    for tr, te in GroupKFold(n_splits=n_splits).split(ids, groups=blocks.values):
        test = set(ids[te])
        train = {p for p in ids[tr] if not (nbrs.get(p, set()) & test)}
        yield sorted(train), sorted(test)

def assert_no_leak(train, test, nb):
    pairs = set(zip(nb["a"], nb["b"]))
    bad = [(a, b) for a in train for b in test if (a, b) in pairs]
    assert not bad, f"Neighbor leakage: {bad}"
    