import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import average_precision_score, roc_auc_score

from src.models.DL_models.DL_lib import make_windows, make_model, fit, predict, set_seed


def _safe(fn, y, p):
    try:
        return float(fn(y, p))
    except ValueError:                      # subset has a single class (or is empty)
        return np.nan


def evaluate_safe(model, loader, meta):
    p = predict(model, loader)
    y = loader.dataset.tensors[1].numpy()
    onset = meta["onset_row"].to_numpy() == 1
    res = {"n_test": len(y), "n_onset": int(onset.sum()),
           "base_onset": float(y[onset].mean()) if onset.any() else np.nan}
    for tag, m in (("onset", onset), ("all", np.ones_like(onset))):
        res[f"PR_AUC_{tag}"] = _safe(average_precision_score, y[m], p[m])
        res[f"ROC_AUC_{tag}"] = _safe(roc_auc_score, y[m], p[m])
    return res, p


def fold_data(X, y, meta, train_ids, test_ids, K=3):
    pid = meta["parcel_id"].to_numpy()
    in_tr = np.isin(pid, list(train_ids))
    in_te = np.isin(pid, list(test_ids))

    masks = {}
    for name, parcels in (("train", in_tr), ("val", in_tr), ("test", in_te)):
        m = (meta["split"] == name).to_numpy().copy()
        if name != "test":
            end = meta.loc[m, "date"].max()          # global end of that period
            m &= (meta["date"] <= end - pd.Timedelta(weeks=K)).to_numpy()
        masks[name] = m & parcels

    flat = X[masks["train"]].reshape(-1, X.shape[2])
    mu, sd = flat.mean(0), flat.std(0) + 1e-8        # train parcels only
    return {n: (((X[m] - mu) / sd).astype(np.float32), y[m],
                meta[m].reset_index(drop=True)) for n, m in masks.items()}


def make_loaders(d, batch_size=64, seed=0):
    loaders, metas = {}, {}
    for n, (Xs, ys, ms) in d.items():
        ds = TensorDataset(torch.from_numpy(Xs), torch.from_numpy(ys))
        tr = n == "train"
        loaders[n] = DataLoader(
            ds, batch_size=batch_size, shuffle=tr,
            generator=torch.Generator().manual_seed(seed) if tr else None)
        metas[n] = ms
    p = float(d["train"][1].mean())
    return loaders, metas, (1 - p) / p               # pos_weight = neg / pos


def run_cv(df, folds, name="cnn", T=16, K=3, seeds=(0, 1, 2), **window_kw):
    """folds: list of (train_ids, test_ids). Returns (results DataFrame, preds list)."""
    X, y, meta = make_windows(df, T=T, **window_kw)
    rows, preds = [], []
    for k, (train_ids, test_ids) in enumerate(folds):
        d = fold_data(X, y, meta, train_ids, test_ids, K)
        for seed in seeds:
            set_seed(seed)
            loaders, metas, pw = make_loaders(d, seed=seed)
            model = make_model(name, X.shape[2])
            best_val = fit(model, loaders, metas, pw, verbose=False)
            res, p = evaluate_safe(model, loaders["test"], metas["test"])
            rows.append(dict(fold=k, seed=seed, n_test_parcels=len(test_ids),
                             val_PR_AUC_onset=best_val, **res))
            preds.append(dict(
                fold=k, seed=seed,
                meta=metas["test"], y=loaders["test"].dataset.tensors[1].numpy(), prob=p,
                val_meta=metas["val"], val_y=loaders["val"].dataset.tensors[1].numpy(),
                val_prob=predict(model, loaders["val"])))   # val preds: used to pick the alarm threshold
            print(rows[-1])
    return pd.DataFrame(rows), preds

# ---------------- random-split baseline (leaky on purpose) ----------------
def random_data(X, y, meta, seed, fracs=(0.6, 0.2, 0.2)):
    """Row-level random split: ignores parcels and dates."""
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(X))
    n1, n2 = int(fracs[0] * len(X)), int((fracs[0] + fracs[1]) * len(X))
    parts = {"train": idx[:n1], "val": idx[n1:n2], "test": idx[n2:]}
    flat = X[parts["train"]].reshape(-1, X.shape[2])
    mu, sd = flat.mean(0), flat.std(0) + 1e-8
    return {n: (((X[i] - mu) / sd).astype(np.float32), y[i],
                meta.iloc[i].reset_index(drop=True)) for n, i in parts.items()}


def run_random_cv(df, name="cnn", T=16, seeds=(0, 1, 2), **window_kw):
    X, y, meta = make_windows(df, T=T, **window_kw)
    rows = []
    for seed in seeds:
        set_seed(seed)
        d = random_data(X, y, meta, seed)
        loaders, metas, pw = make_loaders(d, seed=seed)
        model = make_model(name, X.shape[2])
        best_val = fit(model, loaders, metas, pw, verbose=False)
        res, _ = evaluate_safe(model, loaders["test"], metas["test"])
        rows.append(dict(scheme="random", seed=seed,
                         val_PR_AUC_onset=best_val, **res))
        print(rows[-1])
    return pd.DataFrame(rows)
