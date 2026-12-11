"""tabular_cv.py: tabular baseline on exactly the same folds as the CNN."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from cnn_cv import make_windows, fold_data, _safe


def summarize_window(X):                       # (N, T, F) -> (N, 5F)
    return np.concatenate([X[:, -1], X.mean(1), X.min(1), X.max(1),
                           X[:, -1] - X[:, 0]], axis=1)


def run_tabular_cv(df, folds, T=16, K=3, seeds=(0, 1, 2)):
    X, y, meta = make_windows(df, T=T)
    rows = []
    for k, (train_ids, test_ids) in enumerate(folds):
        d = fold_data(X, y, meta, train_ids, test_ids, K)
        Ftr, ytr = summarize_window(d["train"][0]), d["train"][1].astype(int)
        Fte, yte, mte = summarize_window(d["test"][0]), d["test"][1], d["test"][2]
        onset = mte["onset_row"].to_numpy() == 1
        for seed in seeds:
            clf = HistGradientBoostingClassifier(
                class_weight="balanced", max_depth=4, learning_rate=0.05,
                max_iter=200, early_stopping=False, random_state=seed)
            clf.fit(Ftr, ytr)
            p = clf.predict_proba(Fte)[:, 1]
            rows.append(dict(
                fold=k, seed=seed, n_test_parcels=len(test_ids),
                PR_AUC_onset=_safe(average_precision_score, yte[onset], p[onset]),
                ROC_AUC_onset=_safe(roc_auc_score, yte[onset], p[onset]),
                base_onset=float(yte[onset].mean()) if onset.any() else np.nan))
            print(rows[-1])
    return pd.DataFrame(rows)
