import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

K = 7  # horizon in days: MUST match the k used in features.parquet

df = pd.read_parquet("data/processed/features.parquet").sort_values(["parcel_id", "date"])
df["year"] = df["date"].dt.year
df["y_now"] = df.groupby("parcel_id")["y"].shift(K)   # stress at time t (y is the label at t+K)
df = df.dropna(subset=["y_now"])                       # same rows for every model

FEATS = [c for c in df.columns
         if c not in ("parcel_id", "date", "y", "y_now", "split", "onset_row", "year")]

def make(name):
    if name == "logreg":
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=2000, class_weight="balanced"))
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=10,
                                      class_weight="balanced_subsample", n_jobs=-1, random_state=0)
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                          class_weight="balanced", random_state=0)

def top_frac(y, s, frac=0.2):
    k = max(1, int(len(y) * frac))
    hit = y[np.argsort(-s)[:k]]
    return hit.mean(), hit.sum() / max(1, y.sum())   # precision@top, recall@top

rows = []
for year in (2023, 2024, 2025):
    cutoff = pd.Timestamp(year, 1, 1) - pd.Timedelta(days=K)   # purge: no target leaks into test year
    tr = df[df["date"] < cutoff]
    te = df[(df["year"] == year) & (df["onset_row"] == 1)]
    y = te["y"].to_numpy()
    if len(np.unique(y)) < 2:
        continue

    scores = {
        "persistence": te["y_now"].to_numpy(dtype=float),
        "ndvi_rule": -te["z_raw"].to_numpy(),
    }
    for name in ("logreg", "rf", "hgb"):
        m = make(name).fit(tr[FEATS], tr["y"])
        scores[name] = m.predict_proba(te[FEATS])[:, 1]

    for name, s in scores.items():
        p, r = top_frac(y, s)
        rows.append({"year": year, "model": name, "n": len(y), "pos": int(y.sum()),
                     "base": round(y.mean(), 3),
                     "PR_AUC": round(average_precision_score(y, s), 3),
                     "ROC_AUC": round(roc_auc_score(y, s), 3),
                     "precision_top20": round(p, 3),
                     "recall_top20": round(r, 3)})

res = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(res.to_string(index=False))
print("\nMean over years:")
print(res.groupby("model")[["PR_AUC", "ROC_AUC", "precision_top20", "recall_top20"]].mean().round(3))

Path("models").mkdir(exist_ok=True)
res.to_csv("models/expanding_results.csv", index=False)