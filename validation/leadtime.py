"""leadtime.py: warning lead time on the strict test folds."""
import numpy as np
import pandas as pd

HORIZON_WEEKS = 3
LOOKBACK_WEEKS = 0


def pick_threshold(val_y, val_prob, val_meta):
    m = val_meta["onset_row"].to_numpy() == 1
    y, p = val_y[m], val_prob[m]
    best_t, best_f = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        pred = p >= t
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        f = 2 * tp / max(2 * tp + fp + fn, 1)
        if f > best_f:
            best_t, best_f = float(t), f
    return best_t


def lead_times(meta, y, prob, thr, horizon=HORIZON_WEEKS, lookback=LOOKBACK_WEEKS):
    d = meta[["parcel_id", "date", "onset_row"]].copy()
    d["y"], d["prob"] = y, prob
    d = d[d["onset_row"] == 1].sort_values(["parcel_id", "date"]).reset_index(drop=True)
    d["alarm"] = d["prob"] >= thr
    out = []
    for pid, g in d.groupby("parcel_id"):
        g = g.reset_index(drop=True)
        cont = (g["y"].shift() == 1) & (g["date"].diff() <= pd.Timedelta(days=7))
        for i in np.where((g["y"] == 1) & ~cont)[0]:
            t0 = g.loc[i, "date"]
            onset = t0 + pd.Timedelta(weeks=horizon)
            w = g[(g["date"] >= t0 - pd.Timedelta(weeks=lookback))
                  & (g["date"] < onset) & g["alarm"]]
            lead = (onset - w["date"].min()).days / 7 if len(w) else np.nan
            out.append(dict(parcel_id=pid, onset=onset,
                            detected=len(w) > 0, lead_weeks=lead))
    return pd.DataFrame(out, columns=["parcel_id", "onset", "detected", "lead_weeks"]), d


def summarize_leadtime(preds, horizon=HORIZON_WEEKS, lookback=LOOKBACK_WEEKS):
    """Returns (one row per fold x seed, all episodes)."""
    rows, eps_all = [], []
    for pr in preds:
        thr = pick_threshold(pr["val_y"], pr["val_prob"], pr["val_meta"])
        eps, d = lead_times(pr["meta"], pr["y"], pr["prob"], thr, horizon, lookback)
        neg = d[d["y"] == 0]
        rows.append(dict(
            fold=pr["fold"], seed=pr["seed"], threshold=thr, n_episodes=len(eps),
            detection_rate=float(eps["detected"].mean()) if len(eps) else np.nan,
            median_lead_weeks=float(eps["lead_weeks"].median()) if len(eps) else np.nan,
            mean_lead_weeks=float(eps["lead_weeks"].mean()) if len(eps) else np.nan,
            false_alarm_rate=float(neg["alarm"].mean()) if len(neg) else np.nan,
            rows_per_episode=float((d["y"] == 1).sum() / max(len(eps), 1))))
        eps_all.append(eps.assign(fold=pr["fold"], seed=pr["seed"]))
    return pd.DataFrame(rows), pd.concat(eps_all, ignore_index=True)
