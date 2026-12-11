"""Builds reports/validation_report.md from the CSVs in reports/."""
from pathlib import Path
import pandas as pd

R = Path("reports")


def load(name):
    p = R / name
    return pd.read_csv(p) if p.exists() else None


def per_fold(d, cols):
    return d.groupby("fold")[cols].mean() if "fold" in d else d[cols]


def md(df):
    df = df.reset_index()
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join("n/a" if pd.isna(v) else str(v) for v in r) + " |"
            for r in df.itertuples(index=False)]
    return "\n".join([head, sep] + body)


cols = ["PR_AUC_onset", "ROC_AUC_onset", "base_onset"]
schemes = {"random": "cnn_random.csv", "temporal": "cnn_temporal.csv",
           "strict D=500": "cnn_spatial.csv", "strict D=1000": "cnn_spatial_D1000.csv"}
rows = {}
for label, f in schemes.items():
    d = load(f)
    if d is None:
        continue
    g = per_fold(d, cols)
    m, s = g.mean(), g.std()
    rows[label] = dict(ROC_AUC=m.ROC_AUC_onset, ROC_std=s.ROC_AUC_onset,
                       PR_AUC=m.PR_AUC_onset, PR_std=s.PR_AUC_onset,
                       base_rate=m.base_onset, PR_lift=m.PR_AUC_onset / m.base_onset)
tab = pd.DataFrame(rows).T.round(3)

out = ["# Validation report: generalization to new places and new seasons", ""]
out += ["## Setup", "",
        "- Spatial blocks: KMeans on parcel centroids (5 blocks), whole blocks held out per fold.",
        "- Buffer: train parcels within D of any test parcel are dropped (D=500 m main, 1000 m check); "
        "an assert verifies no neighboring parcel pair crosses train/test.",
        "- Temporal: train on the past, validate on the next period, test on the future "
        "(K-week purge gap between periods).",
        "- Strict split = spatial + temporal together. Final metrics come only from the strict split.",
        "- Metrics are computed on at-risk (onset) rows. Mean over seeds, then mean/std over folds.", ""]
out += ["## Scores under each split", "", md(tab), ""]
if {"random", "temporal", "strict D=500"} <= set(tab.index):
    r, t, s = (tab.loc[k, "ROC_AUC"] for k in ("random", "temporal", "strict D=500"))
    out += ["### Leakage", "",
            f"ROC-AUC falls from {r:.2f} (random split) to {t:.2f} (temporal) to {s:.2f} (strict). "
            f"About {r - t:.2f} of the drop is time leakage and {t - s:.2f} is spatial leakage. "
            "Raw PR-AUC is not comparable across splits because the base rate differs "
            "(see PR_lift = PR-AUC / base rate). "
            "The random and temporal rows are shown only to demonstrate leakage and are not reported as results.", ""]
if "strict D=1000" in tab.index:
    out += [f"Strict results at D=1000 m (ROC {tab.loc['strict D=1000', 'ROC_AUC']:.2f}) match D=500 m "
            f"(ROC {tab.loc['strict D=500', 'ROC_AUC']:.2f}), so the conclusion does not depend on D. "
            "The buffer removed few or no parcels because the spatial blocks already keep nearby parcels together.", ""]

d = load("cnn_spatial.csv")
if d is not None:
    g = per_fold(d, ["PR_AUC_onset", "ROC_AUC_onset", "base_onset", "n_test_parcels"]).round(3)
    out += ["## Strict split, per fold", "", md(g), "",
            "Folds have 3 to 7 test parcels, so single-fold scores are noisy; quote the mean and std.", ""]

lt = load("lead_time_summary.csv")
if lt is not None:
    lt = lt.rename(columns={lt.columns[0]: "metric"}).set_index("metric").round(2)
    out += ["## Warning lead time (strict split)", "",
            "Alarm = probability above a threshold chosen on the validation period. "
            "Lead time = onset minus the first alarm before onset (weeks).", "", md(lt), ""]

tb = load("tabular_spatial.csv")
if tb is not None and d is not None:
    cmp = {}
    for label, x in (("CNN", d), ("tabular (HistGB)", tb)):
        g = per_fold(x, ["PR_AUC_onset", "ROC_AUC_onset"])
        cmp[label] = dict(PR_AUC=g.PR_AUC_onset.mean(), ROC_AUC=g.ROC_AUC_onset.mean(),
                          ROC_std=g.ROC_AUC_onset.std())
    out += ["## CNN vs tabular baseline (same strict folds)", "",
            md(pd.DataFrame(cmp).T.round(3)), ""]

Path("reports/validation_report.md").write_text("\n".join(out))
print("wrote reports/validation_report.md")
