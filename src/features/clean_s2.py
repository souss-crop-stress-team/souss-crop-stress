import pandas as pd
from pathlib import Path

df = pd.read_parquet("data/interim/s2_series.parquet")

DROP_THR = {"NDVI": 0.08, "NDMI": 0.06}   # clouds only push values down
SPIKE_THR = {"NDVI": 0.12, "NDMI": 0.10}  # isolated upward spikes

parts = []
for pid, g in df.groupby("parcel_id"):
    g = g.set_index("date").sort_index()[["NDVI", "NDMI"]]
    for col in ["NDVI", "NDMI"]:
        for _ in range(2):
            med = g[col].rolling(7, center=True, min_periods=3).median()
            g.loc[(med - g[col]) > DROP_THR[col], col] = float("nan")
    g = g.resample("7D").max()
    for col in ["NDVI", "NDMI"]:
        med = g[col].rolling(5, center=True, min_periods=3).median()
        g.loc[(g[col] - med) > SPIKE_THR[col], col] = float("nan")
    g = g.interpolate(limit=3)
    g["parcel_id"] = pid
    parts.append(g.reset_index())

clean = pd.concat(parts, ignore_index=True)
clean = clean[(clean["date"] >= "2017-04-15") & (clean["date"] <= "2025-11-30")]

print(clean.groupby("parcel_id")[["NDVI", "NDMI"]].count())
print(clean[["NDVI", "NDMI"]].isna().mean())


# drop parcels with too many gaps, fill the remaining short ones
bad = clean.groupby("parcel_id")["NDMI"].apply(lambda s: s.isna().mean())
print("NaN share per parcel:\n", bad.round(3))
keep = bad[bad < 0.1].index
print("Dropped parcels:", sorted(set(bad.index) - set(keep)))
clean = clean[clean["parcel_id"].isin(keep)].copy()
for col in ["NDVI", "NDMI"]:
    clean[col] = clean.groupby("parcel_id")[col].transform(
        lambda s: s.interpolate(limit_direction="both"))

clean.to_parquet("data/interim/s2_clean.parquet", index=False)
print(clean.head(10))