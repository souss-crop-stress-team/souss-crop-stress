
import numpy as np
import pandas as pd


# 1. LOAD DATA

df = (
    pd.read_parquet("data/processed/labeled.parquet")
    .sort_values(["parcel_id", "date"])
    .reset_index(drop=True)
)

df["date"] = pd.to_datetime(df["date"])

# Calculate raw NDMI anomaly first
df["z_raw"] = (df["NDMI"] - df["clim"]) / df["sigma"]

# Create groupby AFTER adding z_raw
g = df.groupby("parcel_id", sort=False)

f = pd.DataFrame(index=df.index)

f["parcel_id"] = df["parcel_id"]
f["date"] = df["date"]
f["ndmi"] = df["NDMI"]
f["ndvi"] = df["NDVI"]
f["z_raw"] = df["z_raw"]

# 2. CREATE FEATURES

g = df.groupby("parcel_id", sort=False)

f = pd.DataFrame(index=df.index)

f["parcel_id"] = df["parcel_id"]
f["date"] = df["date"]

# Current satellite observations
f["ndmi"] = df["NDMI"]
f["ndvi"] = df["NDVI"]

# Raw NDMI anomaly using existing training climatology
f["z_raw"] = (df["NDMI"] - df["clim"]) / df["sigma"]

# Historical anomaly features
for lag in (1, 2, 4):
    f[f"z_lag{lag}"] = g["z_raw"].shift(lag)

# NDMI and NDVI changes
for lag in (1, 2, 4):
    f[f"ndmi_diff{lag}"] = g["NDMI"].diff(lag)

f["ndvi_diff2"] = g["NDVI"].diff(2)

# Rolling satellite features
f["ndmi_mean4"] = g["NDMI"].transform(
    lambda s: s.rolling(4, min_periods=4).mean()
)

f["ndmi_std4"] = g["NDMI"].transform(
    lambda s: s.rolling(4, min_periods=4).std()
)

# 3. WEATHER FEATURES

weather_cols = [
    "temp_c",
    "precip_mm_7d",
    "pet_mm_7d",
    "radiation_mj",
    "soil_moisture"
]

for col in weather_cols:
    f[col] = df[col]

# Four-week accumulated weather
for col, output in [
    ("precip_mm_7d", "precip_4w"),
    ("pet_mm_7d", "pet_4w")
]:
    f[output] = g[col].transform(
        lambda s: s.rolling(4, min_periods=4).sum()
    )

# Soil moisture changes
f["soil_diff2"] = g["soil_moisture"].diff(2)

# 4. SEASONAL FEATURES

f["woy_sin"] = np.sin(2 * np.pi * df["woy"] / 52)
f["woy_cos"] = np.cos(2 * np.pi * df["woy"] / 52)


# 5. TARGET AND EVALUATION FLAGS

f["y"] = df["y"]
f["split"] = df["split"]

# Currently not stressed according to raw NDMI anomaly
f["currently_not_stressed"] = (f["z_raw"] >= -1.0).astype(int)


# 6. REMOVE INCOMPLETE FEATURE ROWS

f = f.replace([np.inf, -np.inf], np.nan)

print("\n=== MISSING VALUES BEFORE CLEANING ===")
print(f.isna().sum())

f = f.dropna().reset_index(drop=True)

# 7. DIAGNOSTICS

print("\n=== FEATURE DATASET ===")
print("Shape:", f.shape)
print("Parcels:", f["parcel_id"].nunique())
print("Date range:", f["date"].min(), "to", f["date"].max())

print("\n=== TARGET DISTRIBUTION ===")
print(f["y"].value_counts(normalize=True).round(3))

print("\n=== TARGET RATE BY SPLIT ===")
print(f.groupby("split")["y"].agg(["size", "mean"]).round(3))

print("\n=== CURRENTLY NON-STRESSED OBSERVATIONS ===")
onset = f[f["currently_not_stressed"] == 1]

print(
    onset.groupby("split")["y"]
    .agg(["size", "sum", "mean"])
    .round(3)
)

print("\n=== FEATURE SUMMARY ===")
print(f.describe().round(3))

print("\n=== FINAL MISSING VALUES ===")
print(f.isna().sum().sum())

print("\nFEATURE ENGINEERING COMPLETED")
