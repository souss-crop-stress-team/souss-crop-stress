"""Check the Sentinel-2 Zarr files written by download_s2.py."""
import argparse
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr

warnings.filterwarnings("ignore", category=UserWarning)

TARGET_CRS = "EPSG:32629"
RESOLUTION = 20
BANDS = ["B04", "B08", "B11", "SCL"]

failures = []


def check(ok, message, detail=""):
    print(f"  [{'OK' if ok else 'FAIL'}] {message}" + (f" ({detail})" if detail else ""))
    if not ok:
        failures.append(message)


def grid_of(ds):
    return (
        float(ds.x.values[0]), float(ds.x.values[-1]), float(ds.y.values[0]),
        float(ds.y.values[-1]), ds.sizes["x"], ds.sizes["y"],
    )


def crs_of(ds):
    if "spatial_ref" in ds.coords and "crs_wkt" in ds["spatial_ref"].attrs:
        from pyproj import CRS

        return CRS.from_wkt(ds["spatial_ref"].attrs["crs_wkt"]).to_string()
    return str(ds.attrs.get("crs", "unknown"))


def parcel_raster(parcels, ds):
    """Integer image: index+1 of the parcel covering each pixel, 0 elsewhere."""
    from rasterio import features
    from rasterio.transform import from_origin

    transform = from_origin(float(ds.x.values[0]) - RESOLUTION / 2,
                            float(ds.y.values[0]) + RESOLUTION / 2, RESOLUTION, RESOLUTION)
    shapes = [(g, i + 1) for i, g in enumerate(parcels.geometry)]
    return features.rasterize(shapes, out_shape=(ds.sizes["y"], ds.sizes["x"]),
                              transform=transform, fill=0, dtype="int32")


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rasters", type=Path, default=root / "data/raw/s2_rasters")
    parser.add_argument("--parcels", type=Path, default=root / "data/parcels/parcels.parquet")
    parser.add_argument("--month", type=int, default=5, help="month shown in the NDVI table")
    args = parser.parse_args()

    files = sorted(args.rasters.glob("s2_*.zarr"))
    print(f"Found {len(files)} file(s) in {args.rasters}")
    check(len(files) >= 2, "at least 2 years of rasters", f"{len(files)} found")
    if not files:
        sys.exit(1)

    datasets = {int(f.stem.split("_")[1]): xr.open_zarr(f) for f in files}
    parcels = gpd.read_parquet(args.parcels).to_crs(TARGET_CRS).reset_index(drop=True)

    print("\n1. Structure: CRS, grid, extent, variables")
    ref_year = min(datasets)
    ref_grid = grid_of(datasets[ref_year])
    for year, ds in datasets.items():
        check(crs_of(ds) in (TARGET_CRS, "EPSG:32629"), f"{year}: CRS is {TARGET_CRS}", crs_of(ds))
        check(grid_of(ds) == ref_grid, f"{year}: same grid and extent as {ref_year}")
        check(abs(abs(float(ds.x.diff("x").median())) - RESOLUTION) < 1e-6, f"{year}: resolution {RESOLUTION} m")
        check(all(b in ds.data_vars for b in BANDS), f"{year}: variables {BANDS}")
        check(pd.Index(ds.time.values).is_monotonic_increasing, f"{year}: dates sorted")
        years_in_time = set(pd.DatetimeIndex(ds.time.values).year)
        check(years_in_time == {year}, f"{year}: all dates are in {year}", str(sorted(years_in_time)))

    print("\n2. Reflectance values")
    medians = {}
    for year, ds in datasets.items():
        for band in ["B04", "B08", "B11"]:
            sample = ds[band].isel(time=slice(None, None, max(1, ds.sizes["time"] // 12))).values
            vals = sample[np.isfinite(sample)]
            ok = vals.size > 0 and vals.min() >= 0 and np.percentile(vals, 99.9) <= 1.2
            check(ok, f"{year} {band}: values in 0..1.2", f"median {np.median(vals):.3f}" if vals.size else "all NaN")
            if band == "B08" and vals.size:
                medians[year] = float(np.median(vals))
    if len(medians) >= 3:
        for year, m in medians.items():
            others = np.median([v for y, v in medians.items() if y != year])
            check(abs(m - others) < 0.05, f"{year}: B08 brightness close to other years (offset check)",
                  f"{m:.3f} vs {others:.3f}")

    print("\n3. Parcels inside the rasters")
    pid = parcel_raster(parcels, datasets[ref_year])
    pixels = np.bincount(pid.ravel(), minlength=len(parcels) + 1)[1:]
    check((pixels > 0).all(), "every parcel covers at least one pixel",
          f"empty: {list(parcels.parcel_id[pixels == 0])}" if (pixels == 0).any() else f"min {pixels.min()} px")

    ndvi_table, valid_dates = {}, {}
    for year, ds in datasets.items():
        red, nir = ds["B04"].values, ds["B08"].values
        with np.errstate(invalid="ignore", divide="ignore"):
            ndvi = (nir - red) / (nir + red)
        per_parcel = np.full((ds.sizes["time"], len(parcels)), np.nan)
        for k in range(len(parcels)):
            m = pid == k + 1
            if m.any():
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    per_parcel[:, k] = np.nanmean(ndvi[:, m], axis=1)
        frame = pd.DataFrame(per_parcel, index=pd.DatetimeIndex(ds.time.values), columns=parcels.parcel_id)
        ndvi_table[year] = frame
        valid_dates[year] = frame.notna().sum()
        ok = np.nanmin(per_parcel) >= -0.3 and np.nanmax(per_parcel) <= 1.0
        check(ok, f"{year}: parcel NDVI between -0.3 and 1.0",
              f"min {np.nanmin(per_parcel):.2f}, max {np.nanmax(per_parcel):.2f}")
        pct = frame.notna().to_numpy().mean()
        check(pct > 0.15, f"{year}: parcels have valid data on enough dates", f"{pct:.0%} of parcel-dates")

    print("\n4. Valid dates per month (any parcel), look for holes")
    months = pd.DataFrame({y: t.notna().any(axis=1).groupby(t.index.month).sum() for y, t in ndvi_table.items()})
    print(months.reindex(range(1, 13)).fillna(0).astype(int).to_string())
    missing = {y: [m for m in range(1, 13) if months.get(y, pd.Series()).get(m, 0) == 0] for y in months}
    for y, m in missing.items():
        check(len(m) <= 2, f"{y}: at most 2 months without any valid date", f"missing months {m}" if m else "")

    print(f"\n5. Mean NDVI per parcel, month {args.month} (compare 2-3 parcels with the GEE series by hand)")
    table = pd.DataFrame({y: t[t.index.month == args.month].mean() for y, t in ndvi_table.items()}).round(2)
    table.insert(0, "px", pixels)
    print(table.to_string())

    print(f"\n{'ALL CHECKS PASSED' if not failures else f'{len(failures)} CHECK(S) FAILED'}")
    for f in failures:
        print("  -", f)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
