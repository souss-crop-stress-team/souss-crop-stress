"""Download Sentinel-2 L2A from Planetary Computer: one cloud-masked Zarr per year."""
import argparse
import shutil
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np

TARGET_CRS = "EPSG:32629"
RESOLUTION = 20  # metres
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "sentinel-2-l2a"
REFLECTANCE_BANDS = ["B04", "B08", "B11"]
BANDS = REFLECTANCE_BANDS + ["SCL"]

# Processing baseline 04.00 (25 Jan 2022) added +1000 to every DN.
BASELINE_CUTOFF = np.datetime64("2022-01-25")
DN_OFFSET = 1000

# SCL classes to remove: 0 no data, 1 saturated/defective, 3 cloud shadow,
# 8 cloud medium, 9 cloud high, 10 thin cirrus, 11 snow/ice.
# Kept: 2 dark area, 4 vegetation, 5 bare soil, 6 water, 7 unclassified.
SCL_BAD = [0, 1, 3, 8, 9, 10, 11]


def make_geobox(parcels, margin_m=40):
    """Grid covering all parcels, snapped to multiples of the resolution."""
    from odc.geo.geobox import GeoBox

    minx, miny, maxx, maxy = parcels.total_bounds
    r = RESOLUTION
    bbox = (
        np.floor((minx - margin_m) / r) * r,
        np.floor((miny - margin_m) / r) * r,
        np.ceil((maxx + margin_m) / r) * r,
        np.ceil((maxy + margin_m) / r) * r,
    )
    return GeoBox.from_bbox(bbox, crs=TARGET_CRS, resolution=r)


def to_reflectance(dn, time):
    """Raw DN -> reflectance 0..1. DN 0 is nodata; remove the baseline offset."""
    import xarray as xr

    offset = xr.where(time >= BASELINE_CUTOFF, DN_OFFSET, 0)
    refl = (dn.astype("float32") - offset) / 10000.0
    return refl.where(dn != 0).clip(min=0)


def process(ds):
    """Convert to reflectance and apply the SCL cloud mask."""
    good = ~ds["SCL"].isin(SCL_BAD)
    out = ds[["SCL"]].copy()
    for band in REFLECTANCE_BANDS:
        out[band] = to_reflectance(ds[band], ds["time"]).where(good)
    out["SCL"] = ds["SCL"].astype("uint8")
    return out[BANDS]


def download_year(year, catalog, geobox, parcels_wgs84, max_cloud, outdir, overwrite):
    import odc.stac
    import planetary_computer

    target = outdir / f"s2_{year}.zarr"
    if target.exists() and not overwrite:
        print(f"[{year}] {target.name} exists, skipping (use --overwrite)")
        return

    search = catalog.search(
        collections=[COLLECTION],
        bbox=tuple(parcels_wgs84.total_bounds),
        datetime=f"{year}-01-01/{year}-12-31",
        query={"eo:cloud_cover": {"lt": max_cloud}},
    )
    items = list(search.items())
    print(f"[{year}] {len(items)} scenes with cloud cover < {max_cloud}%")
    if not items:
        print(f"[{year}] nothing to download")
        return

    ds = odc.stac.load(
        items,
        bands=BANDS,
        geobox=geobox,
        groupby="solar_day",  # merge tiles of the same day into one image
        resampling={"SCL": "nearest", "*": "average"},
        chunks={"time": 1, "x": 512, "y": 512},
        patch_url=planetary_computer.sign,  # sign lazily, tokens expire
    )
    ds = process(ds)
    ds.attrs.update(crs=TARGET_CRS, resolution_m=RESOLUTION, year=year)

    # Write to a temporary folder first, so a failed run leaves no half-file.
    outdir.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"[{year}] downloading {ds.sizes['time']} dates, grid {ds.sizes['y']}x{ds.sizes['x']} ...")
    ds.to_zarr(tmp, mode="w")
    shutil.rmtree(target, ignore_errors=True)
    tmp.rename(target)

    valid = float(ds["B04"].notnull().mean().compute())
    print(f"[{year}] saved {target} ({valid:.0%} of pixel-dates valid after masking)")


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--years", type=int, nargs="+", default=[2021, 2022, 2023, 2024, 2025])
    parser.add_argument("--parcels", type=Path, default=root / "data/parcels/parcels.parquet")
    parser.add_argument("--outdir", type=Path, default=root / "data/raw/s2_rasters")
    parser.add_argument("--max-cloud", type=float, default=80, help="scene cloud cover, %%")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not args.parcels.exists():
        sys.exit(f"ERROR: {args.parcels} not found. Run prepare_parcels.py first.")

    import pystac_client

    parcels = gpd.read_parquet(args.parcels)
    if str(parcels.crs) != TARGET_CRS:
        parcels = parcels.to_crs(TARGET_CRS)
    parcels_wgs84 = parcels.to_crs("EPSG:4326")

    geobox = make_geobox(parcels)
    print(f"{len(parcels)} parcels, grid {geobox.shape[0]}x{geobox.shape[1]} px at {RESOLUTION} m")

    catalog = pystac_client.Client.open(STAC_URL)
    for year in args.years:
        download_year(year, catalog, geobox, parcels_wgs84, args.max_cloud, args.outdir, args.overwrite)


if __name__ == "__main__":
    main()