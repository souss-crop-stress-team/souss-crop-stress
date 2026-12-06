"""Clean raw parcel polygons and save them in the shared project format."""

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely import force_2d, make_valid

TARGET_CRS = "EPSG:32629"
COLUMNS = ["parcel_id", "crop", "area_ha", "geometry"]
ROOT = Path(__file__).resolve().parents[2]


def clean_text(series):
    """Strip strings and turn empty values into missing values."""
    return series.astype("string").str.strip().replace("", pd.NA)


def polygons_only(gdf):
    """Explode multi-part geometries and keep non-empty polygons."""
    # Two passes: make_valid can return a collection that contains MultiPolygons.
    gdf = gdf.explode(index_parts=False).explode(index_parts=False)
    keep = (gdf.geom_type == "Polygon") & ~gdf.geometry.is_empty
    return gdf[keep].reset_index(drop=True)


def assign_ids(gdf):
    """Fill missing parcel_id values with unused P01, P02, ... codes."""
    ids = gdf["parcel_id"]
    duplicated = sorted(ids.dropna()[ids.dropna().duplicated()].unique())
    if duplicated:
        sys.exit(f"ERROR: duplicate parcel_id in input: {duplicated}")

    used = set(ids.dropna())
    number = 1
    for i in gdf.index[ids.isna()]:
        while f"P{number:02d}" in used:
            number += 1
        gdf.loc[i, "parcel_id"] = f"P{number:02d}"
        used.add(f"P{number:02d}")
        print(f"  feature #{i + 1} had no parcel_id -> P{number:02d}")
    return gdf


def read_inputs(paths):
    """Read every input file and stack them, in the given order."""
    frames = []
    for path in paths:
        if not path.exists():
            sys.exit(f"ERROR: input file not found: {path}")
        gdf = gpd.read_file(path)
        if gdf.crs is None:
            gdf = gdf.set_crs("EPSG:4326")
        if "crop" not in gdf.columns and "class" in gdf.columns:
            gdf = gdf.rename(columns={"class": "crop"})
        print(f"Read {len(gdf)} feature(s) from {path.name}")
        for col in ("parcel_id", "crop"):
            if col not in gdf.columns:
                gdf[col] = pd.NA
            gdf[col] = clean_text(gdf[col])
        frames.append(gdf[["parcel_id", "crop", "geometry"]].to_crs("EPSG:4326"))
    return pd.concat(frames, ignore_index=True)


def drop_duplicates(gdf, min_iou=0.9):
    """Keep one copy of polygons that cover (almost) the same ground.

    The later copy wins (newer shape and values). Values it lacks are taken
    from the earlier copy.
    """
    shapes = [make_valid(force_2d(g)) for g in gdf.geometry.to_crs(TARGET_CRS)]
    bounds = [shape.bounds for shape in shapes]
    kept = []
    removed = 0
    for i in range(len(gdf)):
        for k, j in enumerate(kept):
            left_i, bottom_i, right_i, top_i = bounds[i]
            left_j, bottom_j, right_j, top_j = bounds[j]
            if right_i < left_j or right_j < left_i or top_i < bottom_j or top_j < bottom_i:
                continue
            union = shapes[i].union(shapes[j]).area
            if union and shapes[i].intersection(shapes[j]).area / union >= min_iou:
                for col in ("parcel_id", "crop"):
                    old, new = gdf.at[j, col], gdf.at[i, col]
                    if pd.isna(new):
                        gdf.at[i, col] = old
                    elif pd.notna(old) and old != new:
                        print(f"WARNING: same polygon, {col} '{old}' replaced by '{new}'")
                kept[k] = i
                removed += 1
                break
        else:
            kept.append(i)
    if removed:
        print(f"  removed {removed} duplicate polygon(s)")
    return gdf.loc[kept].reset_index(drop=True)


def prepare(raw, shrink_m, min_area_ha):
    if raw.crs is None:
        raw = raw.set_crs("EPSG:4326")
    gdf = raw.reset_index(drop=True).copy()

    for col in ("parcel_id", "crop"):
        if col not in gdf.columns:
            gdf[col] = pd.NA
        gdf[col] = clean_text(gdf[col])

    is_area = gdf.geom_type.isin(["Polygon", "MultiPolygon", "GeometryCollection"])
    if (~is_area).any():
        print(f"  dropped {(~is_area).sum()} feature(s) that are not polygons")
    gdf = gdf[is_area].reset_index(drop=True)
    if gdf.empty:
        sys.exit("ERROR: no polygons found in the input file")

    gdf = drop_duplicates(gdf)
    gdf = assign_ids(gdf)
    gdf["crop"] = gdf["crop"].fillna("unknown")
    input_ids = set(gdf["parcel_id"])

    # Reproject first, so that buffer and area are in metres.
    gdf = gdf.to_crs(TARGET_CRS)
    gdf["geometry"] = [make_valid(force_2d(g)) for g in gdf.geometry]
    gdf = polygons_only(gdf)

    # Negative buffer removes mixed edge pixels. It can split or erase a parcel.
    gdf["geometry"] = gdf.geometry.buffer(-shrink_m)
    gdf = polygons_only(gdf)

    gdf["area_ha"] = gdf.geometry.area / 10_000
    small = gdf["area_ha"] < min_area_ha
    for row in gdf[small].itertuples():
        print(f"  dropped a piece of {row.parcel_id}: {row.area_ha:.2f} ha")
    gdf = gdf[~small].reset_index(drop=True)

    lost = sorted(input_ids - set(gdf["parcel_id"]))
    if lost:
        print(f"WARNING: parcels removed completely: {lost}")
    if gdf.empty:
        sys.exit("ERROR: no parcel left after shrinking and filtering")

    # Split parcels get a suffix: P03 -> P03_1, P03_2 (largest first).
    gdf = gdf.sort_values(["parcel_id", "area_ha"], ascending=[True, False])
    gdf = gdf.reset_index(drop=True)
    split = gdf["parcel_id"].duplicated(keep=False)
    part = (gdf.groupby("parcel_id").cumcount() + 1).astype(str)
    gdf.loc[split, "parcel_id"] = gdf.loc[split, "parcel_id"] + "_" + part[split]
    if not gdf["parcel_id"].is_unique:
        sys.exit("ERROR: parcel_id not unique after split; avoid IDs like P03_1")

    gdf["area_ha"] = gdf["area_ha"].round(3)
    return gdf[COLUMNS]


def warn_overlaps(gdf):
    left, right = gdf.sindex.query(gdf.geometry, predicate="intersects")
    for i, j in zip(left, right):
        if i < j:
            area = gdf.geometry.iloc[i].intersection(gdf.geometry.iloc[j]).area
            if area > 1:
                a, b = gdf["parcel_id"].iloc[i], gdf["parcel_id"].iloc[j]
                print(f"WARNING: {a} and {b} overlap by {area:.0f} m2")


def main():
    folder = ROOT / "data" / "parcels"

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    defaults = [folder / "parcels_raw.geojson", folder / "parcels_raw23.geojson"]
    parser.add_argument("--input", type=Path, nargs="+", default=defaults)
    parser.add_argument("--outdir", type=Path, default=folder)
    parser.add_argument("--shrink", type=float, default=10.0, help="metres")
    parser.add_argument("--min-area", type=float, default=0.5, help="hectares")
    args = parser.parse_args()

    raw = read_inputs(args.input)
    parcels = prepare(raw, args.shrink, args.min_area)
    warn_overlaps(parcels)

    wgs84 = parcels.to_crs("EPSG:4326")
    west, _, east, _ = wgs84.total_bounds
    if west < -12 or east > -6:
        print("WARNING: some parcels are outside UTM zone 29N; check coordinates")

    args.outdir.mkdir(parents=True, exist_ok=True)
    parcels.to_parquet(args.outdir / "parcels.parquet", index=False)
    wgs84.to_file(args.outdir / "parcels.geojson", driver="GeoJSON")

    print()
    print(parcels.drop(columns="geometry").to_string(index=False))
    print(f"\nSaved {len(parcels)} parcels, {parcels['area_ha'].sum():.1f} ha total")


if __name__ == "__main__":
    main()
