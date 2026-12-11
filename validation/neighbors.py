import geopandas as gpd
import pandas as pd
import numpy as np

PARCELS_PATH = "data/parcels/parcels.parquet"  
ID_COL = "parcel_id"                  
METRIC_CRS = "EPSG:32629"

def load_parcels(path=PARCELS_PATH):
    gdf = gpd.read_parquet(path).to_crs(METRIC_CRS)
    gdf = gdf[[ID_COL, "geometry"]].copy()
    gdf["centroid"] = gdf.geometry.centroid
    gdf["area_m2"] = gdf.geometry.area
    return gdf

def nearest_distances(gdf):
    """Edge-to-edge distance from each parcel to its closest other parcel."""
    d = []
    for i, geom in enumerate(gdf.geometry):
        others = gdf.geometry.drop(gdf.index[i])
        d.append(others.distance(geom).min())
    return pd.Series(d, index=gdf[ID_COL], name="nearest_m")

def build_neighbors(gdf, D):
    """Pairs of parcels that touch or are within D meters (edge to edge)."""
    rows = []
    ids = gdf[ID_COL].tolist()
    geoms = gdf.geometry.tolist()
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            dist = geoms[i].distance(geoms[j])
            if dist <= D:
                rows.append((ids[i], ids[j], dist,
                             geoms[i].touches(geoms[j]) or dist == 0))
    nb = pd.DataFrame(rows, columns=["a", "b", "dist_m", "touching"])
    # make it symmetric so lookups work in both directions
    sym = pd.concat([nb, nb.rename(columns={"a": "b", "b": "a"})],
                    ignore_index=True)
    return sym

if __name__ == "__main__":
    gdf = load_parcels()
    print(gdf["area_m2"].describe())
    nn = nearest_distances(gdf)
    print(nn.describe())            # use this to choose D

    D = 500                         # meters, set after looking at the stats above
    nb = build_neighbors(gdf, D)
    nb.to_csv("data/parcels/parcel_neighbors.csv", index=False)

    # sanity checks
    n_nb = nb.groupby("a").size().reindex(gdf[ID_COL]).fillna(0)
    print("parcels with 0 neighbors:", (n_nb == 0).sum())
    print("avg neighbors per parcel:", n_nb.mean())
    assert set(nb["a"]) | set(nb["b"]) <= set(gdf[ID_COL])