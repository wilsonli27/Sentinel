"""
Stage 1 diagnostic: detect geographic tile leakage across Dataset_Split/{train,val,test}.

Read-only against the .tif patches. For each patch, recovers its true centroid
from embedded georeferencing (filenames do not encode location), buckets it into
a 5x5 degree tile using the same convention as Clustering_mod1.py
(tile_id = f"Tile_X{floor(lon/5)*5}_Y{floor(lat/5)*5}"), and flags patches whose
16km bounding box comes within ~10km of a tile boundary.

Outputs patch_tile_mapping.csv and prints a leakage summary across all three splits.
"""

import math
import os
import re

import pandas as pd
import rasterio
import rasterio.warp

DATASET_SPLIT_DIR = "image_cnn/Dataset_Split"
SPLITS = ("train", "val", "test")
OUTPUT_CSV = "patch_tile_mapping.csv"

TILE_SIZE_DEG = 5.0
BOUNDARY_THRESHOLD_M = 10_000.0
METERS_PER_DEG_LAT = 111_320.0

CLASS_RE_NORMAL = re.compile(r"^Patch_(\d+)_(Conv|Trad|Cons)_S1S2\.tif$", re.IGNORECASE)
CLASS_RE_BOOSTER = re.compile(r"^Patch_Booster_(\d+)_CONS_S1S2\.tif$", re.IGNORECASE)


def parse_class(filename):
    m = CLASS_RE_BOOSTER.match(filename)
    if m:
        return "Cons"
    m = CLASS_RE_NORMAL.match(filename)
    if m:
        return m.group(2).capitalize()
    return None


def get_bounds_wgs84(path):
    with rasterio.open(path) as ds:
        bounds = ds.bounds
        if ds.crs is not None and not ds.crs.is_geographic:
            left, bottom, right, top = rasterio.warp.transform_bounds(
                ds.crs, "EPSG:4326", *bounds
            )
        else:
            left, bottom, right, top = bounds
    return left, bottom, right, top


def tile_id_for(lon, lat):
    tx = math.floor(lon / TILE_SIZE_DEG) * TILE_SIZE_DEG
    ty = math.floor(lat / TILE_SIZE_DEG) * TILE_SIZE_DEG
    return f"Tile_X{int(tx)}_Y{int(ty)}"


def dist_to_gridline_deg(v):
    m = v % TILE_SIZE_DEG
    return min(m, TILE_SIZE_DEG - m)


def is_near_boundary(left, bottom, right, top, centroid_lat):
    straddles_lon = math.floor(left / TILE_SIZE_DEG) != math.floor(right / TILE_SIZE_DEG)
    straddles_lat = math.floor(bottom / TILE_SIZE_DEG) != math.floor(top / TILE_SIZE_DEG)
    if straddles_lon or straddles_lat:
        return True

    lon_dist_deg = min(dist_to_gridline_deg(left), dist_to_gridline_deg(right))
    lat_dist_deg = min(dist_to_gridline_deg(bottom), dist_to_gridline_deg(top))

    meters_per_deg_lon = METERS_PER_DEG_LAT * math.cos(math.radians(centroid_lat))
    lon_dist_m = lon_dist_deg * meters_per_deg_lon
    lat_dist_m = lat_dist_deg * METERS_PER_DEG_LAT

    return lon_dist_m < BOUNDARY_THRESHOLD_M or lat_dist_m < BOUNDARY_THRESHOLD_M


def main():
    rows = []
    skipped = []

    for split in SPLITS:
        split_dir = os.path.join(DATASET_SPLIT_DIR, split)
        if not os.path.isdir(split_dir):
            print(f"Dataset_Split/{split} not found — skipping")
            continue

        filenames = sorted(f for f in os.listdir(split_dir) if f.lower().endswith(".tif"))
        for filename in filenames:
            cls = parse_class(filename)
            if cls is None:
                skipped.append((split, filename))
                continue

            path = os.path.join(split_dir, filename)
            left, bottom, right, top = get_bounds_wgs84(path)
            centroid_lon = (left + right) / 2.0
            centroid_lat = (bottom + top) / 2.0
            tile_id = tile_id_for(centroid_lon, centroid_lat)
            near_boundary = is_near_boundary(left, bottom, right, top, centroid_lat)

            rows.append(
                {
                    "filename": filename,
                    "split": split,
                    "class": cls,
                    "centroid_lon": centroid_lon,
                    "centroid_lat": centroid_lat,
                    "tile_id": tile_id,
                    "near_boundary": near_boundary,
                }
            )

    if skipped:
        print(f"\nWARNING: {len(skipped)} file(s) did not match either filename pattern and were skipped:")
        for split, filename in skipped:
            print(f"  [{split}] {filename}")

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nWrote {len(df)} rows to {OUTPUT_CSV}")

    # ---- Summary ----
    print("\n" + "=" * 60)
    print("STAGE 1 SUMMARY")
    print("=" * 60)

    print(f"\nTotal unique tile_ids: {df['tile_id'].nunique()}")

    print("\nPer-tile patch count + class breakdown:")
    tile_class_counts = (
        df.groupby(["tile_id", "class"]).size().unstack(fill_value=0)
    )
    for cls in ("Conv", "Trad", "Cons"):
        if cls not in tile_class_counts.columns:
            tile_class_counts[cls] = 0
    tile_class_counts["Total"] = tile_class_counts[["Conv", "Trad", "Cons"]].sum(axis=1)
    tile_class_counts = tile_class_counts.sort_values("Total", ascending=False)
    print(tile_class_counts.to_string())

    near_boundary_count = int(df["near_boundary"].sum())
    print(f"\nnear_boundary=True patch count: {near_boundary_count}")

    # Tile-id sets per split present in the data
    split_tiles = {}
    for split in SPLITS:
        split_tiles[split] = set(df.loc[df["split"] == split, "tile_id"].unique())

    present_splits = [s for s in SPLITS if s in df["split"].unique()]

    print("\nPairwise + three-way tile leakage breakdown:")
    from itertools import combinations

    for r in range(2, len(present_splits) + 1):
        for combo in combinations(present_splits, r):
            sets = [split_tiles[s] for s in combo]
            intersection = set.intersection(*sets)
            others = [s for s in present_splits if s not in combo]
            exclusive_intersection = intersection.copy()
            for other in others:
                exclusive_intersection -= split_tiles[other]
            patch_count = df[
                df["tile_id"].isin(exclusive_intersection)
            ].shape[0]
            label = " & ".join(combo) + (" only" if others else "")
            print(
                f"  Tiles in {label}: {len(exclusive_intersection)} tiles, "
                f"{patch_count} patches"
            )

    print("\nTiles present in exactly one split (clean):")
    for split in present_splits:
        others = [s for s in present_splits if s != split]
        exclusive = split_tiles[split].copy()
        for other in others:
            exclusive -= split_tiles[other]
        patch_count = df[df["tile_id"].isin(exclusive)].shape[0]
        print(f"  {split}-only: {len(exclusive)} tiles, {patch_count} patches")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
