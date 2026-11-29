"""
Final independent verification, run fresh -- does NOT read patch_tile_mapping.csv
or proposed_split_manifest.csv. Re-walks image_cnn/Dataset_Split/{train,val,test}
directly from disk right now, reopens every .tif with rasterio, and recomputes
each file's tile_id from scratch to confirm zero tile-level leakage remains
after the Stage 3 restructure.
"""

import math
import os
import re

import rasterio
import rasterio.warp

DATASET_SPLIT_DIR = "image_cnn/Dataset_Split"
SPLITS = ("train", "val", "test")
TILE_SIZE_DEG = 5.0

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


def tile_id_for(lon, lat):
    tx = math.floor(lon / TILE_SIZE_DEG) * TILE_SIZE_DEG
    ty = math.floor(lat / TILE_SIZE_DEG) * TILE_SIZE_DEG
    return f"Tile_X{int(tx)}_Y{int(ty)}"


def main():
    records = []  # (split, class, tile_id)
    skipped = []

    for split in SPLITS:
        split_dir = os.path.join(DATASET_SPLIT_DIR, split)
        filenames = sorted(f for f in os.listdir(split_dir) if f.lower().endswith(".tif"))
        for filename in filenames:
            cls = parse_class(filename)
            if cls is None:
                skipped.append((split, filename))
                continue

            path = os.path.join(split_dir, filename)
            with rasterio.open(path) as ds:
                bounds = ds.bounds
                if ds.crs is not None and not ds.crs.is_geographic:
                    left, bottom, right, top = rasterio.warp.transform_bounds(
                        ds.crs, "EPSG:4326", *bounds
                    )
                else:
                    left, bottom, right, top = bounds

            lon = (left + right) / 2.0
            lat = (bottom + top) / 2.0
            tile_id = tile_id_for(lon, lat)
            records.append((split, cls, tile_id))

    if skipped:
        print(f"WARNING: {len(skipped)} file(s) skipped (unparseable filename):")
        for split, filename in skipped:
            print(f"  [{split}] {filename}")

    print("=" * 60)
    print("INDEPENDENT VERIFICATION (recomputed from disk, no cached CSVs)")
    print("=" * 60)

    # --- Task 1: tile overlap check ---
    split_tiles = {s: set() for s in SPLITS}
    for split, cls, tile_id in records:
        split_tiles[split].add(tile_id)

    overlap_tiles = set()
    for i, s1 in enumerate(SPLITS):
        for s2 in SPLITS[i + 1:]:
            overlap_tiles |= split_tiles[s1] & split_tiles[s2]

    print(f"\nTotal files processed: {len(records)}")
    print(f"Unique tile_ids per split: " + ", ".join(f"{s}={len(split_tiles[s])}" for s in SPLITS))
    print(f"\nTILE OVERLAP COUNT (tiles appearing in more than one split): {len(overlap_tiles)}")
    if overlap_tiles:
        print("  Overlapping tile_ids:")
        for t in sorted(overlap_tiles):
            in_splits = [s for s in SPLITS if t in split_tiles[s]]
            print(f"    {t}: present in {in_splits}")
    else:
        print("  Confirmed: zero tile_id appears in more than one split.")

    # --- Task 2: per-class, per-split counts ---
    print("\nPer-class, per-split counts:")
    counts = {s: {"Conv": 0, "Trad": 0, "Cons": 0} for s in SPLITS}
    for split, cls, tile_id in records:
        counts[split][cls] += 1

    header = f"{'Split':<8}{'Conv':>8}{'Trad':>8}{'Cons':>8}{'Total':>8}"
    print(header)
    for s in SPLITS:
        row_total = sum(counts[s].values())
        print(f"{s:<8}{counts[s]['Conv']:>8}{counts[s]['Trad']:>8}{counts[s]['Cons']:>8}{row_total:>8}")

    grand_total = sum(sum(counts[s].values()) for s in SPLITS)
    print(f"\nGrand total: {grand_total}")

    print("=" * 60)


if __name__ == "__main__":
    main()
