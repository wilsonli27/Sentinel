"""
Stage 2: propose a tile-safe train/val/test split from patch_tile_mapping.csv.

Pools all patches (regardless of their current split) and reassigns them at the
TILE level (never splitting one tile's patches across partitions), targeting a
~70/15/15 ratio stratified by class. Uses StratifiedGroupKFold as the primary
mechanism, followed by a mandatory verification-and-fix pass to guarantee every
split contains all three classes (Conv/Trad/Cons).

Reads patch_tile_mapping.csv only -- never re-touches the .tif files.
Writes proposed_split_manifest.csv (does not move any real dataset files).
"""

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

INPUT_CSV = "patch_tile_mapping.csv"
OUTPUT_CSV = "proposed_split_manifest.csv"
RANDOM_STATE = 42
CLASSES = ("Conv", "Trad", "Cons")


def assign_via_stratified_group_kfold(df):
    sgkf1 = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=RANDOM_STATE)
    train_val_idx, test_idx = next(
        sgkf1.split(X=df, y=df["class"], groups=df["tile_id"])
    )

    remainder = df.iloc[train_val_idx]
    sgkf2 = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=RANDOM_STATE)
    train_idx_rel, val_idx_rel = next(
        sgkf2.split(X=remainder, y=remainder["class"], groups=remainder["tile_id"])
    )

    train_idx = remainder.iloc[train_idx_rel].index
    val_idx = remainder.iloc[val_idx_rel].index
    test_idx = df.iloc[test_idx].index

    proposed = pd.Series(index=df.index, dtype=object)
    proposed.loc[train_idx] = "train"
    proposed.loc[val_idx] = "val"
    proposed.loc[test_idx] = "test"
    return proposed


def tile_class_counts(df):
    return df.groupby(["tile_id", "class"]).size().unstack(fill_value=0)


def verify_and_fix(df, proposed, tile_counts):
    """Ensure every split contains all three classes by moving whole tiles
    from a surplus split to a deficient split (smallest qualifying tile first)."""
    tile_to_split = (
        df.assign(proposed_split=proposed)
        .drop_duplicates("tile_id")
        .set_index("tile_id")["proposed_split"]
        .to_dict()
    )

    max_iterations = 50
    for _ in range(max_iterations):
        split_classes_present = {}
        for split in ("train", "val", "test"):
            tiles_in_split = [t for t, s in tile_to_split.items() if s == split]
            classes_present = set()
            for t in tiles_in_split:
                classes_present |= set(tile_counts.columns[tile_counts.loc[t] > 0])
            split_classes_present[split] = classes_present

        missing = {
            split: set(CLASSES) - present
            for split, present in split_classes_present.items()
            if set(CLASSES) - present
        }
        if not missing:
            break

        fixed_one = False
        for deficient_split, missing_classes in missing.items():
            for cls in missing_classes:
                candidates = []
                for split in ("train", "val", "test"):
                    if split == deficient_split:
                        continue
                    for t, s in tile_to_split.items():
                        if s == split and tile_counts.loc[t, cls] > 0:
                            total_patches_in_tile = tile_counts.loc[t].sum()
                            candidates.append((total_patches_in_tile, t, split))
                if not candidates:
                    continue
                candidates.sort()
                _, tile_to_move, source_split = candidates[0]
                tile_to_split[tile_to_move] = deficient_split
                print(
                    f"  [fix] moved {tile_to_move} from {source_split} to "
                    f"{deficient_split} (provides missing class '{cls}')"
                )
                fixed_one = True
                break
            if fixed_one:
                break

        if not fixed_one:
            print(
                f"  WARNING: could not resolve missing classes {missing} "
                "-- no eligible tile to move without creating a new deficiency."
            )
            break

    new_proposed = df["tile_id"].map(tile_to_split)
    return new_proposed


def main():
    df = pd.read_csv(INPUT_CSV)

    proposed = assign_via_stratified_group_kfold(df)
    counts = tile_class_counts(df)

    print("Running verification-and-fix pass to guarantee all 3 classes in every split...")
    proposed = verify_and_fix(df, proposed, counts)

    df["proposed_split"] = proposed

    tile_to_split_final = df.drop_duplicates("tile_id").set_index("tile_id")["proposed_split"].to_dict()

    def compute_boundary_risk(row):
        if not row["near_boundary"]:
            return False
        try:
            parts = row["tile_id"].replace("Tile_X", "").replace("_Y", " ").split(" ")
            tx, ty = int(parts[0]), int(parts[1])
        except (ValueError, IndexError):
            return False
        own_split = tile_to_split_final.get(row["tile_id"])
        for dx in (-5, 0, 5):
            for dy in (-5, 0, 5):
                if dx == 0 and dy == 0:
                    continue
                neighbor_id = f"Tile_X{tx + dx}_Y{ty + dy}"
                neighbor_split = tile_to_split_final.get(neighbor_id)
                if neighbor_split is not None and neighbor_split != own_split:
                    return True
        return False

    df["boundary_risk"] = df.apply(compute_boundary_risk, axis=1)

    out = df[["filename", "class", "tile_id", "proposed_split", "boundary_risk"]]
    out.to_csv(OUTPUT_CSV, index=False)
    print(f"\nWrote {len(out)} rows to {OUTPUT_CSV}")

    print("\n" + "=" * 60)
    print("STAGE 2 SUMMARY")
    print("=" * 60)

    print("\nPer-class patch count in each proposed split:")
    print(df.groupby(["proposed_split", "class"]).size().unstack(fill_value=0).to_string())

    print("\nTotal patch count per proposed split:")
    print(df["proposed_split"].value_counts().to_string())

    print("\nTotal tile count per proposed split:")
    print(df.groupby("proposed_split")["tile_id"].nunique().to_string())

    print(f"\nboundary_risk=True patch count: {int(df['boundary_risk'].sum())}")

    print("\nVerification -- classes present per split:")
    for split in ("train", "val", "test"):
        classes_present = set(df.loc[df["proposed_split"] == split, "class"].unique())
        status = "OK" if classes_present == set(CLASSES) else "MISSING: " + str(set(CLASSES) - classes_present)
        print(f"  {split}: {sorted(classes_present)} -- {status}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
