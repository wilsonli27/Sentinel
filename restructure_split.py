"""
Stage 3a: physically restructure Dataset_Split into the tile-safe layout
proposed in proposed_split_manifest.csv.

Renames current train/val/test -> train_LEAKY/val_LEAKY/test_LEAKY (kept as a
second safety net alongside Dataset_Split_BACKUP), creates fresh empty
train/val/test folders, and copies each file into its new home per the
manifest. Aborts loudly with a non-zero exit code on any inconsistency
rather than guessing or partially proceeding.
"""

import os
import shutil
import sys

import pandas as pd

BASE_DIR = r"D:\Users\Wilson\Downloads\Sentinel\image_cnn\Dataset_Split"
SPLITS = ("train", "val", "test")
MAPPING_CSV = "patch_tile_mapping.csv"
MANIFEST_CSV = "proposed_split_manifest.csv"
EXPECTED_COUNTS = {"train": 1104, "val": 194, "test": 162}


def fail(msg):
    print(f"\n[ABORT] {msg}")
    sys.exit(1)


def main():
    for s in SPLITS:
        leaky = os.path.join(BASE_DIR, f"{s}_LEAKY")
        if os.path.exists(leaky):
            fail(
                f"'{leaky}' already exists. A previous run may be incomplete. "
                f"Resolve manually before re-running."
            )

    mapping = pd.read_csv(MAPPING_CSV)
    manifest = pd.read_csv(MANIFEST_CSV)

    merged = mapping.merge(manifest, on="filename", how="inner", suffixes=("_old", "_new"))
    if len(merged) != len(mapping) or len(merged) != len(manifest):
        fail(
            f"Join mismatch: mapping={len(mapping)} rows, manifest={len(manifest)} rows, "
            f"joined={len(merged)} rows. Some filenames exist in only one CSV."
        )

    triples = list(zip(merged["filename"], merged["split"], merged["proposed_split"]))
    print(f"Loaded {len(triples)} filename/old_split/new_split triples.")

    for s in SPLITS:
        src = os.path.join(BASE_DIR, s)
        dst = os.path.join(BASE_DIR, f"{s}_LEAKY")
        if not os.path.isdir(src):
            fail(f"Expected existing folder '{src}' not found.")
        os.rename(src, dst)
        print(f"Renamed {src} -> {dst}")

    for s in SPLITS:
        os.makedirs(os.path.join(BASE_DIR, s), exist_ok=False)
    print("Created fresh empty train/val/test folders.")

    copy_failures = []
    copied = {s: 0 for s in SPLITS}

    for filename, old_split, new_split in triples:
        src = os.path.join(BASE_DIR, f"{old_split}_LEAKY", filename)
        dst = os.path.join(BASE_DIR, new_split, filename)
        if not os.path.isfile(src):
            copy_failures.append((filename, old_split, new_split, "source missing"))
            continue
        try:
            shutil.copy2(src, dst)
            copied[new_split] += 1
        except Exception as e:
            copy_failures.append((filename, old_split, new_split, str(e)))

    print(f"Copy pass complete: {sum(copied.values())} succeeded, {len(copy_failures)} failed.")

    problems = []
    if copy_failures:
        problems.append(f"{len(copy_failures)} copy failure(s):")
        for f in copy_failures[:20]:
            problems.append(f"  {f}")

    actual_counts = {}
    for s in SPLITS:
        actual = len([f for f in os.listdir(os.path.join(BASE_DIR, s)) if f.endswith(".tif")])
        actual_counts[s] = actual
        if actual != EXPECTED_COUNTS[s]:
            problems.append(f"Folder '{s}': expected {EXPECTED_COUNTS[s]} files, found {actual}")

    for s in SPLITS:
        expected_names = set(merged.loc[merged["proposed_split"] == s, "filename"])
        actual_names = set(os.listdir(os.path.join(BASE_DIR, s)))
        missing_names = expected_names - actual_names
        if missing_names:
            problems.append(
                f"Folder '{s}': {len(missing_names)} manifest file(s) missing on disk, "
                f"e.g. {list(missing_names)[:5]}"
            )

    if problems:
        print("\n".join(problems))
        fail(
            "Verification failed. train/val/test left in whatever partial state resulted; "
            "*_LEAKY folders and Dataset_Split_BACKUP are untouched and safe. "
            "Fix inputs and re-run from scratch (remove partial train/val/test/_LEAKY manually first)."
        )

    print("\n" + "=" * 50)
    print("RESTRUCTURE SUCCESSFUL")
    for s in SPLITS:
        print(f"  {s}: {actual_counts[s]} files (expected {EXPECTED_COUNTS[s]}) OK")
    print("  Copy failures: 0")
    print("  *_LEAKY folders and Dataset_Split_BACKUP preserved untouched.")
    print("=" * 50)
    sys.exit(0)


if __name__ == "__main__":
    main()
