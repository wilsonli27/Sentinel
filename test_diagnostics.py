"""
Read-only diagnostics on the retrained model, built on top of
test_evaluation.py's existing model-loading / prediction logic
(run_predictions). Does not modify the model or any training files.

1. Confusion matrix + per-class pixel support -- test set.
2. Conventional (class=1) precision/recall/F1 broken down by tile_id,
   using patch_tile_mapping.csv to map test filenames -> tile_id.
3. Per-class F1 on the val set vs. the test set, for comparison.
4. Majority-class baseline accuracy on the test set, for context.
"""

import os

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import confusion_matrix, f1_score

from test_evaluation import CLASSES, MODEL_PATH, run_predictions
from test_set_generator import TestPatchGenerator

BASE_DIR = r"D:\Users\Wilson\Downloads\Sentinel\image_cnn\Dataset_Split"
VAL_DIR = os.path.join(BASE_DIR, "val")
MAPPING_CSV = "patch_tile_mapping.csv"

CONV_IDX = CLASSES.index('Conventional')


def safe_div(n, d):
    return n / d if d > 0 else 0.0


def main():
    print(f"Loading model: {MODEL_PATH}")
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    # ---------------------------------------------------------------
    # Predictions on the test set (reused for sections 1, 2, 3, 4)
    # ---------------------------------------------------------------
    test_gen = TestPatchGenerator()
    print(f"\nRunning predictions on TEST set ({len(test_gen.tiff_files)} patches, {len(test_gen)} batches)...")
    test_files, test_true_hard, test_pred_hard, _, _, _ = run_predictions(model, test_gen)

    y_true_test = test_true_hard.reshape(-1)
    y_pred_test = test_pred_hard.reshape(-1)

    # ================================================================
    # 1. Confusion matrix + per-class support (test set)
    # ================================================================
    print("\n" + "=" * 70)
    print("1. CONFUSION MATRIX (pixel counts, rows=true, cols=predicted) -- TEST SET")
    print("=" * 70)

    cm = confusion_matrix(y_true_test, y_pred_test, labels=[0, 1, 2])
    cm_df = pd.DataFrame(cm, index=[f"true_{c}" for c in CLASSES], columns=[f"pred_{c}" for c in CLASSES])
    print(cm_df.to_string())

    support = [int(np.sum(y_true_test == c)) for c in [0, 1, 2]]
    print("\nPer-class pixel support (true pixel count):")
    for c, s in zip(CLASSES, support):
        print(f"  {c}: {s:,}")

    # ================================================================
    # 2. Conventional precision/recall/F1 by tile_id
    # ================================================================
    print("\n" + "=" * 70)
    print("2. CONVENTIONAL (class=1) PRECISION/RECALL/F1 BY TILE_ID -- TEST SET")
    print("=" * 70)

    mapping = pd.read_csv(MAPPING_CSV)
    filename_to_tile = dict(zip(mapping['filename'], mapping['tile_id']))
    filename_to_class = dict(zip(mapping['filename'], mapping['class']))

    missing = [f for f in test_files if f not in filename_to_tile]
    if missing:
        print(f"WARNING: {len(missing)} test filenames not found in {MAPPING_CSV}: {missing[:5]}")

    tile_stats = {}
    for i, fname in enumerate(test_files):
        tile_id = filename_to_tile.get(fname, "UNKNOWN")
        cls = filename_to_class.get(fname, "UNKNOWN")

        true_pix = test_true_hard[i]
        pred_pix = test_pred_hard[i]

        tp = int(np.sum((true_pix == CONV_IDX) & (pred_pix == CONV_IDX)))
        fp = int(np.sum((true_pix != CONV_IDX) & (pred_pix == CONV_IDX)))
        fn = int(np.sum((true_pix == CONV_IDX) & (pred_pix != CONV_IDX)))
        conv_pixels = int(np.sum(true_pix == CONV_IDX))

        st = tile_stats.setdefault(tile_id, {
            'tp': 0, 'fp': 0, 'fn': 0,
            'conv_patches': 0, 'total_patches': 0, 'conv_pixel_support': 0,
        })
        st['tp'] += tp
        st['fp'] += fp
        st['fn'] += fn
        st['conv_pixel_support'] += conv_pixels
        st['total_patches'] += 1
        if cls == 'Conv':
            st['conv_patches'] += 1

    rows = []
    for tile_id, st in tile_stats.items():
        tp, fp, fn = st['tp'], st['fp'], st['fn']
        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        f1 = safe_div(2 * precision * recall, precision + recall)
        rows.append({
            'tile_id': tile_id,
            'conv_patches': st['conv_patches'],
            'total_patches': st['total_patches'],
            'conv_pixel_support': st['conv_pixel_support'],
            'precision': precision,
            'recall': recall,
            'f1': f1,
        })

    tile_df = pd.DataFrame(rows).sort_values('conv_pixel_support', ascending=False).reset_index(drop=True)
    print(tile_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n(Note: tiles with conv_pixel_support=0 have no true Conventional pixels at all --")
    print(" their precision/recall/F1 are computed via the zero_division=0 convention and")
    print(" should be read as 'not applicable', not as a real negative result.)")

    total_conv_pixel_support = int(tile_df['conv_pixel_support'].sum())
    print(f"\nTotal Conventional true-pixel support across test set: {total_conv_pixel_support:,}")
    if total_conv_pixel_support > 0:
        top3 = tile_df[tile_df['conv_pixel_support'] > 0].head(3)
        top3_share = top3['conv_pixel_support'].sum() / total_conv_pixel_support
        print(f"Top {len(top3)} tile(s) by Conventional pixel support account for "
              f"{top3_share:.1%} of all Conventional pixels in the test set.")

    # ================================================================
    # 3. Val set per-class F1 vs. test set (val is optimistic -- used for model selection)
    # ================================================================
    print("\n" + "=" * 70)
    print("3. PER-CLASS F1 -- VAL SET (used for model selection; optimistic) VS TEST SET")
    print("=" * 70)

    val_gen = TestPatchGenerator(tiff_dir=VAL_DIR)
    print(f"Running predictions on VAL set ({len(val_gen.tiff_files)} patches, {len(val_gen)} batches)...")
    _, val_true_hard, val_pred_hard, _, _, _ = run_predictions(model, val_gen)

    y_true_val = val_true_hard.reshape(-1)
    y_pred_val = val_pred_hard.reshape(-1)

    f1_val = f1_score(y_true_val, y_pred_val, labels=[0, 1, 2], average=None, zero_division=0)
    f1_test = f1_score(y_true_test, y_pred_test, labels=[0, 1, 2], average=None, zero_division=0)

    compare_df = pd.DataFrame({
        'class': CLASSES,
        'f1_val': f1_val,
        'f1_test': f1_test,
        'val_minus_test': f1_val - f1_test,
    })
    print(compare_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # ================================================================
    # 4. Majority-class baseline accuracy (test set)
    # ================================================================
    print("\n" + "=" * 70)
    print("4. MAJORITY-CLASS BASELINE ACCURACY -- TEST SET")
    print("=" * 70)

    counts = np.array(support)
    majority_idx = int(np.argmax(counts))
    baseline_acc = counts[majority_idx] / counts.sum()
    actual_acc = np.sum(y_true_test == y_pred_test) / y_true_test.size

    print(f"Majority class: {CLASSES[majority_idx]} ({counts[majority_idx]:,} / {counts.sum():,} pixels "
          f"= {baseline_acc:.4f})")
    print(f"Baseline accuracy (always predict {CLASSES[majority_idx]}): {baseline_acc:.4f}")
    print(f"Actual model accuracy: {actual_acc:.4f}")
    print(f"Improvement over baseline: {actual_acc - baseline_acc:+.4f}")


if __name__ == "__main__":
    main()
