"""
Read-only evaluation of Global_Tillage_DualHead_Final.h5 on the leak-free
test split (all 162 patches, all 11 batches -- full set, no subsampling).

Methodology (matching the manuscript):
- Per-pixel Precision / Recall / F1 / Mean IoU: both the true proxy
  proportions and the predicted softmax are argmax-hardened to a single
  dominant class per pixel before comparison.
- Per-class ROC AUC / PR AUC (average_precision_score): the model's raw
  softmax probability for each class, scored against the argmax-hardened
  true label used as binary ground truth for that class.
- Regression head MAE: predicted reg_output vs. true mean proportions
  per patch.

Does not modify the model, the dataset, or any training files.

[r1 MASK] Masked copy of test_evaluation.py (the original is untouched).
- A pixel is valid iff the sum of its 3 label bands > 1e-6 after NaN -> 0.
  Every pixel metric (P/R/F1/IoU/ROC AUC/PR AUC/accuracy) uses valid pixels only,
  so the argmax of an all-zero label (-> class 0) never enters any metric.
- Regression MAE: target = class share among valid pixels (sums to 1); patches
  with zero valid pixels are dropped.
- Usage: python test_evaluation_masked.py [--model PATH] [--out_dir DIR]
  Outputs go to --out_dir (default results_v2/eval_masked/<model name>/).
"""

import os
import sys
import argparse

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    accuracy_score,
)

from test_set_generator import TestPatchGenerator

MODEL_PATH = "Global_Tillage_DualHead_Final.h5"
CLASSES = ['Conservational', 'Conventional', 'Traditional']
OUTPUT_CSV_NAME = "test_evaluation_results_masked.csv"  # [r1 MASK] written inside --out_dir
VALID_EPS = 1e-6  # [r1 MASK]


def valid_mask(true_seg):
    """[r1 MASK] (N,H,W,3) labels -> (N,H,W) bool, sum of bands (NaN->0) > 1e-6."""
    return np.nan_to_num(true_seg, nan=0.0).sum(axis=-1) > VALID_EPS


def run_predictions(model, gen):
    """Runs the model over every batch in `gen` (a TestPatchGenerator-style,
    deterministic, full-pass generator) and returns per-patch-aligned arrays:
      filenames      -- list of str, length N
      true_hard      -- (N, H, W) argmax-hardened true class per pixel
      pred_hard      -- (N, H, W) argmax-hardened predicted class per pixel
      pred_probs     -- (N, H, W, n_classes) raw softmax probabilities
      reg_true       -- (N, n_classes) true mean proportions per patch
      reg_pred       -- (N, n_classes) predicted reg_output per patch
      valid          -- (N, H, W) bool [r1 MASK] labeled pixels (band sum > 1e-6)
    Shared by test_evaluation.py and any other read-only diagnostic script
    that needs the same per-patch predictions without re-deriving them.
    NOTE [r1 MASK]: true_hard is still argmax over ALL pixels (unlabeled -> 0);
    callers must index it with `valid` before computing any metric.
    """
    valid_list = []
    filenames = []
    true_hard_list = []
    pred_hard_list = []
    pred_probs_list = []
    reg_true_list = []
    reg_pred_list = []

    for i in range(len(gen)):
        batch_files = gen.tiff_files[i * gen.batch_size:(i + 1) * gen.batch_size]
        X_batch, Y_dict = gen[i]
        true_seg = Y_dict['seg_output']
        true_reg = Y_dict['reg_output']

        seg_pred, reg_pred = model.predict(X_batch, verbose=0)

        true_hard = np.argmax(np.nan_to_num(true_seg, nan=0.0), axis=-1)
        pred_hard = np.argmax(seg_pred, axis=-1)
        valid_list.append(valid_mask(true_seg))  # [r1 MASK]

        filenames.extend(os.path.basename(f) for f in batch_files)
        true_hard_list.append(true_hard)
        pred_hard_list.append(pred_hard)
        pred_probs_list.append(seg_pred)
        reg_true_list.append(true_reg)
        reg_pred_list.append(reg_pred)

        print(f"  Batch {i + 1}/{len(gen)} processed ({X_batch.shape[0]} patches)")

    return (
        filenames,
        np.concatenate(true_hard_list, axis=0),
        np.concatenate(pred_hard_list, axis=0),
        np.concatenate(pred_probs_list, axis=0),
        np.concatenate(reg_true_list, axis=0),
        np.concatenate(reg_pred_list, axis=0),
        np.concatenate(valid_list, axis=0),
    )


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--model', default=MODEL_PATH)
    p.add_argument('--out_dir', default=None)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    model_path = args.model
    out_dir = args.out_dir or os.path.join(
        "results_v2", "eval_masked", os.path.splitext(os.path.basename(model_path))[0])
    os.makedirs(out_dir, exist_ok=True)
    output_csv = os.path.join(out_dir, OUTPUT_CSV_NAME)
    if os.path.exists(output_csv):
        sys.exit(f"Refusing to overwrite {output_csv}")

    print(f"Loading model: {model_path}")
    model = tf.keras.models.load_model(model_path, compile=False)

    gen = TestPatchGenerator()
    print(f"Evaluating on {len(gen.tiff_files)} test patches across {len(gen)} batches (full set, no subsampling).")

    _, true_hard_all, pred_hard_all, pred_probs_all, reg_true_all, reg_pred_all, valid_all = run_predictions(model, gen)

    # [r1 MASK] keep labeled pixels only
    keep = valid_all.reshape(-1)
    print(f"Valid pixels: {int(keep.sum()):,} / {keep.size:,} ({100 * (1 - keep.mean()):.2f}% masked)")
    y_true_pixels = true_hard_all.reshape(-1)[keep]
    y_pred_pixels = pred_hard_all.reshape(-1)[keep]
    y_pred_probs = pred_probs_all.reshape(-1, len(CLASSES))[keep]

    n_classes = len(CLASSES)
    labels = list(range(n_classes))

    precision = precision_score(y_true_pixels, y_pred_pixels, labels=labels, average=None, zero_division=0)
    recall = recall_score(y_true_pixels, y_pred_pixels, labels=labels, average=None, zero_division=0)
    f1 = f1_score(y_true_pixels, y_pred_pixels, labels=labels, average=None, zero_division=0)

    iou = np.zeros(n_classes)
    for c in labels:
        tp = np.sum((y_true_pixels == c) & (y_pred_pixels == c))
        fp = np.sum((y_true_pixels != c) & (y_pred_pixels == c))
        fn = np.sum((y_true_pixels == c) & (y_pred_pixels != c))
        denom = tp + fp + fn
        iou[c] = tp / denom if denom > 0 else 0.0

    roc_auc = np.zeros(n_classes)
    pr_auc = np.zeros(n_classes)
    for c in labels:
        y_true_bin = (y_true_pixels == c).astype(int)
        y_score = y_pred_probs[:, c]
        roc_auc[c] = roc_auc_score(y_true_bin, y_score)
        pr_auc[c] = average_precision_score(y_true_bin, y_score)

    overall_accuracy = accuracy_score(y_true_pixels, y_pred_pixels)
    # [r1 MASK] regression target = class share among valid pixels; zero-valid patches dropped
    reg_sum = np.nan_to_num(reg_true_all).sum(axis=1)
    reg_keep = reg_sum > VALID_EPS
    reg_share = np.nan_to_num(reg_true_all)[reg_keep] / reg_sum[reg_keep, None]
    reg_err = np.abs(reg_share - reg_pred_all[reg_keep])
    print(f"Regression: {int(reg_keep.sum())} patches used, {int((~reg_keep).sum())} dropped (zero valid pixels)")
    reg_mae_per_class = np.mean(reg_err, axis=0)
    reg_mae_overall = float(np.mean(reg_err))

    results = pd.DataFrame({
        'class': CLASSES,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'iou': iou,
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'reg_mae': reg_mae_per_class,
        'accuracy': [np.nan] * n_classes,
    })

    summary_row = pd.DataFrame([{
        'class': 'OVERALL',
        'precision': np.nan,
        'recall': np.nan,
        'f1': np.nan,
        'iou': np.nan,
        'roc_auc': np.nan,
        'pr_auc': np.nan,
        'reg_mae': reg_mae_overall,
        'accuracy': overall_accuracy,
    }])

    out = pd.concat([results, summary_row], ignore_index=True)

    print("\n" + "=" * 90)
    print("TEST SET EVALUATION RESULTS -- MASKED (valid pixels only; leak-free, 162 patches)")
    print("=" * 90)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nOverall pixel accuracy: {overall_accuracy:.4f}")
    print(f"Mean IoU: {float(np.mean(iou)):.4f}")
    print(f"Overall regression MAE: {reg_mae_overall:.4f}")
    print("=" * 90)

    out.to_csv(output_csv, index=False)
    print(f"\nSaved results to {output_csv}")


if __name__ == "__main__":
    main()
