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
"""

import os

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
OUTPUT_CSV = "test_evaluation_results.csv"


def run_predictions(model, gen):
    """Runs the model over every batch in `gen` (a TestPatchGenerator-style,
    deterministic, full-pass generator) and returns per-patch-aligned arrays:
      filenames      -- list of str, length N
      true_hard      -- (N, H, W) argmax-hardened true class per pixel
      pred_hard      -- (N, H, W) argmax-hardened predicted class per pixel
      pred_probs     -- (N, H, W, n_classes) raw softmax probabilities
      reg_true       -- (N, n_classes) true mean proportions per patch
      reg_pred       -- (N, n_classes) predicted reg_output per patch
    Shared by test_evaluation.py and any other read-only diagnostic script
    that needs the same per-patch predictions without re-deriving them.
    """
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

        true_hard = np.argmax(true_seg, axis=-1)
        pred_hard = np.argmax(seg_pred, axis=-1)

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
    )


def main():
    print(f"Loading model: {MODEL_PATH}")
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    gen = TestPatchGenerator()
    print(f"Evaluating on {len(gen.tiff_files)} test patches across {len(gen)} batches (full set, no subsampling).")

    _, true_hard_all, pred_hard_all, pred_probs_all, reg_true_all, reg_pred_all = run_predictions(model, gen)

    y_true_pixels = true_hard_all.reshape(-1)
    y_pred_pixels = pred_hard_all.reshape(-1)
    y_pred_probs = pred_probs_all.reshape(-1, len(CLASSES))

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
    reg_mae_per_class = np.mean(np.abs(reg_true_all - reg_pred_all), axis=0)
    reg_mae_overall = float(np.mean(np.abs(reg_true_all - reg_pred_all)))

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
    print("TEST SET EVALUATION RESULTS (leak-free, 162 patches, 11 batches, full set)")
    print("=" * 90)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nOverall pixel accuracy: {overall_accuracy:.4f}")
    print(f"Overall regression MAE: {reg_mae_overall:.4f}")
    print("=" * 90)

    out.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved results to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
