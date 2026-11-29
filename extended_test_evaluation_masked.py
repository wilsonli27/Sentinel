"""
Read-only extended evaluation of Global_Tillage_DualHead_Final.h5 on the
leak-free test split (162 patches, 11 batches, full set, no subsampling).

Built on top of test_evaluation.py's model-loading / generator logic.
Does not modify the model, the dataset, or any training files.

1. Empty-pixel check: pixels whose true label proportions sum to ~0.
2. Full-set vs. empty-pixel-excluded evaluation (same metrics as
   test_evaluation.py), plus per-class pixel share and Mean IoU.
4. Boundary-risk sensitivity: additionally excludes whole test patches
   flagged boundary_risk=True in proposed_split_manifest.csv.
6. Figures (empty-pixel-excluded version): per-class ROC curves,
   per-class PR curves with a prevalence baseline, normalized confusion
   matrix.

[r1 MASK] Masked copy of extended_test_evaluation.py (original untouched).
- Valid pixel = sum of the 3 label bands > 1e-6 after NaN -> 0 (same rule as
  gvrsf_model.py / test_evaluation_masked.py). EVERY metric uses valid pixels
  only; the unmasked "full" columns of item 2 are removed.
- Usage: python extended_test_evaluation_masked.py [--model PATH] [--out_dir DIR]
  All CSVs / figures go to --out_dir (default results_v2/eval_masked/<model>/).
"""

import os
import sys
import argparse

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
)

from test_evaluation_masked import MODEL_PATH, CLASSES, valid_mask
from test_set_generator import TestPatchGenerator

EMPTY_EPS = 1e-6
MANIFEST_CSV = "proposed_split_manifest.csv"

# Display-only class names for all reported labels/figures (underlying class
# order/indices are unchanged -- this only renames "Conservational" -> "Conservation").
PLOT_CLASSES = ['Conservation' if c == 'Conservational' else c for c in CLASSES]


def run_predictions_full(model, gen):
    """Like test_evaluation.run_predictions, but also keeps the raw (un-hardened)
    true segmentation proportions per pixel, needed for the empty-pixel check."""
    filenames = []
    true_prop_list = []
    true_hard_list = []
    pred_hard_list = []
    pred_probs_list = []

    for i in range(len(gen)):
        batch_files = gen.tiff_files[i * gen.batch_size:(i + 1) * gen.batch_size]
        X_batch, Y_dict = gen[i]
        true_seg = Y_dict['seg_output']

        seg_pred, _ = model.predict(X_batch, verbose=0)

        true_hard = np.argmax(np.nan_to_num(true_seg, nan=0.0), axis=-1)
        pred_hard = np.argmax(seg_pred, axis=-1)

        filenames.extend(os.path.basename(f) for f in batch_files)
        true_prop_list.append(np.nan_to_num(true_seg, nan=0.0))
        true_hard_list.append(true_hard)
        pred_hard_list.append(pred_hard)
        pred_probs_list.append(seg_pred)

        print(f"  Batch {i + 1}/{len(gen)} processed ({X_batch.shape[0]} patches)")

    return (
        filenames,
        np.concatenate(true_prop_list, axis=0),
        np.concatenate(true_hard_list, axis=0),
        np.concatenate(pred_hard_list, axis=0),
        np.concatenate(pred_probs_list, axis=0),
    )


def compute_metrics(y_true_pixels, y_pred_pixels, y_pred_probs, n_classes=3):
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
    pixel_share = np.array([(y_true_pixels == c).mean() for c in labels])

    return {
        'precision': precision, 'recall': recall, 'f1': f1, 'iou': iou,
        'roc_auc': roc_auc, 'pr_auc': pr_auc, 'accuracy': overall_accuracy,
        'mean_iou': float(np.mean(iou)), 'pixel_share': pixel_share,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=MODEL_PATH)
    ap.add_argument('--out_dir', default=None)
    args = ap.parse_args(argv)
    out_dir = args.out_dir or os.path.join(
        "results_v2", "eval_masked", os.path.splitext(os.path.basename(args.model))[0])
    os.makedirs(out_dir, exist_ok=True)
    def outp(name):
        path = os.path.join(out_dir, name)
        if os.path.exists(path):
            sys.exit(f"Refusing to overwrite {path}")
        return path

    print(f"Loading model: {args.model}")
    model = tf.keras.models.load_model(args.model, compile=False)

    gen = TestPatchGenerator()
    print(f"Evaluating on {len(gen.tiff_files)} test patches across {len(gen)} batches (full set, no subsampling).")

    filenames, true_prop_all, true_hard_all, pred_hard_all, pred_probs_all = run_predictions_full(model, gen)

    n_patches, H, W, n_classes = true_prop_all.shape
    total_pixels = n_patches * H * W

    # ================================================================
    # 1. Empty-pixel check
    # ================================================================
    prop_sum = true_prop_all.sum(axis=-1)          # (N, H, W)
    empty_mask = ~valid_mask(true_prop_all)         # [r1 MASK] same rule as everywhere: sum <= 1e-6
    n_empty = int(empty_mask.sum())
    pct_empty = 100.0 * n_empty / total_pixels

    empty_argmax_classes = true_hard_all[empty_mask]
    vals, counts = np.unique(empty_argmax_classes, return_counts=True)

    print("\n" + "=" * 90)
    print("ITEM 1: EMPTY-PIXEL CHECK")
    print("=" * 90)
    print(f"Total test pixels: {total_pixels:,}")
    print(f"Empty pixels (true label proportions sum < {EMPTY_EPS}): {n_empty:,} ({pct_empty:.4f}% of all test pixels)")
    print("argmax class assigned to these pixels by test_evaluation.py's np.argmax(true_seg, axis=-1) logic:")
    if n_empty:
        for v, c in zip(vals, counts):
            print(f"  {PLOT_CLASSES[v]} (class index {v}): {c:,} pixels ({100.0 * c / n_empty:.2f}% of empty pixels)")
    else:
        print("  (no empty pixels found)")

    # Flatten pixel-level arrays for metric computation
    y_true_flat = true_hard_all.reshape(-1)
    y_pred_flat = pred_hard_all.reshape(-1)
    y_probs_flat = pred_probs_all.reshape(-1, n_classes)
    empty_flat = empty_mask.reshape(-1)
    keep_nonempty = ~empty_flat

    # ================================================================
    # 2. Full vs. empty-pixel-excluded evaluation
    # ================================================================
    metrics_excl = compute_metrics(y_true_flat[keep_nonempty], y_pred_flat[keep_nonempty], y_probs_flat[keep_nonempty], n_classes)

    print("\n" + "=" * 90)
    print("ITEM 2: MASKED TEST EVALUATION (valid pixels only)")
    print("=" * 90)
    rows = []
    for i, cls in enumerate(PLOT_CLASSES):
        rows.append({
            'class': cls,
            'precision': metrics_excl['precision'][i],
            'recall': metrics_excl['recall'][i],
            'f1': metrics_excl['f1'][i],
            'iou': metrics_excl['iou'][i],
            'roc_auc': metrics_excl['roc_auc'][i],
            'pr_auc': metrics_excl['pr_auc'][i],
            'pixel_share': metrics_excl['pixel_share'][i],
        })
    df2 = pd.DataFrame(rows)
    print(df2.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nOverall pixel accuracy (masked): {metrics_excl['accuracy']:.4f}")
    print(f"Mean IoU (masked): {metrics_excl['mean_iou']:.4f}")
    df2.to_csv(outp("masked_test_metrics.csv"), index=False)
    print("\nSaved masked_test_metrics.csv")

    # ================================================================
    # 4. Boundary-risk sensitivity (on top of empty-pixel exclusion)
    # ================================================================
    print("\n" + "=" * 90)
    print("ITEM 4: BOUNDARY-RISK SENSITIVITY (empty-pixel-excluded baseline)")
    print("=" * 90)

    manifest = pd.read_csv(MANIFEST_CSV)
    test_manifest = manifest[manifest['proposed_split'] == 'test']
    boundary_risk_files = set(test_manifest.loc[test_manifest['boundary_risk'] == True, 'filename'])

    n_boundary_excluded = sum(1 for f in filenames if f in boundary_risk_files)
    print(f"Test patches flagged boundary_risk=True: {n_boundary_excluded} / {len(filenames)}")

    patch_keep_mask = np.array([f not in boundary_risk_files for f in filenames])
    patch_keep_pixel = np.repeat(patch_keep_mask, H * W)
    combined_keep = keep_nonempty & patch_keep_pixel

    metrics_br = compute_metrics(y_true_flat[combined_keep], y_pred_flat[combined_keep], y_probs_flat[combined_keep], n_classes)

    df4 = pd.DataFrame({
        'class': PLOT_CLASSES,
        'f1_empty_excluded': metrics_excl['f1'],
        'f1_empty_and_boundary_excluded': metrics_br['f1'],
        'f1_change': metrics_br['f1'] - metrics_excl['f1'],
    })
    print(df4.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nMean IoU -- empty-excluded: {metrics_excl['mean_iou']:.4f}   empty+boundary-excluded: {metrics_br['mean_iou']:.4f}")
    df4.to_csv(outp("boundary_risk_sensitivity_results_masked.csv"), index=False)
    print("\nSaved boundary_risk_sensitivity_results.csv")

    # ================================================================
    # 6. Figures (empty-pixel-excluded version)
    # ================================================================
    print("\n" + "=" * 90)
    print("ITEM 6: SAVING FIGURES (empty-pixel-excluded)")
    print("=" * 90)

    y_true_e = y_true_flat[keep_nonempty]
    y_pred_e = y_pred_flat[keep_nonempty]
    y_probs_e = y_probs_flat[keep_nonempty]

    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

    # --- ROC curves ---
    fig, ax = plt.subplots(figsize=(7, 6))
    for c in range(n_classes):
        y_bin = (y_true_e == c).astype(int)
        fpr, tpr, _ = roc_curve(y_bin, y_probs_e[:, c])
        ax.plot(fpr, tpr, label=f"{PLOT_CLASSES[c]} (AUC={metrics_excl['roc_auc'][c]:.3f})", color=colors[c % len(colors)])
    ax.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Chance')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('Per-Class ROC Curves -- Test Set (empty pixels excluded)')
    ax.legend(loc='lower right')
    ax.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(outp("Test_PerClass_ROC_Curves_masked.png"), dpi=300)
    plt.close(fig)
    print("Saved Test_PerClass_ROC_Curves.png")

    # --- PR curves with prevalence baseline ---
    fig, ax = plt.subplots(figsize=(7, 6))
    for c in range(n_classes):
        y_bin = (y_true_e == c).astype(int)
        prec, rec, _ = precision_recall_curve(y_bin, y_probs_e[:, c])
        prevalence = y_bin.mean()
        color = colors[c % len(colors)]
        ax.plot(rec, prec, label=f"{PLOT_CLASSES[c]} (AP={metrics_excl['pr_auc'][c]:.3f})", color=color)
        ax.axhline(prevalence, linestyle='--', color=color, alpha=0.6,
                   label=f"{PLOT_CLASSES[c]} prevalence baseline ({prevalence:.3f})")
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_ylim(0, 1.02)
    ax.set_title('Per-Class PR Curves -- Test Set (empty pixels excluded)')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(outp("Test_PerClass_PR_Curves_masked.png"), dpi=300)
    plt.close(fig)
    print("Saved Test_PerClass_PR_Curves.png")

    # --- Normalized confusion matrix ---
    cm = confusion_matrix(y_true_e, y_pred_e, labels=[0, 1, 2])
    pd.DataFrame(cm, index=PLOT_CLASSES, columns=PLOT_CLASSES).to_csv(outp("confusion_matrix_masked_counts.csv"))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(n_classes))
    ax.set_xticklabels(PLOT_CLASSES, rotation=45, ha='right')
    ax.set_yticks(range(n_classes))
    ax.set_yticklabels(PLOT_CLASSES)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title('Normalized Confusion Matrix -- Test Set (empty pixels excluded)')
    for i in range(n_classes):
        for j in range(n_classes):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha='center', va='center',
                    color='white' if cm_norm[i, j] > 0.5 else 'black')
    fig.colorbar(im, ax=ax, label='Fraction of true class')
    plt.tight_layout()
    plt.savefig(outp("Test_Normalized_Confusion_Matrix_masked.png"), dpi=300)
    plt.close(fig)
    print("Saved Test_Normalized_Confusion_Matrix.png")

    print("\nDone.")


if __name__ == "__main__":
    main()
