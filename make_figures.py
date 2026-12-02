"""
make_figures.py -- evaluation figures for the paper (no training, read-only on run folders).

Model: results_v2/dual_250_seed42/best_model.h5 on the test split, with the same deterministic
generator and masking as the reported metrics (gvrsf_model.DualHeadPatchGenerator,
valid pixel = sum of the 3 label bands > 1e-6 after NaN -> 0).

Writes to results_v2/figures/ (300 dpi PNG, no titles baked in):
  confusion_matrix_test_dual_seed42.png  row-normalised confusion matrix, valid pixels only
  roc_test_dual_seed42.png               per-class one-vs-rest ROC curves with AUC
  pr_test_dual_seed42.png                per-class precision-recall curves with AP
  loss_curves_dual_seeds.png             train/val loss for the dual seeds that have history.json
plus figure_values.json (the numbers behind the figures, checked against metrics.json).
Refuses to overwrite an existing file.

Usage: python make_figures.py [--run dual_250_seed42] [--out_dir results_v2/figures]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results_v2")
LABELS = ["Conservation", "Conventional", "Traditional"]   # plain labels for figures
COLORS = ["#1b9e77", "#d95f02", "#7570b3"]
DUAL_SEEDS = [1, 2, 42]
DPI = 300


def check_free(paths):
    taken = [p for p in paths if os.path.exists(p)]
    if taken:
        sys.exit("Refusing to overwrite existing file(s):\n  " + "\n  ".join(taken))


def predict_test(run):
    import tensorflow as tf
    import gvrsf_model as g
    model = tf.keras.models.load_model(os.path.join(RESULTS, run, "best_model.h5"), compile=False)
    gen = g.DualHeadPatchGenerator(g.TEST_DIR, g.BATCH_SIZE, g.PATCH_SIZE, is_training=False)
    true_seg, seg_pred, reg_pred, files = g.collect_predictions(model, gen)
    return true_seg, seg_pred, reg_pred, files, g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="dual_250_seed42")
    ap.add_argument("--out_dir", default=os.path.join(RESULTS, "figures"))
    args = ap.parse_args()
    out = {k: os.path.join(args.out_dir, v) for k, v in {
        "cm": f"confusion_matrix_test_{args.run.replace('_250_', '_')}.png",
        "roc": f"roc_test_{args.run.replace('_250_', '_')}.png",
        "pr": f"pr_test_{args.run.replace('_250_', '_')}.png",
        "loss": "loss_curves_dual_seeds.png",
        "values": "figure_values.json",
    }.items()}
    check_free(out.values())
    os.makedirs(args.out_dir, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import (confusion_matrix, roc_curve, roc_auc_score,
                                 precision_recall_curve, average_precision_score)

    true_seg, seg_pred, reg_pred, files, g = predict_test(args.run)
    y = np.nan_to_num(true_seg.astype(np.float64), nan=0.0)
    valid = y.sum(-1) > g.VALID_EPS
    yt = np.argmax(y, -1)[valid]
    probs = seg_pred[valid].astype(np.float64)
    yp = np.argmax(probs, -1)
    print(f"test: {len(files)} patches, {valid.sum()} valid pixels ({100 * (1 - valid.mean()):.2f}% masked); "
          f"all valid pixels used (no subsampling)")

    values = {"run": args.run, "n_patches": len(files), "n_valid_pixels": int(valid.sum()), "classes": LABELS}

    # ---- 1. row-normalised confusion matrix ----------------------------------------------
    cm = confusion_matrix(yt, yp, labels=[0, 1, 2])
    cmn = cm / cm.sum(1, keepdims=True)
    values["confusion_matrix"] = cm.tolist()
    values["confusion_matrix_row_normalised"] = cmn.tolist()
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cmn[i, j]:.2f}\n(n={cm[i, j]:,})", ha="center", va="center", fontsize=8,
                    color="white" if cmn[i, j] > 0.55 else "black")
    ax.set_xticks(range(3), LABELS, rotation=20, ha="right")
    ax.set_yticks(range(3), LABELS)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Share of true-class pixels")
    fig.tight_layout()
    fig.savefig(out["cm"], dpi=DPI, bbox_inches="tight")
    plt.close(fig)

    # ---- 2. ROC and 3. PR curves ------------------------------------------------------------
    values["roc_auc"], values["average_precision"], values["prevalence"] = [], [], []
    fig_r, ax_r = plt.subplots(figsize=(4.6, 4.2))
    fig_p, ax_p = plt.subplots(figsize=(4.6, 4.2))
    for c in range(3):
        yb = (yt == c).astype(int)
        fpr, tpr, _ = roc_curve(yb, probs[:, c])
        auc = roc_auc_score(yb, probs[:, c])
        prec, rec, _ = precision_recall_curve(yb, probs[:, c])
        ap_ = average_precision_score(yb, probs[:, c])
        prev = yb.mean()
        values["roc_auc"].append(float(auc)); values["average_precision"].append(float(ap_))
        values["prevalence"].append(float(prev))
        ax_r.plot(fpr, tpr, color=COLORS[c], lw=1.6, label=f"{LABELS[c]} (AUC = {auc:.3f})")
        ax_p.plot(rec, prec, color=COLORS[c], lw=1.6, label=f"{LABELS[c]} (AP = {ap_:.3f})")
        ax_p.axhline(prev, color=COLORS[c], lw=0.8, ls=":")
    ax_r.plot([0, 1], [0, 1], color="grey", lw=0.8, ls="--")
    ax_r.set_xlabel("False positive rate"); ax_r.set_ylabel("True positive rate")
    ax_p.set_xlabel("Recall"); ax_p.set_ylabel("Precision")
    for ax in (ax_r, ax_p):
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
    ax_r.legend(loc="lower right", fontsize=8, frameon=False)
    ax_p.legend(loc="lower right", bbox_to_anchor=(1.0, 0.07), fontsize=8, frameon=False)  # empty area
    for fig, key in ((fig_r, "roc"), (fig_p, "pr")):
        fig.tight_layout(); fig.savefig(out[key], dpi=DPI, bbox_inches="tight"); plt.close(fig)
    values["pr_note"] = "dotted horizontal lines = class prevalence among valid test pixels (no-skill AP)"

    # ---- check against the stored metrics ----------------------------------------------------
    m = json.load(open(os.path.join(RESULTS, args.run, "metrics.json")))["eval_best_model"]["test"]
    values["check_vs_metrics_json"] = {
        "n_valid_pixels": [int(valid.sum()), m["n_valid_pixels"]],
        "roc_auc_max_abs_diff": float(np.max(np.abs(np.array(values["roc_auc"]) - m["roc_auc"]))),
        "ap_max_abs_diff": float(np.max(np.abs(np.array(values["average_precision"]) - m["pr_auc"]))),
        "confusion_matrix_equal": cm.tolist() == m["confusion_matrix"],
    }
    print("check vs metrics.json:", values["check_vs_metrics_json"])

    # ---- 4. loss curves for the dual seeds ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    used = []
    for k, s in enumerate(DUAL_SEEDS):
        hp = os.path.join(RESULTS, f"dual_250_seed{s}", "history.json")
        if not os.path.exists(hp):
            print(f"no history for dual seed {s}; skipped")
            continue
        h = json.load(open(hp))
        ep = np.arange(1, len(h["loss"]) + 1)
        col = plt.cm.tab10(k)
        ax.plot(ep, h["loss"], color=col, lw=1.4, label=f"Seed {s} training")
        ax.plot(ep, h["val_loss"], color=col, lw=1.4, ls="--", label=f"Seed {s} validation")
        b = int(np.argmin(h["val_loss"]))
        ax.plot(ep[b], h["val_loss"][b], "o", color=col, ms=4)
        used.append(dict(seed=s, epochs=len(ep), best_epoch=b + 1, best_val_loss=float(h["val_loss"][b])))
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss (Focal Tversky + 0.5 × MAE)")
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper right")
    fig.tight_layout(); fig.savefig(out["loss"], dpi=DPI, bbox_inches="tight"); plt.close(fig)
    values["loss_curves"] = used
    values["loss_note"] = "dots = epoch with the lowest validation loss (= best_model.h5)"

    with open(out["values"], "w") as f:
        json.dump(values, f, indent=1)
    print("wrote:\n  " + "\n  ".join(out.values()))


if __name__ == "__main__":
    main()
