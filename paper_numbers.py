"""
paper_numbers.py -- tables of the reported numbers, read from results_v2 (no TF, no training,
read-only on run folders).

Sources per run (results_v2/<run>/):
  metrics.json  eval_best_model.<split>: one deterministic masked pass with best_model.h5
                (precision, recall, F1, PR AUC, ROC AUC, accuracy, regression MAE).
  history.json  Keras history: train/val mean IoU at the best epoch (the epoch with the lowest
                val_loss = best_model.h5). Train IoU there is the running mean over the epoch's
                augmented random batches, not a clean pass.

Writes:
  results_v2/paper_numbers.md
  results_v2/figures/iou_curves.png  (train/val mean IoU per epoch, 3 dual seeds, 300 dpi)
Refuses to overwrite either file unless --force.

Usage: python paper_numbers.py [--split test] [--force]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results_v2")
CLASSES = ["Conservation", "Conventional", "Traditional"]
SEEDS = [1, 2, 42]
DPI = 300


def load(run):
    d = os.path.join(RESULTS, run)
    m = json.load(open(os.path.join(d, "metrics.json")))
    h = json.load(open(os.path.join(d, "history.json")))
    return m, h


def iou_key(h):
    return "seg_output_mean_iou" if "seg_output_mean_iou" in h else "mean_iou"


def run_row(run, split):
    """Flat dict of the numbers for one run."""
    m, h = load(run)
    t = m["eval_best_model"][split]
    b = int(np.argmin(h["val_loss"])) + 1
    assert b == m["best_epoch"], (run, b, m["best_epoch"])
    k = iou_key(h)
    r = {"best_epoch": b, "epochs_run": len(h["loss"]),
         "train_miou_best_ep": h[k][b - 1], "val_miou_best_ep": h["val_" + k][b - 1],
         "accuracy": t["accuracy"], "macro_f1": t["macro_f1"], "mean_iou": t["mean_iou"],
         "n_valid_pixels": t["n_valid_pixels"]}
    for i, c in enumerate(CLASSES):
        for key, name in [("precision", "precision"), ("recall", "recall"), ("f1", "F1"),
                          ("iou", "IoU"), ("pr_auc", "PR AUC"), ("roc_auc", "ROC AUC")]:
            r[(c, name)] = t[key][i]
        if "reg_mae_per_class" in t:
            r[(c, "MAE")] = t["reg_mae_per_class"][i]
    if "reg_mae" in t:
        r["reg_mae"] = t["reg_mae"]
    return r


def fmt(v, nd=3):
    if isinstance(v, (int, np.integer)):
        return f"{v:,}" if v >= 10000 else str(v)
    return f"{v:.{nd}f}"


def mean_sd(vals, nd=3):
    a = np.asarray(vals, float)
    return f"{a.mean():.{nd}f} ± {a.std(ddof=1):.{nd}f}"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def head_section(head, split):
    runs = [f"{head}_250_seed{s}" for s in SEEDS]
    rr = [run_row(r, split) for r in runs]
    cols = [f"Seed {s}" for s in SEEDS] + ["Mean ± sd"]
    metrics = ["precision", "recall", "F1", "IoU", "PR AUC", "ROC AUC"] + (["MAE"] if head == "dual" else [])
    md = []
    # per-class
    rows = []
    for c in CLASSES:
        for mt in metrics:
            v = [r[(c, mt)] for r in rr]
            rows.append([c, mt] + [fmt(x) for x in v] + [mean_sd(v)])
    md.append(f"**Per class ({split}, best_model.h5, valid pixels only)**\n")
    md.append(md_table(["Class", "Metric"] + cols, rows))
    # overall
    overall = [("Pixel accuracy", "accuracy", 3), ("Macro F1", "macro_f1", 3), ("Mean IoU", "mean_iou", 3)]
    if head == "dual":
        overall.append(("Regression MAE (mean over classes)", "reg_mae", 3))
    overall += [("Best epoch", "best_epoch", 1), ("Epochs run", "epochs_run", 1),
                ("Train mean IoU at best epoch (history)", "train_miou_best_ep", 3),
                ("Val mean IoU at best epoch (history)", "val_miou_best_ep", 3)]
    rows = []
    for label, key, nd in overall:
        v = [r[key] for r in rr]
        rows.append([label] + [fmt(x) for x in v] + [mean_sd(v, nd)])
    md.append(f"\n**Overall**\n")
    md.append(md_table(["Metric"] + cols, rows))
    return md, rr


def res_section(split):
    a, b = run_row("dual_250_seed42", split), run_row("dual_500_seed42", split)
    rows = []
    for c in CLASSES:
        for mt in ["precision", "recall", "F1", "IoU", "PR AUC", "ROC AUC", "MAE"]:
            rows.append([c, mt, fmt(a[(c, mt)]), fmt(b[(c, mt)]), f"{b[(c, mt)] - a[(c, mt)]:+.3f}"])
    for label, key in [("Pixel accuracy", "accuracy"), ("Macro F1", "macro_f1"), ("Mean IoU", "mean_iou"),
                       ("Regression MAE", "reg_mae"), ("Best epoch", "best_epoch"),
                       ("Train mean IoU at best epoch", "train_miou_best_ep"),
                       ("Val mean IoU at best epoch", "val_miou_best_ep"), ("Valid test pixels", "n_valid_pixels")]:
            d = b[key] - a[key]
            rows.append(["Overall", label, fmt(a[key]), fmt(b[key]),
                         f"{d:+,d}" if isinstance(d, (int, np.integer)) else f"{d:+.3f}"])
    return md_table(["Class", "Metric", "250 m", "500 m", "500 − 250"], rows)


def iou_figure(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for k, s in enumerate(SEEDS):
        _, h = load(f"dual_250_seed{s}")
        key = iou_key(h)
        ep = np.arange(1, len(h[key]) + 1)
        b = int(np.argmin(h["val_loss"]))
        col = plt.cm.tab10(k)
        ax.plot(ep, h[key], color=col, lw=1.4, label=f"Seed {s} training")
        ax.plot(ep, h["val_" + key], color=col, lw=1.4, ls="--", label=f"Seed {s} validation")
        ax.plot(ep[b], h["val_" + key][b], "o", color=col, ms=4)
        ax.axvline(ep[b], color=col, lw=0.6, ls=":")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean IoU")
    ax.set_ylim(0, None)
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    md_path = os.path.join(RESULTS, "paper_numbers.md")
    fig_path = os.path.join(RESULTS, "figures", "iou_curves.png")
    taken = [p for p in (md_path, fig_path) if os.path.exists(p)]
    if taken and not args.force:
        sys.exit("Refusing to overwrite (use --force):\n  " + "\n  ".join(taken))

    md = ["# Numbers for the paper\n",
          f"Generated by `paper_numbers.py` from `results_v2/<run>/metrics.json` and `history.json`. "
          f"Classification and regression metrics: **{args.split} split**, `best_model.h5` (epoch with the "
          "lowest val_loss), one deterministic pass, unlabeled pixels masked. Regression MAE = mean absolute "
          "error of the predicted class shares per patch (patches with no valid pixel dropped). "
          "Mean ± sd over the 3 seeds, sd with n − 1. Train/val mean IoU at the best epoch come from the "
          "Keras history; the train value is the running mean over augmented random batches, so it is not "
          "directly comparable with a clean evaluation pass. Runs are not bit-reproducible (CPU "
          "nondeterminism): treat the seed sd as the noise level.\n"]
    md.append("## a) Dual head, 250 m (seeds 1, 2, 42)\n")
    s, _ = head_section("dual", args.split)
    md += s
    md.append("\n## b) Single head, 250 m (seeds 1, 2, 42; segmentation only, no MAE)\n")
    s, _ = head_section("single", args.split)
    md += s
    md.append("\n## c) 500 m vs 250 m, dual head, seed 42\n")
    md.append("Single seed each, so differences smaller than the dual seed sd in (a) are within noise. "
              "The 500 m test set has fewer, coarser pixels (2×2 blocks, majority label).\n")
    md.append(res_section(args.split))
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    iou_figure(fig_path)
    print("wrote:\n  " + md_path + "\n  " + fig_path)


if __name__ == "__main__":
    main()
