"""
Read-only reconstruction of the Mean IoU panel (Figure 2, 3rd subplot) from
Training_History_DualHead.png, as a standalone single-panel figure.

Source data: no saved Keras History object or pickle exists on disk -- the
original plot_dual_history() in "Final Code Dualhead Tversky.py" plots
directly from the in-memory `history.history` dict returned by model.fit()
and never serializes it. The only persisted record of per-epoch metrics is
training_run.log (stdout captured during the Sep 27 run), which contains one
Keras epoch-end summary line per epoch (the "150/150 ... - seg_output_mean_iou:
... - val_seg_output_mean_iou: ..." line). This script parses those 57 lines.

Does not touch the model, dataset, or any training files.
"""

import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOG_PATH = "training_run.log"
OUT_PATH = "Figure2_New_IoU_Curve.png"

EPOCH_LINE_RE = re.compile(
    r"seg_output_mean_iou:\s*([0-9.]+).*?val_seg_output_mean_iou:\s*([0-9.]+)"
)


def parse_epoch_iou(log_path):
    train_iou = []
    val_iou = []
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if "val_seg_output_mean_iou" not in line:
                continue
            m = EPOCH_LINE_RE.search(line)
            if not m:
                continue
            train_iou.append(float(m.group(1)))
            val_iou.append(float(m.group(2)))
    return train_iou, val_iou


def main():
    train_iou, val_iou = parse_epoch_iou(LOG_PATH)
    n_epochs = len(train_iou)
    print(f"Parsed {n_epochs} epoch-end records from {LOG_PATH}.")
    assert n_epochs == 57, f"Expected 57 epochs, found {n_epochs}"

    epochs = list(range(1, n_epochs + 1))  # Epoch 1..57

    best_epoch = 42
    print(f"Epoch {best_epoch} (best, EarlyStopping restore point): "
          f"train_iou={train_iou[best_epoch - 1]:.4f} val_iou={val_iou[best_epoch - 1]:.4f}")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_iou, label='Train Mean IoU', color='green')
    ax.plot(epochs, val_iou, label='Val Mean IoU', color='red')
    ax.set_title('Mean IoU')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Mean IoU')
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.savefig(OUT_PATH, dpi=300)
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
