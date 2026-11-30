"""
gvrsf_model.py -- importable copy of "Final Code Dualhead Tversky.py" with
unlabeled-pixel masking (revision r1).

Model, data pipeline, hyperparameters and split are UNCHANGED from the original.
Changes (each marked "# [r1 MASK]" / "# [r1 SEED]" / "# [r1 IO]"):
  * A pixel is valid iff sum of its 3 label bands > 1e-6 after NaN -> 0.
    The mask is derived from y_true inside every loss / metric, so the
    generators (data pipeline) are untouched.
  * Focal Tversky: TP / FP / FN summed over valid pixels only.
  * Regression: target = class share among valid pixels (sums to 1). Patches
    with zero valid pixels are dropped from the regression loss and metric.
  * MeanIoU, CategoricalAccuracy and regression MAE metrics: valid pixels /
    patches only (train and val identically).
  * Test metrics (F1, precision, recall, ROC AUC, PR AUC, confusion matrix,
    MAE): masked_test_metrics(), applied identically to train / val / test.
  * --seed calls tf.keras.utils.set_random_seed(seed). The split is the fixed
    folder layout and does not depend on the seed.
  * All outputs go to --out_dir (under results_v2/), never the repo root.
"""
import os
import sys
import json
import time
import argparse
import subprocess
import cv2
import numpy as np
import rasterio
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Conv2D, BatchNormalization, Dropout, Input, MaxPooling2D, UpSampling2D, Concatenate, GlobalAveragePooling2D, Dense
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint, CSVLogger
from tensorflow.keras.regularizers import l2
from tensorflow.keras.applications import ResNet50
import tensorflow.keras.backend as K
import matplotlib
matplotlib.use("Agg")  # [r1 IO] headless background run
import matplotlib.pyplot as plt
import warnings

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
warnings.filterwarnings('ignore')
# [r1 IO] redirected stdout on this machine defaults to cp950, which cannot encode the emoji prints
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

BASE_DIR = r"D:\Users\Wilson\Downloads\Sentinel\image_cnn\Dataset_Split"
TRAIN_DIR = os.path.join(BASE_DIR, "train")
VAL_DIR = os.path.join(BASE_DIR, "val")
TEST_DIR = os.path.join(BASE_DIR, "test")  # [r1 IO] same folder test_set_generator.py uses

BATCH_SIZE = 16
PATCH_SIZE = 64
STEPS_PER_EPOCH = 150
EPOCHS = 75

# [r2 RES] --res switches ONLY the data folders and the patch size.
# 500 m patches are built from the 250 m ones by make_500m.py (same IDs, same split).
BASE_DIR_500M = r"D:\Users\Wilson\Downloads\Sentinel\image_cnn\Dataset_Split_500m"
RES_CONFIG = {
    250: dict(base_dir=BASE_DIR, patch_size=64),
    500: dict(base_dir=BASE_DIR_500M, patch_size=32),
}

CLASSES = ['Conservational', 'Conventional', 'Traditional']

# [r1 MASK] valid-pixel threshold: sum of the 3 label bands (NaN -> 0) must exceed this.
VALID_EPS = 1e-6

print("=" * 60)
print("INITIALIZING DUAL-HEAD RESNET-50 WITH FOCAL TVERSKY LOSS")
print("=" * 60)


# ---------------------------------------------------------------------------
# [r1 MASK] mask helpers
# ---------------------------------------------------------------------------
def clean_and_mask(y_true):
    """Returns (y_clean, valid): NaN -> 0 labels, and a float32 mask over the
    last axis (1.0 where the sum of the label bands > VALID_EPS)."""
    y = tf.cast(y_true, tf.float32)
    y = tf.where(tf.math.is_nan(y), tf.zeros_like(y), y)
    valid = tf.cast(tf.reduce_sum(y, axis=-1) > VALID_EPS, tf.float32)
    return y, valid


def regression_share_target(y_reg_true):
    """Patch-level target -> (share, patch_valid).

    The generator's reg target is mean(Y_patch) over all 64x64 pixels, i.e.
    count_c / 4096 for one-hot labels (unlabeled pixels contribute 0). Dividing
    by its sum gives the class share among valid pixels only, which sums to 1.
    Exact because every valid pixel's 3 bands sum to exactly 1 (verified on all
    patches). A sum of 0 means the patch has zero valid pixels -> dropped."""
    y, _ = clean_and_mask(y_reg_true)
    s = tf.reduce_sum(y, axis=-1, keepdims=True)
    patch_valid = tf.cast(s[:, 0] > VALID_EPS, tf.float32)
    share = y / tf.maximum(s, VALID_EPS)
    return share, patch_valid


def focal_tversky_loss(alpha=0.3, beta=0.7, gamma=1.33):
    def loss(y_true, y_pred):
        smooth = 1e-6
        y_true, valid = clean_and_mask(y_true)  # [r1 MASK]
        y_pred = K.clip(y_pred, K.epsilon(), 1.0 - K.epsilon())
        epsilon = 0.1
        y_true_smooth = y_true * (1.0 - epsilon) + (epsilon / 3.0)
        y_true_idx = tf.argmax(y_true_smooth, axis=-1)
        y_true_hard = tf.one_hot(y_true_idx, depth=3)
        v = K.flatten(valid)  # [r1 MASK]
        tversky_total = 0.0
        class_weights = [3.0, 1.0, 1.0]
        for c in range(3):
            y_t = K.flatten(y_true_hard[:, :, :, c])
            y_p = K.flatten(y_pred[:, :, :, c])
            # [r1 MASK] every term is multiplied by the valid mask, so unlabeled
            # pixels contribute nothing to TP, FP or FN.
            TP = K.sum(v * y_t * y_p)
            FP = K.sum(v * (1 - y_t) * y_p)
            FN = K.sum(v * y_t * (1 - y_p))
            tversky = (TP + smooth) / (TP + alpha * FN + beta * FP + smooth)
            tversky_total += class_weights[c] * K.pow((1.0 - tversky), gamma)
        return tversky_total / K.sum(tf.constant(class_weights, dtype=tf.float32))
    return loss


def masked_regression_mae(y_true, y_pred):
    """[r1 MASK] MAE between predicted fractions and the valid-pixel class share,
    averaged over patches with >= 1 valid pixel only (others dropped)."""
    share, patch_valid = regression_share_target(y_true)
    per_patch = tf.reduce_mean(tf.abs(share - tf.cast(y_pred, tf.float32)), axis=-1)
    return tf.reduce_sum(per_patch * patch_valid) / tf.maximum(tf.reduce_sum(patch_valid), 1.0)


class CustomMeanIoU(tf.keras.metrics.Metric):
    def __init__(self, name='mean_iou', **kwargs):
        super(CustomMeanIoU, self).__init__(name=name, **kwargs)
        self.iou_metric = tf.keras.metrics.MeanIoU(num_classes=3)
    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true, valid = clean_and_mask(y_true)  # [r1 MASK]
        y_true_idx = tf.argmax(y_true, axis=-1)
        y_pred_idx = tf.argmax(y_pred, axis=-1)
        # [r1 MASK] weight 0 on unlabeled pixels -> excluded from the confusion matrix
        self.iou_metric.update_state(tf.reshape(y_true_idx, [-1]), tf.reshape(y_pred_idx, [-1]),
                                     sample_weight=tf.reshape(valid, [-1]))
    def result(self):
        return self.iou_metric.result()
    def reset_state(self):
        self.iou_metric.reset_state()


class MaskedCategoricalAccuracy(tf.keras.metrics.Metric):
    """[r1 MASK] CategoricalAccuracy over valid pixels only."""
    def __init__(self, name='accuracy', **kwargs):
        super().__init__(name=name, **kwargs)
        self.correct = self.add_weight(name='correct', initializer='zeros')
        self.count = self.add_weight(name='count', initializer='zeros')
    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true, valid = clean_and_mask(y_true)
        hit = tf.cast(tf.equal(tf.argmax(y_true, axis=-1), tf.argmax(y_pred, axis=-1)), tf.float32)
        self.correct.assign_add(tf.reduce_sum(hit * valid))
        self.count.assign_add(tf.reduce_sum(valid))
    def result(self):
        return tf.math.divide_no_nan(self.correct, self.count)
    def reset_state(self):
        self.correct.assign(0.0)
        self.count.assign(0.0)


class MaskedMAE(tf.keras.metrics.Metric):
    """[r1 MASK] Regression MAE vs valid-pixel class share; zero-valid patches dropped."""
    def __init__(self, name='mae', **kwargs):
        super().__init__(name=name, **kwargs)
        self.total = self.add_weight(name='total', initializer='zeros')
        self.count = self.add_weight(name='count', initializer='zeros')
    def update_state(self, y_true, y_pred, sample_weight=None):
        share, patch_valid = regression_share_target(y_true)
        per_patch = tf.reduce_mean(tf.abs(share - tf.cast(y_pred, tf.float32)), axis=-1)
        self.total.assign_add(tf.reduce_sum(per_patch * patch_valid))
        self.count.assign_add(tf.reduce_sum(patch_valid))
    def result(self):
        return tf.math.divide_no_nan(self.total, self.count)
    def reset_state(self):
        self.total.assign(0.0)
        self.count.assign(0.0)


# ---------------------------------------------------------------------------
# Data pipeline -- UNCHANGED from the original
# ---------------------------------------------------------------------------
class DualHeadPatchGenerator(tf.keras.utils.Sequence):
    def __init__(self, tiff_dir, batch_size=16, patch_size=64, steps_per_epoch=100, is_training=False, **kwargs):
        super().__init__(**kwargs)
        self.batch_size = batch_size
        self.patch_size = patch_size
        self.steps_per_epoch = steps_per_epoch
        self.is_training = is_training
        self.tiff_files = [os.path.join(tiff_dir, f) for f in os.listdir(tiff_dir) if f.endswith('.tif')]

    def __len__(self):
        if self.is_training:
            return self.steps_per_epoch
        # Deterministic mode (validation/test): one full pass over every file per epoch.
        return int(np.ceil(len(self.tiff_files) / self.batch_size))

    def __getitem__(self, idx):
        if not self.is_training:
            return self._get_deterministic_batch(idx)

        batch_x = np.zeros((self.batch_size, self.patch_size, self.patch_size, 13), dtype=np.float32)
        batch_y_seg = np.zeros((self.batch_size, self.patch_size, self.patch_size, 3), dtype=np.float32)
        batch_y_reg = np.zeros((self.batch_size, 3), dtype=np.float32) # New target for the R2 Head

        b = 0
        while b < self.batch_size:
            file_path = np.random.choice(self.tiff_files)
            with rasterio.open(file_path) as src:
                data = src.read()
                data = np.transpose(data, (1, 2, 0))
                data = np.nan_to_num(data, nan=0.0)

                h, w, _ = data.shape
                if h < self.patch_size or w < self.patch_size: continue

                start_y = (h - self.patch_size) // 2
                start_x = (w - self.patch_size) // 2
                data_cropped = data[start_y:start_y+self.patch_size, start_x:start_x+self.patch_size, :]

                X_patch = data_cropped[:, :, :13].astype(np.float32)
                Y_patch = data_cropped[:, :, 13:16].astype(np.float32)

                if np.all(X_patch[:, :, :10] == 0.0): continue

                X_patch[:, :, :10] /= 10000.0
                X_patch[:, :, 10:12] /= 30000.0

                if self.is_training:
                    if np.random.rand() > 0.5: X_patch = np.flip(X_patch, axis=1); Y_patch = np.flip(Y_patch, axis=1)
                    if np.random.rand() > 0.5: X_patch = np.flip(X_patch, axis=0); Y_patch = np.flip(Y_patch, axis=0)
                    k_rot = np.random.randint(0, 4)
                    X_patch = np.rot90(X_patch, k_rot, axes=(0, 1)); Y_patch = np.rot90(Y_patch, k_rot, axes=(0, 1))

                ndvi = X_patch[:, :, 7]
                cropland_mask = (ndvi > -0.1) & (ndvi < 0.8)
                cropland_mask = np.expand_dims(cropland_mask, axis=-1)
                X_patch = X_patch * cropland_mask

                batch_x[b] = X_patch
                batch_y_seg[b] = Y_patch
                batch_y_reg[b] = np.mean(Y_patch, axis=(0, 1)) # Collapse the 64x64 into 3 exact fractional averages
                b += 1

        # Return a dictionary targeting both neural heads
        return batch_x, {'seg_output': batch_y_seg, 'reg_output': batch_y_reg}

    def _get_deterministic_batch(self, idx):
        # One sequential slice through the fixed file list -- every file visited
        # exactly once per epoch, no resampling, no augmentation (mirrors
        # InferencePatchGenerator in "Generate Visuals.py").
        batch_files = self.tiff_files[idx * self.batch_size:(idx + 1) * self.batch_size]
        batch_x = np.zeros((len(batch_files), self.patch_size, self.patch_size, 13), dtype=np.float32)
        batch_y_seg = np.zeros((len(batch_files), self.patch_size, self.patch_size, 3), dtype=np.float32)
        batch_y_reg = np.zeros((len(batch_files), 3), dtype=np.float32)

        for b, file_path in enumerate(batch_files):
            with rasterio.open(file_path) as src:
                data = src.read()
                data = np.transpose(data, (1, 2, 0))
                data = np.nan_to_num(data, nan=0.0)

                h, w, _ = data.shape
                start_y = (h - self.patch_size) // 2
                start_x = (w - self.patch_size) // 2
                data_cropped = data[start_y:start_y+self.patch_size, start_x:start_x+self.patch_size, :]

                X_patch = data_cropped[:, :, :13].astype(np.float32)
                Y_patch = data_cropped[:, :, 13:16].astype(np.float32)

                X_patch[:, :, :10] /= 10000.0
                X_patch[:, :, 10:12] /= 30000.0

                ndvi = X_patch[:, :, 7]
                cropland_mask = (ndvi > -0.1) & (ndvi < 0.8)
                cropland_mask = np.expand_dims(cropland_mask, axis=-1)
                X_patch = X_patch * cropland_mask

                batch_x[b] = X_patch
                batch_y_seg[b] = Y_patch
                batch_y_reg[b] = np.mean(Y_patch, axis=(0, 1))

        return batch_x, {'seg_output': batch_y_seg, 'reg_output': batch_y_reg}


class SegOnlyTargets(tf.keras.utils.Sequence):
    """[r2 HEAD] Wraps an unchanged DualHeadPatchGenerator for the single-head model:
    yields (x, y['seg_output']) and drops the regression target. Same batches,
    same order, same randomness (it just calls the wrapped generator)."""
    def __init__(self, gen, **kwargs):
        super().__init__(**kwargs)
        self.gen = gen

    def __len__(self):
        return len(self.gen)

    def __getitem__(self, idx):
        x, y = self.gen[idx]
        return x, y['seg_output']


def build_dual_head_resnet50(input_shape=(PATCH_SIZE, PATCH_SIZE, 13), head='dual'):
    """head='dual' (default, original model) or 'single' ([r2 HEAD] segmentation
    head only: no regression head, no 0.5*MAE term; everything else identical)."""
    if head not in ('dual', 'single'):
        raise ValueError(f"head must be 'dual' or 'single', got {head!r}")
    inputs = Input(shape=input_shape)

    adapter = Conv2D(3, (1, 1), padding='same', use_bias=False, name='channel_adapter')(inputs)
    # [r2 RES] ResNet input follows input_shape (was hard-wired to the global PATCH_SIZE)
    resnet_base = ResNet50(include_top=False, weights='imagenet', input_shape=(input_shape[0], input_shape[1], 3))

    skip_layer_names = ["conv1_relu", "conv2_block3_out", "conv3_block4_out", "conv4_block6_out", "conv5_block3_out"]
    resnet_outputs = [resnet_base.get_layer(name).output for name in skip_layer_names]
    resnet_extractor = Model(inputs=resnet_base.input, outputs=resnet_outputs, name="resnet_extractor")

    s1, s2, s3, s4, b1 = resnet_extractor(adapter)

    # --- HEAD 1: SEGMENTATION (The Map Drawer) ---
    u1 = UpSampling2D((2, 2))(b1)
    c6 = Concatenate()([u1, s4])
    c6 = Conv2D(512, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(1e-4))(c6)
    c6 = BatchNormalization()(c6)

    u2 = UpSampling2D((2, 2))(c6)
    c7 = Concatenate()([u2, s3])
    c7 = Conv2D(256, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(1e-4))(c7)
    c7 = BatchNormalization()(c7)

    u3 = UpSampling2D((2, 2))(c7)
    c8 = Concatenate()([u3, s2])
    c8 = Conv2D(128, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(1e-4))(c8)
    c8 = BatchNormalization()(c8)

    u4 = UpSampling2D((2, 2))(c8)
    c9 = Concatenate()([u4, s1])
    c9 = Conv2D(64, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(1e-4))(c9)
    c9 = BatchNormalization()(c9)

    u5 = UpSampling2D((2, 2))(c9)
    c10 = Concatenate()([u5, adapter])
    c10 = Conv2D(64, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(1e-4))(c10)
    c10 = BatchNormalization()(c10)

    outputs_seg = Conv2D(3, (1, 1), activation='softmax', name='seg_output')(c10)

    if head == 'single':
        # [r2 HEAD] same encoder/decoder, same masked Focal Tversky, same optimizer.
        model = Model(inputs=inputs, outputs=outputs_seg)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.0002),
            loss=focal_tversky_loss(alpha=0.3, beta=0.7),
            metrics=[CustomMeanIoU(), MaskedCategoricalAccuracy(name='accuracy')],
        )
        return model

    # --- HEAD 2: REGRESSION (The Fraction Calculator) ---
    # Tap directly into the ResNet bottleneck (b1) before it gets upsampled
    flat = GlobalAveragePooling2D()(b1)
    d1 = Dense(256, activation='relu', kernel_regularizer=l2(1e-4))(flat)
    d1 = Dropout(0.3)(d1)
    outputs_reg = Dense(3, activation='softmax', name='reg_output')(d1)

    # Build Model with 2 Outputs
    model = Model(inputs=inputs, outputs=[outputs_seg, outputs_reg])

    # Compile with two completely separate loss functions
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0002),
        loss={
            'seg_output': focal_tversky_loss(alpha=0.3, beta=0.7), # Strict Map Drawing (masked)
            'reg_output': masked_regression_mae                    # [r1 MASK] was 'mae'
        },
        loss_weights={'seg_output': 1.0, 'reg_output': 0.5}, # Balance the gradients
        metrics={
            # [r1 MASK] masked versions; names kept so history keys are unchanged
            'seg_output': [CustomMeanIoU(), MaskedCategoricalAccuracy(name='accuracy')],
            'reg_output': [MaskedMAE(name='mae')]
        }
    )
    return model


def plot_dual_history(history, out_path="Training_History_DualHead.png"):
    fig, axes = plt.subplots(1, 3, figsize=(20, 5))

    # Plot 1: Segmentation Tversky Loss
    axes[0].plot(history.history['seg_output_loss'], label='Seg Train Loss', color='blue')
    axes[0].plot(history.history['val_seg_output_loss'], label='Seg Val Loss', color='orange')
    axes[0].set_title('Focal Tversky Loss (Shapes)')
    axes[0].legend()
    axes[0].grid(True, linestyle='--', alpha=0.6)

    # Plot 2: Regression MAE Loss
    if 'reg_output_mae' in history.history:
        axes[1].plot(history.history['reg_output_mae'], label='Reg Train MAE', color='purple')
        axes[1].plot(history.history['val_reg_output_mae'], label='Reg Val MAE', color='magenta')
        axes[1].set_title('Fractional Error (R-Squared Driver)')
    else:
        axes[1].set_title('No regression head (--head single)')  # [r2 HEAD]
    axes[1].legend()
    axes[1].grid(True, linestyle='--', alpha=0.6)

    # Plot 3: Mean IoU
    axes[2].plot(history.history['seg_output_mean_iou'], label='Train Mean IoU', color='green')
    axes[2].plot(history.history['val_seg_output_mean_iou'], label='Val Mean IoU', color='red')
    axes[2].set_title('Mean IoU')
    axes[2].legend()
    axes[2].grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    print(f"✓ Saved {out_path}")
    plt.close()


class EpochTimeLogger(tf.keras.callbacks.Callback):
    def on_train_begin(self, logs=None):
        self.train_start = time.time()

    def on_epoch_begin(self, epoch, logs=None):
        self.epoch_start = time.time()

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        epoch_time = time.time() - self.epoch_start
        cumulative = time.time() - self.train_start
        print(
            f"[Epoch {epoch + 1}] time={epoch_time:.1f}s "
            f"cumulative={cumulative / 60:.2f}min "
            f"loss={logs.get('loss'):.4f} val_loss={logs.get('val_loss'):.4f}",
            flush=True,
        )


# ---------------------------------------------------------------------------
# [r1 MASK] masked evaluation (numpy) -- identical for train / val / test
# ---------------------------------------------------------------------------
def collect_predictions(model, gen):
    """Full deterministic pass. Returns true_seg (N,H,W,3), seg_pred (N,H,W,3), reg_pred (N,3)
    or None for a single-head model, filenames."""
    ts, sp, rp = [], [], []
    for i in range(len(gen)):
        X, Y = gen[i]
        pred = model.predict(X, verbose=0)
        if isinstance(pred, (list, tuple)):
            seg_pred, reg_pred = pred
            rp.append(reg_pred)
        else:                       # [r2 HEAD] single-head model
            seg_pred = pred
        ts.append(Y['seg_output']); sp.append(seg_pred)
    return (np.concatenate(ts), np.concatenate(sp), np.concatenate(rp) if rp else None,
            [os.path.basename(f) for f in gen.tiff_files])


def masked_test_metrics(true_seg, seg_pred, reg_pred, n_classes=3):
    """All pixel metrics over valid pixels only; regression MAE over patches with
    >= 1 valid pixel, against the class share among valid pixels.
    reg_pred=None (single head) -> the reg_* fields are omitted."""
    from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score,
                                 average_precision_score, accuracy_score, confusion_matrix)
    y = np.nan_to_num(np.asarray(true_seg, dtype=np.float64), nan=0.0)
    valid = y.sum(-1) > VALID_EPS                     # (N,H,W)
    labels = list(range(n_classes))
    yt = np.argmax(y, -1)[valid]
    yp = np.argmax(seg_pred, -1)[valid]
    probs = np.asarray(seg_pred)[valid]

    out = {
        'n_patches': int(y.shape[0]),
        'n_pixels': int(valid.size),
        'n_valid_pixels': int(valid.sum()),
        'pct_masked_pixels': float(100.0 * (1 - valid.mean())),
    }
    out['precision'] = precision_score(yt, yp, labels=labels, average=None, zero_division=0).tolist()
    out['recall'] = recall_score(yt, yp, labels=labels, average=None, zero_division=0).tolist()
    out['f1'] = f1_score(yt, yp, labels=labels, average=None, zero_division=0).tolist()
    out['macro_f1'] = float(np.mean(out['f1']))
    out['accuracy'] = float(accuracy_score(yt, yp)) if yt.size else float('nan')
    cm = confusion_matrix(yt, yp, labels=labels)
    out['confusion_matrix'] = cm.tolist()                      # rows = true, cols = predicted
    with np.errstate(invalid='ignore', divide='ignore'):
        out['confusion_matrix_row_normalized'] = np.nan_to_num(cm / cm.sum(1, keepdims=True)).tolist()
    iou = []
    for c in labels:
        tp = cm[c, c]; fp = cm[:, c].sum() - tp; fn = cm[c, :].sum() - tp
        d = tp + fp + fn
        iou.append(float(tp / d) if d > 0 else 0.0)
    out['iou'] = iou
    out['mean_iou'] = float(np.mean(iou))
    roc, pr = [], []
    for c in labels:
        yb = (yt == c).astype(int)
        if yb.min() == yb.max():   # class absent (or only class) -> undefined
            roc.append(float('nan')); pr.append(float('nan'))
        else:
            roc.append(float(roc_auc_score(yb, probs[:, c])))
            pr.append(float(average_precision_score(yb, probs[:, c])))
    out['roc_auc'] = roc
    out['pr_auc'] = pr
    out['class_share_valid_pixels'] = [float((yt == c).mean()) if yt.size else float('nan') for c in labels]
    out['classes'] = CLASSES
    if reg_pred is None:            # [r2 HEAD] no regression head -> no reg_* fields
        return out

    # Regression: class share among valid pixels, zero-valid patches dropped
    counts = (y * valid[..., None]).sum(axis=(1, 2))          # (N,3)
    nvalid = valid.sum(axis=(1, 2))                            # (N,)
    keep = nvalid > 0
    share = counts[keep] / counts[keep].sum(1, keepdims=True)
    err = np.abs(share - np.asarray(reg_pred)[keep])
    out['reg_n_patches_used'] = int(keep.sum())
    out['reg_n_patches_dropped_zero_valid'] = int((~keep).sum())
    out['reg_mae_per_class'] = err.mean(0).tolist() if keep.any() else [float('nan')] * n_classes
    out['reg_mae'] = float(err.mean()) if keep.any() else float('nan')
    out['classes'] = CLASSES
    return out


def _git_commit():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=os.path.dirname(os.path.abspath(__file__)),
                                       text=True).strip()
    except Exception:
        return None


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="ResNet-50 U-Net, masked Focal Tversky (dual or single head)")
    p.add_argument('--seed', type=int, default=None,
                   help='calls tf.keras.utils.set_random_seed(seed) (Python, NumPy, TF). Split is unaffected.')
    p.add_argument('--head', choices=['dual', 'single'], default='dual',
                   help="[r2 HEAD] 'single' = segmentation head only (no regression head, no 0.5*MAE term)")
    p.add_argument('--res', type=int, choices=[250, 500], default=250,
                   help='[r2 RES] 500 -> image_cnn/Dataset_Split_500m folders and patch size 32. Nothing else changes.')
    p.add_argument('--out_dir', default=None,
                   help='output folder (default results_v2/<head>_<res>_seed<seed>). Must not already contain results.')
    p.add_argument('--dry_run', action='store_true',
                   help='pipeline check only: runs 1 epoch instead of EPOCHS. Hyperparameters otherwise unchanged.')
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.seed is not None:
        tf.keras.utils.set_random_seed(args.seed)   # [r1 SEED]
        print(f"Seed set: tf.keras.utils.set_random_seed({args.seed})")
    else:
        print("No --seed given: running unseeded (original behaviour).")

    # [r2 RES] the only things --res changes: the three data folders and the patch size
    cfg = RES_CONFIG[args.res]
    patch_size = cfg['patch_size']
    train_dir, val_dir, test_dir = (os.path.join(cfg['base_dir'], s) for s in ('train', 'val', 'test'))
    for d in (train_dir, val_dir, test_dir):
        if not os.path.isdir(d):
            sys.exit(f"Data folder missing: {d}" + (" (run make_500m.py first)" if args.res == 500 else ""))

    seed_tag = args.seed if args.seed is not None else 'none'
    out_dir = args.out_dir or os.path.join("results_v2", f"{args.head}_{args.res}_seed{seed_tag}")
    # [r1 IO] never overwrite existing results
    if os.path.isdir(out_dir) and os.listdir(out_dir):
        sys.exit(f"Refusing to run: {out_dir} already exists and is not empty.")
    os.makedirs(out_dir, exist_ok=True)
    epochs = 1 if args.dry_run else EPOCHS
    print(f"Output dir: {out_dir} | head={args.head} | res={args.res} m (patch {patch_size}) | "
          f"epochs={epochs}{' (DRY RUN)' if args.dry_run else ''}", flush=True)

    train_gen = DualHeadPatchGenerator(train_dir, BATCH_SIZE, patch_size, STEPS_PER_EPOCH, is_training=True)
    val_gen = DualHeadPatchGenerator(val_dir, BATCH_SIZE, patch_size, is_training=False)
    if args.head == 'single':      # [r2 HEAD] feed only the segmentation target
        fit_train, fit_val = SegOnlyTargets(train_gen), SegOnlyTargets(val_gen)
    else:
        fit_train, fit_val = train_gen, val_gen

    model = build_dual_head_resnet50(input_shape=(patch_size, patch_size, 13), head=args.head)

    best_path = os.path.join(out_dir, "best_model.h5")
    # The monitor variable must target the combined primary metric
    lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1)
    early_stop = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1)
    checkpoint = ModelCheckpoint(best_path, monitor='val_loss', mode='min', save_best_only=True, verbose=1)
    epoch_logger = EpochTimeLogger()
    csv_logger = CSVLogger(os.path.join(out_dir, "history.csv"))  # [r1 IO]

    print(f"\n🚀 Commencing {args.head.title()}-Head Training Run ({epochs} Epochs)...", flush=True)
    t0 = time.time()
    history = model.fit(
        fit_train,
        validation_data=fit_val,
        epochs=epochs,
        callbacks=[lr_scheduler, early_stop, checkpoint, epoch_logger, csv_logger],
        verbose=2,  # [r1 IO] one line per epoch in the log file (display only)
    )
    train_minutes = (time.time() - t0) / 60

    model.save(os.path.join(out_dir, "final_model.h5"))
    h = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    if args.head == 'single':
        # [r2 HEAD] single-output Keras models log 'mean_iou' etc. without the output-name
        # prefix; add the prefixed names so history/metrics keys match the dual runs.
        for k in list(h):
            is_val = k.startswith('val_')
            base = k[4:] if is_val else k
            if base in ('loss', 'mean_iou', 'accuracy'):
                h[('val_' if is_val else '') + 'seg_output_' + base] = h[k]
        history.history = h
    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump(h, f, indent=1)
    plot_dual_history(history, os.path.join(out_dir, "Training_History_DualHead.png"))

    best_idx = int(np.argmin(h['val_loss']))
    metrics = {
        'seed': args.seed,
        'head': args.head,          # [r2] run identity (absent in dual_250_seed42 -> dual, 250)
        'res': args.res,
        'patch_size': patch_size,
        'dry_run': args.dry_run,
        'git_commit': _git_commit(),
        'epochs_run': len(h['val_loss']),
        'train_minutes': train_minutes,
        'best_epoch': best_idx + 1,  # 1-based, = epoch with min val_loss (= best_model.h5)
        'best_val_loss': h['val_loss'][best_idx],
        'final_train_mean_iou': h['seg_output_mean_iou'][-1],
        'final_val_mean_iou': h['val_seg_output_mean_iou'][-1],
        'best_epoch_train_mean_iou': h['seg_output_mean_iou'][best_idx],
        'best_epoch_val_mean_iou': h['val_seg_output_mean_iou'][best_idx],
        'notes': ('final_* = last epoch in Keras history; train IoU there is the running mean over the '
                  "epoch's augmented random batches. eval_best_model = one deterministic full pass per "
                  'split with best_model.h5 weights, all metrics masked.'),
    }
    # [r2 IO] training numbers go to metrics_partial.json first; metrics.json is written only
    # after evaluation has finished, so "metrics.json exists" means the run is complete.
    with open(os.path.join(out_dir, "metrics_partial.json"), "w") as f:
        json.dump(metrics, f, indent=1)

    # Masked evaluation of the best checkpoint, identical for every split
    best_model = tf.keras.models.load_model(best_path, compile=False)
    metrics['eval_best_model'] = {}
    for split, d in [('train', train_dir), ('val', val_dir), ('test', test_dir)]:
        gen = DualHeadPatchGenerator(d, BATCH_SIZE, patch_size, is_training=False)
        true_seg, seg_pred, reg_pred, _ = collect_predictions(best_model, gen)
        metrics['eval_best_model'][split] = masked_test_metrics(true_seg, seg_pred, reg_pred)
        m = metrics['eval_best_model'][split]
        reg_txt = f" | reg MAE {m['reg_mae']:.4f}" if 'reg_mae' in m else ""
        print(f"[eval {split}] masked {m['pct_masked_pixels']:.2f}% | mIoU {m['mean_iou']:.4f} | "
              f"F1 {np.round(m['f1'], 4).tolist()}{reg_txt}", flush=True)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)
    print(f"\n✅ Done. Results in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
