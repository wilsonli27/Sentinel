"""
Unit tests for the r1 unlabeled-pixel masking in gvrsf_model.py.

Core check: build a synthetic batch with an unlabeled region, change the
predictions ONLY inside that region, assert the loss (and metrics) do not change.

Run:  python -m unittest test_gvrsf_masking -v
"""
import importlib.util
import os
import unittest

import numpy as np
import tensorflow as tf

import gvrsf_model as G

HERE = os.path.dirname(os.path.abspath(__file__))
RNG = np.random.default_rng(0)
B, H, W, C = 4, 64, 64, 3


def random_softmax(shape):
    z = RNG.normal(size=shape).astype(np.float32) * 2
    e = np.exp(z - z.max(-1, keepdims=True))
    return (e / e.sum(-1, keepdims=True)).astype(np.float32)


def synthetic_batch():
    """One-hot labels with an unlabeled block (all-zero, plus some NaN), one fully
    unlabeled patch, and a region mask marking every unlabeled pixel."""
    cls = RNG.integers(0, 3, size=(B, H, W))
    y = np.eye(3, dtype=np.float32)[cls]
    region = np.zeros((B, H, W), bool)
    region[:, 10:40, 5:50] = True          # unlabeled block in every patch
    region[3] = True                        # patch 3 fully unlabeled
    y[region] = 0.0
    y[0, 12:15, 8:11, :] = np.nan            # NaN inside the unlabeled block
    return y, region


def perturb_inside(pred, region):
    p2 = pred.copy()
    p2[region] = random_softmax(pred.shape)[region]
    return p2


class TestMasking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.y, cls.region = synthetic_batch()
        cls.p1 = random_softmax((B, H, W, C))
        cls.p2 = perturb_inside(cls.p1, cls.region)
        assert not np.allclose(cls.p1[cls.region], cls.p2[cls.region])
        cls.loss = staticmethod(G.focal_tversky_loss(alpha=0.3, beta=0.7, gamma=1.33))

    def seg_loss(self, pred):
        return float(self.loss(tf.constant(self.y), tf.constant(pred)))

    # --- Focal Tversky -----------------------------------------------------
    def test_tversky_invariant_to_unlabeled_predictions(self):
        l1, l2 = self.seg_loss(self.p1), self.seg_loss(self.p2)
        print(f"\n  masked FT loss: original preds {l1:.8f} | perturbed-in-unlabeled {l2:.8f}")
        self.assertTrue(np.isfinite(l1))
        self.assertAlmostEqual(l1, l2, places=6)

    def test_tversky_sensitive_to_labeled_predictions(self):
        p3 = self.p1.copy()
        lab = ~self.region
        p3[lab] = random_softmax(self.p1.shape)[lab]
        self.assertGreater(abs(self.seg_loss(self.p1) - self.seg_loss(p3)), 1e-4)

    def test_original_loss_was_not_invariant(self):
        """Documents the bug: the unmodified original loss DOES change."""
        spec = importlib.util.spec_from_file_location("orig", os.path.join(HERE, "Final Code Dualhead Tversky.py"))
        orig = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(orig)
        ol = orig.focal_tversky_loss(alpha=0.3, beta=0.7)
        y0 = np.nan_to_num(self.y)   # original pipeline already does NaN -> 0
        a = float(ol(tf.constant(y0), tf.constant(self.p1)))
        b = float(ol(tf.constant(y0), tf.constant(self.p2)))
        print(f"\n  ORIGINAL FT loss: {a:.6f} vs {b:.6f} (changes -> bug confirmed)")
        self.assertGreater(abs(a - b), 1e-4)

    def test_masked_equals_original_when_fully_labeled(self):
        """No unlabeled pixels -> masked loss == original loss (nothing else changed)."""
        spec = importlib.util.spec_from_file_location("orig2", os.path.join(HERE, "Final Code Dualhead Tversky.py"))
        orig = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(orig)
        y_full = np.eye(3, dtype=np.float32)[RNG.integers(0, 3, size=(B, H, W))]
        a = float(orig.focal_tversky_loss(alpha=0.3, beta=0.7)(tf.constant(y_full), tf.constant(self.p1)))
        b = float(self.loss(tf.constant(y_full), tf.constant(self.p1)))
        self.assertAlmostEqual(a, b, places=6)

    def test_all_unlabeled_batch_is_finite(self):
        z = np.zeros((B, H, W, C), np.float32)
        self.assertTrue(np.isfinite(float(self.loss(tf.constant(z), tf.constant(self.p1)))))

    # --- Training metrics ----------------------------------------------------
    def _metric(self, m, pred):
        m.reset_state(); m.update_state(tf.constant(self.y), tf.constant(pred)); return float(m.result())

    def test_mean_iou_invariant(self):
        m = G.CustomMeanIoU()
        a, b = self._metric(m, self.p1), self._metric(m, self.p2)
        self.assertAlmostEqual(a, b, places=7)
        # cross-check against numpy on valid pixels only
        valid = ~self.region
        yt = np.argmax(np.nan_to_num(self.y), -1)[valid]; yp = np.argmax(self.p1, -1)[valid]
        ious = []
        for c in range(3):
            tp = np.sum((yt == c) & (yp == c)); d = np.sum((yt == c) | (yp == c)); ious.append(tp / d)
        self.assertAlmostEqual(a, float(np.mean(ious)), places=5)

    def test_accuracy_invariant(self):
        m = G.MaskedCategoricalAccuracy()
        a, b = self._metric(m, self.p1), self._metric(m, self.p2)
        self.assertAlmostEqual(a, b, places=7)
        valid = ~self.region
        ref = np.mean(np.argmax(np.nan_to_num(self.y), -1)[valid] == np.argmax(self.p1, -1)[valid])
        self.assertAlmostEqual(a, float(ref), places=5)

    # --- Regression ------------------------------------------------------------
    def test_regression_target_and_drop(self):
        y0 = np.nan_to_num(self.y)
        y_reg = y0.mean(axis=(1, 2))                       # exactly what the generator emits
        share, pv = G.regression_share_target(tf.constant(y_reg))
        share, pv = share.numpy(), pv.numpy()
        np.testing.assert_array_equal(pv, [1, 1, 1, 0])   # patch 3 has zero valid pixels
        valid = ~self.region
        for i in range(3):
            ref = y0[i][valid[i]].mean(0)                  # class share among valid pixels
            np.testing.assert_allclose(share[i], ref, atol=1e-6)
            self.assertAlmostEqual(float(share[i].sum()), 1.0, places=5)
        r1 = random_softmax((B, C)); r2 = r1.copy(); r2[3] = random_softmax((1, C))[0]
        l1 = float(G.masked_regression_mae(tf.constant(y_reg), tf.constant(r1)))
        l2 = float(G.masked_regression_mae(tf.constant(y_reg), tf.constant(r2)))
        self.assertAlmostEqual(l1, l2, places=7)          # dropped patch has no effect
        self.assertAlmostEqual(l1, float(np.abs(share[:3] - r1[:3]).mean()), places=6)
        m = G.MaskedMAE(); m.update_state(tf.constant(y_reg), tf.constant(r1))
        self.assertAlmostEqual(float(m.result()), l1, places=6)

    # --- Test metrics (numpy) --------------------------------------------------
    def test_test_metrics_invariant(self):
        reg = random_softmax((B, C))
        a = G.masked_test_metrics(self.y, self.p1, reg)
        b = G.masked_test_metrics(self.y, self.p2, reg)
        for k in ['precision', 'recall', 'f1', 'iou', 'roc_auc', 'pr_auc', 'confusion_matrix', 'reg_mae', 'accuracy']:
            np.testing.assert_allclose(np.array(a[k], float), np.array(b[k], float), atol=1e-12, err_msg=k)
        self.assertEqual(a['n_valid_pixels'], int((~self.region).sum()))
        self.assertEqual(a['reg_n_patches_dropped_zero_valid'], 1)
        self.assertEqual(int(np.sum(a['confusion_matrix'])), int((~self.region).sum()))

    # --- Seed ------------------------------------------------------------------
    def test_seed_reproducible_and_split_independent(self):
        def batch(seed):
            tf.keras.utils.set_random_seed(seed)
            g = G.DualHeadPatchGenerator(G.TRAIN_DIR, 4, 64, 1, is_training=True)
            return g.tiff_files, g[0]
        f1, (x1, y1) = batch(42); f2, (x2, _) = batch(42); f3, (x3, _) = batch(7)
        np.testing.assert_array_equal(x1, x2)
        self.assertFalse(np.array_equal(x1, x3))
        self.assertEqual(f1, f3)                           # file list (split) independent of seed


if __name__ == "__main__":
    unittest.main(verbosity=2)
