"""
Deterministic test-set generator for final evaluation only.

Mirrors the fixed deterministic branch of DualHeadPatchGenerator
("Final Code Dualhead Tversky.py") / InferencePatchGenerator
("Generate Visuals.py"): one sequential pass through every file in the
test split per call to len(), no resampling, no augmentation.

NOT wired into training or model selection -- do not import this into the
training script's model.fit call. This is only meant to be used later for
final held-out evaluation (e.g. F1 / PR-AUC), which is not implemented here.
"""

import os

import numpy as np
import rasterio
import tensorflow as tf

BASE_DIR = r"D:\Users\Wilson\Downloads\Sentinel\image_cnn\Dataset_Split"
TEST_DIR = os.path.join(BASE_DIR, "test")
BATCH_SIZE = 16
PATCH_SIZE = 64


class TestPatchGenerator(tf.keras.utils.Sequence):
    def __init__(self, tiff_dir=TEST_DIR, batch_size=BATCH_SIZE, patch_size=PATCH_SIZE, **kwargs):
        super().__init__(**kwargs)
        self.batch_size = batch_size
        self.patch_size = patch_size
        self.tiff_files = [os.path.join(tiff_dir, f) for f in os.listdir(tiff_dir) if f.endswith('.tif')]

    def __len__(self):
        return int(np.ceil(len(self.tiff_files) / self.batch_size))

    def __getitem__(self, idx):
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


if __name__ == "__main__":
    gen = TestPatchGenerator()
    print(f"Test files found: {len(gen.tiff_files)}")
    print(f"Computed batches (len()): {len(gen)}")
