# CLAUDE.md — working rules for this repo

## Source of truth
- Reported results come from `Final Code Dualhead Tversky.py`: ResNet-50 U-Net, dual-head
  (segmentation + patch-fraction regression), Focal Tversky with alpha=0.3, beta=0.7, gamma=1.33.
  Total loss = FocalTversky(seg_output) + 0.5 * MAE(reg_output).
- Code is ground truth over prose. If the README, paper text or comments disagree with the
  code, trust the code and flag the discrepancy.

## Hard rules
- Never delete or overwrite existing results (models `*.h5`, `FINAL_*`, `*.png`, `*.csv`,
  `*.log`, `*.txt` at the repo root, anything under `image_cnn/`).
- New runs write only into `results_v2/` (one subfolder per run, logs in `results_v2/logs/`).
- Never change hyperparameters (batch 16, patch 64, 150 steps/epoch, 75 epochs, Adam 2e-4,
  ReduceLROnPlateau / EarlyStopping settings, loss weights, class weights, alpha/beta/gamma).
- Never change the train/val/test split (`image_cnn/Dataset_Split/{train,val,test}`). The
  split must not depend on any seed.
- `Final Code Dualhead Tversky.py` stays untouched. Its importable copy is `gvrsf_model.py`;
  all edits go in the copy.

## Status (Nov 30)
- Labels on disk are one-hot (bands 13-15: Conservational, Conventional, Traditional);
  unlabeled pixels are all-zero. Masking rule: a pixel is valid iff the sum of its 3 label
  bands > 1e-6 after NaN -> 0, derived from y_true inside every loss and metric. Masked:
  Focal Tversky, MeanIoU, accuracy and all test metrics. The regression target is the class
  share among valid pixels only (sums to 1); patches with zero valid pixels are dropped from
  the regression loss.
- Five finished runs, outputs in `results_v2/<run>/` (metrics.json, history, best/final
  models), logs in `results_v2/logs/`:
  - `dual_250_seed1`, `dual_250_seed2`, `dual_250_seed42` (dual head, 250 m)
  - `single_250_seed42` (single head = segmentation only, no 0.5*MAE term, 250 m)
  - `dual_500_seed42` (dual head, 500 m)
  `dual_250_seed42` ran at commit dc8f0ef, the others at 8497979.
- `run_queue2.ps1` runs single-head seeds 1 and 2 at 250 m (`results_v2/single_250_seed{1,2}`;
  status in `results_v2/status2.txt`, log in `results_v2/logs/run_queue2.log`).
- 500 m data (`image_cnn/Dataset_Split_500m`, built by `make_500m.py` from the 250 m patches,
  same IDs and split): centre-crop to 64x64, then 2x2 blocks. Inputs = nanmean, cluster_id =
  most common value. Labels stay one-hot: the majority class among the valid pixels of the
  block, ties broken by raster order (class of the first valid pixel, TL/TR/BL/BR, among
  the tied classes); no valid pixel -> all-zero (unlabeled). Labels are never averaged.
- Runs are not bit-reproducible: `--seed` sets Python/NumPy/TF seeds, but CPU (oneDNN)
  nondeterminism means the same seed gives slightly different numbers. Use seed spread
  (sd over seeds) as the noise level, not single-run differences.
- `aggregate.py` summarises everything in `results_v2/` (dual seed mean +- sd, dual vs single
  at seed 42 and over seeds, 250 m vs 500 m, train-val IoU gap per run).
