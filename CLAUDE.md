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
