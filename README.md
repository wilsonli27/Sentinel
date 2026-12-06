# Toward Global Tillage Classification from Sentinel Imagery Using a Dual-Head Fully Convolutional Network

Code for a Fully Convolutional Network (ResNet-50 U-Net with a segmentation head and a
patch-level regression head, Focal Tversky loss) that learns a rule-based tillage proxy and
classifies cropland into Conventional, Traditional and Conservation tillage from Sentinel-1/2
imagery at 250 m. All scores measure agreement with the proxy, not with field observations.

Section and table numbers below refer to the revised manuscript.

## How the code is organised

1. **Tillage proxy (Section 2):** Modules 1 to 6 rebuild the Porwollik et al. (2019) logic tree
   with 2020-era datasets and produce the label raster.
2. **Image extraction (Section 3):** two-pass clustering finds each region's bare-soil window,
   then Sentinel-1/2 patches are exported from Google Earth Engine.
3. **Model and experiments (Sections 4 and 5):** `gvrsf_model.py` trains and evaluates the
   network. The other scripts in "Revision experiments" produce the tables and figures.

## 1. Tillage proxy (Modules 1 to 6)

| Step | File | Purpose |
|------|------|---------|
| Mod 1 | `Mod 1.py` | Imports the datasets; disaggregates SPAM2020 crop area to 250 m (dasymetric, using ESA cropland fraction) |
| Mod 2 | `Mod 2 - Crop Mix.py` | Crop mix ratio (CA-suitable grain area / total cropland) per pixel |
| Mod 2 (data fix) | `Mod2 Conservation Booster.py` | Adds Conservation-centred patches to reduce class imbalance |
| Mod 3 | `Mod 3 - Logit.py` | Logit suitability score (aridity, field size, crop mix), thresholded per country to match AQUASTAT CA area |
| Mod 3b | `Mod 3b - CA Allocation for Mod 5.py` | 22-band CA allocation map used by Module 4 |
| Mod 4 | `Mod 4 - Tillage.py` | Applies the logic tree with Boolean masks (field size, income, soil depth) |
| Mod 5 | `Mod 5 - Tillage Sums.py` | Global tillage sums and statistics to CSV |
| Mod 6 | `Mod_6_NetCDF_Export.py` | Collapses per-crop outputs into the 6-band master tillage raster |

`Mod 3 new.py` and `Mod 3b - fast tracked without Pass1.py` are earlier trial versions kept for
provenance. They are not part of the reported pipeline.

## 2. Image extraction

| File | Purpose |
|------|---------|
| `Clustering_mod1.py` | Pass 1: per 5° tile, k = 12 clustering on the date of the annual NDVI minimum (Section 3.2) |
| `Clustering_mod2.py` | Pass 2: re-clusters into k = 4 tillage-timing regimes, sets each patch's 30-day window and exports 16 km patches (13 input bands + 3 label bands, Section 3.3) |

Patches are split into train, validation and test by whole 5° tiles (StratifiedGroupKFold,
seed 42): 1,104 / 194 / 162 patches from 109 / 20 / 14 tiles. The split is a fixed folder layout,
`image_cnn/Dataset_Split/{train,val,test}`, and does not depend on the training seed.

## 3. Model

| File | Purpose |
|------|---------|
| `Final Code Dualhead Tversky.py` | Original training script, kept unchanged for reference |
| `gvrsf_model.py` | The version used for every reported result. Same architecture, hyperparameters and split as the original, plus unlabeled-pixel masking, a `--seed` option, a single-head option and a 500 m option. |
| `test_gvrsf_masking.py` | Unit test: changing predictions only inside an unlabeled region must not change the loss or metrics |

**Settings:** 64 × 64 × 13 input, 1 × 1 adapter to 3 channels, ImageNet ResNet-50 encoder,
batch 16, 150 training steps per epoch, up to 75 epochs, Adam (learning rate 2e-4),
ReduceLROnPlateau (factor 0.5, patience 5, floor 1e-6), EarlyStopping (patience 15, best
weights restored). Focal Tversky α = 0.3, β = 0.7, γ = 1.33, class weights (3, 1, 1) for
Conservation, Conventional and Traditional. Total loss = Focal Tversky + 0.5 × MAE.

**Unlabeled pixels:** a pixel is labeled if the sum of its three label bands is greater than
1e-6 (after NaN is set to 0). Unlabeled pixels are left out of the Focal Tversky sums, the
regression target, and every metric during training, validation and testing. The regression
target is each patch's class share among its labeled pixels, and patches with no labeled
pixels are dropped from the regression loss.

## 4. Revision experiments

| File | What it produces | Paper |
|------|------------------|-------|
| `gvrsf_model.py --seed {1,2,42}` | Dual-head runs at 250 m, one per seed | Tables 5 and 6, Section 5.3 |
| `gvrsf_model.py --head single` | Single-head comparison (no regression head, no MAE term) | Table 7, Section 5.5 |
| `make_500m.py` | Builds 500 m patches from the 250 m patches (2 × 2 blocks; inputs averaged, label = most common class among labeled pixels) | Section 4.4 |
| `gvrsf_model.py --res 500` | Dual-head runs at 500 m | Table 8, Section 5.6 |
| `aggregate.py` | Mean ± SD over seeds, dual vs single, 250 m vs 500 m, train/val IoU gap | Tables 5, 7 and 8 |
| `paper_numbers.py` | Table of reported numbers and the IoU curves | Figure 3 |
| `make_figures.py` | Confusion matrix, ROC and PR curves (seed 42) | Figures 2, 4 and 5 |
| `tile_bootstrap.py` | 2,000 redraws of the 14 test tiles, and leave-one-tile-out | Section 5.7 |
| `independence_covariates.py` | Clay, sand, soil organic carbon, aridity and elevation at each patch (Earth Engine) | Section 4.4 |
| `independence.py` | Intraclass correlation, design effect, effective number of patches, test tiles by continent | Tables 9 and 10 |
| `test_evaluation_masked.py`, `extended_test_evaluation_masked.py` | Standalone masked evaluation of a saved model | Section 5 |
| `run_queue.ps1`, `run_queue2.ps1`, `run_queue3.ps1` | Windows PowerShell scripts that ran the training jobs one after another | |

## Reproducing the results

1. Set `BASE_DIR` (and `BASE_DIR_500M` for 500 m) near the top of `gvrsf_model.py` to your own
   copy of `image_cnn/Dataset_Split`. Do the same for `SRC` and `DST` in `make_500m.py`.
2. Check the masking:
   ```
   python -m unittest test_gvrsf_masking -v
   ```
3. Train. Each run writes `metrics.json`, `history.json` and the best and final models to its
   own folder:
   ```
   python -u gvrsf_model.py --head dual   --res 250 --seed 42 --out_dir results_v2/dual_250_seed42
   python -u gvrsf_model.py --head single --res 250 --seed 42 --out_dir results_v2/single_250_seed42
   python make_500m.py
   python -u gvrsf_model.py --head dual   --res 500 --seed 42 --out_dir results_v2/dual_500_seed42
   ```
   Repeat with `--seed 1` and `--seed 2`. Add `--dry_run` for a quick check that everything loads.
4. Summarise and plot:
   ```
   python aggregate.py
   python paper_numbers.py
   python make_figures.py
   python tile_bootstrap.py
   python independence_covariates.py
   python independence.py
   ```
   `independence_covariates.py` needs an authenticated Earth Engine account. The others only
   read the run folders.

**Reproducibility:** `--seed` fixes the Python, NumPy and TensorFlow random number generators.
On CPU, TensorFlow (oneDNN) is still slightly nondeterministic, so rerunning the same seed gives
close but not identical numbers. This is why the paper reports the spread over three seeds
rather than single runs.

## Requirements

Python 3 with TensorFlow/Keras, numpy, pandas, rasterio, opencv-python, scikit-learn and
matplotlib. Google Earth Engine (`earthengine-api` and a registered project) is needed for
Modules 1 to 3b, the clustering scripts and `independence_covariates.py`.

## Data

Sentinel-1/2 imagery is extracted through Google Earth Engine as described in Section 3.3.
SPAM2020, SoilGrids250m, GloSEM 1.3, the Global Aridity Index v3, World Bank income groups and
FAO AQUASTAT Conservation Agriculture statistics are sourced as listed in Table 3. Raw rasters,
exported patches and trained models are not included because of their size (see
`.gitignore`). They are available from the authors on request.

## Citation

If you use this code, please cite the associated paper (details added upon publication).
