"""
tile_bootstrap.py -- tile-level uncertainty of the test metrics (evaluation only, no training).

For each of the 3 dual-head and 3 single-head 250 m runs (results_v2/{dual,single}_250_seed{1,2,42}):
  1. best_model.h5 on the test split, same deterministic generator and masking as the reported
     metrics (valid pixel = sum of the 3 label bands > 1e-6 after NaN -> 0). One 3x3 confusion
     matrix per patch (valid pixels only) -> patch_confusion_counts.csv (reused on re-runs, so
     the statistics can be recomputed without TensorFlow).
  2. Patches are grouped by 5-degree tile of the patch centre (floor(lon/5), floor(lat/5); same
     rule as independence_covariates.py), read from the GeoTIFF georeferencing only.
  3. Per-tile table: n patches, n valid pixels, macro F1, mIoU (per run).
  4. Tile bootstrap: the 14 test tiles are resampled with replacement (2000 times, fixed RNG
     seed, the SAME resamples for every run). Each resample pools the confusion counts of the
     drawn tiles and recomputes macro F1 and mIoU. 95% percentile CI per run, and for the
     seed-averaged metric of each head (average over the 3 seeds within each resample).
     Also the paired dual - single difference of the seed-averaged metrics.
  5. Leave-one-tile-out: pooled macro F1 / mIoU with each tile removed; min and max.

Metric conventions (identical to gvrsf_model.masked_test_metrics for the pooled numbers):
  F1_c = 2TP / (2TP + FP + FN), IoU_c = TP / (TP + FP + FN), 0 when the denominator is 0;
  macro F1 and mIoU = mean over the 3 classes. In the per-tile table only, a class with no
  true and no predicted pixels in that tile is undefined and left out of the tile's mean.

Outputs (results_v2/tile_bootstrap/): patch_confusion_counts.csv, per_tile_metrics.csv,
bootstrap_ci.csv, loto.csv, loto_minmax.csv, summary.md.

Usage: python tile_bootstrap.py [--n_boot 2000] [--rng_seed 20261201]
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results_v2")
OUT = os.path.join(RESULTS, "tile_bootstrap")
TEST_DIR = os.path.join(HERE, "image_cnn", "Dataset_Split", "test")
RUNS = [(h, s) for h in ("dual", "single") for s in (1, 2, 42)]
CM_COLS = [f"c{t}{p}" for t in range(3) for p in range(3)]     # rows = true, cols = predicted
VALID_EPS = 1e-6
DERIVED = ["per_tile_metrics.csv", "bootstrap_ci.csv", "loto.csv", "loto_minmax.csv", "summary.md"]


# ---------------------------------------------------------------- metrics from confusion counts
def scores(cm, undefined_as_nan=False):
    """cm (..., 3, 3) -> macro F1, mIoU (...). Pooled convention: undefined class -> 0."""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    fp = cm.sum(-2) - tp
    fn = cm.sum(-1) - tp
    d_f1, d_iou = 2 * tp + fp + fn, tp + fp + fn
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(d_f1 > 0, 2 * tp / d_f1, np.nan if undefined_as_nan else 0.0)
        iou = np.where(d_iou > 0, tp / d_iou, np.nan if undefined_as_nan else 0.0)
    if undefined_as_nan:
        return np.nanmean(f1, -1), np.nanmean(iou, -1)
    return f1.mean(-1), iou.mean(-1)


# ---------------------------------------------------------------- tiles (georeferencing only)
def test_tiles():
    import rasterio
    rows = {}
    for f in sorted(os.listdir(TEST_DIR)):
        if f.endswith(".tif"):
            with rasterio.open(os.path.join(TEST_DIR, f)) as src:
                b = src.bounds
            lon, lat = (b.left + b.right) / 2, (b.bottom + b.top) / 2
            rows[os.path.splitext(f)[0]] = f"{math.floor(lon / 5)}_{math.floor(lat / 5)}"
    return rows


# ---------------------------------------------------------------- inference -> per-patch counts
def patch_counts(head, seed, tiles):
    import tensorflow as tf
    import gvrsf_model as g
    run = f"{head}_250_seed{seed}"
    model = tf.keras.models.load_model(os.path.join(RESULTS, run, "best_model.h5"), compile=False)
    gen = g.DualHeadPatchGenerator(g.TEST_DIR, g.BATCH_SIZE, g.PATCH_SIZE, is_training=False)
    true_seg, seg_pred, _, files = g.collect_predictions(model, gen)
    y = np.nan_to_num(true_seg.astype(np.float64), nan=0.0)
    valid = y.sum(-1) > g.VALID_EPS
    yt, yp = np.argmax(y, -1), np.argmax(seg_pred, -1)
    rows = []
    for i, f in enumerate(files):
        v = valid[i]
        cm = np.bincount(3 * yt[i][v] + yp[i][v], minlength=9)
        pid = os.path.splitext(f)[0]
        rows.append(dict(run=run, head=head, seed=seed, patch_id=pid, tile_id=tiles[pid],
                         n_valid=int(v.sum()), **dict(zip(CM_COLS, cm.tolist()))))
    df = pd.DataFrame(rows)
    # pooled check against the stored metrics (same pipeline -> should match)
    m = json.load(open(os.path.join(RESULTS, run, "metrics.json")))["eval_best_model"]["test"]
    f1, miou = scores(df[CM_COLS].sum().values.reshape(3, 3))
    print(f"  {run}: pooled macro F1 {f1:.4f} (metrics.json {m['macro_f1']:.4f}) | "
          f"mIoU {miou:.4f} (metrics.json {m['mean_iou']:.4f})", flush=True)
    if abs(f1 - m["macro_f1"]) > 1e-6 or abs(miou - m["mean_iou"]) > 1e-6:
        print(f"  WARNING: {run} differs from metrics.json", flush=True)
    del model
    tf.keras.backend.clear_session()
    return df


def continent(region):
    """LSIB world region (e.g. 'E Asia', 'Caribbean') -> continent (same mapping as independence.py)."""
    if not isinstance(region, str) or not region:
        return "unknown"
    r = region.lower()
    for key, name in (("asia", "Asia"), ("middle east", "Asia"), ("europe", "Europe"), ("africa", "Africa"),
                      ("south america", "South America"), ("north america", "North America"),
                      ("central america", "North America"), ("caribbean", "North America"),
                      ("australia", "Oceania"), ("oceania", "Oceania")):
        if key in r:
            return name
    return region


def ci(x):
    return np.percentile(x, 2.5), np.percentile(x, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--rng_seed", type=int, default=20261201)
    ap.add_argument("--force", action="store_true", help="overwrite the derived tables/summary (not the counts)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if not args.force and any(os.path.exists(os.path.join(OUT, f)) for f in DERIVED):
        sys.exit(f"Refusing to overwrite outputs in {OUT} (use --force for the derived tables)")

    # ---- per-patch confusion counts (inference only for runs not yet in the CSV) -------------
    counts_path = os.path.join(OUT, "patch_confusion_counts.csv")
    counts = pd.read_csv(counts_path) if os.path.exists(counts_path) else pd.DataFrame()
    todo = [(h, s) for h, s in RUNS if counts.empty or f"{h}_250_seed{s}" not in set(counts["run"])]
    if todo:
        tiles = test_tiles()
        print(f"test: {len(tiles)} patches in {len(set(tiles.values()))} tiles; inference for {len(todo)} run(s)")
        for h, s in todo:
            counts = pd.concat([counts, patch_counts(h, s, tiles)], ignore_index=True)
            counts.to_csv(counts_path, index=False)        # saved after each run
    else:
        print(f"reusing {counts_path}")

    tile_ids = sorted(counts["tile_id"].unique())
    n_tiles = len(tile_ids)
    runs = [f"{h}_250_seed{s}" for h, s in RUNS]
    # tile-level confusion matrices: T[run] -> (n_tiles, 3, 3)
    T = {r: counts[counts["run"] == r].groupby("tile_id")[CM_COLS].sum().reindex(tile_ids).values.reshape(-1, 3, 3)
         for r in runs}

    # optional: continent per tile from the independence covariates
    cont = {}
    cov = os.path.join(RESULTS, "independence", "patch_covariates.csv")
    if os.path.exists(cov):
        c = pd.read_csv(cov)
        c = c[c["split"] == "test"]
        cont = c.groupby("tile_id")["world_region"].agg(
            lambda s: continent(s.dropna().mode().iloc[0]) if s.notna().any() else "unknown").to_dict()

    # ---- 1. per-tile table ----------------------------------------------------------------
    base = counts[counts["run"] == runs[0]].groupby("tile_id").agg(n_patches=("patch_id", "size"),
                                                                    n_valid_pixels=("n_valid", "sum"))
    rows = []
    for r in runs:
        f1, miou = scores(T[r], undefined_as_nan=True)
        for k, t in enumerate(tile_ids):
            support = T[r][k].sum(1)
            rows.append(dict(run=r, head=r.split("_")[0], tile_id=t, continent=cont.get(t, ""),
                             n_patches=int(base.loc[t, "n_patches"]), n_valid_pixels=int(base.loc[t, "n_valid_pixels"]),
                             classes_present="".join("CVT"[i] for i in range(3) if support[i] > 0),
                             macro_f1=f1[k], mean_iou=miou[k]))
    per_tile = pd.DataFrame(rows)
    per_tile.to_csv(os.path.join(OUT, "per_tile_metrics.csv"), index=False)
    wide = per_tile.pivot_table(index=["tile_id", "continent", "n_patches", "n_valid_pixels", "classes_present"],
                                columns="head", values=["macro_f1", "mean_iou"], aggfunc="mean")
    wide.columns = [f"{m}_{h}_seedmean" for m, h in wide.columns]
    wide = wide.reset_index().sort_values("n_valid_pixels", ascending=False)

    # ---- 2. tile bootstrap ------------------------------------------------------------------
    rng = np.random.default_rng(args.rng_seed)
    idx = rng.integers(0, n_tiles, size=(args.n_boot, n_tiles))        # same resamples for all runs
    boot, point = {}, {}
    for r in runs:
        point[r] = scores(T[r].sum(0))
        boot[r] = scores(T[r][idx].sum(1))                               # each (n_boot,)
    # resamples in which a class has no true pixels at all
    pooled_support = np.stack([T[r][idx].sum(1).sum(-1) for r in runs[:1]])[0]
    n_missing_class = int((pooled_support == 0).any(-1).sum())

    rows = []
    for r in runs:
        for j, metric in enumerate(["macro_f1", "mean_iou"]):
            lo, hi = ci(boot[r][j])
            rows.append(dict(level="run", name=r, metric=metric, point=point[r][j], ci_low=lo, ci_high=hi,
                             ci_width=hi - lo, boot_sd=boot[r][j].std(ddof=1)))
    avg = {}
    for h in ("dual", "single"):
        hr = [r for r in runs if r.startswith(h)]
        for j, metric in enumerate(["macro_f1", "mean_iou"]):
            b = np.mean([boot[r][j] for r in hr], axis=0)
            avg[(h, metric)] = b
            p = np.mean([point[r][j] for r in hr])
            lo, hi = ci(b)
            rows.append(dict(level="seed-averaged", name=h, metric=metric, point=p, ci_low=lo, ci_high=hi,
                             ci_width=hi - lo, boot_sd=b.std(ddof=1),
                             seed_sd=np.std([point[r][j] for r in hr], ddof=1)))
    for metric in ["macro_f1", "mean_iou"]:
        d = avg[("dual", metric)] - avg[("single", metric)]
        p = (np.mean([point[r][["macro_f1", "mean_iou"].index(metric)] for r in runs if r.startswith("dual")])
             - np.mean([point[r][["macro_f1", "mean_iou"].index(metric)] for r in runs if r.startswith("single")]))
        lo, hi = ci(d)
        rows.append(dict(level="paired difference", name="dual - single", metric=metric, point=p, ci_low=lo,
                         ci_high=hi, ci_width=hi - lo, boot_sd=d.std(ddof=1), share_resamples_below_0=(d < 0).mean()))
    bci = pd.DataFrame(rows)
    bci.to_csv(os.path.join(OUT, "bootstrap_ci.csv"), index=False)

    # ---- 3. leave-one-tile-out --------------------------------------------------------------
    rows = []
    for r in runs:
        total = T[r].sum(0)
        for k, t in enumerate(tile_ids):
            f1, miou = scores(total - T[r][k])
            rows.append(dict(run=r, head=r.split("_")[0], removed_tile=t, macro_f1=f1, mean_iou=miou))
    loto = pd.DataFrame(rows)
    loto.to_csv(os.path.join(OUT, "loto.csv"), index=False)
    mm = []
    groups = [(r, loto[loto["run"] == r]) for r in runs]
    for h in ("dual", "single"):   # seed-averaged per removed tile
        g = loto[loto["head"] == h].groupby("removed_tile")[["macro_f1", "mean_iou"]].mean().reset_index()
        groups.append((f"{h} (seed-averaged)", g))
    for name, g in groups:
        for metric in ["macro_f1", "mean_iou"]:
            i_min, i_max = g[metric].idxmin(), g[metric].idxmax()
            mm.append(dict(name=name, metric=metric, min=g.loc[i_min, metric], tile_at_min=g.loc[i_min, "removed_tile"],
                           max=g.loc[i_max, metric], tile_at_max=g.loc[i_max, "removed_tile"],
                           range=g[metric].max() - g[metric].min()))
    loto_mm = pd.DataFrame(mm)
    loto_mm.to_csv(os.path.join(OUT, "loto_minmax.csv"), index=False)

    # ---- summary -------------------------------------------------------------------------------
    def tbl(df, nd=4):
        return "```\n" + df.round(nd).to_string(index=False) + "\n```\n"

    sa = bci[bci["level"] == "seed-averaged"].set_index(["name", "metric"])
    pdiff = bci[bci["level"] == "paired difference"].set_index("metric")
    md = [
        "# Tile-level uncertainty of the test metrics\n",
        f"Test split: {counts[counts['run'] == runs[0]].shape[0]} patches in **{n_tiles} five-degree tiles**. "
        f"Runs: {', '.join(runs)} (best_model.h5, masked, valid pixels only). "
        f"Bootstrap: {args.n_boot} resamples of the {n_tiles} tiles with replacement (RNG seed {args.rng_seed}, "
        "same resamples for every run); 95% percentile intervals.\n",
        "**Read this first.** With only 14 tiles the intervals are wide, and they are themselves rough: a "
        "percentile bootstrap over so few clusters tends to be too narrow rather than too wide, a few large tiles "
        "dominate the pooled pixel counts, and the intervals reflect which places happen to be in the test set "
        "(tile sampling), not seed-to-seed training noise. Treat them as a lower bound on the real uncertainty.\n",
        "## Seed-averaged results (3 seeds per head)\n",
    ]
    for h in ("dual", "single"):
        f, m = sa.loc[(h, "macro_f1")], sa.loc[(h, "mean_iou")]
        md.append(f"- **{h}**: macro F1 {f.point:.3f} (95% CI {f.ci_low:.3f}-{f.ci_high:.3f}; seed sd {f.seed_sd:.3f}), "
                  f"mIoU {m.point:.3f} (95% CI {m.ci_low:.3f}-{m.ci_high:.3f}; seed sd {m.seed_sd:.3f})")
    for metric, lab in (("macro_f1", "macro F1"), ("mean_iou", "mIoU")):
        d = pdiff.loc[metric]
        md.append(f"- **dual - single, {lab}**: {d.point:+.3f} (95% CI {d.ci_low:+.3f} to {d.ci_high:+.3f}; "
                  f"dual below single in {d.share_resamples_below_0:.0%} of resamples)")
    md += ["", "## Bootstrap intervals per run and seed-averaged\n", tbl(bci.drop(columns=[c for c in bci.columns if
                                                                                       bci[c].isna().all()])),
           "## Leave-one-tile-out (pooled metric with one tile removed)\n", tbl(loto_mm),
           "## Per-tile metrics (mean over the 3 seeds of each head)\n",
           "classes_present: C = Conservation, V = Conventional, T = Traditional (true pixels in the tile). "
           "Per-tile means leave out classes with no true and no predicted pixels in the tile, so tiles with one "
           "class (e.g. a tile scoring 1.000) are not comparable with multi-class tiles; per-tile numbers are "
           "descriptive only. The pooled, bootstrap and leave-one-tile-out numbers always use all 3 classes.\n",
           tbl(wide, 3)]
    if n_missing_class:
        md.append(f"Note: {n_missing_class} of {args.n_boot} resamples contained no true pixels of at least one class; "
                  "that class then scores 0 (same convention as the pooled metrics).\n")
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n".join(l for l in md if l.startswith("- **")))
    print(f"\nwrote {', '.join(DERIVED)} to {OUT}")


if __name__ == "__main__":
    main()
