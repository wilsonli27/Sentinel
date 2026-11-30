"""
make_500m.py -- build 500 m patches from the existing 250 m patches.

Reads  image_cnn/Dataset_Split/{train,val,test}/*.tif      (read-only)
Writes image_cnn/Dataset_Split_500m/{train,val,test}/*.tif (NEW folder; refuses if non-empty)

Same patch IDs, same file names, same split, same 16-band layout, so
gvrsf_model.DualHeadPatchGenerator works unchanged with patch_size=32.

Per patch:
  1. Centre-crop to 64x64 exactly as the loader does:
       start_y = (h - 64) // 2, start_x = (w - 64) // 2
  2. Aggregate 2x2 blocks -> 32x32:
     - bands 0-11 (B2..STI, VV, VH): nanmean of the block (all-NaN block -> NaN,
       which the loader turns into 0, as it does at 250 m).
     - band 12 (cluster_id): most common non-NaN value in the block
       (tie -> smallest value; all-NaN -> NaN).
     - bands 13-15 (labels): kept ONE-HOT. A 250 m pixel is valid iff the sum
       of its 3 label bands > 1e-6 after NaN -> 0. The 500 m pixel gets the most
       common class among the VALID pixels of its block; tie -> the class of the
       first valid pixel in raster order (top-left, top-right, bottom-left,
       bottom-right) among the tied classes (deterministic, not biased toward any
       class index). No valid pixel -> all-zero (unlabeled). Labels are never
       averaged.
  3. Georeferencing: transform of the 64x64 crop window, pixel size doubled.

Then verifies: identical patch IDs per split, 16 bands, 32x32, labels in {0,1}
with every pixel one-hot or all-zero, and reports % unlabeled per split at
250 m (same crop) and 500 m. Summary -> results_v2/make_500m_report.json.
"""
import json
import os
import sys
import warnings

import numpy as np
import rasterio
from rasterio.windows import Window
from affine import Affine

SRC = r"D:\Users\Wilson\Downloads\Sentinel\image_cnn\Dataset_Split"
DST = r"D:\Users\Wilson\Downloads\Sentinel\image_cnn\Dataset_Split_500m"
REPORT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_v2", "make_500m_report.json")
SPLITS = ["train", "val", "test"]
P = 64           # loader crop at 250 m
F = 2            # 2x2 blocks
VALID_EPS = 1e-6
N_IN = 12        # bands 0-11: continuous inputs
CLUSTER = 12     # band 12
LAB = slice(13, 16)


def blocks(a):
    """(C, 64, 64) -> (C, 32, 32, 4); last axis in raster order TL, TR, BL, BR."""
    c = a.shape[0]
    b = a.reshape(c, P // F, F, P // F, F).transpose(0, 1, 3, 2, 4)
    return b.reshape(c, P // F, P // F, F * F)


def mode_nonnan(b):
    """(32, 32, 4) -> (32, 32): most common non-NaN value; tie -> smallest; all-NaN -> NaN."""
    out = np.full(b.shape[:2], np.nan, dtype=np.float32)
    n_tie = 0
    for i in range(b.shape[0]):
        for j in range(b.shape[1]):
            v = b[i, j][~np.isnan(b[i, j])]
            if v.size == 0:
                continue
            vals, cnt = np.unique(v, return_counts=True)   # vals sorted ascending
            top = cnt == cnt.max()
            n_tie += int(top.sum() > 1)
            out[i, j] = vals[top][0]
    return out, n_tie


def labels_500m(y_crop):
    """(3, 64, 64) one-hot-or-zero (may contain NaN) -> (3, 32, 32) one-hot-or-zero, stats."""
    y = np.nan_to_num(y_crop, nan=0.0)
    valid = y.sum(0) > VALID_EPS                       # (64, 64)
    cls = np.argmax(y, 0)                              # (64, 64)
    vb = blocks(valid[None])[0]                        # (32, 32, 4)
    cb = blocks(cls[None])[0]                          # (32, 32, 4)
    out = np.zeros((3, P // F, P // F), dtype=np.float32)
    n_tie = 0
    for i in range(P // F):
        for j in range(P // F):
            v = vb[i, j]
            if not v.any():
                continue                               # no valid pixel -> unlabeled
            c_valid = cb[i, j][v]                      # classes of valid pixels, raster order
            counts = np.bincount(c_valid, minlength=3)
            tied = np.flatnonzero(counts == counts.max())
            if tied.size == 1:
                k = tied[0]
            else:
                n_tie += 1
                k = next(c for c in c_valid if c in tied)   # first valid pixel among tied classes
            out[k, i, j] = 1.0
    return out, valid, n_tie


def convert(src_path, dst_path):
    with rasterio.open(src_path) as src:
        a = src.read().astype(np.float32)              # (16, h, w), NaN kept
        h, w = src.height, src.width
        sy, sx = (h - P) // 2, (w - P) // 2            # same formula as the loader
        win = Window(sx, sy, P, P)
        transform = src.window_transform(win) * Affine.scale(F, F)
        profile = src.profile.copy()
        descriptions = src.descriptions
    if a.shape[0] != 16 or h < P or w < P:
        raise ValueError(f"unexpected shape {a.shape} in {src_path}")
    crop = a[:, sy:sy + P, sx:sx + P]

    out = np.empty((16, P // F, P // F), dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)   # all-NaN blocks -> NaN, intended
        out[:N_IN] = np.nanmean(blocks(crop[:N_IN]), axis=-1)
    out[CLUSTER], n_tie_cluster = mode_nonnan(blocks(crop[CLUSTER:CLUSTER + 1])[0])
    out[LAB], valid250, n_tie_label = labels_500m(crop[LAB])

    profile.update(height=P // F, width=P // F, transform=transform, count=16, dtype="float32")
    with rasterio.open(dst_path, "w", **profile) as dst:
        dst.write(out)
        for b, d in enumerate(descriptions, start=1):
            if d:
                dst.set_band_description(b, d)
    return dict(unl250=int((~valid250).sum()), pix250=int(valid250.size),
                tie_label=n_tie_label, tie_cluster=n_tie_cluster)


def verify(split):
    s_ids = sorted(f for f in os.listdir(os.path.join(SRC, split)) if f.endswith(".tif"))
    d_ids = sorted(f for f in os.listdir(os.path.join(DST, split)) if f.endswith(".tif"))
    unl = pix = 0
    bad = []
    for f in d_ids:
        with rasterio.open(os.path.join(DST, split, f)) as d:
            a = d.read()
            if a.shape != (16, P // F, P // F):
                bad.append((f, "shape", a.shape))
                continue
            if tuple(d.descriptions[13:16]) != ('Conservational', 'Conventional', 'Traditional'):
                bad.append((f, "band names", d.descriptions[13:16]))
        y = a[13:16]
        if np.isnan(y).any() or not np.isin(y, [0.0, 1.0]).all():
            bad.append((f, "label values", np.unique(y)[:5]))
        s = y.sum(0)
        if not np.isin(s, [0.0, 1.0]).all():
            bad.append((f, "not one-hot", np.unique(s)[:5]))
        unl += int((s <= VALID_EPS).sum())
        pix += s.size
    return dict(ids_match=(s_ids == d_ids), n_src=len(s_ids), n_dst=len(d_ids),
                missing=sorted(set(s_ids) - set(d_ids))[:10], extra=sorted(set(d_ids) - set(s_ids))[:10],
                unl500=unl, pix500=pix, pct_unlabeled_500m=100.0 * unl / max(pix, 1), problems=bad[:20],
                n_problems=len(bad))


def main():
    if os.path.isdir(DST) and any(os.scandir(DST)):
        sys.exit(f"Refusing to write: {DST} already exists and is not empty.")
    summary = {}
    for split in SPLITS:
        os.makedirs(os.path.join(DST, split), exist_ok=True)
        files = sorted(f for f in os.listdir(os.path.join(SRC, split)) if f.endswith(".tif"))
        agg = dict(unl250=0, pix250=0, tie_label=0, tie_cluster=0)
        for k, f in enumerate(files, 1):
            r = convert(os.path.join(SRC, split, f), os.path.join(DST, split, f))
            for key in agg:
                agg[key] += r[key]
            if k % 200 == 0:
                print(f"  {split}: {k}/{len(files)}", flush=True)
        v = verify(split)
        v.update(agg)
        v["pct_unlabeled_250m"] = 100.0 * agg["unl250"] / agg["pix250"]
        v["pct_label_blocks_tied"] = 100.0 * agg["tie_label"] / max(v["pix500"], 1)
        summary[split] = v
        print(f"{split}: {v['n_dst']} patches | IDs match 250 m: {v['ids_match']} | problems: {v['n_problems']} | "
              f"unlabeled 250 m {v['pct_unlabeled_250m']:.2f}% -> 500 m {v['pct_unlabeled_500m']:.2f}% | "
              f"label ties {agg['tie_label']} ({v['pct_label_blocks_tied']:.2f}% of 500 m px) | "
              f"cluster ties {agg['tie_cluster']}", flush=True)
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w") as f:
        json.dump(summary, f, indent=1, default=str)
    ok = all(s["ids_match"] and s["n_problems"] == 0 for s in summary.values())
    print(f"\n{'ALL CHECKS PASSED' if ok else 'CHECKS FAILED'} -- report: {REPORT}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
