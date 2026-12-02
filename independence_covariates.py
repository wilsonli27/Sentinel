"""
independence_covariates.py -- per-patch location, 5-degree tile and environmental covariates.

Reads ONLY the GeoTIFF georeferencing (bounds/CRS) of every patch in
image_cnn/Dataset_Split/{train,val,test} (no pixel data; the *_LEAKY folders are ignored),
then extracts covariates with the Earth Engine API as the MEAN over each patch footprint
(the full patch bounds, ~0.15 deg ~ 16 km).

  tile_id = "<floor(lon/5)>_<floor(lat/5)>" of the patch centre (5-degree tile)

Covariates (one reduceRegions call per batch, scale 100 m):
  clay_pct_0_30cm   SoilGrids 2.0 clay, depth-weighted 0-5/5-15/15-30 cm (5:10:15), g/kg / 10 -> %
  sand_pct_0_30cm   SoilGrids 2.0 sand, same weighting, %
  soc_gkg_0_30cm    SoilGrids 2.0 soil organic carbon, same weighting, dg/kg / 10 -> g/kg
  aridity_index     repo asset projects/gvrsf-2026/assets/ai_v3_yr_fixed / 10000
                    (same asset and scaling as "Gee sentinel rescaling.py" -> Mod 1)
  elevation_m       SRTM USGS/SRTMGL1_003 (no data north of 60 N / south of 56 S -> empty)
Also country / world_region at the patch centre (USDOS/LSIB_SIMPLE/2017), used by
independence.py to name the continent of each test tile.

NOTE: the only SoilGrids asset the repo uses (projects/gvrsf-2026/assets/BDTICM_M_250m_ll)
is depth to bedrock, not texture or carbon, so clay/sand/SOC come from ISRIC's public GEE
assets projects/soilgrids-isric/{clay,sand,soc}_mean.

Output: results_v2/independence/patch_covariates.csv
  columns: patch_id, split, tile_id, lon, lat, <covariates>, country, world_region
Resumable: rows already in the CSV (same patch_id + split) are skipped; rows are appended
after every batch. Batches are separated by a short sleep; a failing batch is retried and,
if it still fails, logged and left for the next run. Log: results_v2/logs/independence.log.

Usage:
  python independence_covariates.py                 # all patches
  python independence_covariates.py --limit 20 --out results_v2/independence/test20/patch_covariates.csv
"""
import argparse
import logging
import math
import os
import sys
import time

import pandas as pd
import rasterio
from rasterio.warp import transform_bounds

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "image_cnn", "Dataset_Split")
SPLITS = ["train", "val", "test"]
DEFAULT_OUT = os.path.join(HERE, "results_v2", "independence", "patch_covariates.csv")
LOG = os.path.join(HERE, "results_v2", "logs", "independence.log")

EE_PROJECT = "gvrsf-2026"                                       # as in "Gee sentinel rescaling.py"
ARIDITY_ASSET = "projects/gvrsf-2026/assets/ai_v3_yr_fixed"     # as in "Gee sentinel rescaling.py"
SOILGRIDS = "projects/soilgrids-isric/{}_mean"                  # ISRIC SoilGrids 2.0 on GEE
DEPTHS = [("0-5cm", 5), ("5-15cm", 10), ("15-30cm", 15)]        # thickness weights for 0-30 cm
SRTM = "USGS/SRTMGL1_003"
LSIB = "USDOS/LSIB_SIMPLE/2017"
COVARIATES = ["clay_pct_0_30cm", "sand_pct_0_30cm", "soc_gkg_0_30cm", "aridity_index", "elevation_m"]
COLUMNS = ["patch_id", "split", "tile_id", "lon", "lat"] + COVARIATES + ["country", "world_region"]
SCALE_M = 100

log = logging.getLogger("independence")


def setup_logging():
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("[%(asctime)s] %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.FileHandler(LOG, encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)


def tile_id(lon, lat):
    return f"{math.floor(lon / 5)}_{math.floor(lat / 5)}"


def read_patch_locations():
    """Georeferencing only -> one row per patch (no pixel data read)."""
    rows = []
    for split in SPLITS:
        folder = os.path.join(DATA, split)
        for f in sorted(os.listdir(folder)):
            if not f.endswith(".tif"):
                continue
            with rasterio.open(os.path.join(folder, f)) as src:
                b = src.bounds
                if src.crs and src.crs.to_epsg() != 4326:
                    b = transform_bounds(src.crs, "EPSG:4326", *b)
            left, bottom, right, top = b
            lon, lat = (left + right) / 2, (bottom + top) / 2
            rows.append(dict(patch_id=os.path.splitext(f)[0], split=split, tile_id=tile_id(lon, lat),
                             lon=lon, lat=lat, west=left, south=bottom, east=right, north=top))
    return pd.DataFrame(rows)


def check_tiles(loc):
    """No 5-degree tile may appear in more than one split. Returns True if clean."""
    per_split = loc.groupby("split")["tile_id"].agg(lambda s: set(s))
    log.info("Tiles and patches per split (5-degree tiles from patch centres):")
    for split in SPLITS:
        n_p = int((loc["split"] == split).sum())
        log.info(f"  {split:5s}: {len(per_split.get(split, set())):3d} tiles, {n_p:4d} patches")
    log.info(f"  all  : {loc['tile_id'].nunique():3d} tiles, {len(loc):4d} patches")
    shared = loc.groupby("tile_id")["split"].nunique()
    shared = shared[shared > 1]
    if shared.empty:
        log.info("Tile check PASSED: no tile appears in more than one split.")
        return True
    log.info(f"Tile check FAILED: {len(shared)} tile(s) appear in more than one split:")
    for t in shared.index:
        counts = loc[loc["tile_id"] == t]["split"].value_counts().to_dict()
        log.info(f"  tile {t}: {counts}")
    return False


def build_image(ee):
    def depth_weighted(prop):
        img = ee.Image(SOILGRIDS.format(prop))
        total = sum(w for _, w in DEPTHS)
        acc = None
        for d, w in DEPTHS:
            term = img.select(f"{prop}_{d}_mean").multiply(w / total)
            acc = term if acc is None else acc.add(term)
        return acc.divide(10)          # clay/sand g/kg -> %, soc dg/kg -> g/kg

    return ee.Image.cat([
        depth_weighted("clay").rename("clay_pct_0_30cm"),
        depth_weighted("sand").rename("sand_pct_0_30cm"),
        depth_weighted("soc").rename("soc_gkg_0_30cm"),
        ee.Image(ARIDITY_ASSET).select(0).divide(10000).rename("aridity_index"),
        ee.Image(SRTM).select("elevation").rename("elevation_m"),
    ]).toFloat()


def extract_batch(ee, image, lsib, batch):
    """One batch -> list of dict rows (covariate means over each footprint + country)."""
    feats = [ee.Feature(ee.Geometry.Rectangle([r.west, r.south, r.east, r.north], "EPSG:4326", False),
                        {"key": f"{r.split}|{r.patch_id}"}) for r in batch.itertuples()]
    fc = ee.FeatureCollection(feats)
    means = image.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=SCALE_M, tileScale=2)

    pts = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.lon, r.lat]), {"key": f"{r.split}|{r.patch_id}"})
                                for r in batch.itertuples()])
    joined = ee.Join.saveFirst("ctry").apply(pts, lsib, ee.Filter.intersects(leftField=".geo", rightField=".geo"))

    def name(f):
        c = f.get("ctry")
        return ee.Feature(None, {
            "key": f.get("key"),
            "country": ee.Algorithms.If(c, ee.Feature(c).get("country_na"), None),
            "world_region": ee.Algorithms.If(c, ee.Feature(c).get("wld_rgn"), None),
        })

    res = ee.Dictionary({"means": means.toList(len(feats)), "ctry": joined.map(name).toList(len(feats))}).getInfo()
    ctry = {f["properties"]["key"]: f["properties"] for f in res["ctry"]}
    out = []
    for r, f in zip(batch.itertuples(), res["means"]):
        p = f["properties"]
        key = f"{r.split}|{r.patch_id}"
        assert p["key"] == key, (p["key"], key)
        c = ctry.get(key, {})
        out.append(dict(patch_id=r.patch_id, split=r.split, tile_id=r.tile_id, lon=r.lon, lat=r.lat,
                        **{k: p.get(k) for k in COVARIATES},
                        country=c.get("country"), world_region=c.get("world_region")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--limit", type=int, default=None, help="extract only the first N patches still to do (testing)")
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--sleep", type=float, default=2.0, help="seconds between batches")
    ap.add_argument("--retries", type=int, default=3)
    args = ap.parse_args()
    setup_logging()
    log.info(f"=== independence_covariates.py start | out={args.out} | limit={args.limit} | batch={args.batch}")

    loc = read_patch_locations()
    check_tiles(loc)

    done = set()
    if os.path.exists(args.out):
        prev = pd.read_csv(args.out, usecols=["patch_id", "split"])
        done = set(zip(prev["split"], prev["patch_id"]))
        log.info(f"Resuming: {len(done)} patches already in {args.out}")
    todo = loc[[(s, p) not in done for s, p in zip(loc["split"], loc["patch_id"])]]
    if args.limit is not None:
        todo = todo.head(args.limit)
    log.info(f"To extract now: {len(todo)} patches")
    if todo.empty:
        log.info("Nothing to do.")
        return

    import ee
    ee.Initialize(project=EE_PROJECT)
    image = build_image(ee)
    lsib = ee.FeatureCollection(LSIB)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    n_ok = n_fail = 0
    batches = [todo.iloc[i:i + args.batch] for i in range(0, len(todo), args.batch)]
    for bi, batch in enumerate(batches, 1):
        rows = None
        for attempt in range(1, args.retries + 1):
            try:
                rows = extract_batch(ee, image, lsib, batch)
                break
            except Exception as e:                              # EE quota / network hiccups
                log.info(f"batch {bi}/{len(batches)} attempt {attempt} failed: {e}")
                time.sleep(10 * attempt)
        if rows is None:
            n_fail += len(batch)
            log.info(f"batch {bi}/{len(batches)} SKIPPED after {args.retries} attempts (re-run to retry)")
        else:
            pd.DataFrame(rows, columns=COLUMNS).to_csv(args.out, mode="a", index=False,
                                                       header=not os.path.exists(args.out))
            n_ok += len(rows)
            log.info(f"batch {bi}/{len(batches)} ok ({len(rows)} patches, {n_ok} written this run)")
        if bi < len(batches):
            time.sleep(args.sleep)
    log.info(f"=== done: {n_ok} written, {n_fail} failed (re-run to retry failed batches)")


if __name__ == "__main__":
    main()
