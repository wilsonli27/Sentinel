"""
independence.py -- how independent are the patches? (reads patch_covariates.csv; no TF, no EE)

For each covariate, over all patches and separately on the test split only:
  ICC   = between-tile variance / total variance, one-way ANOVA estimator with 5-degree
          tiles as groups:
            MSB = SSB/(k-1), MSW = SSW/(N-k), n0 = (N - sum(n_i^2)/N) / (k-1)
            s2_between = (MSB - MSW) / n0,  ICC = s2_between / (s2_between + MSW)
          (can come out slightly negative when tiles differ less than chance; reported as is,
           and clipped at 0 for the design effect)
  DE    = 1 + (m - 1) * ICC, m = mean number of patches per tile (N / k)
  n_eff = N / DE  (effective number of independent patches)
Patches with a missing covariate value (e.g. no SRTM north of 60 N) are left out of that
covariate only.

Also: a table of the test tiles (tile centre, mean patch centre, continent, countries, patch
count). Continent comes from the LSIB world region of the patches in the tile (majority).

Usage: python independence.py [--csv results_v2/independence/patch_covariates.csv] [--out_dir DIR]
Writes icc_design_effect.csv, test_tiles.csv and independence_summary.md to --out_dir
(default: the folder holding the CSV).
"""
import argparse
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV = os.path.join(HERE, "results_v2", "independence", "patch_covariates.csv")
COVARIATES = {
    "clay_pct_0_30cm": "clay content (0-30 cm)",
    "sand_pct_0_30cm": "sand content (0-30 cm)",
    "soc_gkg_0_30cm": "soil organic carbon (0-30 cm)",
    "aridity_index": "the aridity index",
    "elevation_m": "elevation",
}


def continent(region):
    """LSIB 'wld_rgn' (e.g. 'E Asia', 'Caribbean') -> continent."""
    if not isinstance(region, str) or not region:
        return None
    r = region.lower()
    if "asia" in r or "middle east" in r:
        return "Asia"
    if "europe" in r:
        return "Europe"
    if "africa" in r:
        return "Africa"
    if "south america" in r:
        return "South America"
    if "north america" in r or "central america" in r or "caribbean" in r:
        return "North America"
    if "australia" in r or "oceania" in r:
        return "Oceania"
    if "antarctic" in r:
        return "Antarctica"
    return region


def icc_anova(values, groups):
    """One-way ANOVA ICC. Returns dict with N, k, m, ICC (nan if not estimable)."""
    d = pd.DataFrame({"x": values, "g": groups}).dropna()
    N, k = len(d), d["g"].nunique()
    out = dict(n_patches=N, n_tiles=k, mean_patches_per_tile=(N / k if k else np.nan), icc=np.nan)
    if k < 2 or N <= k:
        return out
    grand = d["x"].mean()
    g = d.groupby("g")["x"]
    n_i, mean_i = g.size(), g.mean()
    ssb = float((n_i * (mean_i - grand) ** 2).sum())
    ssw = float(((d["x"] - d["g"].map(mean_i)) ** 2).sum())
    msb, msw = ssb / (k - 1), ssw / (N - k)
    n0 = (N - float((n_i ** 2).sum()) / N) / (k - 1)
    s2b = (msb - msw) / n0
    out["icc"] = s2b / (s2b + msw) if (s2b + msw) > 0 else np.nan
    return out


def explain_icc(label, icc, scope):
    if np.isnan(icc):
        return f"The ICC for {label} ({scope}) could not be estimated (too few tiles or patches)."
    share = max(icc, 0.0)
    s1 = (f"For {label} ({scope}), {share:.0%} of the variation between patches is variation between "
          f"5-degree tiles, and {1 - share:.0%} is variation among patches within the same tile.")
    if share >= 0.5:
        s2 = ("Patches from the same tile are much more alike than patches from different tiles, so for "
              "this variable they behave far from independent samples.")
    elif share >= 0.1:
        s2 = ("Patches from the same tile are noticeably more alike than patches from different tiles, so "
              "they are only partly independent for this variable.")
    else:
        s2 = ("Patches from the same tile are about as different from each other as patches from different "
              "tiles, so clustering by tile matters little for this variable.")
    return s1 + " " + s2


def explain_de(label, n, m, de, neff, scope):
    if np.isnan(de):
        return f"No design effect for {label} ({scope}) because the ICC could not be estimated."
    return (f"With on average {m:.1f} patches per tile, clustering makes a mean of {label} ({scope}) "
            f"{de:.1f} times as variable as it would be with {n} independent patches. "
            f"In other words, the {n} patches carry about as much independent information as "
            f"{neff:.0f} unrelated patches would.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()
    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.csv))
    os.makedirs(out_dir, exist_ok=True)

    d = pd.read_csv(args.csv)
    d["continent"] = d["world_region"].map(continent)
    md = ["# Patch independence (5-degree tiles)\n", f"Source: `{args.csv}` ({len(d)} patches)\n"]

    # ---- tiles and patches per split ----------------------------------------------------
    per = d.groupby("split").agg(tiles=("tile_id", "nunique"), patches=("patch_id", "size"))
    shared = d.groupby("tile_id")["split"].nunique()
    n_shared = int((shared > 1).sum())
    print(per.to_string())
    print(f"tiles in more than one split: {n_shared}")
    md += ["## Tiles and patches per split\n", "```\n" + per.to_string() + "\n```\n",
           f"Tiles appearing in more than one split: **{n_shared}**.\n"]

    # ---- ICC, design effect, effective n ------------------------------------------------
    rows, text = [], []
    for scope, sub in [("all patches", d), ("test split only", d[d["split"] == "test"])]:
        for cov, label in COVARIATES.items():
            if cov not in sub:
                continue
            r = icc_anova(sub[cov], sub["tile_id"])
            icc_c = max(r["icc"], 0.0) if not np.isnan(r["icc"]) else np.nan
            de = 1 + (r["mean_patches_per_tile"] - 1) * icc_c if not np.isnan(icc_c) else np.nan
            neff = r["n_patches"] / de if not np.isnan(de) else np.nan
            rows.append(dict(scope=scope, covariate=cov, **r, design_effect=de, n_effective=neff))
            text.append((scope, cov, explain_icc(label, r["icc"], scope),
                         explain_de(label, r["n_patches"], r["mean_patches_per_tile"], de, neff, scope)))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out_dir, "icc_design_effect.csv"), index=False)
    show = res.copy()
    for c in ["mean_patches_per_tile", "icc", "design_effect", "n_effective"]:
        show[c] = show[c].map(lambda v: "n/a" if pd.isna(v) else f"{v:.3f}" if c == "icc" else f"{v:.1f}")
    print("\n" + show.to_string(index=False))
    md += ["## ICC, design effect and effective number of patches\n", "```\n" + show.to_string(index=False) + "\n```\n"]
    for scope, cov, s_icc, s_de in text:
        print(f"\n[{scope} | {cov}]\n  ICC: {s_icc}\n  Design effect: {s_de}")
        md.append(f"**{cov} — {scope}**\n\n- ICC: {s_icc}\n- Design effect: {s_de}\n")

    # ---- test tiles ------------------------------------------------------------------------
    t = d[d["split"] == "test"]
    if t.empty:
        tiles = pd.DataFrame()
        print("\nNo test patches in this CSV.")
    else:
        def first_mode(s):
            s = s.dropna()
            return s.mode().iloc[0] if not s.empty else "unknown"

        tiles = t.groupby("tile_id").agg(
            n_patches=("patch_id", "size"), patch_mean_lat=("lat", "mean"), patch_mean_lon=("lon", "mean"),
            continent=("continent", first_mode),
            countries=("country", lambda s: ", ".join(sorted(set(s.dropna()))) or "unknown"),
        ).reset_index()
        ij = tiles["tile_id"].str.split("_", expand=True).astype(int)
        tiles.insert(1, "tile_centre_lon", ij[0] * 5 + 2.5)
        tiles.insert(2, "tile_centre_lat", ij[1] * 5 + 2.5)
        tiles = tiles.sort_values(["continent", "tile_centre_lat"]).reset_index(drop=True)
        tiles.to_csv(os.path.join(out_dir, "test_tiles.csv"), index=False)
        print(f"\nTest tiles ({len(tiles)}):\n" + tiles.round(2).to_string(index=False))
    md += [f"## Test tiles ({len(tiles)})\n",
           ("```\n" + tiles.round(2).to_string(index=False) + "\n```\n") if not tiles.empty else "_No test patches._\n",
           "Tile centre = centre of the 5-degree cell; patch mean = mean of the patch centres in it. "
           "Continent = most common LSIB world region of the tile's patches.\n"]

    with open(os.path.join(out_dir, "independence_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"\nWrote icc_design_effect.csv, test_tiles.csv, independence_summary.md to {out_dir}")


if __name__ == "__main__":
    main()
