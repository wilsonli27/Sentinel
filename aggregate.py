"""
aggregate.py -- summarise whatever runs exist in results_v2/ (read-only on run folders).

A run = results_v2/<name>/metrics.json (complete runs only). dry_run_* folders are
ignored unless --include_dry_runs. Run identity comes from metrics.json
('head', 'res', 'seed'; dual_250_seed42 predates the head/res fields -> dual, 250).

Sections
  1. Dual-head 250 m seeds: mean and sd (sample sd, ddof=1) per metric per class,
     with the individual seed values listed.
  2. Dual vs single head (seed 42, 250 m): gap = dual - single, with the dual
     seed sd printed next to each gap.
  2b. Dual vs single, mean +- sd over seeds (250 m): each head's n, mean and sd,
     the difference of means (dual - single), and the per-seed difference for
     every seed that exists for both heads.
     Sections 2 and 2b leave out best_val_loss: the dual loss includes the
     0.5*MAE regression term and the single loss does not, so they are not comparable.
  3. 250 m vs 500 m (dual, seed 42): gap = 500 - 250 (dual seed sd alongside).
  4. Train - val IoU gap per run.

Metrics come from eval_best_model[<split>] (masked, best checkpoint, one
deterministic full pass); default split = test (--split val to switch). Sections
1-3 also include the Keras-history numbers (final train/val IoU, best epoch).

Usage:  python aggregate.py [--split test|val] [--include_dry_runs] [--results_dir results_v2] [--out_dir DIR]
Prints everything and writes CSVs + summary.md to --out_dir (its own files only).
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results_v2")
CLASSES = ['Conservational', 'Conventional', 'Traditional']
PER_CLASS = ['f1', 'precision', 'recall', 'iou', 'roc_auc', 'pr_auc', 'reg_mae_per_class']
SCALAR_EVAL = ['mean_iou', 'macro_f1', 'accuracy', 'reg_mae']
SCALAR_HIST = ['final_train_mean_iou', 'final_val_mean_iou', 'best_epoch_val_mean_iou', 'best_epoch', 'best_val_loss']
# dual loss = FocalTversky + 0.5*MAE, single loss = FocalTversky only -> not comparable across heads
NOT_ACROSS_HEADS = {'best_val_loss [history]'}
HEAD_NOTE = ("best_val_loss is left out of the dual-vs-single comparisons: the dual loss includes the "
             "0.5*MAE regression term and the single loss does not, so the two are not comparable.")


def load_runs(include_dry, results_dir=RESULTS):
    runs = []
    for path in sorted(glob.glob(os.path.join(results_dir, "*", "metrics.json"))):
        name = os.path.basename(os.path.dirname(path))
        if name.startswith("dry_run") and not include_dry:
            continue
        with open(path) as f:
            m = json.load(f)
        g = re.match(r"(dual|single)_(\d+)_seed(\w+)$", name)
        head = m.get('head') or (g.group(1) if g else 'dual')
        res = int(m.get('res') or (g.group(2) if g else 250))
        runs.append(dict(name=name, head=head, res=res, seed=m.get('seed'), m=m, dry=bool(m.get('dry_run'))))
    return runs


def long_table(run, split):
    """One run -> rows (metric, class, value)."""
    m, rows = run['m'], []
    ev = m.get('eval_best_model', {}).get(split, {})
    for k in PER_CLASS:
        if k in ev:
            for c, v in zip(CLASSES, ev[k]):
                rows.append((k.replace('_per_class', ''), c, v))
    for k in SCALAR_EVAL:
        if k in ev:
            rows.append((k, 'ALL', ev[k]))
    for k in SCALAR_HIST:
        if k in m:
            rows.append((k + ' [history]', 'ALL', m[k]))
    return pd.DataFrame(rows, columns=['metric', 'class', 'value'])


def fmt(v, nd=4):
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


def seed_wide(runs, tables):
    """Runs of one configuration -> wide table: metric, class, seed<k>..., n, mean, sd (ddof=1)."""
    wide = None
    for r in sorted(runs, key=lambda r: (r['seed'] is None, r['seed'])):
        t = tables[r['name']].rename(columns={'value': f"seed{r['seed']}"})
        wide = t if wide is None else wide.merge(t, on=['metric', 'class'], how='outer')
    seed_cols = [c for c in wide.columns if c.startswith('seed')]
    vals = wide[seed_cols].astype(float)
    wide['n'] = vals.notna().sum(1)
    wide['mean'] = vals.mean(1)
    wide['sd'] = vals.std(1, ddof=1)       # NaN when n < 2
    return wide, seed_cols


def section(title, df, lines, note=None):
    bar = "=" * 100
    print(f"\n{bar}\n{title}\n{bar}")
    lines.append(f"\n## {title}\n")
    if note:
        print(f"  Note: {note}")
        lines.append(f"_Note: {note}_\n")
    if df is None or df.empty:
        print("  (no runs available for this comparison yet)")
        lines.append("_No runs available for this comparison yet._\n")
        return
    with pd.option_context('display.width', 250, 'display.max_columns', 50, 'display.max_rows', 500):
        print(df.to_string(index=False))
    lines.append("```\n" + df.to_string(index=False) + "\n```\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='test', choices=['test', 'val', 'train'])
    ap.add_argument('--include_dry_runs', action='store_true')
    ap.add_argument('--results_dir', default=RESULTS, help='folder holding the run folders (default results_v2)')
    ap.add_argument('--out_dir', default=None, help='default <results_dir>/aggregate')
    args = ap.parse_args()
    args.out_dir = args.out_dir or os.path.join(args.results_dir, 'aggregate')

    runs = load_runs(args.include_dry_runs, args.results_dir)
    lines = [f"# Aggregate summary (metrics from eval_best_model['{args.split}'], masked)\n",
             "Runs found: " + (", ".join(f"{r['name']} ({r['head']}, {r['res']} m, seed {r['seed']})" for r in runs)
                               or "none") + "\n"]
    print(lines[1])
    tables = {r['name']: long_table(r, args.split) for r in runs}
    os.makedirs(args.out_dir, exist_ok=True)

    # ---- 1. dual 250 m seeds ------------------------------------------------------
    dual = [r for r in runs if r['head'] == 'dual' and r['res'] == 250]
    s1 = None
    sd_lookup = {}
    if dual:
        wide, seed_cols = seed_wide(dual, tables)
        vals = wide[seed_cols].astype(float)
        sd_lookup = {(a, b): s for a, b, s in zip(wide['metric'], wide['class'], wide['sd'])}
        s1 = pd.DataFrame({
            'metric': wide['metric'], 'class': wide['class'], 'n': wide['n'],
            'mean': wide['mean'].map(fmt), 'sd': wide['sd'].map(fmt),
            'values': vals.apply(lambda row: ", ".join(f"{c}={fmt(v)}" for c, v in row.items() if not np.isnan(v)), axis=1),
        })
        s1.to_csv(os.path.join(args.out_dir, f"1_dual_seeds_{args.split}.csv"), index=False)
    section(f"1. Dual head, 250 m: mean +- sd over seeds ({args.split})", s1, lines)

    # ---- 2 & 3: pairwise comparisons ------------------------------------------------------
    def pick(head, res, seed=42):
        c = [r for r in runs if r['head'] == head and r['res'] == res and r['seed'] == seed]
        return c[0] if c else None

    def compare(a, b, label_a, label_b, gap_label):
        if not (a and b):
            return None
        t = tables[a['name']].merge(tables[b['name']], on=['metric', 'class'], how='outer', suffixes=('_a', '_b'))
        out = pd.DataFrame({'metric': t['metric'], 'class': t['class'],
                            label_a: t['value_a'].map(fmt), label_b: t['value_b'].map(fmt)})
        gap = (t['value_a'] - t['value_b']) if gap_label.startswith(label_a) else (t['value_b'] - t['value_a'])
        out[gap_label] = gap.map(fmt)
        out['dual_seed_sd'] = [fmt(sd_lookup.get((mm, cc), np.nan)) for mm, cc in zip(t['metric'], t['class'])]
        with np.errstate(invalid='ignore', divide='ignore'):
            ratio = np.abs(gap.values) / np.array([sd_lookup.get((mm, cc), np.nan) for mm, cc in zip(t['metric'], t['class'])])
        out['|gap|/sd'] = [fmt(v, 2) if np.isfinite(v) else 'n/a' for v in ratio]   # n/a if sd missing or 0
        return out

    s2 = compare(pick('dual', 250), pick('single', 250), 'dual', 'single', 'dual - single')
    if s2 is not None:
        s2 = s2[~s2['metric'].isin(NOT_ACROSS_HEADS)].reset_index(drop=True)
        s2.to_csv(os.path.join(args.out_dir, f"2_dual_vs_single_{args.split}.csv"), index=False)
    section(f"2. Dual vs single head (seed 42, 250 m; gap with dual seed sd) ({args.split})", s2, lines,
            note=HEAD_NOTE)

    # ---- 2b. dual vs single, mean +- sd over seeds (250 m) ------------------------------
    single = [r for r in runs if r['head'] == 'single' and r['res'] == 250]
    s2b = None
    if dual and single:
        wd, cd = seed_wide(dual, tables)
        ws, cs = seed_wide(single, tables)
        t = wd.merge(ws, on=['metric', 'class'], how='outer', suffixes=('_dual', '_single'))
        t = t[~t['metric'].isin(NOT_ACROSS_HEADS)].reset_index(drop=True)
        diff_means = t['mean_dual'] - t['mean_single']
        s2b = pd.DataFrame({
            'metric': t['metric'], 'class': t['class'],
            'dual_n': t['n_dual'].fillna(0).astype(int), 'dual_mean': t['mean_dual'].map(fmt),
            'dual_sd': t['sd_dual'].map(fmt),
            'single_n': t['n_single'].fillna(0).astype(int), 'single_mean': t['mean_single'].map(fmt),
            'single_sd': t['sd_single'].map(fmt),
            'diff_means (dual - single)': diff_means.map(fmt),
        })
        shared = [c for c in cd if c in cs]   # cd is already in seed order
        for c in shared:   # per-seed difference, only for seeds run with both heads
            s2b[f"{c} diff"] = (t[f"{c}_dual"].astype(float) - t[f"{c}_single"].astype(float)).map(fmt)
        s2b.to_csv(os.path.join(args.out_dir, f"2b_dual_vs_single_seeds_{args.split}.csv"), index=False)
    section(f"2b. Dual vs single, mean +- sd over seeds (250 m) ({args.split})", s2b, lines,
            note=HEAD_NOTE + " sd is the sample sd over seeds (n/a when n < 2). Per-seed diff columns "
                 "= dual - single for seeds that exist for both heads.")

    s3 = compare(pick('dual', 250), pick('dual', 500), '250m', '500m', '500m - 250m')
    if s3 is not None:
        s3.to_csv(os.path.join(args.out_dir, f"3_250m_vs_500m_{args.split}.csv"), index=False)
    section(f"3. 250 m vs 500 m (dual, seed 42) ({args.split})", s3, lines)

    # ---- 4. train - val IoU gap per run --------------------------------------------------
    rows = []
    for r in runs:
        m = r['m']; ev = m.get('eval_best_model', {})
        tr, va = ev.get('train', {}).get('mean_iou', np.nan), ev.get('val', {}).get('mean_iou', np.nan)
        rows.append({
            'run': r['name'], 'head': r['head'], 'res': r['res'], 'seed': r['seed'],
            'best_epoch': m.get('best_epoch'), 'epochs_run': m.get('epochs_run'),
            'hist_final_train_iou': fmt(m.get('final_train_mean_iou', np.nan)),
            'hist_final_val_iou': fmt(m.get('final_val_mean_iou', np.nan)),
            'hist_final_gap': fmt(m.get('final_train_mean_iou', np.nan) - m.get('final_val_mean_iou', np.nan)),
            'hist_best_ep_gap': fmt(m.get('best_epoch_train_mean_iou', np.nan) - m.get('best_epoch_val_mean_iou', np.nan)),
            'eval_train_iou': fmt(tr), 'eval_val_iou': fmt(va), 'eval_gap': fmt(tr - va),
        })
    s4 = pd.DataFrame(rows) if rows else None
    if s4 is not None:
        s4.to_csv(os.path.join(args.out_dir, "4_train_val_iou_gap.csv"), index=False)
    section("4. Train - val mean IoU gap per run (hist = Keras history; eval = masked full pass, best checkpoint)",
            s4, lines)

    lines.append("\nNotes: sd = sample sd over dual 250 m seeds (n/a when fewer than 2 seeds). "
                 "|gap|/sd < ~2 is within seed noise. 500 m metrics are on 32x32 aggregated labels, "
                 "so they are not pixel-for-pixel comparable with 250 m.\n")
    with open(os.path.join(args.out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\nWrote CSVs and summary.md to {args.out_dir}")


if __name__ == "__main__":
    main()
