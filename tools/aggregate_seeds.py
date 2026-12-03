"""Aggregate official NYU test results over ALL completed seeds (no seed selection; docs/SEED_REPORTING_RULE.md).

Reads results/official/OFFICIAL_C0_s<seed>.json (one per completed run) and reports, per row
(final, final_tta, ema, ema_tta; paper NYU headline = ema_tta): mean +- sample SD (ddof=1) over seeds, n, per-seed values.
Paired per-image bootstrap vs BTS DenseNet-161 (results/reference/): 10,000 resamples, seed 20261203, 95% percentile
CI, Wilcoxon signed-rank; diff = RepViT-BTS - BTS; no-TTA rows vs BTS plain, *_tta rows vs BTS flip_tta.
Done per seed where OFFICIAL_C0_s<seed>.perimage.npz exists, and on the per-image mean over those seeds.

  python tools/aggregate_seeds.py [--results results/official] [--out results/SEED_AGGREGATE.json] [--no-bootstrap]
"""
import argparse, json, statistics
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
ROWS = ('final', 'final_tta', 'ema', 'ema_tta')
KEYS = ('d1', 'd2', 'd3', 'abs_rel', 'sq_rel', 'rms', 'log_rms', 'silog', 'log10')
LOWER_BETTER = {'abs_rel', 'sq_rel', 'rms', 'log_rms', 'silog', 'log10'}


def paired(a, b, n_boot=10000, seed=20261203):
    from scipy.stats import wilcoxon
    rng = np.random.default_rng(seed)
    n = len(next(iter(a.values())))
    idx = rng.integers(0, n, size=(n_boot, n))
    out = {}
    for k in KEYS:
        d = a[k].astype(np.float64) - b[k].astype(np.float64)
        lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
        p = float(wilcoxon(d, zero_method='wilcox').pvalue) if np.any(d != 0) else 1.0
        better = (d < 0) if k in LOWER_BETTER else (d > 0)
        out[k] = dict(mean_diff=float(d.mean()), ci95=[float(lo), float(hi)], wilcoxon_p=p,
                      ci_excludes_zero=bool(lo > 0 or hi < 0), frac_images_better=float(better.mean()),
                      direction='lower_is_better' if k in LOWER_BETTER else 'higher_is_better')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', type=Path, default=REPO / 'results' / 'official')
    ap.add_argument('--bts', type=Path, default=REPO / 'results' / 'reference')
    ap.add_argument('--out', type=Path, default=REPO / 'results' / 'SEED_AGGREGATE.json')
    ap.add_argument('--no-bootstrap', action='store_true')
    a = ap.parse_args()
    runs = {}
    for f in sorted(a.results.glob('OFFICIAL_C0_s*.json')):
        d = json.loads(f.read_text())
        assert d['split'] == 'official' and d['seed'] not in runs, f
        assert all(d['rows'][r]['global_step'] == 75750 and d['rows'][r]['eval_samples'] == 654 for r in d['rows']), f
        runs[d['seed']] = d
    seeds = sorted(runs)
    res = {'seeds': seeds, 'n_seeds': len(seeds), 'sd': 'sample SD (ddof=1)', 'headline_row': 'ema_tta', 'rows': {}}
    print('seeds:', seeds)
    for r in ROWS:
        have = [s for s in seeds if r in runs[s]['rows']]
        row = {'n': len(have), 'seeds': have, 'per_seed': {s: runs[s]['rows'][r]['metrics'] for s in have}}
        for k in KEYS:
            v = [runs[s]['rows'][r]['metrics'][k] for s in have]
            row[k] = {'mean': statistics.mean(v) if v else None, 'sd': statistics.stdev(v) if len(v) > 1 else None}
        res['rows'][r] = row
        print('{:10s} n={}  AbsRel {:.4f}+-{:.4f}  RMSE {:.4f}+-{:.4f}  log10 {:.4f}+-{:.4f}  d1 {:.4f}+-{:.4f}'.format(
            r, len(have), *[x for k in ('abs_rel', 'rms', 'log10', 'd1') for x in (row[k]['mean'], row[k]['sd'] or 0.0)]))
    bts_ref = json.loads((a.bts / 'BTS_densenet161_official.json').read_text())
    res['bts_densenet161'] = bts_ref['rows']
    if not a.no_bootstrap:
        z = np.load(a.bts / 'BTS_densenet161.perimage.npz')
        names = list(z['names'])
        bts = {row: {k: z['{}__{}'.format(row, k)] for k in KEYS} for row in ('plain', 'flip_tta')}
        for row in bts:
            assert all(abs(float(bts[row][k].mean()) - bts_ref['rows'][row][k]) < 1e-6 for k in KEYS), 'BTS per-image drift'
        res['paired_vs_bts'], res['perimage_missing'] = {}, []
        for r in ROWS:
            b = bts['flip_tta' if r.endswith('_tta') else 'plain']
            per = {}
            for s in seeds:
                p = a.results / 'OFFICIAL_C0_s{}.perimage.npz'.format(s)
                if not p.is_file() or '{}__d1'.format(r) not in np.load(p).files:
                    res['perimage_missing'].append('{} s{}'.format(r, s))
                    continue
                zz = np.load(p)
                assert list(zz['names']) == names, 'image order differs from BTS reference'
                per[s] = {k: zz['{}__{}'.format(r, k)] for k in KEYS}
                off = runs[s]['rows'][r]['metrics']
                assert max(abs(float(per[s][k].mean()) - off[k]) for k in KEYS) <= 2e-6, ('per-image != official mean', s, r)
                res['paired_vs_bts']['{}_s{}'.format(r, s)] = paired(per[s], b)
            if len(per) > 1:
                mean_img = {k: np.mean([per[s][k] for s in per], axis=0) for k in KEYS}
                res['paired_vs_bts']['{}_seedmean_{}seeds'.format(r, len(per))] = paired(mean_img, b)
        for name, st in res['paired_vs_bts'].items():
            print('vs BTS', name, 'RMSE diff {:+.4f} CI [{:+.4f},{:+.4f}]'.format(st['rms']['mean_diff'], *st['rms']['ci95']))
        if res['perimage_missing']:
            print('per-image file missing (no paired test):', res['perimage_missing'])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, default=str) + '\n')
    print('wrote', a.out)


if __name__ == '__main__':
    main()
