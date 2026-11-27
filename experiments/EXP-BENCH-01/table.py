"""Benchmark table from per_map.csv (+ summary.json set metrics when present). For each method and dimension:
mean [95% bootstrap CI over maps] and whether the mean lies inside the central 90% of REAL_calib maps
(natural-variability band). No aggregate index. Output: results/table_bench.csv, results/table_bench.json"""
import csv
import json
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent / 'results'
P = list(csv.DictReader(open(R / 'per_map.csv')))
S = json.load(open(R / 'summary.json')) if (R / 'summary.json').exists() else {}
rng = np.random.default_rng(0)
DIMS = [('ratio_L1', 'seam L1 ratio'), ('ratio_grad_disc', 'gradient-disc. ratio'), ('ratio_border_ssim', 'border-SSIM ratio'),
        ('moran_tile', "Moran's I"), ('vario_tile_1', 'tile variogram lag 1'), ('vario_tile_4', 'tile variogram lag 4'), ('vario_px_32', 'pixel variogram 32 px'), ('proxy_ratio_sem_mismatch', 'semantic mismatch ratio'),
        ('proxy_like_adj_tile', 'like-adjacency'), ('proxy_n_patches', 'patches per map'), ('proxy_comp_80', 'water components')]
methods = []
for r in P:
    if r['method'] not in methods:
        methods.append(r['method'])
real = {k: np.array([float(r[k]) for r in P if r['method'] == 'REAL_calib' and r.get(k) not in ('', None)]) for k, _ in DIMS}
band = {k: (np.percentile(v, 5), np.percentile(v, 95)) for k, v in real.items()}
out = {}; rows = []
for m in methods:
    out[m] = {}
    row = {'method': m, 'n_maps': sum(r['method'] == m for r in P)}
    for k, lab in DIMS:
        v = np.array([float(r[k]) for r in P if r['method'] == m and r.get(k) not in ('', None)]); v = v[np.isfinite(v)]
        bs = [rng.choice(v, len(v)).mean() for _ in range(5000)]
        mu, lo, hi = float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        if len(v) == 0:
            out[m][k] = dict(mean=None, ci=None, inside_real_band=None, ks_D=None, ks_p=None); row[lab] = 'n/a'; continue
        inside = bool(band[k][0] <= mu <= band[k][1])
        from scipy.stats import ks_2samp
        ks = ks_2samp(v, real[k]) if m != 'REAL_calib' else None
        out[m][k] = dict(mean=mu, ci=[lo, hi], inside_real_band=inside,
                         ks_D=(float(ks.statistic) if ks else None), ks_p=(float(ks.pvalue) if ks else None))
        row[lab] = f'{mu:.2f} [{lo:.2f}, {hi:.2f}]' + ('' if inside else ' *') + (f' D={ks.statistic:.2f}' if ks else '')
    for s in (64, 128, 256):
        if m in S and f'KID_{s}' in S[m]:
            row[f'KID x1e3 {s}px'] = f"{S[m][f'KID_{s}'][0] * 1e3:.1f} ± {S[m][f'KID_{s}'][1] * 1e3:.1f}"
            out[m][f'KID_{s}'] = S[m][f'KID_{s}']; out[m][f'FID_{s}'] = S[m].get(f'FID_{s}')
    rows.append(row)
out['_real_band_5_95'] = {k: [float(a), float(b)] for k, (a, b) in band.items()}
keys = list(rows[0].keys())
for r in rows:
    keys += [k for k in r if k not in keys]
with open(R / 'table_bench.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
json.dump(out, open(R / 'table_bench.json', 'w'), indent=1)
for r in rows:
    print(r['method'].ljust(28), ' | '.join(str(r.get(lab, '')) for _, lab in DIMS[:6]))
print('real band', {k: [round(a, 2), round(b, 2)] for k, (a, b) in band.items()})
