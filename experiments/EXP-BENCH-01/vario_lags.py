"""Post-hoc (not preregistered) check of tile-variogram agreement beyond lag 1, prompted by internal review.
The preregistered organisation statistic is the lag-1 tile variogram; lags 2-4 were computed by bench.py but not
reported. KS two-sample tests of per-map values against REAL_calib. M8 maps are 7x7 tiles (stride 56), so lag 4 is
undefined for M8. Output: results/vario_lags.json"""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import ks_2samp
R = Path(__file__).resolve().parent / 'results'
src = {'main': list(csv.DictReader(open(R / 'per_map.csv'))), 'extra': list(csv.DictReader(open(R / 'per_map_extra.csv'))),
       'seeds': list(csv.DictReader(open(R / 'per_map_seeds.csv')))}
ARMS = [('main', 'REAL_confirm'), ('main', 'B1_nn_edge'), ('main', 'B2_opt_edge_radiom'), ('main', 'B3_quilting'),
        ('main', 'B5_M1_independent'), ('main', 'M2_M1_aligned_overlap'), ('main', 'M3_context'), ('seeds', 'M3_ts1'),
        ('seeds', 'M3_ts2'), ('extra', 'M8_context_plus_aligned_overlap')]


def col(rows, m, k):
    v = np.array([float(r[k]) for r in rows if r['method'] == m and r.get(k) not in ('', None)])
    return v[np.isfinite(v)]


out = {'note': __doc__, 'real_calib_median': {}, 'arms': {}}
for h in (1, 2, 3, 4):
    k = f'vario_tile_{h}'; ref = col(src['main'], 'REAL_calib', k); out['real_calib_median'][k] = float(np.median(ref))
    for s, m in ARMS:
        v = col(src[s], m, k)
        if len(v):
            t = ks_2samp(v, ref)
            out['arms'].setdefault(m, {})[k] = dict(median=float(np.median(v)), ks_D=float(t.statistic), ks_p=float(t.pvalue), n=int(len(v)))
json.dump(out, open(R / 'vario_lags.json', 'w'), indent=1)
for m, d in out['arms'].items():
    print(m.ljust(34), '  '.join(f"L{k[-1]} {v['median']:.0f}/D{v['ks_D']:.2f}{'*' if v['ks_p'] < 0.01 else ''}" for k, v in d.items()))
print('real', {k: round(v) for k, v in out['real_calib_median'].items()})
