"""Window-clustered p-values for M8 and for the M3 training seeds from their REPORTED KS D values.

The per-mosaic statistics of M8 (per_map_extra.csv) and of the seed runs (per_map_seeds.csv) were not copied back
from the GPU workspace. The window-clustered null of run.py depends only on the statistic and on the size of the
tested set (n = 40 independent mosaics), not on the method, so a p-value can be read off it for any reported D.
Because the reported D values are rounded to two decimals, p is given for D - 0.005 and D + 0.005.
These are approximations to be replaced by run.py once the per-mosaic files are available.
"""
import csv, json, math
from pathlib import Path
import numpy as np
from scipy import stats

BENCH = Path(__file__).resolve().parents[1] / 'EXP-BENCH-01' / 'results'
rows = list(csv.DictReader(open(BENCH / 'per_map.csv')))
def windows(method, k):
    v = [(int(r['map']) // 4, float(r[k])) for r in rows if r['method'] == method and r.get(k) not in ('', None)]
    w = np.array([a for a, _ in v]); x = np.array([b for _, b in v])
    return [x[w == u] for u in np.unique(w)]

B = 20000; n = 40
rng = np.random.default_rng(7)
REPORTED = {  # (statistic, label, reported D) from the manuscript (Table 5, Section 4.6, Supplementary S6)
    'ratio_L1': [('M8 seam L1 ratio', 0.31)],
    'proxy_ratio_sem_mismatch': [('M8 semantic mismatch', 0.31), ('M3 semantics, seed 2', 0.31), ('M3 semantics, seed 1', 0.22)],
    'vario_tile_1': [('M8 tile variogram lag 1', 0.25), ('M3 lag 1, seeds', 0.20)],
    'vario_tile_3': [('M3 lag 3, seeds (max)', 0.39), ('M3 lag 3, seeds (min)', 0.27)],
    'vario_tile_4': [('M3 lag 4, seeds (max)', 0.39)],
}
out = {}
for k, items in REPORTED.items():
    pool = windows('REAL_calib', k) + windows('REAL_confirm', k)
    null = np.empty(B)
    for b in range(B):
        perm = rng.permutation(len(pool))
        ref = np.concatenate([pool[i] for i in perm[:23]])
        picks = []
        for i in perm[23:]:
            g = pool[i]; picks.extend(rng.choice(g, size=min(2, len(g)), replace=False))
        test = rng.choice(np.array(picks), size=n, replace=False)
        null[b] = stats.ks_2samp(test, ref).statistic
    out[k] = {'null_q95': float(np.quantile(null, .95)), 'null_q99': float(np.quantile(null, .99)), 'items': {}}
    for lab, D in items:
        lo, hi = D - 0.005, D + 0.005
        p_at = lambda d: float((1 + (null >= d - 1e-12).sum()) / (B + 1))
        naive = lambda d: float(stats.kstwo.sf(d, round(n * 92 / (n + 92))))
        out[k]['items'][lab] = {'D_reported': D, 'p_cluster_range': [p_at(hi), p_at(lo)]}
        print(f'{k:26s} {lab:28s} D={D:.2f}  window-clustered p in [{p_at(hi):.4f}, {p_at(lo):.4f}]  (null q99={out[k]["null_q99"]:.3f})')
json.dump(out, open(Path(__file__).resolve().parent / 'results' / 'e1_reported_D.json', 'w'), indent=1)
