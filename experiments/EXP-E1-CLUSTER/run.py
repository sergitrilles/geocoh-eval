"""EXP-E1-CLUSTER: window-clustered re-analysis of the KS decisions of the generative benchmark (Table 5).

Committee revision, 2026-11-27. Reads experiments/EXP-BENCH-01/results/per_map.csv (and per_map_extra.csv /
per_map_seeds.csv if present); writes results/e1_summary.json and results/e1_table.csv. Original files untouched.

Why: REAL_calib (92 mosaics) and REAL_confirm (80) are the four 512-px quadrants of 23 and 20 windows
(bench.py, real_maps()), stored consecutively, so window = map // 4. The two-sample KS test assumes
independent samples; with clustered real mosaics its p-values are anti-conservative.

Statistics (Table 5): seam L1 ratio (ratio_L1), lag-1 tile variogram (vario_tile_1), Moran's I of tile means
(moran_tile), proxy semantic-mismatch ratio (proxy_ratio_sem_mismatch). Extra: gradient-discontinuity ratio
(ratio_grad_disc, the one real-vs-real difference reported as significant), lags 2-4 of the tile variogram.

Tests, fixed before running (no tuning on outcomes):
 (a) naive: scipy ks_2samp against REAL_calib, as in the manuscript (reproduction check);
 (b) window-level resampling null: pool the 43 real windows (calib + confirm). In each of B draws, 23 random
     windows (all 4 quadrants) form a pseudo-reference; the pseudo-test sample is drawn from the other 20 windows
     with the design of the tested set:
       - REAL_confirm (80 mosaics in 20 windows): all quadrants of the 20 windows -> exact window-label
         permutation test of the real-vs-real negative control;
       - a generated set of n independent mosaics: n quadrants drawn from the 20 windows, at most
         ceil(n/20) per window. Pairs from one window are positively dependent, which widens the null
         relative to n independent mosaics, so this p-value is conservative.
     p = (1 + #{D_null >= D_obs}) / (B + 1).
 (c) design-effect KS: asymptotic KS p-value with effective sizes n_eff = n / (1 + (m - 1) ICC), m = 4 quadrants
     per window, ICC = one-way ANOVA intraclass correlation of the statistic over the 43 real windows.
Decision threshold as in the manuscript: p < 0.01; Holm correction within each method is also reported.
"""
import csv, json, math
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / 'EXP-BENCH-01' / 'results'
OUT = Path(__file__).resolve().parent / 'results'; OUT.mkdir(exist_ok=True)
B = 10000
STATS = ['ratio_L1', 'vario_tile_1', 'moran_tile', 'proxy_ratio_sem_mismatch', 'ratio_grad_disc',
         'vario_tile_2', 'vario_tile_3', 'vario_tile_4']

rows = []
for name in ('per_map.csv', 'per_map_extra.csv', 'per_map_seeds.csv'):
    if (BENCH / name).exists():
        rows += list(csv.DictReader(open(BENCH / name)))
def col(method, k):
    v = [(int(r['map']), float(r[k])) for r in rows if r['method'] == method and r.get(k) not in ('', None)]
    v = [(m, x) for m, x in v if math.isfinite(x)]
    return np.array([m for m, _ in v]), np.array([x for _, x in v])

methods = []
for r in rows:
    if r['method'] not in methods: methods.append(r['method'])
gen_methods = [m for m in methods if not m.startswith('REAL')]

def windows_of(method, k):
    idx, x = col(method, k)
    w = idx // 4
    return [x[w == u] for u in np.unique(w)]

def icc_oneway(groups):
    groups = [g for g in groups if len(g) > 1]
    k = len(groups); n = np.array([len(g) for g in groups]); N = n.sum()
    grand = np.concatenate(groups).mean()
    msb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups) / (k - 1)
    msw = sum(((g - g.mean()) ** 2).sum() for g in groups) / (N - k)
    n0 = (N - (n ** 2).sum() / N) / (k - 1)
    return float(max(0.0, (msb - msw) / (msb + (n0 - 1) * msw)))

def ks_p_eff(D, n1, n2):
    en = math.sqrt(n1 * n2 / (n1 + n2))
    return float(stats.kstwobign.sf(D * en))

rng = np.random.default_rng(20261127)
res = {'B': B, 'note': 'see docstring', 'stats': {}}
table = []
for k in STATS:
    calib = windows_of('REAL_calib', k); conf = windows_of('REAL_confirm', k)
    if not calib or not conf:
        continue
    pool = calib + conf
    ref_all = np.concatenate(calib)
    icc = icc_oneway(pool)
    deff = 1 + 3 * icc
    res['stats'][k] = {'icc': icc, 'design_effect': deff, 'methods': {}}
    tested = ['REAL_confirm'] + gen_methods
    for m in tested:
        _, x = col(m, k)
        if len(x) == 0:
            continue
        D, p_naive = stats.ks_2samp(x, ref_all)
        is_real = m == 'REAL_confirm'
        n = len(x)
        per_w = math.ceil(n / 20)
        null = np.empty(B)
        for b in range(B):
            perm = rng.permutation(len(pool))
            ref = np.concatenate([pool[i] for i in perm[:23]])
            rest = [pool[i] for i in perm[23:]]
            if is_real:
                test = np.concatenate(rest)
            else:
                picks = []
                for g in rest:
                    picks.extend(rng.choice(g, size=min(per_w, len(g)), replace=False))
                test = rng.choice(np.array(picks), size=min(n, len(picks)), replace=False)
            null[b] = stats.ks_2samp(test, ref).statistic
        p_cl = float((1 + (null >= D).sum()) / (B + 1))
        n_ref_eff = len(ref_all) / deff
        n_x_eff = n / deff if is_real else n
        p_eff = ks_p_eff(D, n_x_eff, n_ref_eff)
        d = dict(n=n, D=float(D), p_naive=float(p_naive), p_cluster=p_cl, p_design_effect=p_eff,
                 null_D_q95=float(np.quantile(null, 0.95)), null_D_q99=float(np.quantile(null, 0.99)))
        res['stats'][k]['methods'][m] = d
        table.append(dict(stat=k, method=m, **{a: (round(b, 4) if isinstance(b, float) else b) for a, b in d.items()},
                          icc=round(icc, 3)))
    print(k, 'ICC=%.3f' % icc, 'done', flush=True)

# Holm within method over the four Table-5 statistics, for each p-value type
T5 = ['ratio_L1', 'vario_tile_1', 'moran_tile', 'proxy_ratio_sem_mismatch']
for m in ['REAL_confirm'] + gen_methods:
    for pt in ('p_naive', 'p_cluster', 'p_design_effect'):
        ps = [(k, res['stats'][k]['methods'][m][pt]) for k in T5 if k in res['stats'] and m in res['stats'][k]['methods']]
        order = sorted(ps, key=lambda t: t[1]); adj = {}; run = 0.0
        for i, (k, p) in enumerate(order):
            run = max(run, min(1.0, (len(order) - i) * p)); adj[k] = run
        for k, a in adj.items():
            res['stats'][k]['methods'][m][pt + '_holm'] = a
json.dump(res, open(OUT / 'e1_summary.json', 'w'), indent=1)
with open(OUT / 'e1_table.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(table[0].keys())); w.writeheader(); w.writerows(table)
print('written', OUT)
