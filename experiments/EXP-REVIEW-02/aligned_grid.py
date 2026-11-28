"""EXP-REVIEW-02 (committee revision, 2026-11-28; prompted by an external review).

(a) Organisation statistics of the overlap methods on a grid aligned with their generated tiles.
    B3, B4, M2 and M8 place 64-px tiles at a stride of 56 px (456-px mosaics). EXP-BENCH-01/bench.py computed
    Moran's I and the tile variogram on img[:448, :448] with 64-px cells, i.e. 7x7 cells NOT aligned with the
    generated tiles (lags 1-3 only). Here they are recomputed on 8x8 cells of 56 px aligned with the tiles
    (lags 1-4, as for real mosaics), and compared with the real calibration mosaics (64-px cells, 8x8) by the
    two-sample KS distance D and by the window-level null of EXP-E1-CLUSTER/run.py (same construction, B = 10,000).
    Reproduction check: the original 64-px/7x7 values are recomputed and compared with per_map(.extra).csv.
(b) Multiplicity: Holm and Benjamini-Hochberg over all generated methods x the four Table-5 statistics, using
    the window-level p-values of EXP-E1-CLUSTER/results/e1_summary.json.

Pure numpy (the organisation functions are copied verbatim from geocoh/metrics.py, which imports scipy).
Usage: python -I experiments/EXP-REVIEW-02/aligned_grid.py
Outputs: results/aligned_grid.json, results/aligned_grid_per_map.csv, results/multiplicity.json
"""
import csv, json, math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
BENCH = ROOT / 'experiments' / 'EXP-BENCH-01' / 'results'
GEN = ROOT / 'experiments' / 'EXP-GEN-01' / 'runs'
E1 = ROOT / 'experiments' / 'EXP-E1-CLUSTER' / 'results' / 'e1_summary.json'
OUT = HERE / 'results'; OUT.mkdir(exist_ok=True)


# ---- verbatim from geocoh/metrics.py
def lum(img):
    f = img.astype(np.float32)
    return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]

def tile_means(img, t):
    Y = lum(img); n = Y.shape[0] // t
    return Y[:n * t, :n * t].reshape(n, t, n, t).mean((1, 3))

def moran_rook(G):
    z = G - G.mean()
    num = (z[:, 1:] * z[:, :-1]).sum() + (z[1:] * z[:-1]).sum()
    wsum = z[:, 1:].size + z[1:].size
    return float((G.size / wsum) * num / (z ** 2).sum()) if (z ** 2).sum() > 0 else np.nan

def variogram(G, lags):
    out = []
    for h in lags:
        d = np.concatenate([(G[:, h:] - G[:, :-h]).ravel(), (G[h:] - G[:-h]).ravel()])
        out.append(0.5 * float(np.mean(d ** 2)))
    return out
# ----

def ks_D(x, y):
    x = np.sort(x); y = np.sort(y); z = np.concatenate([x, y])
    return float(np.max(np.abs(np.searchsorted(x, z, 'right') / len(x) - np.searchsorted(y, z, 'right') / len(y))))

def ks_p_asym(D, n1, n2):
    en = math.sqrt(n1 * n2 / (n1 + n2)); lam = (en + 0.12 + 0.11 / en) * D
    return float(min(1.0, max(0.0, 2 * sum((-1) ** (k - 1) * math.exp(-2 * k * k * lam * lam) for k in range(1, 101)))))

rows = []
for name in ('per_map.csv', 'per_map_extra.csv'):
    rows += list(csv.DictReader(open(BENCH / name)))

def col(method, k):
    v = [(int(r['map']), float(r[k])) for r in rows if r['method'] == method and r.get(k) not in ('', None)]
    v = [(m, x) for m, x in v if math.isfinite(x)]
    return np.array([m for m, _ in v]), np.array([x for _, x in v])

def windows_of(method, k):
    idx, x = col(method, k); w = idx // 4
    return [x[w == u] for u in np.unique(w)]

SUF = '_cos2_v'
ARMS = {'B3_quilting': None, 'B4_M1_original_overlap': f'maps_overlap_original_g8_s0{SUF}.npy',
        'M2_M1_aligned_overlap': f'maps_overlap_aligned_g8_s0{SUF}.npy',
        'M8_context_plus_aligned_overlap': f'maps_overlap_aligned_M3_g8_s0{SUF}.npy'}
STATS = ['moran_tile', 'vario_tile_1', 'vario_tile_2', 'vario_tile_3', 'vario_tile_4']

new = {}; per_rows = []; repro = {}
for arm, fn in ARMS.items():
    if fn is None:
        continue   # B3 mosaics are rebuilt by bench.py (quilting), not stored; reported as not recomputed
    maps = np.load(GEN / fn)[:40]
    vals = {k: [] for k in STATS}; old = {k: [] for k in STATS[:4]}
    for i, m in enumerate(maps):
        G56 = tile_means(m[:448, :448], 56)                 # 8x8 cells aligned with the generated tiles
        rec = {'moran_tile': moran_rook(G56)}
        for h, v in zip(range(1, 5), variogram(G56, range(1, 5))):
            rec[f'vario_tile_{h}'] = v
        for k in STATS:
            vals[k].append(rec[k])
        G64 = tile_means(m[:448, :448], 64)                 # original computation (7x7)
        o = {'moran_tile': moran_rook(G64)}
        for h, v in zip(range(1, 4), variogram(G64, range(1, 4))):
            o[f'vario_tile_{h}'] = v
        for k in old:
            old[k].append(o[k])
        per_rows.append(dict(method=arm, map=i, **{k + '_aligned56': rec[k] for k in STATS}))
    diffs = []
    for k in old:
        _, stored = col(arm, k)
        if len(stored) == 40:
            diffs.append(float(np.max(np.abs(np.array(old[k]) - stored))))
    repro[arm] = max(diffs) if diffs else None
    new[arm] = {k: np.array(v) for k, v in vals.items()}

rng = np.random.default_rng(20261128); B = 10000
res = {'B': B, 'reproduction_max_abs_diff_original_7x7': repro, 'stats': {}}
for k in STATS:
    calib = windows_of('REAL_calib', k); conf = windows_of('REAL_confirm', k)
    pool = calib + conf; ref_all = np.concatenate(calib)
    res['stats'][k] = {'real_calib_median': float(np.median(ref_all))}
    for arm, d in new.items():
        x = d[k]; n = len(x); D = ks_D(x, ref_all); per_w = math.ceil(n / 20)
        null = np.empty(B)
        for b in range(B):
            perm = rng.permutation(len(pool))
            ref = np.concatenate([pool[i] for i in perm[:23]]); rest = [pool[i] for i in perm[23:]]
            picks = []
            for g in rest:
                picks.extend(rng.choice(g, size=min(per_w, len(g)), replace=False))
            test = rng.choice(np.array(picks), size=min(n, len(picks)), replace=False)
            null[b] = ks_D(test, ref)
        _, orig = col(arm, k)
        res['stats'][k][arm] = dict(n=n, D_aligned56=D, p_window=float((1 + (null >= D).sum()) / (B + 1)),
                                    p_naive_asymptotic=ks_p_asym(D, n, len(ref_all)), median_aligned56=float(np.median(x)),
                                    D_original_7x7=(ks_D(orig, ref_all) if len(orig) else None),
                                    median_original_7x7=(float(np.median(orig)) if len(orig) else None))
    print(k, {a: round(v['D_aligned56'], 3) for a, v in res['stats'][k].items() if isinstance(v, dict)}, flush=True)
json.dump(res, open(OUT / 'aligned_grid.json', 'w'), indent=1)
with open(OUT / 'aligned_grid_per_map.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(per_rows[0])); w.writeheader(); w.writerows(per_rows)

# (b) multiplicity over generated methods x Table-5 statistics (window-level p from EXP-E1-CLUSTER)
e1 = json.load(open(E1))
T5 = ['ratio_L1', 'vario_tile_1', 'moran_tile', 'proxy_ratio_sem_mismatch']
fam = []
for k in T5:
    for m, d in e1['stats'][k]['methods'].items():
        if m.startswith('REAL') or m.endswith(('_ts1', '_ts2')):
            continue
        fam.append((m, k, d['D'], d['p_cluster']))
ps = np.array([f[3] for f in fam]); M = len(ps); order = np.argsort(ps)
holm = np.empty(M); run = 0.0
for r, i in enumerate(order):
    run = max(run, min(1.0, (M - r) * ps[i])); holm[i] = run
bh = np.empty(M); prev = 1.0
for r in range(M - 1, -1, -1):
    i = order[r]; prev = min(prev, ps[i] * M / (r + 1)); bh[i] = prev
out = [dict(method=m, stat=k, D=D, p_window=p, p_holm=float(h), q_bh=float(q),
            sig_unadj_01=bool(p < 0.01), sig_holm_01=bool(h < 0.01), sig_bh_01=bool(q < 0.01))
       for (m, k, D, p), h, q in zip(fam, holm, bh)]
changed = [o for o in out if o['sig_unadj_01'] != o['sig_holm_01']]
json.dump({'family_size': M, 'alpha': 0.01, 'tests': out,
           'changed_by_holm': changed, 'changed_by_bh': [o for o in out if o['sig_unadj_01'] != o['sig_bh_01']]},
          open(OUT / 'multiplicity.json', 'w'), indent=1)
print('family', M, 'significant unadjusted', sum(o['sig_unadj_01'] for o in out), 'Holm', sum(o['sig_holm_01'] for o in out),
      'BH', sum(o['sig_bh_01'] for o in out))
for o in changed:
    print('changed by Holm:', o['method'], o['stat'], round(o['D'], 3), o['p_window'], round(o['p_holm'], 4))
print('repro', repro)
