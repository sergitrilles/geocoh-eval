"""EXP-REVIEW-02 (second external review, 2026-11-28): M2 and M8 against real mosaics on the SAME spatial support.

overlap_fix.py evaluated M2/M8 on their true grid (crop img[8:, 8:], 448 px, 8x8 cells of 56 px) but compared them with
real mosaics evaluated on 512 px with 64-px cells. Here the 92 calibration and 80 confirmatory real mosaics are
re-evaluated on the same support: the crop [8:456, 8:456] of each 512-px quadrant (448 px), 8x8 cells of 56 px,
"seams" at multiples of 56 px (natural lines in real imagery), mid-lines at 28 px, the same proxy classifier
(scikit-learn 1.6.1, accuracy reproduced) for semantics. M2/M8 values are read from results/overlap_fix_per_map.csv.
KS D and the window-level null of EXP-E1-CLUSTER/run.py (B = 10,000) are then recomputed with these references, and
Holm / BH over the 48 tests of Table 5 (M2 and M8 replaced by these values; other methods from e1_summary.json).
Outputs: results/equal_support_real_per_map.csv, results/equal_support.json
"""
import csv, json, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'experiments' / 'EXP-BENCH-01'))
import bench  # noqa: E402
from geocoh import metrics, landcover_proxy as lcp  # noqa: E402
from geocoh.data import manifest, load_window, load_landcover  # noqa: E402

R = ROOT / 'experiments' / 'EXP-BENCH-01' / 'results'; OUT = HERE / 'results'
train = [r for r in manifest() if r['split'] == 'train']
clf = lcp.train_proxy([load_window(r) for r in train], [load_landcover(r) for r in train])
a = n = 0
for r in [r for r in manifest() if r['split'] == 'confirm']:
    p = lcp.predict(clf, load_window(r)); t = load_landcover(r); m = t > 0
    a += (p[m] == t[m]).sum(); n += m.sum()
acc = float(a / n); acc_ref = json.load(open(R / 'landcover_proxy_accuracy.json'))['confirm']
assert abs(acc - acc_ref) < 1e-9, (acc, acc_ref)

def stats56(img, lc_pred):
    c = img[8:456, 8:456]; rec = {}
    rec.update(metrics.seam_metrics(c, 56))
    G = metrics.tile_means(c, 56)
    rec['moran_tile'] = metrics.moran_rook(G)
    for h, v in zip(range(1, 5), metrics.variogram(G, range(1, 5))):
        rec[f'vario_tile_{h}'] = v
    rec.update({f'proxy_{k}': v for k, v in metrics.semantic_metrics(lc_pred[8:456, 8:456], 56).items()})
    return rec

real = {}; rows = []
for split, name in (('calib', 'REAL_calib'), ('confirm', 'REAL_confirm')):
    recs = []
    for i, (im, _) in enumerate(bench.real_maps(split)):
        rec = stats56(im, lcp.predict(clf, im)); recs.append(rec); rows.append(dict(method=name, map=i, **rec))
    real[name] = recs
    print(name, len(recs), flush=True)
with open(OUT / 'equal_support_real_per_map.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

gen = {}
for r in csv.DictReader(open(OUT / 'overlap_fix_per_map.csv')):
    gen.setdefault(r['method'], []).append({k: float(v) for k, v in r.items() if k not in ('method', 'map')})

def ks_D(x, y):
    x = np.sort(x); y = np.sort(y); z = np.concatenate([x, y])
    return float(np.max(np.abs(np.searchsorted(x, z, 'right') / len(x) - np.searchsorted(y, z, 'right') / len(y))))

def windows(recs, k):
    x = np.array([r[k] for r in recs], float); idx = np.arange(len(x)); ok = np.isfinite(x)
    return [x[(idx // 4 == u) & ok] for u in np.unique(idx // 4)]

STATS = ['ratio_L1', 'ratio_grad_disc', 'ratio_border_ssim', 'moran_tile', 'vario_tile_1', 'vario_tile_2', 'vario_tile_3',
         'vario_tile_4', 'proxy_ratio_sem_mismatch']
rng = np.random.default_rng(20261129); B = 10000
res = {'proxy_accuracy': acc, 'B': B, 'stats': {}}
for k in STATS:
    calib = windows(real['REAL_calib'], k); conf = windows(real['REAL_confirm'], k)
    pool = calib + conf; ref_all = np.concatenate(calib)
    res['stats'][k] = {'real_calib_mean_56': float(ref_all.mean()), 'real_calib_median_56': float(np.median(ref_all))}
    tests = {'REAL_confirm': np.concatenate(conf)}
    tests.update({m: np.array([r[k] for r in v], float) for m, v in gen.items()})
    for m, x in tests.items():
        x = x[np.isfinite(x)]; D = ks_D(x, ref_all); nn = len(x); is_real = m == 'REAL_confirm'
        per_w = math.ceil(nn / 20); null = np.empty(B)
        for b in range(B):
            perm = rng.permutation(len(pool))
            ref = np.concatenate([pool[i] for i in perm[:23]]); rest = [pool[i] for i in perm[23:]]
            if is_real:
                test = np.concatenate(rest)
            else:
                picks = []
                for g in rest:
                    picks.extend(rng.choice(g, size=min(per_w, len(g)), replace=False))
                test = rng.choice(np.array(picks), size=min(nn, len(picks)), replace=False)
            null[b] = ks_D(test, ref)
        res['stats'][k][m] = dict(n=nn, mean=float(x.mean()), D=D, p_window=float((1 + (null >= D).sum()) / (B + 1)))
    print(k, {m: (round(v['D'], 3), round(v['p_window'], 4)) for m, v in res['stats'][k].items() if isinstance(v, dict)}, flush=True)

e1 = json.load(open(ROOT / 'experiments' / 'EXP-E1-CLUSTER' / 'results' / 'e1_summary.json'))
T5 = ['ratio_L1', 'vario_tile_1', 'moran_tile', 'proxy_ratio_sem_mismatch']
fam = []
for k in T5:
    for m, d in e1['stats'][k]['methods'].items():
        if m.startswith('REAL') or m.endswith(('_ts1', '_ts2')):
            continue
        if m in gen:
            fam.append((m, k, res['stats'][k][m]['D'], res['stats'][k][m]['p_window']))
        else:
            fam.append((m, k, d['D'], d['p_cluster']))
ps = np.array([f[3] for f in fam]); M = len(ps); order = np.argsort(ps)
holm = np.empty(M); run = 0.0
for r_, i in enumerate(order):
    run = max(run, min(1.0, (M - r_) * ps[i])); holm[i] = run
bh = np.empty(M); prev = 1.0
for r_ in range(M - 1, -1, -1):
    i = order[r_]; prev = min(prev, ps[i] * M / (r_ + 1)); bh[i] = prev
tests = [dict(method=m, stat=k, D=D, p_window=p, p_holm=float(h), q_bh=float(q)) for (m, k, D, p), h, q in zip(fam, holm, bh)]
res['real_confirm_window_p_64px'] = {k: e1['stats'][k]['methods']['REAL_confirm']['p_cluster'] for k in T5}
res['multiplicity'] = dict(family=M, n_sig_unadj=int((ps < 0.01).sum()), n_sig_holm=int((holm < 0.01).sum()),
                           n_sig_bh=int((bh < 0.01).sum()),
                           lost_holm=[t for t in tests if t['p_window'] < 0.01 <= t['p_holm']],
                           lost_bh=[t for t in tests if t['p_window'] < 0.01 <= t['q_bh']], tests=tests)
print('multiplicity', {k: v for k, v in res['multiplicity'].items() if k.startswith('n_')},
      [(t['method'], t['stat']) for t in res['multiplicity']['lost_holm']], flush=True)
json.dump(res, open(OUT / 'equal_support.json', 'w'), indent=1)
