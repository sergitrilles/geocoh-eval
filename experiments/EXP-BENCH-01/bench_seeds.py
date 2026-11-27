"""Training-seed robustness of the benchmark: M1 (independent tiles) and M3 (causal context),
seeds 0, 1, 2 (identical recipe: v-prediction, cos^2, 100k steps, 1000-step x0-clipped sampler; only the training
seed differs; sampling seed 0 for all).
- Per-map metrics for the seed-1/2 arms are computed with the SAME deterministic land-cover proxy as bench.py and cached
  in results/per_map_seeds.csv (arms already present are not recomputed). Seed-0 rows come from results/per_map.csv.
- KS D of per-map statistics against REAL_calib, per seed.
- Set metrics (Inception KID/FD) for all six arms and REAL_confirm against ONE shared calib reference sample per scale,
  so that seeds are mutually comparable.
Output: results/seeds_summary.json"""
import csv
import json
import sys
from pathlib import Path
import numpy as np
from scipy.stats import ks_2samp
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import bench  # noqa: E402
from geocoh import metrics, landcover_proxy as lcp  # noqa: E402
from geocoh.data import manifest, load_window, load_landcover  # noqa: E402

R = HERE / 'results'; GEN = bench.GEN; SUF = '_cos2_v'
ARMS = {('M1', 1): f'maps_M1_g8_s0_ts1{SUF}.npy', ('M1', 2): f'maps_M1_g8_s0_ts2{SUF}.npy',
        ('M3', 1): f'maps_M3_g8_s0_ts1{SUF}.npy', ('M3', 2): f'maps_M3_g8_s0_ts2{SUF}.npy'}
SEED0 = {'M1': ('B5_M1_independent', f'maps_M1_g8_s0{SUF}.npy'), 'M3': ('M3_context', f'maps_M3_g8_s0{SUF}.npy')}
DIMS = ['ratio_L1', 'ratio_grad_disc', 'ratio_border_ssim', 'moran_tile', 'vario_tile_1', 'vario_tile_4', 'proxy_ratio_sem_mismatch']
name = lambda m, s: f'{m}_ts{s}'

cache = R / 'per_map_seeds.csv'
per = list(csv.DictReader(open(cache))) if cache.exists() else []
have = {r['method'] for r in per}
todo = [(k, fn) for k, fn in ARMS.items() if name(*k) not in have and (GEN / fn).exists()]
if todo:
    rows = manifest(); train = [r for r in rows if r['split'] == 'train']
    clf = lcp.train_proxy([load_window(r) for r in train], [load_landcover(r) for r in train])
    a, n = 0, 0
    for r in [r for r in rows if r['split'] == 'confirm']:
        p = lcp.predict(clf, load_window(r)); t = load_landcover(r); m = t > 0; a += (p[m] == t[m]).sum(); n += m.sum()
    acc = float(a / n); ref_acc = json.load(open(R / 'landcover_proxy_accuracy.json'))['confirm']
    assert abs(acc - ref_acc) < 1e-9, ('land-cover proxy differs from the main run', acc, ref_acc)
    for (m, s), fn in todo:
        for k, im in enumerate(np.load(GEN / fn)[:bench.NMAP]):
            rec = dict(method=name(m, s), map=k, stride=64); rec.update(bench.per_map(im, 64, None, clf)); per.append(rec)
        print('per-map', name(m, s), flush=True)
    keys = []
    for p in per:
        keys += [k for k in p if k not in keys]
    with open(cache, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(per)

main = list(csv.DictReader(open(R / 'per_map.csv')))
col = lambda rows, meth, k: np.array([float(r[k]) for r in rows if r['method'] == meth and r.get(k) not in ('', None)])
real = {k: col(main, 'REAL_calib', k) for k in DIMS}
out = {'note': __doc__, 'per_seed': {}, 'across_seeds': {}}
avail = {}
for m in ('M1', 'M3'):
    avail[m] = [0] + [s for s in (1, 2) if name(m, s) in {r['method'] for r in per}]
    for s in avail[m]:
        src, meth = (main, SEED0[m][0]) if s == 0 else (per, name(m, s))
        d = {}
        for k in DIMS:
            v = col(src, meth, k); v = v[np.isfinite(v)]; ks = ks_2samp(v, real[k])
            d[k] = dict(mean=float(v.mean()), median=float(np.median(v)), ks_D=float(ks.statistic), ks_p=float(ks.pvalue), n=int(len(v)))
        out['per_seed'][name(m, s)] = d
# shared-reference set metrics
rng = np.random.default_rng(321)
cal = bench.real_maps('calib'); conf = bench.real_maps('confirm')
sets = {'REAL_confirm': [im for im, _ in conf]}
for m in ('M1', 'M3'):
    for s in avail[m]:
        sets[name(m, s)] = list(np.load(GEN / (SEED0[m][1] if s == 0 else ARMS[(m, s)]))[:bench.NMAP])
setm = {}
for sc in (64, 128, 256):
    X = np.concatenate([metrics.crops(im, sc) for im, _ in cal]); X = X[rng.choice(len(X), min(1000, len(X)), replace=False)]
    fr = metrics.inception_features(X)
    for nm, mp in sets.items():
        Y = np.concatenate([metrics.crops(im, sc) for im in mp]); Y = Y[rng.choice(len(Y), min(1000, len(Y)), replace=False)]
        f = metrics.inception_features(Y)
        k, sd = metrics.kid_from_feats(fr, f, sub=min(len(f), len(fr), 1000) // 2)
        setm.setdefault(nm, {})[f'KID_{sc}'] = [k, sd]; setm[nm][f'FID_{sc}'] = metrics.fid_from_feats(fr, f)
    print(sc, {nm: round(v[f'KID_{sc}'][0] * 1e3, 1) for nm, v in setm.items()}, flush=True)
out['set_metrics_shared_ref'] = setm
for m in ('M1', 'M3'):
    S = [name(m, s) for s in avail[m]]
    agg = {}
    for k in DIMS:
        for q in ('mean', 'ks_D'):
            v = np.array([out['per_seed'][x][k][q] for x in S])
            agg[f'{k}|{q}'] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else None, min=float(v.min()), max=float(v.max()))
        agg[f'{k}|n_seeds_p<0.01'] = int(sum(out['per_seed'][x][k]['ks_p'] < 0.01 for x in S))
    for sc in (64, 128, 256):
        v = np.array([setm[x][f'KID_{sc}'][0] for x in S])
        agg[f'KID_{sc}'] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else None, min=float(v.min()), max=float(v.max()))
    out['across_seeds'][m] = dict(seeds=avail[m], **agg)
# ranking stability: does M1 beat M3 on tiles and lose at 256 px, in every seed pairing?
out['ranking'] = {f'{sc}px_M1<M3_all_pairs': bool(all(setm[name('M1', a)][f'KID_{sc}'][0] < setm[name('M3', b)][f'KID_{sc}'][0]
                                                       for a in avail['M1'] for b in avail['M3'])) for sc in (64, 128, 256)}
out['ranking'].update({f'{sc}px_M3<M1_all_pairs': bool(all(setm[name('M3', b)][f'KID_{sc}'][0] < setm[name('M1', a)][f'KID_{sc}'][0]
                                                            for a in avail['M1'] for b in avail['M3'])) for sc in (64, 128, 256)})
json.dump(out, open(R / 'seeds_summary.json', 'w'), indent=1)
for m in ('M1', 'M3'):
    print(m, 'seeds', avail[m])
    for k in DIMS:
        print('  ', k.ljust(26), ' '.join(f"{out['per_seed'][name(m, s)][k]['mean']:.3f}/D{out['per_seed'][name(m, s)][k]['ks_D']:.2f}" for s in avail[m]))
print(out['ranking'])
