"""
EXP-BENCH-01: competitive benchmark of map-construction methods with one metric
suite, one data access (train split), one evaluation set (confirm split, 8x8-tile = 512-px maps) and an
independent real reference (calib split). Usage: python -I experiments/EXP-BENCH-01/bench.py
Generative maps are produced by experiments/EXP-GEN-01/gen.py and loaded if present.
Outputs (results/): per_map.csv, summary.json, landcover_proxy_accuracy.json, propagation.json, copying.json
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from geocoh import metrics, baselines, arrange, landcover_proxy as lcp  # noqa: E402
from geocoh.data import manifest, load_window, load_landcover, original_filter  # noqa: E402

RES = HERE / 'results'; RES.mkdir(exist_ok=True)
GEN = ROOT / 'experiments' / 'EXP-GEN-01' / 'runs'
G = 8          # tiles per map side
NMAP = 40
CAP = 1000


def real_maps(split):
    out = []
    for r in [r for r in manifest() if r['split'] == split]:
        im = load_window(r); lc = load_landcover(r)
        for a in (0, 512):
            for b in (0, 512):
                out.append((im[a:a + 512, b:b + 512], lc[a:a + 512, b:b + 512]))
    return out


def per_map(img, stride, lc_true, clf):
    rec = {}
    rec.update(metrics.seam_metrics(img, stride))
    o = metrics.organisation_metrics(img[:(img.shape[0] // 64) * 64, :(img.shape[1] // 64) * 64], 64)
    rec['moran_tile'] = o['moran_tile']
    for h, v in zip(o['vario_tile_lags'], o['vario_tile']):
        rec[f'vario_tile_{h}'] = v
    for h, v in zip(o['vario_px_lags'], o['vario_px']):
        rec[f'vario_px_{h}'] = v
    lcp_map = lcp.predict(clf, img)
    rec.update({f'proxy_{k}': v for k, v in metrics.semantic_metrics(lcp_map, stride).items()})
    if lc_true is not None:
        rec.update({f'wc_{k}': v for k, v in metrics.semantic_metrics(lc_true, stride).items()})
    return rec


def boot_ci(v, rng, B=5000):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) == 0:
        return [np.nan, np.nan, np.nan]
    bs = [rng.choice(v, len(v)).mean() for _ in range(B)]
    return [float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main():
    t0 = time.time(); rng = np.random.default_rng(0)
    rows = manifest()
    train = [r for r in rows if r['split'] == 'train']
    tw = [load_window(r) for r in train]; tl = [load_landcover(r) for r in train]
    pool = baselines.tile_pool(tw, original_filter)
    # land-cover proxy
    clf = lcp.train_proxy(tw, tl)
    acc = {}
    for sp in ['confirm', 'ood_sah', 'ood_kal']:
        a, n = 0, 0
        for r in [r for r in rows if r['split'] == sp]:
            p = lcp.predict(clf, load_window(r)); t = load_landcover(r); m = t > 0
            a += (p[m] == t[m]).sum(); n += m.sum()
        acc[sp] = float(a / n)
    json.dump(acc, open(RES / 'landcover_proxy_accuracy.json', 'w'), indent=1)
    print('proxy acc', acc, f'{time.time() - t0:.0f}s', flush=True)
    # methods
    methods = {}
    methods['REAL_confirm'] = ([m for m in real_maps('confirm')], 64)
    methods['REAL_calib'] = ([m for m in real_maps('calib')], 64)
    methods['B0_random'] = ([(baselines.b0_random(pool, G, np.random.default_rng(k)), None) for k in range(NMAP)], 64)
    methods['B1_nn_edge'] = ([(baselines.retrieval(pool, G, np.random.default_rng(k), K=500), None) for k in range(NMAP)], 64)
    methods['B2_opt_edge_radiom'] = ([(baselines.retrieval(pool, G, np.random.default_rng(k), K=4000, radiom_weight=1.0), None) for k in range(NMAP)], 64)
    print('B0-B2 done', f'{time.time() - t0:.0f}s', flush=True)
    methods['B3_quilting'] = ([(baselines.quilting(pool, G, np.random.default_rng(k)), None) for k in range(NMAP)], 56)
    pp = baselines.PPCA().fit(pool[np.random.default_rng(0).choice(len(pool), 6000, replace=False)])
    methods['B7_ppca'] = ([(baselines.assemble(pp.sample(G * G, np.random.default_rng(k)), G), None) for k in range(NMAP)], 64)
    print('B3,B7 done', f'{time.time() - t0:.0f}s', flush=True)
    # generative arms: v-prediction, cos^2 schedule, x0-clipped sampler (see EXP-GEN-01/INCIDENTS.md); training seeds ts1/ts2
    SUF = '_cos2_v'
    gens = {'B5_M1_independent': (f'maps_M1_g8_s0{SUF}.npy', 64), 'B4_M1_original_overlap': (f'maps_overlap_original_g8_s0{SUF}.npy', 56),
            'M2_M1_aligned_overlap': (f'maps_overlap_aligned_g8_s0{SUF}.npy', 56), 'M3_context': (f'maps_M3_g8_s0{SUF}.npy', 64),
            'B5_M1_independent_ts1': (f'maps_M1_g8_s0_ts1{SUF}.npy', 64), 'M3_context_ts1': (f'maps_M3_g8_s0_ts1{SUF}.npy', 64),
            'B5_M1_independent_ts2': (f'maps_M1_g8_s0_ts2{SUF}.npy', 64), 'M3_context_ts2': (f'maps_M3_g8_s0_ts2{SUF}.npy', 64),
            'M1_original_config_eps_cos': ('maps_M1_g8_s0.npy', 64),
            'M8_context_plus_aligned_overlap': (f'maps_overlap_aligned_M3_g8_s0{SUF}.npy', 56)}
    for name, (fn, st) in gens.items():
        if (GEN / fn).exists():
            mp = np.load(GEN / fn)[:NMAP]
            methods[name] = ([(m, None) for m in mp], st)
            if name == 'B5_M1_independent':
                methods['B6_M1_blend'] = ([(arrange.seam_smooth(m, 64)[0], None) for m in mp], 64)
    # per-map metrics
    per = []
    for name, (maps, st) in methods.items():
        for k, (im, lc) in enumerate(maps):
            rec = dict(method=name, map=k, stride=st); rec.update(per_map(im, st, lc, clf)); per.append(rec)
        print('metrics', name, f'{time.time() - t0:.0f}s', flush=True)
    keys = []
    for p in per:
        keys += [k for k in p if k not in keys]
    with open(RES / 'per_map.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(per)
    # set metrics vs REAL_calib
    def crops_of(maps, s):
        return np.concatenate([metrics.crops(im, s) for im, _ in maps])
    ref = {}
    for s in (64, 128, 256):
        X = crops_of(methods['REAL_calib'][0], s)
        X = X[rng.choice(len(X), min(CAP, len(X)), replace=False)]
        ref[s] = metrics.inception_features(X)
    summ = {}
    for name, (maps, st) in methods.items():
        if name == 'REAL_calib':
            continue
        summ[name] = {}
        for s in (64, 128, 256):
            X = crops_of(maps, s); X = X[rng.choice(len(X), min(CAP, len(X)), replace=False)]
            f = metrics.inception_features(X)
            kid, sd = metrics.kid_from_feats(ref[s], f, sub=min(len(f), len(ref[s]), 1000) // 2)
            summ[name][f'KID_{s}'] = [kid, sd]; summ[name][f'FID_{s}'] = metrics.fid_from_feats(ref[s], f); summ[name][f'N_{s}'] = int(len(f))
        print('set', name, summ[name], f'{time.time() - t0:.0f}s', flush=True)
    # per-map summaries with CIs
    cols = ['ratio_L1', 'ratio_grad_disc', 'ratio_border_ssim', 'ratio_radiom_disc', 'ratio_texture_disc', 'ratio_xcorr',
            'moran_tile', 'vario_tile_1', 'vario_tile_4', 'vario_px_1', 'vario_px_32', 'vario_px_256',
            'proxy_ratio_sem_mismatch', 'proxy_like_adj_tile', 'proxy_n_patches', 'proxy_edge_density', 'proxy_comp_80', 'proxy_comp_50']
    for name in methods:
        pm = [p for p in per if p['method'] == name]
        summ.setdefault(name, {})['per_map'] = {c: boot_ci([p.get(c, np.nan) for p in pm], rng) for c in cols}
    json.dump(summ, open(RES / 'summary.json', 'w'), indent=1)
    # copying / memorisation test (Meehan-style NN distances, 16x16 downsampled pixels)
    from PIL import Image
    small = lambda T: np.stack([np.asarray(Image.fromarray(t).resize((16, 16), Image.BILINEAR)) for t in T]).reshape(len(T), -1).astype(np.float32)
    P = small(pool)
    def nn_d(T):
        Q = small(T); d = (Q ** 2).sum(1)[:, None] + (P ** 2).sum(1)[None] - 2 * Q @ P.T
        return np.sqrt(np.maximum(d.min(1), 0))
    cop = {}
    for name in ['REAL_confirm', 'B5_M1_independent', 'M3_context', 'B7_ppca']:
        if name in methods:
            T = np.concatenate([metrics.crops(im, 64) for im, _ in methods[name][0]])[:1500]
            d = nn_d(T); cop[name] = dict(median_nn_dist=float(np.median(d)), p05=float(np.percentile(d, 5)), frac_below_real_p01=None, _d=d)
    if 'REAL_confirm' in cop:
        thr = np.percentile(cop['REAL_confirm']['_d'], 1)
        for k in cop:
            cop[k]['frac_below_real_p01'] = float(np.mean(cop[k]['_d'] < thr)); del cop[k]['_d']
    json.dump(cop, open(RES / 'copying.json', 'w'), indent=1)
    print('done', f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
