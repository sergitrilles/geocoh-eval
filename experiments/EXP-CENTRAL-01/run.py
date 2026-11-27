"""
EXP-CENTRAL-01 (see PREREGISTRATION.md). Usage: python -I experiments/EXP-CENTRAL-01/run.py
Outputs (results/): per_window.csv, set_metrics.json, blend_stats.csv, examples.npz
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
from geocoh import arrange, metrics  # noqa: E402
from geocoh.data import manifest, load_window, load_landcover, to_grid, from_grid  # noqa: E402

T = 64
CAP = 1000
RES = HERE / 'results'; RES.mkdir(exist_ok=True)


def conditions(img, lc, rng):
    g = to_grid(img, T); gl = to_grid(lc, T) if lc is not None else None
    n = g.shape[0]
    out = {'A': (img, lc)}
    flip = g[:, :, :, ::-1].copy()
    out['A-flip'] = (from_grid(flip), from_grid(gl[:, :, :, ::-1].copy()) if gl is not None else None)
    for name, b in (('C2', 2), ('D4', 4), ('D8', 8), ('B', 16)):
        idx = arrange.perm_index(n, b, rng)
        out[name] = (from_grid(arrange.apply_index(g, idx)), from_grid(arrange.apply_index(gl, idx)) if gl is not None else None)
    tiles = g.reshape(n * n, T, T, 3)
    idx = arrange.edge_greedy_index(tiles, n, rng)
    out['E'] = (from_grid(arrange.apply_index(g, idx)), from_grid(arrange.apply_index(gl, idx)) if gl is not None else None)
    Fimg, bstat = arrange.seam_smooth(out['E'][0], T)
    out['F'] = (Fimg, out['E'][1])
    # fraction of E placements that recover a true neighbour (jigsaw recovery)
    place = idx.reshape(n, n)
    rec = 0; tot = 0
    for i in range(n):
        for j in range(n - 1):
            a, b = place[i, j], place[i, j + 1]; tot += 1
            rec += int(b == a + 1 and (a % n) != n - 1)
    bstat['E_true_right_neighbour_recovered'] = rec / tot
    return out, bstat


def main():
    rows = manifest()
    conf = [r for r in rows if r['split'] == 'confirm']
    cal = [r for r in rows if r['split'] == 'calib']
    rng_global = np.random.default_rng(0)
    per_window, blend = [], []
    pools = {}  # (cond, scale) -> list of crops
    t0 = time.time()
    for wi, r in enumerate(conf):
        img = load_window(r); lc = load_landcover(r)
        conds, bstat = conditions(img, lc, np.random.default_rng(wi))
        blend.append(dict(window_id=r['window_id'], **bstat))
        for c, (im, l) in conds.items():
            rec = dict(window_id=r['window_id'], cond=c)
            rec.update(metrics.seam_metrics(im, T))
            o = metrics.organisation_metrics(im, T)
            rec['moran_tile'] = o['moran_tile']
            for h, v in zip(o['vario_tile_lags'], o['vario_tile']):
                rec[f'vario_tile_{h}'] = v
            for h, v in zip(o['vario_px_lags'], o['vario_px']):
                rec[f'vario_px_{h}'] = v
            rec.update(metrics.semantic_metrics(l, T))
            per_window.append(rec)
            for s, off in ((128, 0), (256, 0), (512, 0), (64, 32)):
                pools.setdefault((c, s, off), []).append(metrics.crops(im, s, off))
            if c in ('A', 'A-flip', 'F'):
                pools.setdefault((c, 64, 0), []).append(metrics.crops(im, 64, 0))
        print(f'window {wi + 1}/{len(conf)} {time.time() - t0:.0f}s', flush=True)
    keys = list(per_window[0].keys())
    for p in per_window:
        keys += [k for k in p if k not in keys]
    with open(RES / 'per_window.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(per_window)
    with open(RES / 'blend_stats.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(blend[0].keys())); w.writeheader(); w.writerows(blend)
    # reference pools from calib
    ref = {}
    for r in cal:
        img = load_window(r)
        for s, off in ((64, 0), (128, 0), (256, 0), (512, 0), (64, 32)):
            ref.setdefault((s, off), []).append(metrics.crops(img, s, off))
    rs = np.random.default_rng(1)

    def cap(a, k):
        a = np.concatenate(a)
        return a[rs.choice(len(a), min(k, len(a)), replace=False)] if len(a) > k else a
    feats_ref = {k: metrics.inception_features(cap(v, 3000 if k == (64, 0) else CAP)) for k, v in ref.items()}
    print('ref feats done', time.time() - t0, flush=True)
    setm = {}
    tile_feats_A = None
    for (c, s, off), lst in sorted(pools.items()):
        X = cap(lst, 10 ** 9 if (s, off) == (64, 0) else CAP)
        f = metrics.inception_features(X)
        if (c, s, off) == ('A', 64, 0):
            tile_feats_A = f
        fr = feats_ref[(s, off)]
        kid, kid_sd = metrics.kid_from_feats(fr, f, sub=min(1000, len(f), len(fr)))
        setm[f'{c}|{s}|{off}'] = dict(N=int(len(f)), N_ref=int(len(fr)), FID=metrics.fid_from_feats(fr, f), KID=kid, KID_sd=kid_sd)
        print(c, s, off, setm[f'{c}|{s}|{off}'], f'{time.time() - t0:.0f}s', flush=True)
    # H1: permutations leave the multiset of aligned tiles unchanged -> identical statistics.
    # Verified by multiset hashing of the tile arrays (the features of identical tiles are identical).
    setm['H1_note'] = ('aligned 64-px tile multisets of C2,D4,D8,B,E equal that of A (verified by sorted tile hashes '
                       'in verify_h1.py); FID/KID for these conditions are therefore those of A|64|0')
    json.dump(setm, open(RES / 'set_metrics.json', 'w'), indent=1)
    print('done', time.time() - t0)


if __name__ == '__main__':
    main()
