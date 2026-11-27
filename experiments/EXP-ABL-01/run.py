"""
EXP-ABL-01: non-generative factorial ablations (CPU). Pre-specified design, no tuning on confirm.
 A1  tile size t in {32,64,128} x overlap o in {0,4,8,16} for image-quilting mosaics from the TRAIN pool
     (o=0 => random placement; seams straight). 10 maps of 512 px per cell, evaluated on:
     seam L1 ratio (seams at stride t-o vs natural mid-lines), Moran's I of 32-px block means (fixed analysis
     scale, comparable across t), 32-px block variogram lag 1.
 A2  tile size x reorganisation on REAL confirm windows: for t in {32,64,128}: A vs full permutation B;
     effect on Moran's I at the fixed 32-px analysis scale and on seam ratio -> interaction t x permutation.
 A3  quality-filter threshold in {0 (no filter), 0.05%, 0.5%, 5%, 50%}: share of train tiles kept and
     WorldCover composition / mean RGB of kept tiles (does the filter bias the landscape distribution?).
Outputs: results/ablation.json
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from geocoh import baselines, metrics, arrange  # noqa: E402
from geocoh.data import manifest, load_window, load_landcover, to_grid, from_grid  # noqa: E402

RES = HERE / 'results'; RES.mkdir(exist_ok=True)


def org(img):
    G = metrics.tile_means(img, 32)
    return metrics.moran_rook(G), metrics.variogram(G, [1])[0]


def pool_t(windows, t, n_max=6000, rng=None):
    tiles = []
    for im in windows:
        g = to_grid(im, t); n = g.shape[0]
        for i in range(n):
            for j in range(n):
                tl = g[i, j]
                f = tl.reshape(-1, 3)
                if np.mean(np.all(f == 0, 1)) <= 5e-4 and np.mean(np.all(f == 255, 1)) <= 5e-4:
                    tiles.append(tl)
    tiles = np.stack(tiles)
    return tiles[rng.choice(len(tiles), min(n_max, len(tiles)), replace=False)]


def quilt_t(pool, t, o, size, rng, K=600):
    step = t - o
    n = int(np.ceil((size - o) / step))
    if o == 0:
        idx = rng.choice(len(pool), n * n, replace=False)
        img = pool[idx].reshape(n, n, t, t, 3).swapaxes(1, 2).reshape(n * t, n * t, 3)
    else:
        import geocoh.baselines as B
        img = _quilt(pool, n, t, o, rng, K)
    return img[:size, :size]


def _quilt(pool, n, B, ov, rng, K):
    step = B - ov; S = n * step + ov
    out = np.zeros((S, S, 3), np.float32); P = pool.astype(np.float32)
    for i in range(n):
        for j in range(n):
            y, x = i * step, j * step
            cand = rng.choice(len(P), min(K, len(P)), replace=False)
            if i == 0 and j == 0:
                out[y:y + B, x:x + B] = P[cand[0]]; continue
            cost = np.zeros(len(cand))
            if j > 0:
                cost += ((P[cand][:, :, :ov] - out[y:y + B, x:x + ov][None]) ** 2).mean((1, 2, 3))
            if i > 0:
                cost += ((P[cand][:, :ov] - out[y:y + ov, x:x + B][None]) ** 2).mean((1, 2, 3))
            ok = np.flatnonzero(cost <= cost.min() * 1.1)
            patch = P[cand[rng.choice(ok)]]
            mask = np.ones((B, B), bool)
            if j > 0:
                mask[:, :ov] &= baselines._min_cut_vertical(((patch[:, :ov] - out[y:y + B, x:x + ov]) ** 2).sum(-1))
            if i > 0:
                mask[:ov, :] &= baselines._min_cut_vertical(((patch[:ov] - out[y:y + ov, x:x + B]) ** 2).sum(-1).T).T
            out[y:y + B, x:x + B] = np.where(mask[..., None], patch, out[y:y + B, x:x + B])
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def ci(v, rng):
    v = np.asarray(v, float); bs = [rng.choice(v, len(v)).mean() for _ in range(3000)]
    return [float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


if __name__ == '__main__':
    rng = np.random.default_rng(0); out = {}
    rows = manifest()
    tw = [load_window(r) for r in rows if r['split'] == 'train']
    conf = [r for r in rows if r['split'] == 'confirm']
    # A1
    out['A1'] = {}
    for t in (32, 64, 128):
        P = pool_t(tw, t, rng=np.random.default_rng(t))
        for o in (0, 4, 8, 16):
            if o >= t // 2:
                continue
            s_r, m_r, v_r = [], [], []
            for k in range(10):
                img = quilt_t(P, t, o, 512, np.random.default_rng(1000 * t + 10 * o + k))
                s_r.append(metrics.seam_metrics(img, t - o)['ratio_L1'])
                m, v = org(img); m_r.append(m); v_r.append(v)
            out['A1'][f't{t}_o{o}'] = dict(seam_L1_ratio=ci(s_r, rng), moran32=ci(m_r, rng), vario32_lag1=ci(v_r, rng))
            print('A1', t, o, out['A1'][f't{t}_o{o}'], flush=True)
    real = [org(load_window(r)[:512, :512])[0] for r in conf]
    out['A1']['REAL_confirm_512'] = dict(moran32=ci(real, rng))
    # A2
    out['A2'] = {}
    for t in (32, 64, 128):
        dm, ds = [], []
        for wi, r in enumerate(conf):
            img = load_window(r); g = to_grid(img, t); n = g.shape[0]
            B = from_grid(arrange.apply_index(g, arrange.perm_index(n, n, np.random.default_rng(wi))))
            dm.append(org(B)[0] - org(img)[0])
            ds.append(metrics.seam_metrics(B, t)['ratio_L1'] - metrics.seam_metrics(img, t)['ratio_L1'])
        out['A2'][f't{t}'] = dict(delta_moran32_B_minus_A=ci(dm, rng), delta_seam_ratio_B_minus_A=ci(ds, rng))
        print('A2', t, out['A2'][f't{t}'], flush=True)
    # A3
    out['A3'] = {}
    trows = [r for r in rows if r['split'] == 'train']
    allt = []
    for r in trows:
        g = to_grid(load_window(r), 64).reshape(-1, 64, 64, 3); gl = to_grid(load_landcover(r), 64).reshape(-1, 64, 64)
        for tl, lc in zip(g, gl):
            f = tl.reshape(-1, 3)
            allt.append((max(np.mean(np.all(f == 0, 1)), np.mean(np.all(f == 255, 1))), f.mean(0), np.bincount(lc.ravel(), minlength=101)[[10, 20, 30, 40, 50, 60, 80, 90]] / lc.size))
    bad = np.array([a[0] for a in allt]); rgb = np.array([a[1] for a in allt]); lcs = np.array([a[2] for a in allt])
    for thr in (None, 5e-4, 5e-3, 5e-2, 0.5):
        keep = np.ones(len(bad), bool) if thr is None else bad <= thr
        out['A3'][str(thr)] = dict(kept_frac=float(keep.mean()), mean_RGB=rgb[keep].mean(0).round(2).tolist(),
                                   wc_props_10_20_30_40_50_60_80_90=lcs[keep].mean(0).round(4).tolist(),
                                   rejected_mean_RGB=(rgb[~keep].mean(0).round(2).tolist() if (~keep).any() else None))
    json.dump(out, open(RES / 'ablation.json', 'w'), indent=1)
    print(json.dumps(out['A3'], indent=1))
