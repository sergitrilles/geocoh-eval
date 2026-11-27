"""EXP-CTX-01 (see PREREGISTRATION.md). python -I experiments/EXP-CTX-01/run.py"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from geocoh.data import manifest, load_window, load_landcover, to_grid  # noqa: E402
from geocoh.metrics import WC_CLASSES, tile_means, variogram  # noqa: E402

T = 64
RES = HERE / 'results'; RES.mkdir(exist_ok=True)
CONTEXTS = ['c0', 'edge', 'LT', 'N4', 'N8', 'R2', 'R2+reg']


def tile_desc(g, gl):
    n = g.shape[0]
    f = g.astype(np.float32)
    Y = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
    gy, gx = np.gradient(Y, axis=(2, 3))
    D = np.concatenate([f.mean((2, 3)), np.log(f.std((2, 3)) + 1), np.sqrt(gx ** 2 + gy ** 2).mean((2, 3))[..., None]], -1)
    lc = np.stack([(gl == c).mean((2, 3)) for c in WC_CLASSES], -1)
    return np.concatenate([D, lc], -1)  # (n,n,18)


def strip_desc(img, i, j, w=4):
    y0, x0 = i * T, j * T
    parts = [img[y0 - w:y0, x0:x0 + T], img[y0 + T:y0 + T + w, x0:x0 + T], img[y0:y0 + T, x0 - w:x0], img[y0:y0 + T, x0 + T:x0 + T + w]]
    return np.concatenate([np.concatenate([p.reshape(-1, 3).mean(0), np.log(p.reshape(-1, 3).std(0) + 1)]) for p in parts])


def build(rows):
    X = {c: [] for c in CONTEXTS}; Yt = []; win = []; ranges = {}
    for r in rows:
        img = load_window(r); lc = load_landcover(r)
        g = to_grid(img, T); gl = to_grid(lc, T)
        d = tile_desc(g, gl); n = d.shape[0]
        G = tile_means(img, T)
        gam = variogram(G, list(range(1, 9)))
        try:
            p, _ = curve_fit(lambda h, c, a: c * (1 - np.exp(-h / a)), np.arange(1, 9), gam, p0=[max(gam), 2], bounds=([0, 0.05], [1e6, 200]), maxfev=5000)
            ranges[r['window_id']] = float(3 * p[1])  # practical range (tiles)
        except Exception:
            ranges[r['window_id']] = np.nan
        for i in range(2, n - 2):
            for j in range(2, n - 2):
                Yt.append(d[i, j]); win.append(r['window_id'])
                X['c0'].append(np.zeros(0))
                X['edge'].append(strip_desc(img, i, j).astype(np.float32))
                X['LT'].append(np.concatenate([d[i, j - 1], d[i - 1, j]]))
                n4 = [d[i - 1, j], d[i + 1, j], d[i, j - 1], d[i, j + 1]]
                X['N4'].append(np.concatenate(n4))
                n8 = n4 + [d[i - 1, j - 1], d[i - 1, j + 1], d[i + 1, j - 1], d[i + 1, j + 1]]
                X['N8'].append(np.concatenate(n8))
                ring = [d[a, b] for a in range(i - 2, i + 3) for b in range(j - 2, j + 3) if max(abs(a - i), abs(b - j)) == 2]
                X['R2'].append(np.concatenate(n8 + [np.mean(ring, 0), np.std(ring, 0)] + ring))
                mask = np.ones((n, n), bool); mask[i - 2:i + 3, j - 2:j + 3] = False
                X['R2+reg'].append(np.concatenate([X['R2'][-1], d[mask].mean(0)]))
    return {c: np.array(v, np.float64) for c, v in X.items()}, np.array(Yt, np.float64), np.array(win), ranges


def ridge_fit(X, Y, a):
    if X.shape[1] == 0:
        return None
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    W = np.linalg.solve(Z.T @ Z + a * np.eye(Z.shape[1]), Z.T @ (Y - Y.mean(0)))
    return mu, sd, W, Y.mean(0)


def ridge_pred(m, X, Ymean):
    if m is None:
        return np.broadcast_to(Ymean, (len(X), len(Ymean)))
    mu, sd, W, ym = m
    return ((X - mu) / sd) @ W + ym


def scores(Y, P, idx):
    """Pooled block R2 = 1 - SSE/SST summed over the dims of a block; returns [all, radiometric, landcover]."""
    res = Y - P; dev = Y - Y.mean(0)
    out = []
    for sl in (slice(0, 18), slice(0, 7), slice(7, 18)):
        out.append(1 - (res[:, sl] ** 2).sum() / max((dev[:, sl] ** 2).sum(), 1e-12))
    return np.array(out)


if __name__ == '__main__':
    rows = manifest()
    sets = {s: [r for r in rows if r['split'] == s] for s in ['train', 'calib', 'confirm', 'ood_sah', 'ood_kal']}
    data = {s: build(v) for s, v in sets.items()}
    Xtr, Ytr, _, _ = data['train']
    ys_mu, ys_sd = Ytr.mean(0), Ytr.std(0) + 1e-9
    ys_mu[7:] = 0.0; ys_sd[7:] = 1.0  # land-cover proportions kept unstandardised (rare classes)
    std = lambda Y: (Y - ys_mu) / ys_sd
    Ytr_s = std(Ytr)
    out = {'alpha': {}, 'eval': {}}
    models = {}
    for c in CONTEXTS:
        best = None
        for a in [1e-3, 1e-2, 0.1, 1, 10, 100, 1000]:
            m = ridge_fit(Xtr[c], Ytr_s, a)
            Xc, Yc, _, _ = data['calib']
            r2 = scores(std(Yc), ridge_pred(m, Xc[c], Ytr_s.mean(0)), None)[1]
            if best is None or r2 > best[0]:
                best = (r2, a, m)
        out['alpha'][c] = best[1]; models[c] = best[2]
    rng = np.random.default_rng(0)
    perwin = {}
    for s in ['confirm', 'ood_sah', 'ood_kal']:
        X, Y, win, ranges = data[s]
        Ys = std(Y); uw = np.unique(win)
        out['eval'][s] = {}
        resid0 = None
        for c in CONTEXTS:
            P = ridge_pred(models[c], X[c], Ytr_s.mean(0))
            res = Ys - P
            if c == 'c0':
                resid0 = res
            r2 = scores(Ys, P, None)
            boots = []
            for _ in range(2000):
                pick = rng.choice(uw, len(uw), replace=True)
                ii = np.concatenate([np.flatnonzero(win == w) for w in pick])
                boots.append(scores(Ys[ii], P[ii], None)[1])
            S0 = np.cov(resid0[:, :7], rowvar=False); Sc = np.cov(res[:, :7], rowvar=False)
            info = 0.5 * (np.linalg.slogdet(S0)[1] - np.linalg.slogdet(Sc)[1])
            out['eval'][s][c] = dict(R2_all=float(r2[0]), R2_radiometric=float(r2[1]),
                                     R2_radiometric_ci=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                                     R2_landcover=float(r2[2]), info_nats_radiometric=float(info))
            for w in uw:
                ii = win == w
                perwin.setdefault((s, w), {})[c] = float(scores(Ys[ii], P[ii], None)[1])
        for w in uw:
            perwin[(s, w)]['range_tiles'] = ranges[w]
    # C4: gain from widening context vs variogram range
    g = [(v['range_tiles'], v['R2'] - v['N4']) for v in perwin.values() if np.isfinite(v['range_tiles'])]
    g = np.array(g)
    rho = spearmanr(g[:, 0], g[:, 1]).correlation
    bs = []
    for _ in range(2000):
        ii = rng.choice(len(g), len(g), replace=True)
        bs.append(spearmanr(g[ii, 0], g[ii, 1]).correlation)
    out['C4'] = dict(n_windows=int(len(g)), spearman_rho=float(rho), ci=[float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
                     note='gain = R2_radiometric(R2) - R2_radiometric(N4), per window; range = 3*a of exponential fit to tile-mean variogram (tiles)')
    out['per_window'] = {f'{k[0]}|{k[1]}': v for k, v in perwin.items()}
    json.dump(out, open(RES / 'ctx_results.json', 'w'), indent=1)
    for s in out['eval']:
        print(s, {c: (round(v['R2_all'], 3), round(v['R2_radiometric'], 3), round(v['R2_landcover'], 3), round(v['info_nats_radiometric'], 2)) for c, v in out['eval'][s].items()})
    print('alpha', out['alpha']); print('C4', out['C4'])
