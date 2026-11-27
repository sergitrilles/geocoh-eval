"""
EXP-MATH-02 (post hoc): (1) positive control with KNOWN organisation; (2) scale law estimated on real data.
(1) Synthetic landscapes: 16x16 tiles; each tile is a real calib tile drawn i.i.d. (texture), shifted in luminance
    by Z_k, where Z is a stationary Gaussian field on the tile grid with exponential covariance
    sigma^2 exp(-d/rho), sigma = 20 DN, rho in {0 (i.i.d.), 0.5, 1, 2, 4} tiles. The organisation is known:
    TC per tile delta(16) of Z is computed analytically. 20 windows per rho. Metrics must rank rho correctly.
(2) Real data: per region, tile-mean luminance de-meaned per window; empirical isotropic covariogram (lags
    1..8 tiles) -> fitted exponential range rho_hat; Gaussian TC_b/b^2 from pooled empirical b x b block
    covariances (b = 2,3,4) and delta(b)/delta_inf under the fitted model.
Output: results/math02.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'experiments' / 'EXP-MATH-01'))
from verify import cov_block, delta_inf  # noqa: E402
from geocoh import metrics  # noqa: E402
from geocoh.data import manifest, load_window, to_grid, from_grid  # noqa: E402

RES = HERE / 'results'; RES.mkdir(exist_ok=True)
rng = np.random.default_rng(0)


def grf(n, rho, rng):
    if rho == 0:
        return rng.standard_normal((n, n))
    C = cov_block(n, rho)
    L = np.linalg.cholesky(C + 1e-9 * np.eye(n * n))
    return (L @ rng.standard_normal(n * n)).reshape(n, n)


def tc_per_tile(n, rho):
    if rho == 0:
        return 0.0
    return float(-0.5 * np.linalg.slogdet(cov_block(n, rho))[1] / (n * n))


if __name__ == '__main__':
    rows = manifest(); out = {}
    cal = [load_window(r) for r in rows if r['split'] == 'calib']
    pool = np.concatenate([to_grid(w, 64).reshape(-1, 64, 64, 3) for w in cal])
    # (1) positive control
    pc = {}; feats_needed = {}
    for rho in (0, 0.5, 1, 2, 4):
        mo, se, va = [], [], []
        imgs = []
        for k in range(20):
            Z = 20.0 * grf(16, rho, rng)
            idx = rng.choice(len(pool), 256, replace=False)
            T = pool[idx].astype(np.float32) + Z.reshape(256, 1, 1, 1)
            img = from_grid(np.clip(T, 0, 255).astype(np.uint8).reshape(16, 16, 64, 64, 3))
            mo.append(metrics.organisation_metrics(img, 64)['moran_tile']); se.append(metrics.seam_metrics(img, 64)['ratio_L1'])
            imgs.append(metrics.crops(img, 512))
        pc[rho] = dict(true_TC_per_tile=tc_per_tile(16, rho), moran_tile=float(np.mean(mo)), moran_sd=float(np.std(mo)),
                       seam_L1_ratio=float(np.mean(se)))
        feats_needed[rho] = np.concatenate(imgs)
        print('PC', rho, pc[rho], flush=True)
    try:
        ref = metrics.inception_features(np.concatenate([metrics.crops(w, 512) for w in cal]))
        for rho, X in feats_needed.items():
            f = metrics.inception_features(X)
            pc[rho]['KID512'] = metrics.kid_from_feats(ref, f, sub=min(len(f), len(ref)) // 2)[0]
    except Exception as e:  # CPU-only fallback documented
        pc['KID_error'] = str(e)
    rhos = [0, 0.5, 1, 2, 4]
    out['positive_control'] = dict(per_rho={str(k): v for k, v in pc.items() if k != 'KID_error'},
                                   spearman_truth_vs_moran=float(spearmanr(rhos, [pc[r]['moran_tile'] for r in rhos]).correlation),
                                   spearman_truth_vs_seam=float(spearmanr(rhos, [pc[r]['seam_L1_ratio'] for r in rhos]).correlation),
                                   spearman_truth_vs_KID512=(float(spearmanr(rhos, [pc[r]['KID512'] for r in rhos]).correlation) if 'KID512' in pc[0] else None))
    # (2) real-data scale law
    out['real_scale_law'] = {}
    for reg in ('EA', 'SAH', 'KAL'):
        G = [metrics.tile_means(load_window(r), 64) for r in rows if r['region'] == reg]
        G = [g - g.mean() for g in G]
        lags = np.arange(1, 9); cov = []
        var0 = np.mean([np.mean(g * g) for g in G])
        for h in lags:
            c = np.mean([np.mean(np.concatenate([(g[:, h:] * g[:, :-h]).ravel(), (g[h:] * g[:-h]).ravel()])) for g in G])
            cov.append(c / var0)
        cov = np.array(cov)
        p, _ = curve_fit(lambda h, a: np.exp(-h / a), lags, cov, p0=[2], bounds=([0.05], [100]))
        rho_hat = float(p[0])
        emp = {}
        for b in (2, 3, 4):
            S = []
            for g in G:
                for i in range(0, 16 - b + 1, b):
                    for j in range(0, 16 - b + 1, b):
                        S.append(g[i:i + b, j:j + b].ravel())
            S = np.array(S); C = np.corrcoef(S, rowvar=False)
            emp[b] = float(-0.5 * np.linalg.slogdet(C)[1] / (b * b))
        dinf = delta_inf(rho_hat)
        model = {b: float(-0.5 * np.linalg.slogdet(cov_block(b, rho_hat))[1] / (b * b) / dinf) for b in (2, 4, 8, 16)}
        b90 = next(b for b in range(1, 40) if -0.5 * np.linalg.slogdet(cov_block(b, rho_hat))[1] / (b * b) / dinf >= 0.9)
        out['real_scale_law'][reg] = dict(n_windows=len(G), corr_by_lag=cov.round(3).tolist(), rho_hat_tiles=rho_hat,
                                          rho_hat_m=rho_hat * 640, empirical_delta_b_nats=emp, model_delta_inf=dinf,
                                          model_frac_visible=model, model_b90_tiles=b90)
        print('REAL', reg, out['real_scale_law'][reg], flush=True)
    json.dump(out, open(RES / 'math02.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in out['positive_control'].items() if k != 'per_rho'}, indent=1))
