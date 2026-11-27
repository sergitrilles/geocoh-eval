"""
EXP-GENABL-01: generative ablations and error propagation. Runs where the maps are
(GPU workspace). Inputs: experiments/EXP-GEN-01/runs/maps_*.npy, train_log.json. Reference: calib tiles.
 G1 training duration: M1 checkpoints 25k/50k/100k/150k -> tile KID/FID vs calib (equal N = 1024 tiles).
 G2 sampling steps: M1 and M3 at 100/250/1000 ancestral steps -> tile KID; M3 seam/organisation.
 G3 error propagation in raster-order generation (16x16-tile maps, M3 vs M1-independent vs REAL confirm):
    per raster index k: (a) radiometric drift |Ybar_k - Ybar_map|, (b) seam L1 to left/top neighbour,
    (c) diversity = across-map SD of tile mean Y at position k, (d) repetition = share of tiles whose nearest
    other tile in the same map (16x16-px L2) is closer than the 5th percentile of the same statistic in real maps.
Output: results/genabl.json
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from geocoh import metrics  # noqa: E402
from geocoh.data import manifest, load_window  # noqa: E402

RUNS = ROOT / 'experiments' / 'EXP-GEN-01' / 'runs'
RES = HERE / 'results'; RES.mkdir(exist_ok=True)
FD = ROOT / 'data' / 'features'


def tiles_of(maps, n=None):
    T = np.concatenate([metrics.crops(m, 64) for m in maps])
    return T[:n] if n else T


def setm(T, ref):
    f = metrics.inception_features(T)
    k, sd = metrics.kid_from_feats(ref, f, sub=min(500, len(f)))
    return dict(N=int(len(f)), KID=k, KID_sd=sd, FID=metrics.fid_from_feats(ref, f))


def small(T):
    from PIL import Image
    return np.stack([np.asarray(Image.fromarray(t).resize((16, 16), Image.BILINEAR)) for t in T]).reshape(len(T), -1).astype(np.float32)


def propagation(maps, n):
    """maps: (M, n*64, n*64, 3)."""
    M = len(maps)
    Y = np.stack([metrics.tile_means(m, 64).ravel() for m in maps])  # (M, n*n)
    drift = np.abs(Y - Y.mean(1, keepdims=True)).mean(0)
    div = Y.std(0)
    seam = np.full((M, n * n), np.nan)
    for a, m in enumerate(maps):
        f = m.astype(np.float32)
        for i in range(n):
            for j in range(n):
                v = []
                if j > 0:
                    v.append(np.abs(f[i * 64:(i + 1) * 64, j * 64] - f[i * 64:(i + 1) * 64, j * 64 - 1]).mean())
                if i > 0:
                    v.append(np.abs(f[i * 64, j * 64:(j + 1) * 64] - f[i * 64 - 1, j * 64:(j + 1) * 64]).mean())
                if v:
                    seam[a, i * n + j] = np.mean(v)
    nn = []
    for m in maps:
        S = small(metrics.crops(m, 64)); d = ((S[:, None] - S[None]) ** 2).mean(-1); np.fill_diagonal(d, np.inf)
        nn.append(np.sqrt(d.min(1)))
    nn = np.stack(nn)
    k = np.arange(n * n)
    fit = lambda y: float(np.polyfit(k[np.isfinite(y)], y[np.isfinite(y)], 1)[0]) if np.isfinite(y).sum() > 2 else None
    return dict(drift_by_k=drift.round(3).tolist(), diversity_by_k=div.round(3).tolist(), seam_by_k=np.nanmean(seam, 0).round(3).tolist(),
                slope_drift_per_tile=fit(drift), slope_diversity_per_tile=fit(div), slope_seam_per_tile=fit(np.nanmean(seam, 0)),
                first_quarter_vs_last_quarter=dict(seam=[float(np.nanmean(seam[:, :n * n // 4])), float(np.nanmean(seam[:, -n * n // 4:]))],
                                                   diversity=[float(div[:n * n // 4].mean()), float(div[-n * n // 4:].mean())]),
                _nn=nn)


if __name__ == '__main__':
    out = {}
    ref = np.load(FD / 'calib_t64.npy').astype(np.float64)
    rng = np.random.default_rng(0); ref = ref[rng.choice(len(ref), 3000, replace=False)]
    # G1
    out['G1_training_duration'] = {}
    SUF = '_cos2_v'
    for c in (25000, 50000, 75000):
        p = RUNS / f'maps_M1_g8_s0_c{c}{SUF}.npy'
        if p.exists():
            out['G1_training_duration'][c] = setm(tiles_of(np.load(p), 1024), ref)
    if (RUNS / f'maps_M1_g8_s0{SUF}.npy').exists():
        out['G1_training_duration'][100000] = setm(tiles_of(np.load(RUNS / f'maps_M1_g8_s0{SUF}.npy')[:16], 1024), ref)
    for kind in ('M1_cos2_v', 'M3_cos2_v', 'M1', 'M3'):
        lg = RUNS / kind / 'train_log.json'
        if lg.exists():
            L = json.load(open(lg))
            out[f'loss_curve_{kind}'] = [(l['step'], round(l['loss'], 5)) for l in L['log'][::5]]
            out[f'train_meta_{kind}'] = {k: L[k] for k in ('steps', 'wall_sec', 'bs', 'lr', 'params')}
    print('G1', out['G1_training_duration'], flush=True)
    # G2
    out['G2_sampling_steps'] = {}
    for kind in ('M1', 'M3'):
        for k in (100, 250, 1000):
            p = RUNS / (f'maps_{kind}_g8_s0_k{k}{SUF}.npy' if k != 1000 else f'maps_{kind}_g8_s0{SUF}.npy')
            if p.exists():
                mp = np.load(p)[:16]
                r = setm(tiles_of(mp, 1024), ref)
                if kind == 'M3':
                    sm = [metrics.seam_metrics(m, 64)['ratio_L1'] for m in mp]
                    mo = [metrics.organisation_metrics(m, 64)['moran_tile'] for m in mp]
                    r.update(seam_L1_ratio=float(np.mean(sm)), moran_tile=float(np.mean(mo)))
                out['G2_sampling_steps'][f'{kind}_k{k}'] = r
    print('G2', out['G2_sampling_steps'], flush=True)
    # G3
    out['G3_propagation'] = {}
    real = [load_window(r) for r in manifest() if r['split'] == 'confirm'][:8]
    sets = {'REAL_confirm': np.stack(real)}
    for kind in ('M3', 'M1'):
        p = RUNS / f'maps_{kind}_g16_s0{SUF}.npy'
        if p.exists():
            sets[kind] = np.load(p)
    props = {k: propagation(v, 16) for k, v in sets.items()}
    thr = np.percentile(props['REAL_confirm']['_nn'], 5)
    for k, v in props.items():
        v['repetition_share_below_real_p05'] = float(np.mean(v['_nn'] < thr)); del v['_nn']
        out['G3_propagation'][k] = v
        print('G3', k, {kk: vv for kk, vv in v.items() if not kk.endswith('_by_k')}, flush=True)
    json.dump(out, open(RES / 'genabl.json', 'w'), indent=1, default=float)
