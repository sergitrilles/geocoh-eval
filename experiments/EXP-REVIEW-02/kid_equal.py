"""EXP-REVIEW-02 (second external review): KID of M2, M3 and M8 with the same number of crops per mosaic.

In the shared-reference sub-benchmark (EXP-BENCH-01/bench_extra.py) M3 (512-px mosaics) contributed 640 and 160
aligned crops at 128 and 256 px, whereas M2 and M8 (456-px mosaics) contributed 360 and 40. Here every method
contributes the same number of crops per mosaic (9 at 128 px, 1 at 256 px; the maximum available in a 456-px mosaic),
against the same real reference sample, and the uncertainty is estimated by resampling mosaics (B = 200 replicates;
in each, 40 mosaics are drawn with replacement and, where a mosaic has more crops than needed, the crops are drawn at
random). M1 is included for context.
Step 1 replays bench_extra.py (same seed and call sequence) to check that the stored KID values are reproduced on CPU.
Outputs: results/kid_equal.json
"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'experiments' / 'EXP-BENCH-01'))
import bench  # noqa: E402
from geocoh import metrics  # noqa: E402

R = ROOT / 'experiments' / 'EXP-BENCH-01' / 'results'; GEN = bench.GEN; SUF = '_cos2_v'
stored = json.load(open(R / 'extra_set_metrics.json'))
cal = bench.real_maps('calib'); conf = bench.real_maps('confirm')
SETS = {'M2_M1_aligned_overlap': np.load(GEN / f'maps_overlap_aligned_g8_s0{SUF}.npy')[:40],
        'M3_context': np.load(GEN / f'maps_M3_g8_s0{SUF}.npy')[:40],
        'M8_context_plus_aligned_overlap': np.load(GEN / f'maps_overlap_aligned_M3_g8_s0{SUF}.npy')[:40]}
order = ['REAL_confirm', 'M2_M1_aligned_overlap', 'M3_context', 'M8_context_plus_aligned_overlap']
sizes = {'REAL_confirm': [m for m, _ in conf]}; sizes.update({k: list(v) for k, v in SETS.items()})

# 1. replay of bench_extra.py: same rng sequence; features only for 128 and 256 px
rng = np.random.default_rng(123); ref_feats = {}; repro = {}
for s in (64, 128, 256):
    X = np.concatenate([metrics.crops(m, s) for m, _ in cal]); xi = rng.choice(len(X), min(1000, len(X)), replace=False)
    fr = metrics.inception_features(X[xi]) if s > 64 else None
    if s > 64:
        ref_feats[s] = fr
    for name in order:
        Y = np.concatenate([metrics.crops(m, s) for m in sizes[name]]); yi = rng.choice(len(Y), min(1000, len(Y)), replace=False)
        if s > 64 and name != 'REAL_confirm':
            f = metrics.inception_features(Y[yi])
            k, _ = metrics.kid_from_feats(fr, f, sub=min(len(f), len(fr), 1000) // 2)
            repro[f'{name}|{s}'] = [k * 1e3, stored[name][f'KID_{s}'][0] * 1e3]
print('reproduction (CPU vs stored, KIDx1e3):', {k: [round(a, 1), round(b, 1)] for k, (a, b) in repro.items()}, flush=True)

# 2. equal crops per mosaic
SETS['B5_M1_independent'] = np.load(GEN / f'maps_M1_g8_s0{SUF}.npy')[:40]
K = {128: 9, 256: 1}; B = 200; out = {'reproduction': repro, 'B': B, 'crops_per_mosaic': K, 'reference_n': {}, 'methods': {}}
for s in (128, 256):
    fr = ref_feats[s]; out['reference_n'][s] = int(len(fr))
    for name, maps in SETS.items():
        per_map = [metrics.inception_features(metrics.crops(m, s)) for m in maps]   # features of all aligned crops
        brng = np.random.default_rng(1000 + s)
        vals = []
        for b in range(B):
            idx = brng.integers(0, len(per_map), len(per_map))
            f = np.concatenate([per_map[i][brng.choice(len(per_map[i]), K[s], replace=False)] for i in idx])
            k, _ = metrics.kid_from_feats(fr, f, n_sub=10, sub=min(len(f), len(fr)) // 2, seed=b)
            vals.append(k * 1e3)
        vals = np.array(vals)
        out['methods'].setdefault(name, {})[s] = dict(n_crops=int(len(maps) * K[s]), median=float(np.median(vals)),
                                                       ci95=[float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
                                                       replicates=vals.round(3).tolist())
        print(s, name, round(float(np.median(vals)), 1), [round(float(np.percentile(vals, q)), 1) for q in (2.5, 97.5)], flush=True)
    a = np.array(out['methods']['M8_context_plus_aligned_overlap'][s]['replicates']); b_ = np.array(out['methods']['M3_context'][s]['replicates'])
    out.setdefault('share_M8_below_M3', {})[s] = float((a[:, None] < b_[None, :]).mean())
json.dump(out, open(HERE / 'results' / 'kid_equal.json', 'w'), indent=1)
print('share of replicate pairs with M8 < M3:', out['share_M8_below_M3'])
