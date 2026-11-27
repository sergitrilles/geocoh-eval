"""
EXP-FID-01: reproducibility conditions and sensitivity of FID; spatial generalisation of the reference.
Feature extractor: pytorch-fid 0.3.0 InceptionV3 pool3 (2048-d), the package/version used originally (thesis
p.30). Preprocessing identical to pytorch-fid (bilinear resize to 299 inside the network, [-1,1]).

Caches: data/features/<split>_t64.npy (all tiles of the split, row-major per window) + _ids.json
Analyses:
  1. Controls at full size: calib vs {confirm, train(subsample), ood_sah, ood_kal, confirm-shuffled}.
  2. Sample-size curve: FID(calib_all, confirm subsample of N) for N in {50,75,100,200,500,1000,2000,5120},
     20 repeats each -> bias of small N_gen (the original N_gen was 51-100 against N_ref ~134k).
  3. Original-protocol emulation: reference = TRAIN tiles (the model's own training data) vs reference = calib.
  4. KID (unbiased) for the same comparisons.
Output: results/fid_results.json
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

FD = ROOT / 'data' / 'features'; FD.mkdir(parents=True, exist_ok=True)
RES = HERE / 'results'; RES.mkdir(exist_ok=True)


def split_features(split, max_windows=None):
    p = FD / f'{split}_t64.npy'
    if p.exists():
        return np.load(p)
    rows = [r for r in manifest() if r['split'] == split][:max_windows]
    X = np.concatenate([metrics.crops(load_window(r), 64) for r in rows])
    f = metrics.inception_features(X)
    np.save(p, f.astype(np.float32)); json.dump([r['window_id'] for r in rows], open(FD / f'{split}_t64_ids.json', 'w'))
    return f


if __name__ == '__main__':
    F = {s: split_features(s).astype(np.float64) for s in ['calib', 'confirm', 'ood_sah', 'ood_kal']}
    F['train'] = split_features('train', max_windows=24).astype(np.float64)  # 24 windows = 6144 tiles
    rng = np.random.default_rng(0)
    out = {'controls': {}, 'sample_size': {}, 'reference_choice': {}}
    for s in ['confirm', 'train', 'ood_sah', 'ood_kal']:
        kid, sd = metrics.kid_from_feats(F['calib'], F[s])
        out['controls'][f'calib_vs_{s}'] = dict(N_ref=len(F['calib']), N=len(F[s]), FID=metrics.fid_from_feats(F['calib'], F[s]), KID=kid, KID_sd=sd)
    perm = rng.permutation(len(F['confirm']))
    out['controls']['calib_vs_confirm_shuffled_positions'] = dict(FID=metrics.fid_from_feats(F['calib'], F['confirm'][perm]),
                                                                note='tile positions permuted: identical by Prop. 1')
    for N in [50, 75, 100, 200, 500, 1000, 2000, 5120]:
        v = []
        for k in range(20 if N < 5120 else 1):
            idx = rng.choice(len(F['confirm']), N, replace=False)
            v.append(metrics.fid_from_feats(F['calib'], F['confirm'][idx]))
        out['sample_size'][N] = dict(mean=float(np.mean(v)), sd=float(np.std(v)), min=float(np.min(v)), max=float(np.max(v)))
        print('N', N, out['sample_size'][N], flush=True)
    # reference choice: training data as reference (original) vs independent reference, same eval set
    for ref in ['train', 'calib']:
        out['reference_choice'][ref] = {s: metrics.fid_from_feats(F[ref], F[s]) for s in ['confirm', 'ood_sah', 'ood_kal']}
    json.dump(out, open(RES / 'fid_results.json', 'w'), indent=1)
    print(json.dumps(out['controls'], indent=1)); print(out['reference_choice'])
