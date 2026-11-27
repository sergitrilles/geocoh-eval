"""
EXP-ENC-01 (post hoc robustness; not preregistered): do the set-level conclusions of EXP-CENTRAL-01 and
EXP-FID-01 hold in other feature spaces? Encoders: inception, ssl4eo (EO-specific), dinov2 (general SSL).
For each encoder: Frechet distance (FD) and KID vs the calib reference for
  (1) EXP-CENTRAL-01 conditions x crop scales (same crops, same caps, same seeds as the original run);
  (2) real controls: confirm, ood_sah, ood_kal; FD sample-size curve N in {50,100,1000};
  (3) EXP-BENCH-01 generated / baseline maps if present (tile and 256-px crops).
Report Spearman rank agreement between encoders over all (condition, scale) cells.
Output: results/enc_results.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'experiments' / 'EXP-CENTRAL-01'))
from run import conditions  # noqa: E402
from geocoh import encoders, metrics  # noqa: E402
from geocoh.data import manifest, load_window, load_landcover  # noqa: E402

RES = HERE / 'results'; RES.mkdir(exist_ok=True)
ENC = ['inception', 'ssl4eo', 'dinov2']
SCALES = [(64, 0), (64, 32), (128, 0), (256, 0), (512, 0)]
CAP = 1000


def cap(a, k, rs):
    a = np.concatenate(a)
    return a[rs.choice(len(a), min(k, len(a)), replace=False)] if len(a) > k else a


def dist(fr, f):
    k, sd = metrics.kid_from_feats(fr, f, sub=max(2, min(len(f), len(fr), 1000) // 2))
    return dict(N=int(len(f)), FD=metrics.fid_from_feats(fr, f), KID=k, KID_sd=sd)


if __name__ == '__main__':
    rows = manifest()
    conf = [r for r in rows if r['split'] == 'confirm']; cal = [r for r in rows if r['split'] == 'calib']
    pools, ref = {}, {}
    for wi, r in enumerate(conf):
        cs, _ = conditions(load_window(r), load_landcover(r), np.random.default_rng(wi))
        for c, (im, _) in cs.items():
            for s, o in SCALES:
                pools.setdefault((c, s, o), []).append(metrics.crops(im, s, o))
    for r in cal:
        im = load_window(r)
        for s, o in SCALES:
            ref.setdefault((s, o), []).append(metrics.crops(im, s, o))
    ctrl = {sp: [metrics.crops(load_window(r), 64) for r in rows if r['split'] == sp] for sp in ('confirm', 'ood_sah', 'ood_kal')}
    out = {e: {'central': {}, 'controls': {}, 'sample_size': {}, 'bench': {}} for e in ENC}
    for e in ENC:
        rs = np.random.default_rng(1)
        fref = {k: encoders.features(cap(v, 3000 if k == (64, 0) else CAP, rs), e) for k, v in ref.items()}
        for (c, s, o), lst in sorted(pools.items()):
            if (s, o) == (64, 0) and c not in ('A', 'A-flip', 'F'):
                continue  # identical multiset to A (Prop. 1)
            out[e]['central'][f'{c}|{s}|{o}'] = dist(fref[(s, o)], encoders.features(cap(lst, CAP if (s, o) != (64, 0) else 10 ** 9, rs), e))
        for sp, lst in ctrl.items():
            f = encoders.features(np.concatenate(lst), e)
            out[e]['controls'][sp] = dist(fref[(64, 0)], f)
            if sp == 'confirm':
                for N in (50, 100, 1000):
                    v = [metrics.fid_from_feats(fref[(64, 0)], f[rs.choice(len(f), N, replace=False)]) for _ in range(10)]
                    out[e]['sample_size'][N] = [float(np.mean(v)), float(np.std(v))]
        bench = ROOT / 'experiments' / 'EXP-GEN-01' / 'runs'
        for name, fn in [('M1', 'maps_M1_g8_s0_cos2_v.npy'), ('M3', 'maps_M3_g8_s0_cos2_v.npy'), ('B4_orig_overlap', 'maps_overlap_original_g8_s0_cos2_v.npy'),
                         ('M2_aligned_overlap', 'maps_overlap_aligned_g8_s0_cos2_v.npy'), ('M1_original_config', 'maps_M1_g8_s0.npy')]:
            if (bench / fn).exists():
                mp = np.load(bench / fn)
                for s in (64, 256):
                    out[e]['bench'][f'{name}|{s}'] = dist(fref[(s, 0)], encoders.features(cap([metrics.crops(m, s) for m in mp], CAP, rs), e))
        print(e, 'done', flush=True)
        json.dump(out, open(RES / 'enc_results.json', 'w'), indent=1)
    keys = sorted(out['inception']['central'])
    agree = {}
    for i, a in enumerate(ENC):
        for b in ENC[i + 1:]:
            for m in ('KID', 'FD'):
                agree[f'{a}~{b}|{m}'] = float(spearmanr([out[a]['central'][k][m] for k in keys], [out[b]['central'][k][m] for k in keys]).correlation)
    out['rank_agreement_central'] = agree
    # the key control question in every encoder: is A-flip (organisation intact) judged worse than F at 512 px?
    out['aflip_vs_F_512'] = {e: dict(Aflip=out[e]['central']['A-flip|512|0']['KID'], F=out[e]['central']['F|512|0']['KID'],
                                     E=out[e]['central']['E|512|0']['KID'], A=out[e]['central']['A|512|0']['KID']) for e in ENC}
    json.dump(out, open(RES / 'enc_results.json', 'w'), indent=1)
    print(json.dumps({'agree': agree, 'aflip_vs_F_512': out['aflip_vs_F_512']}, indent=1))
