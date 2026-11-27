"""
EXP-CENTRAL-02 (post hoc, NOT preregistered; labelled exploratory/replication):
 (1) block-level re-analysis of EXP-CENTRAL-01: the 20 confirm windows lie in 1-degree blocks, so windows are
     not independent units. CIs by cluster (block) bootstrap and sign tests on block means.
 (2) out-of-ecoregion replication of the per-window metrics (seam, organisation, semantic) on ood_sah (13) and
     ood_kal (16) windows with the identical conditions and seeds scheme.
Outputs: results/block_reanalysis.json, results/ood_per_window.csv, results/ood_summary.json
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'experiments' / 'EXP-CENTRAL-01'))
from run import conditions, T  # noqa: E402
from geocoh import metrics  # noqa: E402
from geocoh.data import manifest, load_window, load_landcover  # noqa: E402

RES = HERE / 'results'; RES.mkdir(exist_ok=True)
CONDS = ['A', 'A-flip', 'C2', 'D4', 'D8', 'B', 'E', 'F']
KEYS = ['ratio_L1', 'ratio_grad_disc', 'ratio_border_ssim', 'moran_tile', 'ratio_sem_mismatch', 'n_patches']
rng = np.random.default_rng(0)


def cluster_ci(vals, clusters, B=10000):
    vals = np.asarray(vals, float); cl = np.asarray(clusters); u = np.unique(cl)
    means = []
    for _ in range(B):
        pick = rng.choice(u, len(u))
        means.append(np.mean(np.concatenate([vals[cl == c] for c in pick])))
    return [float(vals.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def per_window(rows, seed_offset=0):
    out = []
    for wi, r in enumerate(rows):
        cs, _ = conditions(load_window(r), load_landcover(r), np.random.default_rng(seed_offset + wi))
        for c, (im, l) in cs.items():
            rec = dict(window_id=r['window_id'], block=r['block'], region=r['region'], cond=c)
            rec.update({k: v for k, v in metrics.seam_metrics(im, T).items() if k.startswith('ratio_')})
            rec['moran_tile'] = metrics.organisation_metrics(im, T)['moran_tile']
            rec.update(metrics.semantic_metrics(l, T))
            out.append(rec)
        print(r['window_id'], flush=True)
    return out


def summarise(recs, by_cluster):
    s = {}
    for c in CONDS:
        rr = [x for x in recs if x['cond'] == c]
        s[c] = {k: cluster_ci([x[k] for x in rr], [x['block' if by_cluster else 'window_id'] for x in rr]) for k in KEYS}
    def paired(c1, c2, k):
        a = {x['window_id']: x for x in recs if x['cond'] == c1}; b = {x['window_id']: x for x in recs if x['cond'] == c2}
        w = sorted(a); d = np.array([a[i][k] - b[i][k] for i in w]); bl = np.array([a[i]['block'] for i in w])
        bm = np.array([d[bl == u].mean() for u in np.unique(bl)])
        return dict(mean_diff=cluster_ci(d, bl), n_blocks=int(len(bm)), blocks_pos=int((bm > 0).sum()), blocks_neg=int((bm < 0).sum()),
                    sign_p_blocks=float(binomtest(int((bm > 0).sum()), int((bm != 0).sum())).pvalue) if (bm != 0).any() else 1.0)
    s['contrasts'] = {'B-A ratio_L1': paired('B', 'A', 'ratio_L1'), 'E-B ratio_L1': paired('E', 'B', 'ratio_L1'),
                      'E-A moran_tile': paired('E', 'A', 'moran_tile'), 'Aflip-A ratio_L1': paired('A-flip', 'A', 'ratio_L1'),
                      'Aflip-A moran_tile': paired('A-flip', 'A', 'moran_tile'), 'B-A ratio_sem_mismatch': paired('B', 'A', 'ratio_sem_mismatch'),
                      'F-E ratio_L1': paired('F', 'E', 'ratio_L1'), 'F-E moran_tile': paired('F', 'E', 'moran_tile')}
    return s


if __name__ == '__main__':
    rows = manifest(); blk = {r['window_id']: r['block'] for r in rows}
    # (1) block re-analysis of confirm from the stored per-window table
    pw = list(csv.DictReader(open(ROOT / 'experiments' / 'EXP-CENTRAL-01' / 'results' / 'per_window.csv')))
    recs = []
    for x in pw:
        rec = dict(window_id=x['window_id'], block=blk[x['window_id']], region='EA', cond=x['cond'])
        for k in KEYS:
            rec[k] = float(x[k])
        recs.append(rec)
    out1 = summarise(recs, by_cluster=True)
    out1['n_blocks_confirm'] = len({blk[x['window_id']] for x in pw})
    json.dump(out1, open(RES / 'block_reanalysis.json', 'w'), indent=1)
    print('confirm blocks', out1['n_blocks_confirm']); print(json.dumps(out1['contrasts'], indent=1))
    # (2) out-of-region replication
    allr = []
    for sp, off in (('ood_sah', 1000), ('ood_kal', 2000)):
        rr = [r for r in rows if r['split'] == sp]
        # pseudo-blocks for OOD: 1-degree cells
        for r in rr:
            r['block'] = f"{r['region']}_{int(np.floor(r['lon']))}_{int(np.floor(r['lat']))}"
        allr += per_window(rr, off)
    keys = list(allr[0].keys())
    for x in allr:
        keys += [k for k in x if k not in keys]
    with open(RES / 'ood_per_window.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(allr)
    out2 = {reg: summarise([x for x in allr if x['region'] == reg], by_cluster=True) for reg in ('SAH', 'KAL')}
    json.dump(out2, open(RES / 'ood_summary.json', 'w'), indent=1)
    for reg in out2:
        print(reg, {c: (round(out2[reg][c]['ratio_L1'][0], 2), round(out2[reg][c]['moran_tile'][0], 2), round(out2[reg][c]['ratio_sem_mismatch'][0], 2)) for c in CONDS})
        print(reg, {k: (round(v['mean_diff'][0], 3), v['blocks_pos'], v['blocks_neg'], round(v['sign_p_blocks'], 4)) for k, v in out2[reg]['contrasts'].items()})
