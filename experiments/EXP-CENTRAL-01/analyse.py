"""Confirmatory analysis of EXP-CENTRAL-01 exactly as pre-registered. Output: results/analysis.json, tables, figures."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
R = HERE / 'results'
rows = list(csv.DictReader(open(R / 'per_window.csv')))
conds = ['A', 'A-flip', 'C2', 'D4', 'D8', 'B', 'E', 'F']
wins = sorted({r['window_id'] for r in rows})
V = lambda c, k: np.array([float(next(r[k] for r in rows if r['window_id'] == w and r['cond'] == c) or 'nan') for w in wins])
rng = np.random.default_rng(0)


def ci(x, B=10000):
    bs = rng.choice(x, (B, len(x))).mean(1)
    return [float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


metrics = ['ratio_L1', 'ratio_L2', 'ratio_grad_disc', 'ratio_border_ssim', 'ratio_radiom_disc', 'ratio_texture_disc', 'ratio_xcorr',
           'moran_tile', 'vario_tile_1', 'vario_tile_4', 'vario_px_1', 'vario_px_64', 'vario_px_256',
           'ratio_sem_mismatch', 'like_adj_tile', 'n_patches', 'edge_density', 'comp_80', 'comp_50', 'comp_10']
desc = {c: {m: ci(V(c, m)) for m in metrics} for c in conds}


def paired(c1, c2, m):
    d = V(c1, m) - V(c2, m)
    s = binomtest(int((d > 0).sum()), int((d != 0).sum())).pvalue if (d != 0).sum() else 1.0
    return dict(mean_diff=ci(d), n_pos=int((d > 0).sum()), n_neg=int((d < 0).sum()), sign_p=float(s), max_abs=float(np.abs(d).max()))


primary = {'H2: B-A ratio_L1': paired('B', 'A', 'ratio_L1'), 'H3: E-B ratio_L1': paired('E', 'B', 'ratio_L1'),
           'H4: E-A moran_tile': paired('E', 'A', 'moran_tile'), 'H5: Aflip-A ratio_L1': paired('A-flip', 'A', 'ratio_L1'),
           'H7: B-A ratio_sem_mismatch': paired('B', 'A', 'ratio_sem_mismatch'), 'H8: F-E ratio_L1': paired('F', 'E', 'ratio_L1')}
ps = sorted(primary.items(), key=lambda kv: kv[1]['sign_p'])
m = len(ps)
for i, (k, v) in enumerate(ps):
    v['holm_p'] = float(min(1.0, max((m - j) * ps[j][1]['sign_p'] for j in range(i + 1))))
secondary = {
    'H2 all seam ratios > 1 for B,C2,D4,D8,A-flip': {c: {k: desc[c][k][0] for k in metrics[:7]} for c in ['A', 'A-flip', 'C2', 'D4', 'D8', 'B']},
    'H3 E-B grad_disc': paired('E', 'B', 'ratio_grad_disc'),
    'H4 share windows moran(E)<moran(A)': float(np.mean(V('E', 'moran_tile') < V('A', 'moran_tile'))),
    'H4 E vs B seam (E lower) and E vs A moran': dict(E_seam=desc['E']['ratio_L1'], B_seam=desc['B']['ratio_L1'], E_moran=desc['E']['moran_tile'], A_moran=desc['A']['moran_tile']),
    'H5 A-flip vs A organisation max abs diff': {k: float(np.abs(V('A-flip', k) - V('A', k)).max()) for k in ['moran_tile', 'vario_tile_1', 'vario_tile_4']},
    'H7 B-A like_adj_tile': paired('B', 'A', 'like_adj_tile'), 'H7 B-A n_patches': paired('B', 'A', 'n_patches'),
    'H7 class proportions identical (max abs diff, all conds)': float(max(np.abs(V(c, f'prop_{p}') - V('A', f'prop_{p}')).max() for c in conds for p in [10, 20, 30, 40, 50, 60, 80] if True)),
    'H8 F-E moran_tile': paired('F', 'E', 'moran_tile'), 'H8 F-E grad_disc': paired('F', 'E', 'ratio_grad_disc'),
    'radius curve moran_tile': {c: desc[c]['moran_tile'] for c in ['A', 'C2', 'D4', 'D8', 'B']},
}
blend = list(csv.DictReader(open(R / 'blend_stats.csv')))
secondary['F modification'] = {k: ci(np.array([float(b[k]) for b in blend])) for k in blend[0] if k != 'window_id'}
out = dict(n_windows=len(wins), descriptive=desc, primary=primary, secondary=secondary)
json.dump(out, open(R / 'analysis.json', 'w'), indent=1)
with open(R / 'table_conditions.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['metric'] + conds)
    for mm in metrics:
        w.writerow([mm] + [f'{desc[c][mm][0]:.3f} [{desc[c][mm][1]:.3f},{desc[c][mm][2]:.3f}]' for c in conds])
for k, v in primary.items():
    print(k, {kk: (vv if not isinstance(vv, list) else [round(x, 3) for x in vv]) for kk, vv in v.items()})
for k, v in secondary.items():
    if 'radius' in k or 'share' in k or 'H5' in k or 'proportions' in k:
        print(k, v)
print('F', secondary['F modification'])
