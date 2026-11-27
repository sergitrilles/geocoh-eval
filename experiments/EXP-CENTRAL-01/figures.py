"""Figures 1-2 of the paper, generated ONLY from EXP-CENTRAL-01 outputs (per_window.csv,
analysis.json, set_metrics.json) and the confirm-split imagery. Output: figures/fig1_problem.png, fig2_metrics.png"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1])); sys.path.insert(0, str(HERE))
from run import conditions  # noqa: E402
from geocoh.data import manifest, load_window, load_landcover  # noqa: E402

R = HERE / 'results'; F = HERE / 'figures'; F.mkdir(exist_ok=True)
A = json.load(open(R / 'analysis.json'))['descriptive']
SM = json.load(open(R / 'set_metrics.json'))
CONDS = ['A', 'A-flip', 'C2', 'D4', 'D8', 'B', 'E', 'F']
LABEL = {'A': 'A original', 'A-flip': 'A-flip (seams only)', 'C2': 'C2 perm. 2×2', 'D4': 'D4 perm. 4×4', 'D8': 'D8 perm. 8×8',
         'B': 'B full perm.', 'E': 'E edge-optimised', 'F': 'F = E + blending'}
PAL = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
COL = dict(zip(CONDS, PAL)); MK = dict(zip(CONDS, ['o', 's', '^', 'v', 'D', 'P', 'X', '*']))
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e6e6e3', 'grid.linewidth': 0.6, 'axes.edgecolor': '#8a8a85', 'axes.labelcolor': '#3a3a38',
                     'xtick.color': '#5a5a56', 'ytick.color': '#5a5a56'})

# ---------------- Figure 1: the same 256 real tiles, five organisations
r = [r for r in manifest() if r['split'] == 'confirm'][3]
conds, _ = conditions(load_window(r), load_landcover(r), np.random.default_rng(3))
show = ['A', 'A-flip', 'B', 'E', 'F']
fig, ax = plt.subplots(1, 5, figsize=(12, 3.0))
for a, c in zip(ax, show):
    a.imshow(conds[c][0][:512, :512]); a.set_xticks([]); a.set_yticks([]); a.grid(False)
    d = A[c]
    tk = SM.get(c + '|64|0', SM['A|64|0'])['KID'] * 1e3  # pure permutations share A's tile multiset (H1)
    a.set_title(f"{LABEL[c]}\nseam L1 ratio {d['ratio_L1'][0]:.2f} · Moran {d['moran_tile'][0]:.2f}\n"
                f"tile KID×10³ {tk:.1f} · 512-px KID×10³ {SM[c + '|512|0']['KID'] * 1e3:.0f}", fontsize=7)
fig.suptitle(f"Same real Sentinel-2 tiles, different spatial organisation (window {r['window_id']}, 512×512 px crop, 10 m). "
             "Values: mean over 20 confirm windows.", fontsize=8)
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(F / 'fig1_problem.png', dpi=220); plt.close(fig)

# ---------------- Figure 2: metric responses
fig, ax = plt.subplots(1, 4, figsize=(13, 3.3))
x = np.arange(len(CONDS))
for k, (m, ttl, ref) in enumerate([('ratio_L1', 'Seam L1 ratio (seam / natural boundary)', 1.0),
                                   ('moran_tile', "Moran's I of tile means (organisation)", None),
                                   ('ratio_sem_mismatch', 'WorldCover seam mismatch ratio', 1.0)]):
    for i, c in enumerate(CONDS):
        mu, lo, hi = A[c][m]
        ax[k].errorbar(i, mu, yerr=[[mu - lo], [hi - mu]], fmt=MK[c], color=COL[c], ms=6, capsize=2, lw=1.2)
    if ref is not None:
        ax[k].axhline(ref, color='#8a8a85', lw=0.8, ls='--'); ax[k].text(len(CONDS) - 0.6, ref, 'real', fontsize=6, va='bottom', ha='right', color='#5a5a56')
    ax[k].set_xticks(x); ax[k].set_xticklabels(CONDS, rotation=0); ax[k].set_title(ttl, fontsize=8)
scales = [(64, 0, '64\naligned'), (64, 32, '64\nstraddling'), (128, 0, '128'), (256, 0, '256'), (512, 0, '512')]
for c in CONDS:
    ys = []
    for s, o, _ in scales:
        key = f'{c}|{s}|{o}'
        if key not in SM and (s, o) == (64, 0):
            key = f'A|{s}|{o}'  # pure permutations have the identical tile multiset (H1)
        ys.append(SM[key]['KID'] * 1e3)
    ax[3].plot(range(len(scales)), ys, marker=MK[c], color=COL[c], lw=2, ms=5, label=LABEL[c])
    ax[3].text(len(scales) - 1 + 0.08, ys[-1], c, fontsize=6, va='center', color='#3a3a38')
ax[3].set_xticks(range(len(scales))); ax[3].set_xticklabels([s[2] for s in scales]); ax[3].set_xlabel('crop size (px)')
ax[3].set_title('KID ×10³ vs independent real (calib)', fontsize=8); ax[3].legend(fontsize=5.5, frameon=False, loc='upper left')
fig.suptitle('Response of local, organisation, semantic and set-level metrics to controlled re-organisation of identical tiles '
             '(EXP-CENTRAL-01, n = 20 windows, 95% bootstrap CI)', fontsize=8)
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(F / 'fig2_metrics.png', dpi=220); plt.close(fig)
print('ok')
