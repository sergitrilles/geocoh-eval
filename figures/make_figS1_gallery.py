"""Supplementary Fig. S1: example mosaics of the generative benchmark, in the house style of the main figures.

Same selection as experiments/EXP-BENCH-01/gallery.py (fixed, not chosen by appearance): generated mosaics 0, 7, 19
and 33 of the 40 of each arm (training seed 0), and real calibration mosaics 0, 14, 38 and 66 of 92 (k * (92 // 40)).
Real mosaics are 512 px (8x8 tiles of 64 px); overlap mosaics (M2, M8) are 456 px (8 tiles at a stride of 56 px);
all are shown at the same printed width.
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from geocoh.data import manifest, load_window  # noqa: E402

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Palatino Linotype', 'STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'custom', 'mathtext.rm': 'Palatino Linotype', 'mathtext.it': 'Palatino Linotype:italic',
                     'pdf.fonttype': 42, 'font.size': 7, 'axes.linewidth': 0.5})
INK, INK2 = '#333333', '#555555'
GEN = ROOT / 'experiments' / 'EXP-GEN-01' / 'runs'; SUF = '_cos2_v'

real = []
for r in [r for r in manifest() if r['split'] == 'calib']:
    im = load_window(r)
    for a in (0, 512):
        for b in (0, 512):
            real.append(im[a:a + 512, b:b + 512])
ARMS = [('Real mosaics (calibration blocks)', None),
        ('Original configuration (ε-prediction, cosine)', 'maps_M1_g8_s0.npy'),
        ('M1 independent tiles', f'maps_M1_g8_s0{SUF}.npy'),
        ('M2 corrected overlap', f'maps_overlap_aligned_g8_s0{SUF}.npy'),
        ('M3 causal context', f'maps_M3_g8_s0{SUF}.npy'),
        ('M8 context + aligned overlap', f'maps_overlap_aligned_M3_g8_s0{SUF}.npy')]
IDX = [0, 7, 19, 33]

fig, ax = plt.subplots(len(ARMS), 4, figsize=(6.3, 9.6), gridspec_kw=dict(wspace=0.04, hspace=0.22))
for i, (lab, fn) in enumerate(ARMS):
    maps = real if fn is None else np.load(GEN / fn)
    for j, k in enumerate(IDX):
        a = ax[i, j]
        a.imshow(np.asarray(maps[k * (len(maps) // 40)] if fn is None else maps[k]), interpolation='nearest')
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_color('#8a8a8a'); s.set_linewidth(0.5)
    ax[i, 0].set_title(f'({"abcdef"[i]})  {lab}', loc='left', fontsize=7.5, color=INK, pad=3)
fig.text(0.5, 0.075, 'Real and non-overlapping mosaics span 5.12 km (512 px); overlap mosaics (M2, M8) span 4.56 km (456 px). '
         'Mosaics 0, 7, 19 and 33 of each arm (training seed 0).',
         ha='center', fontsize=6.5, color=INK2)
out = HERE / 'figS1_gallery'
fig.savefig(str(out) + '.pdf', dpi=200, bbox_inches='tight'); fig.savefig(str(out) + '.png', dpi=200, bbox_inches='tight')
print('saved', out)
