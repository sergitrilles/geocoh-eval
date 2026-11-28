"""Fig. 1 of the manuscript: permutation-controlled evaluation framework.

Version 5 (2026-11-28): data-driven schematic; Palatino typeface and a four-level type scale
(panel titles 9.5 pt, labels 7.5 pt, notes 6.8 pt, axis ticks 6.5 pt; the figure is printed at about its own width).
Every element is drawn from the study itself:
  1  a real confirmatory Sentinel-2 window with its 64-px tile grid and its WorldCover map;
  2  the same window under four controls (A-flip, D4, B, F), built with EXP-CENTRAL-01/run.py:conditions();
  3-4 the calibration matrix: which metric passes which check (values from Table 4 and Section 4.2);
  5  the scale law for the range fitted to East Africa (lambda = 2 tiles; formulas of Supplementary S1);
  6  an evaluation example: per-mosaic Moran's I of real calibration mosaics vs. independent generation (M1),
     from EXP-BENCH-01/results/per_map.csv, with the two-sample KS distance.
"""
import sys
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.colors import ListedColormap, BoundaryNorm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'experiments' / 'EXP-CENTRAL-01'))
from run import conditions                       # noqa: E402
from geocoh.data import manifest, load_window, load_landcover  # noqa: E402

FONT = 'Palatino Linotype'
plt.rcParams.update({'font.family': 'serif', 'font.serif': [FONT, 'TeX Gyre Pagella', 'STIXGeneral', 'DejaVu Serif'],
                     'mathtext.fontset': 'custom', 'mathtext.rm': FONT, 'mathtext.it': FONT + ':italic',
                     'pdf.fonttype': 42, 'font.size': 7.5, 'axes.linewidth': 0.5})
T_TITLE, T_LABEL, T_NOTE, T_TICK = 9.5, 7.5, 6.8, 6.5
INK, INK2, EDGE = '#2f2f2f', '#5a5a5a', '#9a9a9a'
FILL = {'data': '#eaf0f7', 'ctrl': '#fbf0e6', 'met': '#ecf5ee', 'scale': '#f2eef7', 'eval': '#f8f3e4'}
BLUE, ORANGE = '#6f9bc8', '#e9a46a'
WC = {10: '#3d7a3d', 20: '#d9b46a', 30: '#e8e08a', 40: '#e8a8e0', 50: '#d65a5a', 60: '#c9c4bd', 70: '#f0f0f0',
      80: '#6f9bc8', 90: '#78b4b4', 95: '#4aa884', 100: '#e0dcc0'}

# ---------------------------------------------------------------- data
conf = [r for r in manifest() if r['split'] == 'confirm']
best, best_r = -1, None
for r in conf:                                   # window with the most varied land cover in its top-left 4x4 tiles
    lc = load_landcover(r)[:256, :256]
    _, c = np.unique(lc[lc > 0], return_counts=True)
    p = c / c.sum(); h = -(p * np.log(p)).sum()
    if h > best:
        best, best_r = h, r
img, lc = load_window(best_r), load_landcover(best_r)
cs, _ = conditions(img, lc, np.random.default_rng(5))
S = 256

def scale_curve(lam=2.0, bmax=16, N=256):
    def tc(b):
        ij = np.array([(i, j) for i in range(b) for j in range(b)], float)
        d = np.sqrt(((ij[:, None] - ij[None]) ** 2).sum(-1))
        return -0.5 * np.linalg.slogdet(np.exp(-d / lam))[1]
    k = np.minimum(np.arange(N), N - np.arange(N)); dd = np.sqrt(k[:, None] ** 2 + k[None] ** 2)
    dinf = -0.5 * np.mean(np.log(np.real(np.fft.fft2(np.exp(-dd / lam)))))
    b = np.arange(1, bmax + 1)
    return b, np.array([tc(x) / x ** 2 / dinf for x in b])

rows = list(csv.DictReader(open(ROOT / 'experiments' / 'EXP-BENCH-01' / 'results' / 'per_map.csv')))
mor = lambda m: np.array([float(r['moran_tile']) for r in rows if r['method'] == m])
real_m, gen_m = mor('REAL_calib'), mor('B5_M1_independent')
xs = np.linspace(-0.3, 0.9, 400)
ecdf = lambda v: (v[:, None] <= xs[None]).mean(0)
D = np.abs(ecdf(real_m) - ecdf(gen_m)).max(); xD = xs[np.argmax(np.abs(ecdf(real_m) - ecdf(gen_m)))]

# ---------------------------------------------------------------- canvas
W, H = 7.2, 3.75
fig = plt.figure(figsize=(W, H))
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, 1); bg.set_ylim(0, 1); bg.axis('off')

def panel(x, y, w, h, num, title, fill):
    bg.add_patch(Rectangle((x, y), w, h, fc=fill, ec=EDGE, lw=0.6))
    t = bg.text(x + 0.009, y + h - 0.042, num, fontsize=T_TITLE, color=INK2, va='center')
    wnum = t.get_window_extent(fig.canvas.get_renderer()).width / fig.bbox.width
    bg.text(x + 0.009 + wnum + 0.008, y + h - 0.042, title, fontsize=T_TITLE, color=INK, va='center')

def arrow(p, q):
    bg.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=8, lw=0.7, color='#6b6b6b', shrinkA=0, shrinkB=0))

def thumb(rect, im, grid=True):
    a = fig.add_axes(rect); a.imshow(im, interpolation='nearest'); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_color('#8a8a8a'); s.set_linewidth(0.5)
    if grid:
        for k in range(64, im.shape[0], 64):
            a.axhline(k - 0.5, color='white', lw=0.35, alpha=0.8); a.axvline(k - 0.5, color='white', lw=0.35, alpha=0.8)
    return a

def label2(xc, ytop, name, desc=None):
    """Two-level label centred at xc above a thumbnail whose top is at ytop."""
    if desc:
        bg.text(xc, ytop + 0.013, desc, fontsize=T_NOTE, color=INK2, ha='center', va='bottom')
        bg.text(xc, ytop + 0.050, name, fontsize=T_LABEL, color=INK, ha='center', va='bottom')
    else:
        bg.text(xc, ytop + 0.015, name, fontsize=T_LABEL, color=INK, ha='center', va='bottom')

def axstyle(a):
    a.tick_params(labelsize=T_TICK, length=2, width=0.5, pad=1.5, colors=INK2)
    for s in ('top', 'right'):
        a.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        a.spines[s].set_color('#8a8a8a')

# 1 real data -------------------------------------------------------------
P1 = (0.005, 0.03, 0.158, 0.94)
panel(*P1, '1', 'Real data', FILL['data'])
tw, th = 0.132, 0.132 * W / H                     # square thumbnails
x1 = P1[0] + (P1[2] - tw) / 2
thumb([x1, 0.525, tw, th], img[:S, :S]); label2(x1 + tw / 2, 0.525 + th, 'Sentinel-2 window')
codes = sorted(WC); cmap = ListedColormap([WC[c] for c in codes]); norm = BoundaryNorm(codes + [101], cmap.N)
thumb([x1, 0.155, tw, th], np.where(lc[:S, :S] > 0, lc[:S, :S], 60)).images[0].set(cmap=cmap, norm=norm)
label2(x1 + tw / 2, 0.155 + th, 'WorldCover map', 'moves with the tiles')
bg.text(P1[0] + P1[2] / 2, 0.085, '64-px tiles = 640 m\nindependent 1° blocks', fontsize=T_NOTE, color=INK2,
        ha='center', va='center', linespacing=1.25)

# 2 controls --------------------------------------------------------------
P2 = (0.174, 0.03, 0.238, 0.94)
panel(*P2, '2', 'Controls (same tiles)', FILL['ctrl'])
cw = 0.103; ch = cw * W / H; gap = (P2[2] - 2 * cw) / 3
cx = [P2[0] + gap, P2[0] + 2 * gap + cw]
for (c, name, desc), (xx, yy) in zip([('A-flip', 'A-flip', 'seams only'), ('D4', 'D4', 'shuffled in 4×4'),
                                      ('B', 'B', 'full shuffle'), ('F', 'F', 'matched, smoothed')],
                                     [(cx[0], 0.525), (cx[1], 0.525), (cx[0], 0.155), (cx[1], 0.155)]):
    thumb([xx, yy, cw, ch], cs[c][0][:S, :S], grid=False); label2(xx + cw / 2, yy + ch, name, desc)
bg.text(P2[0] + P2[2] / 2, 0.085, 'plus P: real tiles with a known,\nimposed spatial order', fontsize=T_NOTE, color=INK2,
        ha='center', va='center', linespacing=1.25)

# 3-4 metrics x calibration ------------------------------------------------
P3 = (0.423, 0.03, 0.29, 0.94)
panel(*P3, '3–4', 'Metrics and calibration', FILL['met'])
checks = ['responds\nto\nshuffle', 'ignores\nA-flip', 'tracks\nP']
metr = ['FID/KID, tiles', 'KID, 512-px blocks', 'seam ratio', 'land-cover adjacency', "Moran's I, tile means"]
M = [[0, 1, None], [1, 0, 1], [1, 0, None], [1, 0, None], [1, 1, 1]]   # Table 4 and Section 4.2
x0, dx, y0, dy = 0.598, 0.044, 0.655, 0.103
for j, c in enumerate(checks):
    bg.text(x0 + j * dx, y0 + 0.068, c, fontsize=T_NOTE, color=INK2, ha='center', va='bottom', linespacing=1.05)
for i, m in enumerate(metr):
    y = y0 - i * dy
    if all(v == 1 for v in M[i]):
        bg.add_patch(Rectangle((P3[0] + 0.006, y - dy / 2 + 0.012), P3[2] - 0.012, dy - 0.024, fc='#d5e9d9', ec='none'))
    bg.text(P3[0] + 0.012, y, m, fontsize=T_LABEL, color=INK, va='center')
    for j, v in enumerate(M[i]):
        if v is None:
            bg.text(x0 + j * dx, y, '–', fontsize=T_LABEL, color='#9a9a9a', ha='center', va='center')
        else:
            bg.plot([x0 + j * dx], [y], 'o', ms=5.6, mfc=(INK if v else 'white'), mec=INK, mew=0.6)
bg.text(P3[0] + P3[2] / 2, 0.098, 'filled: passes the check. A metric is kept for the\norganisation these controls represent only if\nit passes all three',
        fontsize=T_NOTE, color=INK2, ha='center', va='center', linespacing=1.25)

# 5 scale -----------------------------------------------------------------
P5 = (0.724, 0.525, 0.271, 0.445)
panel(*P5, '5', 'Scale', FILL['scale'])
b, sh = scale_curve()
a = fig.add_axes([0.775, 0.625, 0.2, 0.225])
a.plot(b, sh, color=BLUE, lw=1.2); a.axhline(0.9, color='#9a9a9a', lw=0.6, ls=':'); a.axvline(8, color='#9a9a9a', lw=0.6, ls=':')
a.plot([8], [sh[7]], 'o', color=BLUE, ms=3.2)
a.set_xlim(1, 16); a.set_ylim(0, 1.0); a.set_xticks([1, 4, 8, 12, 16]); a.set_yticks([0, 0.5, 0.9])
a.set_xlabel('block size b (tiles)', fontsize=T_NOTE, labelpad=1.5, color=INK)
a.set_ylabel('share in block', fontsize=T_NOTE, labelpad=2, color=INK)
axstyle(a)
a.text(9.0, 0.32, 'b ≈ 8 tiles\n(5 km)', fontsize=T_NOTE, color=INK2, linespacing=1.2)

# 6 evaluation ------------------------------------------------------------
P6 = (0.724, 0.03, 0.271, 0.475)
panel(*P6, '6', 'Evaluation', FILL['eval'])
bg.text(P6[0] + 0.009, P6[1] + P6[3] - 0.092, f'per property; here KS D = {D:.2f}', fontsize=T_NOTE, color=INK2, va='center')
a = fig.add_axes([0.775, 0.125, 0.2, 0.235])
a.step(xs, ecdf(real_m), color=INK, lw=1.0, label='real mosaics')
a.step(xs, ecdf(gen_m), color=BLUE, lw=1.0, label='generated (M1)')
a.annotate('', xy=(xD, ecdf(gen_m)[np.argmin(abs(xs - xD))]), xytext=(xD, ecdf(real_m)[np.argmin(abs(xs - xD))]),
           arrowprops=dict(arrowstyle='<->', lw=0.6, color='#777777'))
a.set_xlim(-0.25, 0.85); a.set_ylim(0, 1.02); a.set_yticks([0, 0.5, 1]); a.set_xticks([0, 0.4, 0.8])
a.set_xlabel("Moran's I per mosaic", fontsize=T_NOTE, labelpad=1.5, color=INK)
axstyle(a)
a.text(0.2, 0.80, 'generated\n(M1)', fontsize=T_NOTE, color=BLUE, ha='left', va='center', linespacing=1.1)
a.text(0.56, 0.28, 'real\nmosaics', fontsize=T_NOTE, color=INK, ha='left', va='center', linespacing=1.1)

# flow ------------------------------------------------------------------
arrow((P1[0] + P1[2] + 0.001, 0.50), (P2[0] - 0.001, 0.50))
arrow((P2[0] + P2[2] + 0.001, 0.50), (P3[0] - 0.001, 0.50))
arrow((P3[0] + P3[2] + 0.001, 0.75), (P5[0] - 0.001, 0.75))
arrow((P3[0] + P3[2] + 0.001, 0.27), (P6[0] - 0.001, 0.27))
arrow((P5[0] + P5[2] / 2, P5[1] - 0.001), (P5[0] + P5[2] / 2, P6[1] + P6[3] + 0.001))

out = HERE / 'fig0_framework'
fig.savefig(str(out) + '.pdf', dpi=300); fig.savefig(str(out) + '.png', dpi=300)
print('saved', out, 'window', best_r['window_id'], 'D', round(D, 2))
