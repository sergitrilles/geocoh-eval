"""Fig. 1 of the manuscript: permutation-controlled evaluation framework.

Version 6 (2026-11-28): plain scientific layout without coloured boxes or infographic elements; panel letters and
sentence-case titles as in the other figures; every panel is drawn from the study's data:
  (a) a real confirmatory Sentinel-2 window with its 64-px tile grid;
  (b) the same tiles under four controls (A-flip, D4, B, F), built with EXP-CENTRAL-01/run.py:conditions();
  (c) response of three metrics to the controls (means of the 20 confirmatory windows; EXP-CENTRAL-01 results):
      share of the change from A to the full permutation B, along the permutation radius and for the seam-only
      control A-flip;
  (d) the scale law for the range fitted to East Africa (lambda = 2 tiles; formulas of Supplementary S1);
  (e) per-mosaic Moran's I of real calibration mosaics vs. independent generation (M1), with the KS distance.
"""
import sys, json
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'experiments' / 'EXP-CENTRAL-01'))
from run import conditions                       # noqa: E402
from geocoh.data import manifest, load_window  # noqa: E402

FONT = 'Palatino Linotype'
plt.rcParams.update({'font.family': 'serif', 'font.serif': [FONT, 'TeX Gyre Pagella', 'STIXGeneral', 'DejaVu Serif'],
                     'mathtext.fontset': 'custom', 'mathtext.rm': FONT, 'mathtext.it': FONT + ':italic',
                     'pdf.fonttype': 42, 'font.size': 7.5, 'axes.linewidth': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#9a9a9a',
                     'xtick.color': '#5c5c5c', 'ytick.color': '#5c5c5c', 'xtick.major.width': 0.6, 'ytick.major.width': 0.6})
INK, INK2 = '#333333', '#5c5c5c'
BLUE, ORANGE, GREEN = '#6f9bc8', '#e9a46a', '#7fbf8e'
T_LET, T_TTL, T_LAB, T_TICK = 9, 8.2, 7.2, 6.6

# ---------------------------------------------------------------- data
conf = [r for r in manifest() if r['split'] == 'confirm']
best_r = [r for r in conf if r['window_id'] == 'EA_p02.5408_p038.1199'][0]   # window of version 5 (most varied land cover)
img = load_window(best_r)
cs, _ = conditions(img, None, np.random.default_rng(5))
S = 256

C = ROOT / 'experiments' / 'EXP-CENTRAL-01' / 'results'
pw = list(csv.DictReader(open(C / 'per_window.csv')))
cm = lambda key, c: float(np.mean([float(r[key]) for r in pw if r['cond'] == c]))
SM = json.load(open(C / 'set_metrics.json'))
kid = lambda c: SM[f'{c}|512|0']['KID'] * 1e3
radius = ['A', 'C2', 'D4', 'D8', 'B']
series = {"Moran's I": [cm('moran_tile', c) for c in radius + ['A-flip']],
          'block KID': [kid(c) for c in radius + ['A-flip']],
          'seam ratio': [cm('ratio_L1', c) for c in radius + ['A-flip']]}
share = {k: [(v[i] - v[0]) / (v[4] - v[0]) for i in range(6)] for k, v in series.items()}   # 0 at A, 1 at B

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

# ---------------------------------------------------------------- figure (positions in inches)
W, H = 7.2, 2.32
fig = plt.figure(figsize=(W, H))
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(0, H); bg.axis('off')
TOP, BOT = 1.98, 0.52                      # top and bottom of every panel body
ax_in = lambda x0, y0, x1, y1: fig.add_axes([x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H])

def head(x, letter, title):
    bg.text(x, 2.14, f'({letter})', fontsize=T_LET, color=INK2, va='baseline')
    bg.text(x + 0.21, 2.14, title, fontsize=T_TTL, color=INK, va='baseline')

def image(x0, y0, side, im, grid=True):
    a = ax_in(x0, y0, x0 + side, y0 + side); a.imshow(im, interpolation='nearest'); a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values():
        sp.set_visible(True); sp.set_color('#9a9a9a'); sp.set_linewidth(0.5)
    if grid:
        for k in range(64, im.shape[0], 64):
            a.axhline(k - 0.5, color='white', lw=0.4, alpha=0.75); a.axvline(k - 0.5, color='white', lw=0.4, alpha=0.75)

def style(a):
    a.tick_params(labelsize=T_TICK, length=2, pad=1.5)

# (a) real window
head(0.05, 'a', 'Real window')
side = TOP - BOT
image(0.05, BOT, side, img[:S, :S])
bg.text(0.05, BOT - 0.12, '64-px tiles (640 m)', fontsize=T_LAB, color=INK2, va='top')

# (b) controls
xb = 1.75; head(xb, 'b', 'Same tiles, rearranged')
t = 0.66; g = 0.1
cells = [('A-flip', xb, TOP - t), ('D4', xb + t + g, TOP - t), ('B', xb, TOP - 2 * t - 0.2), ('F', xb + t + g, TOP - 2 * t - 0.2)]
for c, xx, yy in cells:
    image(xx, yy, t, cs[c][0][:S, :S], grid=False)
    bg.text(xx + t / 2, yy - 0.03, c, fontsize=T_LAB, color=INK, ha='center', va='top')
bg.text(xb, BOT - 0.29, 'plus P, with imposed spatial order', fontsize=T_LAB, color=INK2, va='top')

# (c) response of metrics to the controls
head(3.33, 'c', 'Response to the controls')
a = ax_in(3.72, BOT, 5.0, TOP)
xr = np.arange(5)
cols = {'seam ratio': GREEN, 'block KID': ORANGE, "Moran's I": BLUE}
xflip = {'seam ratio': 5.45, 'block KID': 5.75, "Moran's I": 5.6}
for k in cols:
    v = share[k]
    a.plot(xr, v[:5], color=cols[k], lw=1.3, marker='o', ms=2.6)
    a.plot([xflip[k]], [v[5]], marker='s', ms=3.6, color=cols[k], mec='white', mew=0.4, ls='none')
a.axvline(4.8, color='#d6d6d6', lw=0.5)
a.set_xticks(list(xr) + [5.6]); a.set_xticklabels(radius + ['A-flip'], fontsize=T_TICK)
a.set_xlim(-0.3, 6.1); a.set_ylim(-0.08, 1.16); a.set_yticks([0, 0.5, 1])
style(a)
a.set_ylabel('share of the change from A to B', fontsize=T_LAB, labelpad=2, color=INK)
a.set_xlabel('permutation radius', fontsize=T_LAB, labelpad=1.5, color=INK)
for n, (k, cl) in enumerate(cols.items()):
    a.text(0.0, 1.09 - 0.1 * n, k, fontsize=T_LAB, color=cl, va='center')

# (d) scale
head(5.32, 'd', 'Scale')
b, sh = scale_curve()
a = ax_in(5.55, BOT, 6.12, TOP)
a.plot(b, sh, color=BLUE, lw=1.2); a.axhline(0.9, color='#9a9a9a', lw=0.5, ls=':'); a.axvline(8, color='#9a9a9a', lw=0.5, ls=':')
a.set_xlim(1, 16); a.set_ylim(0, 1.0); a.set_xticks([1, 8, 16]); a.set_yticks([0, 0.5, 0.9])
style(a)
a.set_xlabel('block size (tiles)', fontsize=T_LAB, labelpad=1.5, color=INK)
a.set_ylabel('share in block', fontsize=T_LAB, labelpad=2, color=INK)
a.text(8.8, 0.33, '8 tiles\n≈ 5 km', fontsize=T_LAB, color=INK2, linespacing=1.15)

# (e) evaluation
head(6.3, 'e', 'Evaluation')
a = ax_in(6.42, BOT, 7.14, TOP)
a.step(xs, ecdf(real_m), color=INK, lw=1.0)
a.step(xs, ecdf(gen_m), color=BLUE, lw=1.0)
a.annotate('', xy=(xD, ecdf(gen_m)[np.argmin(abs(xs - xD))]), xytext=(xD, ecdf(real_m)[np.argmin(abs(xs - xD))]),
           arrowprops=dict(arrowstyle='<->', lw=0.6, color='#777777'))
a.set_xlim(-0.25, 0.85); a.set_ylim(0, 1.02); a.set_yticks([0, 1]); a.set_xticks([0, 0.4, 0.8])
style(a)
a.set_xlabel("Moran's I", fontsize=T_LAB, labelpad=1.5, color=INK)
a.text(-0.23, 0.62, 'M1', fontsize=T_LAB, color=BLUE)
a.text(0.55, 0.32, 'real', fontsize=T_LAB, color=INK)
a.text(0.4, 0.06, f'D = {D:.2f}', fontsize=T_TICK, color=INK2)

out = HERE / 'fig0_framework'
fig.savefig(str(out) + '.pdf', dpi=300); fig.savefig(str(out) + '.png', dpi=300)
print('saved', out, 'D', round(D, 2), {k: [round(x, 2) for x in v] for k, v in share.items()})
