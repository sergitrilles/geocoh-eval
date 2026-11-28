"""
Revised main-text figures (committee revision, 2026-11-27). Derived from manuscript_v2/make_figures.py (same palette and
style), reading only result files. Regenerates the figures whose inputs are available in the project folder:

  fig2_study_area  (manuscript Fig. 2): adds an Africa locator panel and country borders (Natural Earth, via geopandas).
  fig4_scale_law   (Fig. 5): range written as lambda, as in the text. The theoretical curves are recomputed with the
                   formulas of Supplementary S1 (independent implementation: experimentos/verify_theory.py), because
                   EXP-MATH-01/results/v2_scale_curves.csv is not in the project folder; region markers and panels b-c
                   come from EXP-MATH-02/results/math02.json as before.
  fig6_fid_n       (Fig. 7): the star is labelled as the value reported for the audited workflow, with its reference.
  fig7_benchmark   (Fig. 8): "mosaics" instead of "maps"; four panels: edges, lag-1 tile variogram (signed), Moran's I
                   (signed), semantics; training seeds read from per_map_seeds.csv with the method names written by
                   EXP-E1-CLUSTER/per_map_missing.py.

Not regenerated (inputs missing from this folder and from the GPU workspace): fig1 (per_window.csv, set_metrics.json),
fig3 (per_window.csv), fig5 (ctx_results.json).
Output: PDF (vector) and PNG (300 dpi) next to this script.
Run: python -I make_figures_rev.py   (needs numpy, matplotlib, geopandas<1.0 for the bundled Natural Earth data)
"""
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
E = ROOT / 'experiments'
OUT = HERE
SOURCES = dict(math02=E / 'EXP-MATH-02/results/math02.json', fid=E / 'EXP-FID-01/results/fid_results.json',
               splits=ROOT / 'data/splits.csv', bench=E / 'EXP-BENCH-01/results')
# House style (2026-11-28): one muted pastel palette for every figure, serif type matching the text, regular-weight
# titles, thin lines and a faint grid. Colour roles are fixed across figures: blue = training / diffusion-based /
# Moran's I; orange = calibration / non-generative / KID; green = confirmatory; ochre = Kalahari; lavender = Sahel / test.
PAL = ['#6f9bc8', '#e9a46a', '#7fbf8e', '#d4ae55', '#e3a6c0', '#8fbf7f', '#9c8cc9', '#d97f7a']
INK, INK2, GRID = '#333333', '#5c5c5c', '#ededed'
plt.rcParams.update({'font.size': 7.5, 'font.family': 'serif', 'font.serif': ['Palatino Linotype', 'STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'custom', 'mathtext.rm': 'Palatino Linotype', 'mathtext.it': 'Palatino Linotype:italic',
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
                     'axes.edgecolor': '#9a9a9a', 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'lines.linewidth': 1.3, 'lines.markersize': 3.5,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5, 'axes.titlesize': 8, 'axes.titleweight': 'normal',
                     'legend.frameon': False, 'pdf.fonttype': 42})


def rd(p):
    return list(csv.DictReader(open(p)))


def panel(ax, s):
    ax.text(-0.02, 1.04, f'({s})', transform=ax.transAxes, fontsize=8.5, va='bottom', ha='right', color=INK)


def save(fig, name):
    fig.savefig(OUT / f'{name}.pdf'); fig.savefig(OUT / f'{name}.png', dpi=300); plt.close(fig)


def countries():
    import warnings
    import geopandas as gpd
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return gpd.read_file(gpd.datasets.get_path('naturalearth_lowres'))


def fig2():
    S = rd(SOURCES['splits']); W = countries()
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.45), gridspec_kw=dict(width_ratios=[1.2, 2.6, 1.25, 1.05]))
    cmap = {'train': PAL[0], 'calib': PAL[1], 'confirm': PAL[2], 'ood_sah': PAL[6], 'ood_kal': PAL[6]}
    mk = {'train': 'o', 'calib': 's', 'confirm': '^', 'ood_sah': 'D', 'ood_kal': 'D'}
    name = {'train': 'train', 'calib': 'calibration', 'confirm': 'confirmatory', 'ood_sah': 'test', 'ood_kal': 'test'}
    # a: locator
    a = ax[0]; af = W[W['continent'] == 'Africa']
    af.plot(ax=a, color='#f3f1ec', edgecolor='#b5b3ad', lw=0.3)
    boxes = {}
    for reg in ['EA', 'SAH', 'KAL']:
        rr = [r for r in S if r['region'] == reg]
        x = [float(r['lon']) for r in rr]; y = [float(r['lat']) for r in rr]
        boxes[reg] = (min(x) - 0.6, max(x) + 0.6, min(y) - 0.6, max(y) + 0.6)
        x0, x1, y0, y1 = boxes[reg]
        a.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=INK, lw=0.7))
        a.text(x1 + 1.0, (y0 + y1) / 2, {'EA': 'East\nAfrica', 'SAH': 'Sahel', 'KAL': 'Kalahari'}[reg], fontsize=5.8, va='center', color=INK)
    a.set_xlim(-20, 55); a.set_ylim(-36, 38); a.set_aspect('equal'); a.set_xticks([]); a.set_yticks([]); a.grid(False)
    for s in a.spines.values():
        s.set_visible(False)
    a.set_title('Location', fontsize=7, loc='left'); panel(a, 'a')
    # b-d: regions
    for a, reg, title, L in zip(ax[1:], ['EA', 'SAH', 'KAL'], ['East Africa (development, spatial splits)', 'Sahel (test)', 'Kalahari (test)'], 'bcd'):
        x0, x1, y0, y1 = boxes[reg]
        W.cx[x0 - 2:x1 + 2, y0 - 2:y1 + 2].plot(ax=a, color='none', edgecolor='#c9c8c2', lw=0.5, zorder=0)
        rr = [r for r in S if r['region'] == reg]
        seen = set()
        for sp in ['train', 'calib', 'confirm', 'ood_sah', 'ood_kal']:
            q = [r for r in rr if r['split'] == sp]
            if q:
                lab = name[sp] if name[sp] not in seen else None; seen.add(name[sp])
                a.scatter([float(r['lon']) for r in q], [float(r['lat']) for r in q], s=13, marker=mk[sp], color=cmap[sp], label=lab, lw=0, zorder=3)
        if reg == 'EA':
            for x in np.arange(35.3699, 45.7, 1.0):
                a.axvline(x, color='#8a8a85', lw=0.4, ls=(0, (2, 2)), zorder=1)
            for y in np.arange(1.7908, 5.7, 1.0):
                a.axhline(y, color='#8a8a85', lw=0.4, ls=(0, (2, 2)), zorder=1)
            a.legend(fontsize=5.6, loc='lower left', ncol=3, handletextpad=0.2, columnspacing=0.6)
        a.set_xlim(x0 - 0.4, x1 + 0.4); a.set_ylim(y0 - (1.6 if reg == 'EA' else 0.4), y1 + 0.4)
        a.set_title(title, fontsize=7, loc='left'); a.set_xlabel('longitude (°E)')
        a.set_aspect('equal', adjustable='box'); panel(a, L)
    ax[1].set_ylabel('latitude (°)')
    fig.tight_layout(w_pad=0.6); save(fig, 'fig2_study_area')


def _scale_curves(lams=(0.5, 1, 2, 4, 8), bmax=24, N=512):
    def block_tc(b, lam):
        ij = np.array([(i, j) for i in range(b) for j in range(b)], float)
        d = np.sqrt(((ij[:, None, :] - ij[None, :, :]) ** 2).sum(-1))
        return -0.5 * np.linalg.slogdet(np.exp(-d / lam))[1]
    k = np.minimum(np.arange(N), N - np.arange(N)); dd = np.sqrt(k[:, None] ** 2 + k[None, :] ** 2)
    out = {}
    for lam in lams:
        dinf = -0.5 * np.mean(np.log(np.real(np.fft.fft2(np.exp(-dd / lam)))))
        out[lam] = [(b, block_tc(b, lam) / b ** 2 / dinf) for b in range(1, bmax + 1)]
    return out


def fig4():
    M2 = json.load(open(SOURCES['math02'])); C = _scale_curves()
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw=dict(width_ratios=[1.6, 1, 1]))
    a = ax[0]
    for i, lam in enumerate(C):
        a.plot([b for b, _ in C[lam]], [v for _, v in C[lam]], color=['#d4e2f0', '#a9c4e2', '#7fa6d2', '#5886bb', '#3a6597'][i], lw=1.3, label=f'$\\lambda$ = {lam:g} tiles')
    for reg, mk, col, dx in (('EA', 'o', INK, -0.35), ('SAH', 'D', PAL[6], 0.0), ('KAL', 's', PAL[3], 0.35)):
        d = M2['real_scale_law'][reg]
        bs = [2, 4, 8, 16]
        a.scatter([b + dx for b in bs], [d['model_frac_visible'][str(b)] for b in bs], marker=mk, color=col, s=14, zorder=5, edgecolor='white', lw=0.3,
                  label=f"{reg}: fitted $\\hat{{\\lambda}}$ = {d['rho_hat_tiles']:.1f} tiles ({d['rho_hat_m'] / 1000:.1f} km)")
    a.axhline(0.9, color='#8a8a85', lw=0.6, ls=':'); a.set_xlabel('evaluation block size b (tiles of 640 m)'); a.set_ylabel('share of deficit within block, δ(b)/δ∞')
    a.set_xlim(0, 24); a.set_ylim(0, 1.02); a.legend(fontsize=5.2, loc='lower right'); a.set_title('Scale law (theory) and real landscapes', loc='left'); panel(a, 'a')
    pc = M2['positive_control']['per_rho']; r = sorted(pc, key=float); tc = [pc[k]['true_TC_per_tile'] for k in r]
    for a, key, lab, col, mk, sc, L in ((ax[1], 'moran_tile', "Moran's I (tile means)", PAL[0], 'o', 1, 'b'),
                                       (ax[2], 'KID512', 'KID ×10³ (512 px)', PAL[1], 's', 1e3, 'c')):
        a.plot(tc, [pc[k][key] * sc for k in r], marker=mk, color=col, lw=1.4, ms=4)
        a.set_xlabel('TC of imposed field per tile (nats)'); a.set_title(lab, loc='left', fontsize=7); panel(a, L)
    ax[1].text(0.98, 0.04, 'positive control:\nimposed dependence', transform=ax[1].transAxes, fontsize=6, va='bottom', ha='right', color=INK2)
    fig.tight_layout(); save(fig, 'fig4_scale_law')


def fig6():
    F = json.load(open(SOURCES['fid']))
    N = sorted(int(n) for n in F['sample_size']); mu = [F['sample_size'][str(n)]['mean'] for n in N]; sd = [F['sample_size'][str(n)]['sd'] for n in N]
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.fill_between(N, np.array(mu) - 2 * np.array(sd), np.array(mu) + 2 * np.array(sd), color=PAL[0], alpha=0.18, lw=0)
    ax.plot(N, mu, color=PAL[0], marker='o', ms=3.5, lw=1.4, label='real vs. independent real (±2 SD)')
    ax.axvspan(51, 100, color='#f1d9a8', alpha=0.45, lw=0)
    ax.scatter([75], [179.09], marker='*', s=70, color=PAL[7], zorder=5, label='reported for audited workflow\n(N = 51–100, training-tile reference)')
    for k, nm, mk in (('calib_vs_ood_kal', 'Kalahari', 's'), ('calib_vs_ood_sah', 'Sahel', 'D')):
        v = F['controls'][k]; ax.scatter([v['N']], [v['FID']], marker=mk, color=PAL[6] if 'sah' in k else PAL[3], s=22, zorder=5, label=f'real, other region: {nm}')
    ax.set_xscale('log'); ax.set_xlabel('number of evaluated tiles N (log)'); ax.set_ylabel('FID'); ax.set_ylim(0, 200)
    ax.legend(fontsize=5.6, loc='upper right'); ax.set_title('Sensitivity of FID to sample size', loc='left', fontsize=7.5)
    fig.tight_layout(); save(fig, 'fig6_fid_n')


METHODS = [('REAL_confirm', 'Real (independent)', 'o'), ('B0_random', 'B0 random tiles', 'v'), ('B1_nn_edge', 'B1 edge retrieval', '<'),
           ('B2_opt_edge_radiom', 'B2 optimised retrieval', '>'), ('B3_quilting', 'B3 image quilting', 'h'), ('B7_ppca', 'B7 PPCA', 'p'),
           ('B5_M1_independent', 'M1 independent', 's'), ('B6_M1_blend', 'B6 M1 + blending', 'D'),
           ('B4_M1_original_overlap', 'B4 M1 + original overlap', 'X'), ('M2_M1_aligned_overlap', 'M2 M1 + corrected overlap', 'P'),
           ('M3_context', 'M3 causal context', '*'), ('M8_context_plus_aligned_overlap', 'M8 context + aligned overlap', 'd'),
           ('M1_original_config_eps_cos', 'original configuration (ε, cos)', 'x')]


def fig7():
    """Benchmark: deviation from real calibration mosaics on separate dimensions (no aggregate index).
    v1.0.3: M2 and M8 are shown on their true tile grid (EXP-REVIEW-02/overlap_fix.py) and relative to real mosaics on
    the same 56-px support (EXP-REVIEW-02/equal_support.py), with their own grey segment; all other rows relative to the
    real mosaics on 64-px cells. Markers: means; bars: descriptive 95% bootstrap intervals (mosaics resampled for
    generated sets, whole windows for the real set). Grey band: central 90% of the real calibration mosaics."""
    B = SOURCES['bench']
    P = rd(B / 'per_map.csv') + (rd(B / 'per_map_extra.csv') if (B / 'per_map_extra.csv').exists() else [])
    PS = rd(B / 'per_map_seeds.csv') if (B / 'per_map_seeds.csv').exists() else []
    FIX = E / 'EXP-REVIEW-02/results/overlap_fix_per_map.csv'
    R56 = E / 'EXP-REVIEW-02/results/equal_support_real_per_map.csv'
    fixed = set()
    if FIX.exists():
        fx = rd(FIX); fixed = {r['method'] for r in fx}
        P = [r for r in P if r['method'] not in fixed] + fx
    P56 = rd(R56) if R56.exists() else []
    SEEDMAP = {'B5_M1_independent': ['B5_M1_independent_ts1', 'B5_M1_independent_ts2'], 'M3_context': ['M3_context_ts1', 'M3_context_ts2']}
    rng = np.random.default_rng(0)
    col_of = lambda rows, m, k: np.array([float(r[k]) for r in rows if r['method'] == m and r.get(k) not in (None, '')])
    ref = {64: P, 56: P56 if P56 else P}
    stat = {s: dict(moran=col_of(ref[s], 'REAL_calib', 'moran_tile').mean(), v1=np.median(col_of(ref[s], 'REAL_calib', 'vario_tile_1')))
            for s in (64, 56)}
    def trans(key, v, s):
        if key in ('ratio_L1', 'proxy_ratio_sem_mismatch'):
            return abs(np.log(max(v, 1e-6)))
        if key == 'vario_tile_1':
            return np.log(max(v, 1e-6) / stat[s]['v1'])
        return v - stat[s]['moran']
    dims = [('ratio_L1', 'Edges\nabsolute log seam ratio', 'abs'),
            ('vario_tile_1', 'Adjacent tiles\nlog(lag-1 variogram / real)', 'signed'),
            ('moran_tile', "Whole mosaic\nMoran's I − real mean", 'signed'),
            ('proxy_ratio_sem_mismatch', 'Semantics\nabsolute log mismatch ratio', 'abs')]
    def series(rows, m, key, s):
        out = [(int(r['map']), trans(key, float(r[key]), s)) for r in rows if r['method'] == m and r.get(key) not in (None, '')]
        out = [(i, x) for i, x in out if np.isfinite(x)]
        return np.array([i for i, _ in out]), np.array([x for _, x in out])
    def band(key, kind, s):
        _, rc = series(ref[s], 'REAL_calib', key, s)
        return (0, np.percentile(rc, 90)) if kind == 'abs' else (np.percentile(rc, 5), np.percentile(rc, 95))
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 3.7), sharey=True)
    names = [m for m in METHODS if any(r['method'] == m[0] for r in P)]
    for k, (key, ttl, kind) in enumerate(dims):
        a = ax[k]
        lo, hi = band(key, kind, 64)
        a.axvspan(lo, hi, color='#e6e6e3', zorder=0, lw=0)
        if kind != 'abs':
            a.axvline(0, color='#8a8a85', lw=0.6)
        for i, (m, lab, mk) in enumerate(names):
            s = 56 if m in fixed else 64
            if s == 56:
                l2, h2 = band(key, kind, 56)
                a.fill_betweenx([i - 0.42, i + 0.42], l2, h2, color='#d6d6d2', zorder=0.5, lw=0)
            idx, v = series(P, m, key, s)
            if m.startswith('REAL'):                       # resample whole windows (4 quadrants each)
                w = idx // 4; units = [v[w == u] for u in np.unique(w)]
                bs = [np.concatenate([units[j] for j in rng.integers(0, len(units), len(units))]).mean() for _ in range(2000)]
            else:
                bs = [rng.choice(v, len(v)).mean() for _ in range(2000)]
            col = INK if m.startswith('REAL') else (PAL[0] if m.startswith(('M2', 'M3', 'M8', 'B5', 'B6', 'B4', 'M1')) else PAL[1])
            a.errorbar(v.mean(), i, xerr=[[v.mean() - np.percentile(bs, 2.5)], [np.percentile(bs, 97.5) - v.mean()]], fmt=mk,
                       color=col, ms=4.5, capsize=2, lw=1)
            for sm in SEEDMAP.get(m, []):
                _, w_ = series(PS, sm, key, 64)
                if len(w_):
                    a.plot(w_.mean(), i, mk, mfc='none', mec=col, ms=4.5, mew=0.8)
        a.set_title(ttl, loc='left', fontsize=6.3, x=0.05)
        if kind == 'abs':
            a.set_xscale('symlog', linthresh=0.1)
        panel(a, 'abcd'[k])
    ax[0].set_yticks(range(len(names))); ax[0].set_yticklabels([n[1] for n in names], fontsize=6.2); ax[0].invert_yaxis()
    fig.text(0.99, 0.01, 'grey band: central 90% of real calibration mosaics (darker segment for M2, M8: same 56-px support) · blue: diffusion-based · orange: non-generative / linear · open markers: training seeds 1, 2',
             ha='right', fontsize=5.6, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1), w_pad=0.4); save(fig, 'fig7_benchmark')


CONDS = ['A', 'A-flip', 'C2', 'D4', 'D8', 'B', 'E', 'F']
MK = dict(zip(CONDS, ['o', 's', '^', 'v', 'D', 'P', 'X', '*']))
CENTRAL = E / 'EXP-CENTRAL-01/results'


def _pw():
    return rd(CENTRAL / 'per_window.csv')


def _cond_mean(rows, key):
    return {c: float(np.mean([float(r[key]) for r in rows if r['cond'] == c])) for c in CONDS}


def fig1():
    """Verdict matrix (manuscript Fig. 3). Change: values that round to zero are printed as 0.00, not -0.00."""
    import sys
    from matplotlib.colors import LinearSegmentedColormap
    sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(E / 'EXP-CENTRAL-01'))
    from run import conditions
    from geocoh.data import manifest, load_window, load_landcover
    DIV = LinearSegmentedColormap.from_list('div', ['#2a78d6', '#f0efec', '#e34948'])
    PW = _pw(); SM = json.load(open(CENTRAL / 'set_metrics.json'))
    r = [r for r in manifest() if r['split'] == 'confirm'][5]
    cs, _ = conditions(load_window(r), load_landcover(r), np.random.default_rng(5))
    # Version 2 (2026-11-28): only the four arrangements; the verdict matrix is now Table 4 (colour-coded in LaTeX).
    fig = plt.figure(figsize=(7.2, 2.05))
    show = [('A', 'A  original'), ('A-flip', 'A-flip  seams only'), ('B', 'B  full permutation'), ('F', 'F  edge-matched, blended')]
    for i, (c, lab) in enumerate(show):
        ax = fig.add_axes([0.005 + i * 0.25, 0.0, 0.24, 0.86]); ax.imshow(cs[c][0][:384, :384]); ax.set_axis_off()
        ax.set_title(lab, fontsize=8.5, color=INK, loc='left')
    fig.savefig(OUT / 'fig1_punchline.png', dpi=300); fig.savefig(OUT / 'fig1_punchline.pdf', dpi=300); plt.close(fig)
    return
    fig = plt.figure(figsize=(7.2, 4.6))
    show = [('A', 'A  original'), ('A-flip', 'A-flip  seams only'), ('B', 'B  full permutation'), ('F', 'F  edge-optimised + blended')]
    for i, (c, lab) in enumerate(show):
        ax = fig.add_axes([0.03 + i * 0.242, 0.56, 0.23, 0.38]); ax.imshow(cs[c][0][:384, :384]); ax.set_axis_off()
        ax.set_title(lab, fontsize=7.5, color=INK, loc='left')
        if i == 0:
            panel(ax, 'a')
    rows = [('KID tiles (64 px)', lambda c: SM.get(f'{c}|64|0', SM['A|64|0'])['KID'] * 1e3),
            ('KID blocks (512 px)', lambda c: SM[f'{c}|512|0']['KID'] * 1e3),
            ('Seam L1 ratio', lambda c: _cond_mean(PW, 'ratio_L1')[c]),
            ('Border SSIM ratio', lambda c: _cond_mean(PW, 'ratio_border_ssim')[c]),
            ("Moran's I (tile means)", lambda c: _cond_mean(PW, 'moran_tile')[c]),
            ('Semantic mismatch ratio', lambda c: _cond_mean(PW, 'ratio_sem_mismatch')[c])]
    cols = ['A-flip', 'C2', 'D4', 'D8', 'B', 'E', 'F']
    V = np.array([[f(c) for c in cols] for _, f in rows]); A0 = np.array([f('A') for _, f in rows])
    Dv = V - A0[:, None]; S = Dv / np.maximum(np.abs(Dv).max(1, keepdims=True), 1e-12)
    ax = fig.add_axes([0.20, 0.07, 0.62, 0.40]); ax.grid(False)
    ax.imshow(S, cmap=DIV, vmin=-1, vmax=1, aspect='auto')
    for i in range(len(rows)):
        for j, c in enumerate(cols):
            v = V[i, j]; v = 0.0 if abs(v) < 0.005 else v
            txt = f'{v:.2f}' if abs(v) < 10 else f'{v:.0f}'
            if i == 0 and c not in ('A-flip', 'F'):
                txt = '=A'
            ax.text(j, i, txt, ha='center', va='center', fontsize=6.5, color=INK)
        if abs(Dv[i, 0]) > abs(Dv[i, -1]):
            ax.add_patch(plt.Rectangle((-0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.2, ls='--'))
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows])
    ax.tick_params(length=0); ax.set_title('Deviation from A (row-normalised; cell text = metric value)', fontsize=7.5, loc='left', color=INK)
    panel(ax, 'b')
    fig.text(0.83, 0.38, 'dashed box:\nmetric judges A-flip\n(organisation intact)\nfurther from A than F\n(disorganised)', fontsize=6.3, color=INK2, va='top')
    for i, (lab, col) in enumerate([('lower than A', '#2a78d6'), ('= A', '#f0efec'), ('higher than A', '#e34948')]):
        fig.patches.append(plt.Rectangle((0.84, 0.16 - i * 0.035), 0.012, 0.022, transform=fig.transFigure, color=col, ec='#8a8a85', lw=0.4))
        fig.text(0.86, 0.171 - i * 0.035, lab, fontsize=6.3, color=INK2, va='center')
    fig.savefig(OUT / 'fig1_punchline.png', dpi=300); fig.savefig(OUT / 'fig1_punchline.pdf', dpi=300); plt.close(fig)


def fig3():
    """Dose-response (manuscript Fig. 4). Change: colour encodes the region everywhere (lines and control markers);
    marker shape encodes the control condition, with its own legend."""
    from matplotlib.lines import Line2D
    PW = _pw(); OOD = rd(E / 'EXP-CENTRAL-02/results/ood_per_window.csv')
    keys = [('ratio_L1', 'Seam L1 ratio', 1.0), ('moran_tile', "Moran's I (tile means)", None), ('ratio_sem_mismatch', 'Semantic mismatch ratio', 1.0)]
    order = ['A', 'C2', 'D4', 'D8', 'B']; extra = ['A-flip', 'E', 'F']
    RC = {'EA': INK, 'SAH': PAL[6], 'KAL': PAL[3]}
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for k, (key, ttl, ref) in enumerate(keys):
        a = ax[k]
        for reg, rows in (('EA', PW), ('SAH', [r for r in OOD if r['region'] == 'SAH']), ('KAL', [r for r in OOD if r['region'] == 'KAL'])):
            wins = sorted({r['window_id'] for r in rows})
            M = np.array([[float(next(r[key] for r in rows if r['window_id'] == w and r['cond'] == c)) for c in order] for w in wins])
            if reg == 'EA':
                for m in M:
                    a.plot(range(5), m, color='#c9c8c2', lw=0.5, zorder=1)
            a.plot(range(5), M.mean(0), color=RC[reg], lw=2 if reg == 'EA' else 1.3, ls='-' if reg == 'EA' else '--', marker='o', ms=3.2, zorder=3,
                   label={'EA': 'East Africa (n=20)', 'SAH': 'Sahel (n=13)', 'KAL': 'Kalahari (n=16)'}[reg])
            for j, c in enumerate(extra):
                v = np.mean([float(r[key]) for r in rows if r['cond'] == c])
                a.scatter(5.8 + 0.9 * j + {'EA': 0, 'SAH': 0.22, 'KAL': 0.44}[reg], v, marker=MK[c], color=RC[reg], s=40 if c == 'F' else 22, zorder=4, edgecolor='white', lw=0.4)
        if ref is not None:
            a.axhline(ref, color='#8a8a85', lw=0.7, ls=':')
        a.axvline(5.2, color='#d8d7d2', lw=0.6)
        a.set_xticks(list(range(5)) + [6.02, 6.92, 7.82]); a.set_xticklabels(['A', 'C2', 'D4', 'D8', 'B', 'A-flip', 'E', 'F'], fontsize=6.5)
        a.set_title(ttl, loc='left'); panel(a, 'abc'[k])
    ax[0].legend(fontsize=5.8, loc='upper left')
    hd = [Line2D([], [], marker=MK[c], ls='none', color=INK2, ms=4.5, label=l) for c, l in
          (('A-flip', 'A-flip (seams only)'), ('E', 'E (edge-matched)'), ('F', 'F (E + blending)'))]
    ax[2].legend(handles=hd, fontsize=5.8, loc='upper right', title='controls (colour = region)', title_fontsize=5.6)
    ax[0].set_xlabel('permutation radius $\\rightarrow$   |   controls', fontsize=6.5)
    fig.tight_layout(); save(fig, 'fig3_dose_response')


def fig5():
    """Context predictability (manuscript Fig. 6). Unchanged content; vector output."""
    X = json.load(open(E / 'EXP-CTX-01/results/ctx_results.json'))['eval']
    ctx = ['c0', 'edge', 'LT', 'N4', 'N8', 'R2', 'R2+reg']
    lab = ['none', 'edge\nstrips', 'left+top\n(causal)', '4\nneighb.', '8\nneighb.', 'ring\nr=2', 'ring r=2\n+region']
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=False)
    for k, (key, ttl) in enumerate([('R2_radiometric', 'Radiometry and texture (R²)'), ('R2_landcover', 'Land-cover composition (R²)')]):
        a = ax[k]
        for s, col, mk, nm in (('confirm', INK, 'o', 'East Africa (confirm)'), ('ood_sah', PAL[6], 'D', 'Sahel'), ('ood_kal', PAL[3], 's', 'Kalahari')):
            y = [X[s][c][key] for c in ctx]
            a.plot(range(len(ctx)), y, marker=mk, color=col, lw=1.6, ms=4, label=nm)
            if key == 'R2_radiometric':
                lo = [X[s][c]['R2_radiometric_ci'][0] for c in ctx]; hi = [X[s][c]['R2_radiometric_ci'][1] for c in ctx]
                a.fill_between(range(len(ctx)), lo, hi, color=col, alpha=0.12, lw=0)
        a.set_xticks(range(len(ctx))); a.set_xticklabels(lab, fontsize=5.8); a.set_ylim(-1.3 if k else -0.8, 1.0)
        a.axhline(0, color='#8a8a85', lw=0.6); a.set_title(ttl, loc='left'); panel(a, 'ab'[k])
    ax[0].legend(fontsize=6, loc='lower right')
    fig.tight_layout(); save(fig, 'fig5_context')


if __name__ == '__main__':
    import sys
    which = sys.argv[1:] or ['fig1', 'fig2', 'fig3', 'fig4', 'fig5', 'fig6', 'fig7']
    for name in which:
        globals()[name](); print(name, 'ok')
