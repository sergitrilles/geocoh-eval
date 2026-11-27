"""
EXP-MATH-01: numerical verification of the propositions of Section 3 of the paper

V1 (Prop. 3): exhaustive search on a 4x4 binary grid for two configurations with IDENTICAL class counts and
   IDENTICAL multisets of rook-adjacent class pairs (hence identical values of any seam/adjacency statistic
   that is a function of the adjacency-pair multiset) but a DIFFERENT number of connected patches.
V2 (Prop. 2): for a stationary Gaussian field of tile descriptors on Z^2 with exponential covariance
   C(d) = exp(-d/rho) (d in tile units), compute the per-tile multi-information deficit visible at block size b,
   delta(b) = TC_b / b^2 with TC_b = 1/2 (b^2 log C(0) - log det Sigma_b), and the limit delta_inf = 1/2 log C(0) - (h - 1/2 log 2 pi e)
   from the 2-D Szego formula h = 1/2 log(2 pi e) + 1/(8 pi^2) \int log S(w) dw. Reports the block size
   b_90(rho) at which 90% of the asymptotic deficit becomes visible.
Outputs: results/v1_counterexample.json, results/v2_scale_curves.csv, results/v2_scale_curves.png
"""
import itertools
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

OUT = Path(__file__).resolve().parent / 'results'; OUT.mkdir(exist_ok=True)


def adj_pairs(g):
    h = list(zip(g[:, :-1].ravel(), g[:, 1:].ravel())); v = list(zip(g[:-1].ravel(), g[1:].ravel()))
    return tuple(sorted(tuple(sorted(p)) for p in h + v))


def v1():
    seen = {}
    for bits in itertools.product([0, 1], repeat=16):
        g = np.array(bits).reshape(4, 4)
        key = (int(g.sum()), adj_pairs(g))
        ncomp = sum(ndimage.label(g == c)[1] for c in (0, 1))
        if key in seen and seen[key][0] != ncomp:
            return dict(found=True, config_a=seen[key][1].tolist(), patches_a=seen[key][0],
                        config_b=g.tolist(), patches_b=int(ncomp), n_class1=int(g.sum()),
                        adjacency_pair_counts={str(k): int(v) for k, v in zip(*np.unique(np.array(key[1]), axis=0, return_counts=True))})
        seen.setdefault(key, (int(ncomp), g))
    return dict(found=False)


def cov_block(b, rho):
    yy, xx = np.meshgrid(np.arange(b), np.arange(b), indexing='ij')
    P = np.stack([yy.ravel(), xx.ravel()], 1).astype(float)
    D = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1))
    return np.exp(-D / rho)


def delta_inf(rho, L=512):
    # spectral density on an L x L periodic lattice (approximation of Z^2), Szego limit
    d = np.minimum(np.arange(L), L - np.arange(L))
    D = np.sqrt(d[:, None] ** 2 + d[None, :] ** 2)
    S = np.real(np.fft.fft2(np.exp(-D / rho)))
    S = np.maximum(S, 1e-12)
    return float(0.5 * np.log(1.0) - 0.5 * np.mean(np.log(S)))


def v2():
    rows = []
    for rho in [0.25, 0.5, 1, 2, 4, 8]:
        dinf = delta_inf(rho)
        b90 = None
        for b in range(1, 25):
            Sb = cov_block(b, rho)
            tc = 0.5 * (b * b * np.log(1.0) - np.linalg.slogdet(Sb)[1])
            frac = (tc / (b * b)) / dinf if dinf > 0 else np.nan
            rows.append(dict(rho_tiles=rho, b=b, TC_b=tc, delta_b=tc / (b * b), delta_inf=dinf, frac_visible=frac))
            if b90 is None and frac >= 0.9:
                b90 = b
        rows.append(dict(rho_tiles=rho, b='b90', TC_b='', delta_b='', delta_inf=dinf, frac_visible=b90))
    return rows


if __name__ == '__main__':
    r1 = v1(); json.dump(r1, open(OUT / 'v1_counterexample.json', 'w'), indent=1); print('V1', r1)
    rows = v2()
    import csv
    with open(OUT / 'v2_scale_curves.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    for r in rows:
        if r['b'] == 'b90':
            print('rho', r['rho_tiles'], 'delta_inf', round(r['delta_inf'], 3), 'b90', r['frac_visible'])
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for rho in sorted({r['rho_tiles'] for r in rows}):
        rr = [r for r in rows if r['rho_tiles'] == rho and r['b'] != 'b90']
        ax.plot([r['b'] for r in rr], [r['frac_visible'] for r in rr], marker='.', label=f'rho={rho} tiles')
    ax.axhline(0.9, color='k', lw=0.5, ls='--'); ax.set_xlabel('evaluation block size b (tiles)')
    ax.set_ylabel(r'$\delta(b)/\delta_\infty$'); ax.legend(fontsize=7); ax.set_ylim(0, 1.02)
    ax.set_title('Share of the independence deficit visible at block scale b (Gaussian field)', fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / 'v2_scale_curves.png', dpi=150)
