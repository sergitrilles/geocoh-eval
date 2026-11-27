"""High-level functions used in the tutorials.

Example (see tutorials/01_quickstart.py):

    from geocoh.evaluate import make_controls, evaluate_map, compare_to_reference
    ctrl = make_controls(real_window, tile=64, seed=0)       # A, A-flip, C2, D4, D8, B, E, F
    rows = [evaluate_map(img, tile=64) for img in ctrl.values()]
    report = compare_to_reference(generated_rows, real_rows)  # KS tests per statistic

All functions take RGB images as (H, W, 3) uint8 arrays whose side is a multiple of the tile size, and an
optional land-cover map (H, W) of integer class codes (e.g. ESA WorldCover) that is rearranged together with
the tiles.
"""
import numpy as np
from scipy.stats import ks_2samp

from . import arrange, metrics

#: statistics reported by default, grouped by the property they target
DEFAULT_STATS = {
    'edges': ['ratio_L1', 'ratio_grad_disc', 'ratio_border_ssim'],
    'organisation': ['moran_tile', 'vario_tile_1', 'vario_tile_2'],
    'semantics': ['ratio_sem_mismatch'],
}


def _grid(img, t):
    n = img.shape[0] // t
    if img.shape[0] != img.shape[1] or img.shape[0] % t:
        raise ValueError(f'image must be square with side a multiple of the tile size {t}, got {img.shape[:2]}')
    return img.reshape(n, t, n, t, *img.shape[2:]).swapaxes(1, 2), n


def _ungrid(g):
    n, _, t = g.shape[:3]
    return g.swapaxes(1, 2).reshape(n * t, n * t, *g.shape[4:])


def make_controls(img, tile=64, seed=0, landcover=None, blocks=(2, 4, 8)):
    """Build the permutation-controlled conditions of the paper from ONE real image.

    Returns an ordered dict name -> image (or name -> (image, landcover) if `landcover` is given):
      A        original arrangement
      A-flip   every tile mirrored in place (seams change, organisation does not)
      C2/D4/D8 tiles permuted within b x b blocks (organisation destroyed below scale b)
      B        full permutation
      E        greedy edge-matched reordering of the same tiles
      F        E followed by seam blending
    Pure permutations preserve the tile multiset exactly; only F changes pixel values.
    """
    rng = np.random.default_rng(seed)
    g, n = _grid(img, tile)
    lg = _grid(landcover, tile)[0] if landcover is not None else None
    out = {}

    def put(name, gi, li=None):
        im = _ungrid(gi)
        out[name] = (im, _ungrid(li)) if lg is not None else im

    put('A', g, lg)
    put('A-flip', g[:, :, :, ::-1], lg[:, :, :, ::-1] if lg is not None else None)
    for b in blocks:
        idx = arrange.perm_index(n, b, rng)
        put(('C' if b == 2 else 'D') + str(b), arrange.apply_index(g, idx), arrange.apply_index(lg, idx) if lg is not None else None)
    idx = rng.permutation(n * n)
    put('B', arrange.apply_index(g, idx), arrange.apply_index(lg, idx) if lg is not None else None)
    tiles = g.reshape(n * n, tile, tile, 3)
    idx = arrange.edge_greedy_index(tiles, n, rng)
    gE = arrange.apply_index(g, idx); lE = arrange.apply_index(lg, idx) if lg is not None else None
    put('E', gE, lE)
    imF, _ = arrange.seam_smooth(_ungrid(gE), tile)
    out['F'] = (imF, _ungrid(lE)) if lg is not None else imF
    return out


def evaluate_map(img, tile=64, landcover=None):
    """Per-map statistics: boundary ratios (seam / natural boundary), organisation (Moran's I of tile means,
    tile and pixel variograms) and, if a land-cover map is given, semantic statistics. Returns a flat dict."""
    rec = dict(metrics.seam_metrics(img, tile))
    o = metrics.organisation_metrics(img, tile)
    rec['moran_tile'] = o['moran_tile']
    rec.update({f'vario_tile_{h}': v for h, v in zip(o['vario_tile_lags'], o['vario_tile'])})
    rec.update({f'vario_px_{h}': v for h, v in zip(o['vario_px_lags'], o['vario_px'])})
    if landcover is not None:
        rec.update(metrics.semantic_metrics(landcover, tile))
    return rec


def compare_to_reference(candidate, reference, stats=None, alpha=0.01):
    """Two-sample Kolmogorov-Smirnov test of each per-map statistic between a candidate set of maps and a
    real reference set (lists of dicts from `evaluate_map`). Returns {stat: dict(D, p, median_candidate,
    median_reference, indistinguishable)}. Use a real-versus-real comparison as a negative control."""
    stats = stats or [s for v in DEFAULT_STATS.values() for s in v]
    out = {}
    for s in stats:
        a = np.array([r[s] for r in candidate if s in r], float); b = np.array([r[s] for r in reference if s in r], float)
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        if len(a) < 2 or len(b) < 2:
            continue
        t = ks_2samp(a, b)
        out[s] = dict(D=float(t.statistic), p=float(t.pvalue), median_candidate=float(np.median(a)),
                      median_reference=float(np.median(b)), indistinguishable=bool(t.pvalue >= alpha))
    return out


def set_distance(images_a, images_b, crop=64, n_max=1000, seed=0):
    """FID and KID (x1e3) between two lists of images, computed on aligned crops of side `crop` with
    InceptionV3 (pytorch-fid preprocessing). Report the sample size with the result: FID is strongly biased
    below about 1000 crops (Section 4.5 of the paper)."""
    rng = np.random.default_rng(seed)

    def sample(ims):
        X = np.concatenate([metrics.crops(im, crop) for im in ims])
        return X[rng.choice(len(X), min(n_max, len(X)), replace=False)]

    fa, fb = metrics.inception_features(sample(images_a)), metrics.inception_features(sample(images_b))
    kid, kid_sd = metrics.kid_from_feats(fa, fb, sub=min(len(fa), len(fb), 1000) // 2)
    return dict(FID=metrics.fid_from_feats(fa, fb), KIDx1e3=1e3 * kid, KIDx1e3_sd=1e3 * kid_sd, n=(len(fa), len(fb)))
