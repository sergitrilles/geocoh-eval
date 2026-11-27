"""
Spatial re-organisations of a real tile grid. All pure permutations keep tile
values and identities exactly; only F (seam smoothing) modifies values, and the modification is returned.

  A  original organisation
  B  full random permutation within the window
  C  permutation within local b x b blocks (b=2)
  D  permutations within progressively larger blocks (b = 2,4,8,16; b=16 == B for 16x16 grids)
  E  edge-similarity re-organisation of the SAME tiles (greedy jigsaw, raster order)
  E' edge-similarity mosaicking from a POOL of tiles of other windows (retrieval baseline B2; not a permutation)
  F  E followed by seam smoothing (blending)
"""
import numpy as np


def perm_index(n, b, rng):
    """Index map (n*n,) -> source tile for permutation within b x b blocks."""
    idx = np.arange(n * n).reshape(n, n)
    out = idx.copy()
    for i in range(0, n, b):
        for j in range(0, n, b):
            blk = idx[i:i + b, j:j + b].ravel()
            out[i:i + b, j:j + b] = rng.permutation(blk).reshape(out[i:i + b, j:j + b].shape)
    return out.ravel()


def apply_index(g, index):
    n = g.shape[0]
    flat = g.reshape(n * n, *g.shape[2:])
    return flat[index].reshape(g.shape)


def _edges(tiles):
    t = tiles.astype(np.float32)
    return dict(L=t[:, :, 0], R=t[:, :, -1], T=t[:, 0], B=t[:, -1])


def edge_greedy_index(tiles, n, rng, pool_mask=None):
    """Greedy raster-order placement minimising squared edge mismatch with left/top neighbours.
    tiles: (N,t,t,3). Returns list of tile indices of length n*n (each used at most once)."""
    e = _edges(tiles)
    N = len(tiles)
    avail = np.ones(N, bool) if pool_mask is None else pool_mask.copy()
    place = np.full((n, n), -1)
    first = rng.choice(np.flatnonzero(avail))
    for i in range(n):
        for j in range(n):
            if i == 0 and j == 0:
                k = first
            else:
                cost = np.zeros(N, np.float64)
                if j > 0:
                    cost += ((e['L'] - e['R'][place[i, j - 1]][None]) ** 2).mean(axis=(1, 2))
                if i > 0:
                    cost += ((e['T'] - e['B'][place[i - 1, j]][None]) ** 2).mean(axis=(1, 2))
                cost[~avail] = np.inf
                k = int(np.argmin(cost))
            place[i, j] = k
            avail[k] = False
    return place.ravel()


def seam_smooth(img, t, w=4, sigma=2.0):
    """F: blend across every seam with a triangular weight of half-width w towards a Gaussian-smoothed
    image (sigma px). Returns blended image (uint8) and stats of the modification."""
    from scipy.ndimage import gaussian_filter
    f = img.astype(np.float32)
    sm = np.stack([gaussian_filter(f[..., c], sigma) for c in range(3)], -1)
    H, W = img.shape[:2]
    lam = np.zeros((H, W), np.float32)
    for s in range(t, W, t):
        for d in range(-w, w):
            x = s + d
            if 0 <= x < W:
                lam[:, x] = np.maximum(lam[:, x], 1 - abs(d + 0.5) / w)
    for s in range(t, H, t):
        for d in range(-w, w):
            y = s + d
            if 0 <= y < H:
                lam[y, :] = np.maximum(lam[y, :], 1 - abs(d + 0.5) / w)
    out = np.clip(np.round((1 - lam[..., None]) * f + lam[..., None] * sm), 0, 255).astype(np.uint8)
    diff = np.abs(out.astype(np.int16) - img.astype(np.int16))
    return out, dict(frac_pixels_modified=float(np.mean(diff.max(-1) > 0)), mean_abs_change_DN=float(diff.mean()),
                     mean_abs_change_in_band_DN=float(diff[lam > 0].mean()))
