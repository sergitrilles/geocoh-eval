"""
Map-generation baselines. All draw only on the TRAIN split (same data access as the generative models).

B0 random real-tile mosaicking: tiles drawn uniformly (without replacement) from the train tile pool.
B1 nearest-neighbour retrieval: raster order; each position takes the pool tile whose left/top EDGE STRIPS
   (4 px) best match (L2) the already-placed neighbours, searched over a random candidate subset of size K.
B2 optimised retrieval: as B1 with larger candidate set and an objective that adds a radiometric-continuity
   term (mean-colour difference of 8-px strips) - greedy approximation; tiles may repeat (with-replacement)
   unless no_repeat=True.
B3 image quilting (Efros & Freeman 2001): patches of 64 px with 8-px overlap chosen among K candidates within
   tolerance (1.1x min overlap error) and stitched along a minimum-error boundary cut (dynamic programming).
B7 probabilistic PCA (Tipping & Bishop 1999) on 32x32-downsampled tiles (q=64 components), sampled
   independently and bilinearly upsampled to 64 px: a classical linear-Gaussian generative model.
"""
import numpy as np


def tile_pool(windows, filt):
    tiles = []
    for im in windows:
        for i in range(16):
            for j in range(16):
                t = im[i * 64:(i + 1) * 64, j * 64:(j + 1) * 64]
                if filt(t):
                    tiles.append(t)
    return np.stack(tiles)


def b0_random(pool, n, rng):
    idx = rng.choice(len(pool), n * n, replace=False)
    return assemble(pool[idx], n)


def assemble(tiles, n):
    t = tiles.shape[1]
    return tiles.reshape(n, n, t, t, 3).swapaxes(1, 2).reshape(n * t, n * t, 3)


def _strip_feats(pool, w=4):
    p = pool.astype(np.float32)
    return dict(L=p[:, :, :w].reshape(len(p), -1), R=p[:, :, -w:].reshape(len(p), -1),
                T=p[:, :w].reshape(len(p), -1), B=p[:, -w:].reshape(len(p), -1))


def retrieval(pool, n, rng, K=2000, radiom_weight=0.0, no_repeat=True):
    f = _strip_feats(pool)
    pm = pool.astype(np.float32)
    place = np.full((n, n), -1); used = set()
    for i in range(n):
        for j in range(n):
            cand = rng.choice(len(pool), min(K, len(pool)), replace=False)
            if no_repeat:
                cand = np.array([c for c in cand if c not in used])
            cost = np.zeros(len(cand))
            if j > 0:
                L = place[i, j - 1]
                cost += ((f['L'][cand] - f['R'][L][None]) ** 2).mean(1)
                if radiom_weight:
                    cost += radiom_weight * ((pm[cand][:, :, :8].mean((1, 2)) - pm[L][:, -8:].mean((0, 1))) ** 2).mean(1)
            if i > 0:
                U = place[i - 1, j]
                cost += ((f['T'][cand] - f['B'][U][None]) ** 2).mean(1)
                if radiom_weight:
                    cost += radiom_weight * ((pm[cand][:, :8].mean((1, 2)) - pm[U][-8:].mean((0, 1))) ** 2).mean(1)
            k = int(cand[np.argmin(cost)]) if (i or j) else int(cand[0])
            place[i, j] = k; used.add(k)
    return assemble(pool[place.ravel()], n)


def _min_cut_vertical(err):
    """err: (H, w) overlap error; returns mask (H,w) True where the NEW patch is used (right of the cut)."""
    H, w = err.shape
    E = err.copy(); back = np.zeros((H, w), int)
    for y in range(1, H):
        for x in range(w):
            lo, hi = max(0, x - 1), min(w, x + 2)
            k = np.argmin(E[y - 1, lo:hi]) + lo
            back[y, x] = k; E[y, x] += E[y - 1, k]
    path = np.zeros(H, int); path[-1] = int(np.argmin(E[-1]))
    for y in range(H - 1, 0, -1):
        path[y - 1] = back[y, path[y]]
    m = np.zeros((H, w), bool)
    for y in range(H):
        m[y, path[y]:] = True
    return m


def quilting(pool, n, rng, ov=8, K=1500, tol=0.1):
    """Efros-Freeman quilting with 64-px blocks and 8-px overlap. Output side = n*(64-ov)+ov px."""
    B = 64; step = B - ov; S = n * step + ov
    out = np.zeros((S, S, 3), np.float32); P = pool.astype(np.float32)
    for i in range(n):
        for j in range(n):
            y, x = i * step, j * step
            cand = rng.choice(len(P), min(K, len(P)), replace=False)
            if i == 0 and j == 0:
                out[y:y + B, x:x + B] = P[cand[0]]; continue
            cost = np.zeros(len(cand))
            if j > 0:
                cost += ((P[cand][:, :, :ov] - out[y:y + B, x:x + ov][None]) ** 2).mean((1, 2, 3))
            if i > 0:
                cost += ((P[cand][:, :ov] - out[y:y + ov, x:x + B][None]) ** 2).mean((1, 2, 3))
            ok = np.flatnonzero(cost <= cost.min() * (1 + tol))
            patch = P[cand[rng.choice(ok)]]
            mask = np.ones((B, B), bool)
            if j > 0:
                e = ((patch[:, :ov] - out[y:y + B, x:x + ov]) ** 2).sum(-1)
                mask[:, :ov] &= _min_cut_vertical(e)
            if i > 0:
                e = ((patch[:ov] - out[y:y + ov, x:x + B]) ** 2).sum(-1)
                mask[:ov, :] &= _min_cut_vertical(e.T).T
            region = out[y:y + B, x:x + B]
            out[y:y + B, x:x + B] = np.where(mask[..., None], patch, region)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


class PPCA:
    def __init__(self, q=64, size=32):
        self.q, self.s = q, size

    def fit(self, pool):
        from PIL import Image
        X = np.stack([np.asarray(Image.fromarray(t).resize((self.s, self.s), Image.BILINEAR)) for t in pool]).reshape(len(pool), -1).astype(np.float64)
        self.mu = X.mean(0); Xc = X - self.mu
        U, Sv, Vt = np.linalg.svd(Xc, full_matrices=False)
        lam = Sv ** 2 / (len(X) - 1); d = X.shape[1]
        self.sigma2 = lam[self.q:].mean()
        self.W = Vt[:self.q].T * np.sqrt(np.maximum(lam[:self.q] - self.sigma2, 0))
        return self

    def sample(self, n, rng):
        from PIL import Image
        z = rng.standard_normal((n, self.q))
        X = self.mu + z @ self.W.T + np.sqrt(self.sigma2) * rng.standard_normal((n, self.W.shape[0]))
        X = np.clip(X, 0, 255).reshape(n, self.s, self.s, 3).astype(np.uint8)
        return np.stack([np.asarray(Image.fromarray(x).resize((64, 64), Image.BILINEAR)) for x in X])
