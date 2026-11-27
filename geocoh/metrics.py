r"""
Metric suite. Every metric is computed on an assembled image I (H x W x 3, uint8, 10 m pixels) with a known
tile size t (seams at multiples of t). Notation: Y = luminance 0.299R+0.587G+0.114B (DN).
For every *boundary* statistic S_seam we also compute the identical statistic S_int on pixel pairs at the
tile mid-lines (x = k t + t/2), which are natural, non-seam boundaries of the same image; the reported
ratio  rho = S_seam / S_int  is therefore ~1 for real continuous imagery (natural variability reference).

LOCAL (seam-level; region = pixel pairs straddling a boundary; channels RGB averaged unless stated)
  seam_L1   = mean |I(x-1) - I(x)|                                [DN]
  seam_L2   = sqrt(mean (I(x-1) - I(x))^2)                        [DN]
  grad_disc = mean |D(x) - (D(x-1)+D(x+1))/2|, D(x)=I(x)-I(x-1)   [DN/px]  (second-difference excess)
  border_ssim = SSIM(Y strip [x-w,x) mirrored, Y strip [x,x+w)), w=8, win 7, data_range 255   [-]
  xcorr     = Pearson corr(Y(x-1), Y(x)) over all straddling pairs [-]
  radiom_disc = mean |mean_RGB(strip_left,w) - mean_RGB(strip_right,w)| per 8-px segment [DN]
  texture_disc = mean |sd(Y patch_left 8x8) - sd(Y patch_right 8x8)|  [DN]
ORGANISATION (between-tile; insensitive to pixel seams because it uses tile means only)
  moran_tile = Moran's I of tile-mean Y on the n x n grid, rook weights   [-]
  vario_tile(h) = 0.5 mean (Ybar_k - Ybar_{k+h})^2, h = 1..n/2 tiles (rows+cols) [DN^2]
  vario_px(h)   = same on pixels, h in {1,..,256} px                      [DN^2]
SEMANTIC / TOPOLOGICAL (ESA WorldCover classes C, re-arranged with the tiles)
  sem_mismatch = P(C(x-1) != C(x)) on straddling pairs (ratio to interior reported)
  like_adj_tile = share of rook-adjacent tile pairs with equal dominant class
  n_patches, mean_patch_px, edge_density (8-connectivity, per class then summed)
  comp_<c>     = number of connected components of class c (water 80, built-up 50, tree 10)
"""
import numpy as np
from scipy import ndimage

WC_CLASSES = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]


def lum(img):
    f = img.astype(np.float32)
    return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]


def _pairs(img, t, offset):
    """Return (left, right) arrays of pixel columns/rows straddling boundaries at x = k t + offset."""
    H, W = img.shape[:2]
    xs = [x for x in range(offset, W, t) if 2 <= x <= W - 2]
    ys = [y for y in range(offset, H, t) if 2 <= y <= H - 2]
    return xs, ys


def boundary_stats(img, t, offset, w=8):
    from skimage.metrics import structural_similarity as ssim
    f = img.astype(np.float32); Y = lum(img)
    xs, ys = _pairs(img, t, offset)
    l1, l2, gd, xa, xb, rd, td, ss = [], [], [], [], [], [], [], []
    for axis, pos in ((1, xs), (0, ys)):
        F = f if axis == 1 else f.transpose(1, 0, 2)
        Yy = Y if axis == 1 else Y.T
        for x in pos:
            a, b = F[:, x - 1], F[:, x]
            d = a - b
            l1.append(np.abs(d).mean()); l2.append((d ** 2).mean())
            Dx = F[:, x] - F[:, x - 1]; Dl = F[:, x - 1] - F[:, x - 2]; Dr = F[:, x + 1] - F[:, x]
            gd.append(np.abs(Dx - (Dl + Dr) / 2).mean())
            xa.append(Yy[:, x - 1]); xb.append(Yy[:, x])
            if x - w >= 0 and x + w <= F.shape[1]:
                L = F[:, x - w:x]; R = F[:, x:x + w]
                segL = L.reshape(-1, 8, w, 3).mean((1, 2)); segR = R.reshape(-1, 8, w, 3).mean((1, 2))
                rd.append(np.abs(segL - segR).mean())
                YL = Yy[:, x - w:x].reshape(-1, 8, w); YR = Yy[:, x:x + w].reshape(-1, 8, w)
                td.append(np.abs(YL.std((1, 2)) - YR.std((1, 2))).mean())
                ss.append(ssim(Yy[:, x - w:x][:, ::-1], Yy[:, x:x + w], data_range=255, win_size=7))
    xa = np.concatenate(xa); xb = np.concatenate(xb)
    return dict(L1=float(np.mean(l1)), L2=float(np.sqrt(np.mean(l2))), grad_disc=float(np.mean(gd)),
                xcorr=float(np.corrcoef(xa, xb)[0, 1]), radiom_disc=float(np.mean(rd)),
                texture_disc=float(np.mean(td)), border_ssim=float(np.mean(ss)))


def seam_metrics(img, t):
    s = boundary_stats(img, t, 0 if False else t)  # seams at k t (k>=1)
    i = boundary_stats(img, t, t // 2)
    out = {f'seam_{k}': v for k, v in s.items()}
    out.update({f'int_{k}': v for k, v in i.items()})
    for k in s:
        out[f'ratio_{k}'] = s[k] / i[k] if i[k] != 0 else np.nan
    return out


def tile_means(img, t):
    Y = lum(img); n = Y.shape[0] // t
    return Y[:n * t, :n * t].reshape(n, t, n, t).mean((1, 3))


def moran_rook(G):
    z = G - G.mean()
    num = (z[:, 1:] * z[:, :-1]).sum() + (z[1:] * z[:-1]).sum()
    wsum = z[:, 1:].size + z[1:].size
    return float((G.size / wsum) * num / (z ** 2).sum()) if (z ** 2).sum() > 0 else np.nan


def variogram(G, lags):
    out = []
    for h in lags:
        d = np.concatenate([(G[:, h:] - G[:, :-h]).ravel(), (G[h:] - G[:-h]).ravel()])
        out.append(0.5 * float(np.mean(d ** 2)))
    return out


def organisation_metrics(img, t):
    G = tile_means(img, t); n = G.shape[0]
    Y = lum(img)
    tl = list(range(1, n // 2 + 1)); pl = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    return dict(moran_tile=moran_rook(G), vario_tile=variogram(G, tl), vario_tile_lags=tl,
                vario_px=variogram(Y, pl), vario_px_lags=pl)


def semantic_metrics(lc, t):
    if lc is None:
        return {}
    out = {}
    H, W = lc.shape
    for name, off in (('seam', t), ('int', t // 2)):
        mism = []
        for x in range(off, W, t):
            if 1 <= x < W:
                mism.append(np.mean(lc[:, x - 1] != lc[:, x]))
        for y in range(off, H, t):
            if 1 <= y < H:
                mism.append(np.mean(lc[y - 1] != lc[y]))
        out[f'{name}_sem_mismatch'] = float(np.mean(mism))
    out['ratio_sem_mismatch'] = out['seam_sem_mismatch'] / max(out['int_sem_mismatch'], 1e-9)
    n = H // t
    g = lc[:n * t, :n * t].reshape(n, t, n, t).swapaxes(1, 2).reshape(n, n, -1)
    dom = np.array([[np.bincount(g[i, j], minlength=256).argmax() for j in range(n)] for i in range(n)])
    out['like_adj_tile'] = float(np.mean(np.concatenate([(dom[:, 1:] == dom[:, :-1]).ravel(), (dom[1:] == dom[:-1]).ravel()])))
    st8 = np.ones((3, 3))
    npatch, sizes = 0, []
    for c in WC_CLASSES:
        lab, k = ndimage.label(lc == c, structure=st8)
        if k:
            npatch += k; sizes += list(np.bincount(lab.ravel())[1:])
        if c in (10, 50, 80):
            out[f'comp_{c}'] = int(k)
    out['n_patches'] = int(npatch)
    out['mean_patch_px'] = float(np.mean(sizes)) if sizes else np.nan
    e = np.mean(lc[:, 1:] != lc[:, :-1]) + np.mean(lc[1:] != lc[:-1])
    out['edge_density'] = float(e / 2)
    for c in WC_CLASSES:
        out[f'prop_{c}'] = float(np.mean(lc == c))
    return out


# ---------------------------------------------------------------- set-level perceptual metrics
_INC = None


def inception():
    global _INC
    if _INC is None:
        import torch
        from pytorch_fid.inception import InceptionV3
        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        _INC = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).eval().to(dev)
        torch.set_num_threads(20)
    return _INC


def inception_features(images, bs=64):
    """images: (N,h,w,3) uint8. Same preprocessing as pytorch-fid 0.3.0: [0,1] -> bilinear resize to 299
    inside InceptionV3 (resize_input=True) -> normalise to [-1,1]."""
    import torch
    m = inception(); feats = []
    with torch.no_grad():
        for i in range(0, len(images), bs):
            x = torch.from_numpy(np.ascontiguousarray(images[i:i + bs])).permute(0, 3, 1, 2).float() / 255.
            x = x.to(next(m.parameters()).device)
            feats.append(m(x)[0].squeeze(-1).squeeze(-1).float().cpu().numpy().astype(np.float64))
    return np.concatenate(feats)


def fid_from_feats(f1, f2):
    from pytorch_fid.fid_score import calculate_frechet_distance
    return float(calculate_frechet_distance(f1.mean(0), np.cov(f1, rowvar=False), f2.mean(0), np.cov(f2, rowvar=False)))


def kid_from_feats(f1, f2, n_sub=50, sub=1000, seed=0):
    """Unbiased KID (Binkowski et al. 2018), cubic polynomial kernel, mean over subsets."""
    rng = np.random.default_rng(seed); d = f1.shape[1]; vals = []
    m = min(sub, len(f1), len(f2))
    for _ in range(n_sub):
        x = f1[rng.choice(len(f1), m, replace=False)]; y = f2[rng.choice(len(f2), m, replace=False)]
        kxx = (x @ x.T / d + 1) ** 3; kyy = (y @ y.T / d + 1) ** 3; kxy = (x @ y.T / d + 1) ** 3
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean())
    return float(np.mean(vals)), float(np.std(vals))


def crops(img, s, offset=0):
    H, W = img.shape[:2]
    return np.stack([img[y:y + s, x:x + s] for y in range(offset, H - s + 1, s) for x in range(offset, W - s + 1, s)])
