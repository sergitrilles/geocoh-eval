"""
Land-cover proxy classifier: maps RGB imagery to ESA WorldCover classes so that synthetic maps (which have no
WorldCover) receive the same semantic treatment as real ones. Per-pixel features: RGB, Lab, local mean and SD
of luminance at 3, 9 and 27 px (box filters). Classifier: sklearn HistGradientBoostingClassifier trained on
a stratified pixel subsample of the TRAIN split; accuracy reported on CONFIRM and OOD splits against WorldCover.
The proxy is applied identically to real and generated maps; its errors are part of the measurement.
"""
import numpy as np
from scipy.ndimage import uniform_filter


def pixel_features(img):
    f = img.astype(np.float32) / 255.
    Y = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
    feats = [f[..., 0], f[..., 1], f[..., 2], Y, f[..., 0] - f[..., 1], f[..., 2] - f[..., 1]]
    for s in (3, 9, 27):
        m = uniform_filter(Y, s); m2 = uniform_filter(Y * Y, s)
        feats += [m, np.sqrt(np.maximum(m2 - m * m, 0))]
        for c in range(3):
            feats.append(uniform_filter(f[..., c], s))
    return np.stack(feats, -1).reshape(-1, len(feats))


def train_proxy(imgs, lcs, n_per_img=6000, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    rng = np.random.default_rng(seed); X, y = [], []
    for im, lc in zip(imgs, lcs):
        F = pixel_features(im); L = lc.ravel()
        keep = np.flatnonzero(L > 0)
        idx = rng.choice(keep, min(n_per_img, len(keep)), replace=False)
        X.append(F[idx]); y.append(L[idx])
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed)
    clf.fit(np.concatenate(X), np.concatenate(y))
    return clf


def predict(clf, img):
    return clf.predict(pixel_features(img)).reshape(img.shape[:2]).astype(np.uint8)
