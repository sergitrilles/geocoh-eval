"""Generate the small synthetic test dataset used by the tutorials and tests (no download needed).

Each synthetic 'landscape' is a 512x512 RGB image with a KNOWN spatial organisation: a smooth Gaussian random
field (correlation range `range_px`) controls brightness and a two-colour 'land cover', plus fine texture.
A matching land-cover map (classes 20 = shrubland, 30 = grassland, WorldCover codes) is written alongside.

Usage:  python examples/make_synthetic.py            # writes examples/synthetic/*.png
Outputs: examples/synthetic/scene_XX.png (RGB) and examples/synthetic/scene_XX_lc.png (land cover), XX = 00..11
"""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

OUT = Path(__file__).resolve().parent / 'synthetic'


def scene(seed, size=512, range_px=60):
    rng = np.random.default_rng(seed)
    field = gaussian_filter(rng.standard_normal((size, size)), range_px / 2, mode='wrap')
    field = (field - field.mean()) / field.std()
    texture = gaussian_filter(rng.standard_normal((size, size)), 1.2)
    lc = np.where(field > 0.3, 20, 30).astype(np.uint8)
    base = np.where(lc[..., None] == 20, np.array([150, 120, 90]), np.array([175, 150, 115])).astype(np.float32)
    img = base + 18 * field[..., None] + 10 * texture[..., None] * np.array([1.0, 0.9, 0.8])
    return np.clip(img, 0, 255).astype(np.uint8), lc


def main(n=12):
    OUT.mkdir(parents=True, exist_ok=True)
    for k in range(n):
        img, lc = scene(k)
        Image.fromarray(img).save(OUT / f'scene_{k:02d}.png')
        Image.fromarray(lc).save(OUT / f'scene_{k:02d}_lc.png')
    print(f'wrote {n} scenes to {OUT}')


if __name__ == '__main__':
    main()
