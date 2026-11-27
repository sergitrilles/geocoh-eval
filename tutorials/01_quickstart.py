"""Tutorial 1 - What do the metrics detect? (runs on CPU in about a minute, no download)

1. Load a synthetic landscape with known organisation (examples/synthetic, created by make_synthetic.py).
2. Build the permutation-controlled conditions of the paper from it (A, A-flip, C2, D4, D8, B, E, F).
3. Compute edge, organisation and semantic statistics for every condition.
4. Read the table: seam ratios react to edges (A-flip, B), Moran's I reacts to organisation (C2...B, E) but
   NOT to the seam-only control A-flip, and blending (F) makes seams smoother than natural boundaries.

Usage:  python tutorials/01_quickstart.py
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from geocoh.evaluate import make_controls, evaluate_map  # noqa: E402

SYN = ROOT / 'examples' / 'synthetic'
if not (SYN / 'scene_00.png').exists():
    sys.path.insert(0, str(ROOT / 'examples'))
    import make_synthetic  # noqa: E402
    make_synthetic.main()

TILE = 64
rows = {}
for k in range(4):
    img = np.asarray(Image.open(SYN / f'scene_{k:02d}.png').convert('RGB'))
    lc = np.asarray(Image.open(SYN / f'scene_{k:02d}_lc.png'))
    for name, (im, l) in make_controls(img, tile=TILE, seed=k, landcover=lc).items():
        rows.setdefault(name, []).append(evaluate_map(im, TILE, l))

cols = [('ratio_L1', 'seam L1 ratio'), ('ratio_border_ssim', 'border SSIM ratio'), ('moran_tile', "Moran's I"),
        ('ratio_sem_mismatch', 'semantic mismatch ratio')]
print(f"{'condition':<10}" + ''.join(f'{c[1]:>26}' for c in cols))
for name, rs in rows.items():
    print(f'{name:<10}' + ''.join(f"{np.mean([r[k] for r in rs]):>26.3f}" for k, _ in cols))
print("\nExpected: seam ratios ~1 for A and >1 for permutations and A-flip; Moran's I identical for A and A-flip"
      "\nand falling from A to B; F has seam ratios below 1 (smoother than natural boundaries).")
