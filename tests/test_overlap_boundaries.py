"""Overlapping tiles: boundaries must be measured where newly generated content starts (v1.0.2).

When tiles of t px are written at a stride of t - ov px and the first ov px of every new tile are copied from the
pixels already there (aligned overlap conditioning, EXP-GEN-01/gen.py), pixel pairs at multiples of the stride lie
inside the previous tile; the boundaries between tiles lie ov px later. Measuring seams at the stride hides them.
Run with:  python -m pytest -q tests
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'examples'))
from geocoh import metrics  # noqa: E402
from geocoh.evaluate import make_controls  # noqa: E402
import make_synthetic  # noqa: E402

T, OV, N = 64, 8, 8


def _overlap_mosaic(tiles):
    step = T - OV; S = N * step + OV
    M = np.zeros((S, S, 3), np.uint8)
    for r in range(N):
        for c in range(N):
            y, x = r * step, c * step
            tile = tiles[r * N + c].copy()
            if r > 0:
                tile[:OV, :] = M[y:y + OV, x:x + T]
            if c > 0:
                tile[:, :OV] = M[y:y + T, x:x + OV]
            M[y:y + T, x:x + T] = tile
    return M


def test_overlap_seams_are_hidden_at_the_stride_and_visible_after_the_copied_band():
    img, _ = make_synthetic.scene(0)
    shuffled = make_controls(img, T, seed=0)['B']                       # tiles from unrelated positions
    tiles = shuffled[:N * T, :N * T].reshape(N, T, N, T, 3).swapaxes(1, 2).reshape(N * N, T, T, 3)
    M = _overlap_mosaic(tiles)
    nominal = metrics.seam_metrics(M, T - OV)['ratio_L1']                # pairs at multiples of 56 px
    true = metrics.seam_metrics(M[OV:, OV:], T - OV)['ratio_L1']         # pairs 8 px later
    assert abs(nominal - 1) < 0.25, nominal
    assert true > 1.5 * nominal, (true, nominal)
