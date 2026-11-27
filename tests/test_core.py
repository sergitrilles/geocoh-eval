"""Unit tests of the properties the paper relies on. Run with:  python -m pytest -q tests"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'examples'))
from geocoh import metrics  # noqa: E402
from geocoh.evaluate import make_controls, evaluate_map, compare_to_reference  # noqa: E402
import make_synthetic  # noqa: E402

T = 64


def _scene(k=0):
    return make_synthetic.scene(k)


def test_permutations_preserve_tile_multiset():
    img, _ = _scene()
    c = make_controls(img, T, seed=1)
    tiles = lambda im: sorted(bytes(x) for x in im.reshape(8, T, 8, T, 3).swapaxes(1, 2).reshape(64, -1))
    for name in ('C2', 'D4', 'D8', 'B', 'E'):
        assert tiles(c[name]) == tiles(c['A']), name


def test_seam_only_control_leaves_moran_unchanged():
    img, _ = _scene()
    c = make_controls(img, T, seed=0)
    a, f = metrics.tile_means(c['A'], T), metrics.tile_means(c['A-flip'], T)
    assert np.allclose(a, f, atol=1e-3)
    assert abs(metrics.moran_rook(a.astype(np.float64)) - metrics.moran_rook(f.astype(np.float64))) < 1e-6


def test_seam_ratio_is_about_one_for_contiguous_imagery_and_rises_when_shuffled():
    img, _ = _scene()
    c = make_controls(img, T, seed=0)
    rA, rB = evaluate_map(c['A'], T)['ratio_L1'], evaluate_map(c['B'], T)['ratio_L1']
    assert 0.8 < rA < 1.25
    assert rB > rA


def test_moran_falls_with_permutation_radius():
    img, _ = _scene()
    c = make_controls(img, T, seed=0)
    m = [evaluate_map(c[k], T)['moran_tile'] for k in ('A', 'C2', 'D4', 'B')]
    assert m[0] > m[-1]


def test_blending_makes_seams_smoother_than_edge_matched_mosaic():
    img, _ = _scene()
    c = make_controls(img, T, seed=0)
    assert evaluate_map(c['F'], T)['ratio_L1'] < evaluate_map(c['E'], T)['ratio_L1']


def test_ks_comparison_flags_shuffled_maps():
    real = [evaluate_map(_scene(k)[0], T) for k in range(6)]
    shuf = [evaluate_map(make_controls(_scene(k)[0], T, seed=k)['B'], T) for k in range(6, 12)]
    rep = compare_to_reference(shuf, real, stats=['ratio_L1'])
    assert not rep['ratio_L1']['indistinguishable']
