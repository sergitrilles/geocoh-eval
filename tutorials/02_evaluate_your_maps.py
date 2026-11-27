"""Tutorial 2 - Evaluate your own generated maps against real maps.

Put your generated maps and real reference maps (RGB PNG, square, side a multiple of the tile size) in two
folders and run:

    python tutorials/02_evaluate_your_maps.py --generated path/to/generated --reference path/to/real --tile 64

Without arguments, the script uses the synthetic scenes as 'real' maps and a fully shuffled version of other
synthetic scenes as 'generated' maps, so that you can see what a failing candidate looks like.

Output: a table of KS tests per statistic (D, p, medians) and, with --set_metrics, FID/KID on 64-px and
256-px crops. Always compare with a real-versus-real control (--reference split in two halves, --control).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from geocoh.evaluate import make_controls, evaluate_map, compare_to_reference, set_distance  # noqa: E402


def load(folder):
    files = sorted(p for p in Path(folder).glob('*.png') if not p.stem.endswith('_lc'))
    return [np.asarray(Image.open(p).convert('RGB')) for p in files]


ap = argparse.ArgumentParser()
ap.add_argument('--generated'); ap.add_argument('--reference'); ap.add_argument('--tile', type=int, default=64)
ap.add_argument('--set_metrics', action='store_true', help='also compute FID/KID (downloads InceptionV3 weights)')
ap.add_argument('--control', action='store_true', help='also run a real-versus-real control (reference halves)')
a = ap.parse_args()

if a.generated and a.reference:
    gen, ref = load(a.generated), load(a.reference)
else:
    syn = ROOT / 'examples' / 'synthetic'
    if not (syn / 'scene_00.png').exists():
        sys.path.insert(0, str(ROOT / 'examples')); import make_synthetic; make_synthetic.main()  # noqa: E401,E702
    allm = load(syn)
    ref = allm[:6]
    gen = [make_controls(im, a.tile, seed=k)['B'] for k, im in enumerate(allm[6:])]
    print('demo mode: reference = 6 synthetic scenes, candidate = 6 fully shuffled scenes\n')

G = [evaluate_map(im, a.tile) for im in gen]; R = [evaluate_map(im, a.tile) for im in ref]
rep = compare_to_reference(G, R)
print(f"{'statistic':<20}{'D':>7}{'p':>10}{'median cand.':>15}{'median ref.':>14}  verdict")
for s, v in rep.items():
    print(f"{s:<20}{v['D']:>7.2f}{v['p']:>10.1e}{v['median_candidate']:>15.3f}{v['median_reference']:>14.3f}  "
          + ('indistinguishable' if v['indistinguishable'] else 'DIFFERENT'))
if a.control and len(R) >= 4:
    h = len(R) // 2
    print('\nreal-versus-real control:', {s: round(v['D'], 2) for s, v in compare_to_reference(R[:h], R[h:]).items()})
if a.set_metrics:
    for c in (64, 256):
        print(f'\nset metrics on {c}-px crops:', set_distance(gen, ref, crop=c))
