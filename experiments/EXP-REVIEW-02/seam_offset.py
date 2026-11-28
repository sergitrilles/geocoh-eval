"""EXP-REVIEW-02: where are the seams of the overlap mosaics?

In EXP-GEN-01/gen.py (generate_maps_overlap), tile (r, c) is written at (56 r, 56 c) and, in the aligned mode, its
first 8 px rows/columns are set exactly to the pixels already generated there. The pixel pairs at x = 56 k therefore
lie inside the previous tile's content, and the boundary between existing and newly generated content is at
x = 56 k + 8. bench.py measured seams at x = 56 k. This script computes the seam L1 ratio (as in geocoh.metrics:
mean absolute RGB difference across a boundary line, divided by the same at the tile mid-lines) at both positions.
Pure numpy. Output: results/seam_offset.json
"""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
GEN = ROOT / 'experiments' / 'EXP-GEN-01' / 'runs'; SUF = '_cos2_v'

def l1_at(img, xs_list):
    f = img.astype(np.float32); out = []
    for F in (f, f.transpose(1, 0, 2)):
        for x in xs_list:
            if 2 <= x <= F.shape[1] - 2:
                out.append(np.abs(F[:, x - 1] - F[:, x]).mean())
    return float(np.mean(out))

def ratio(img, stride, offset):
    W = img.shape[1]
    seams = list(range(stride + offset, W, stride))
    mids = list(range(stride // 2 + offset, W, stride))
    return l1_at(img, seams) / l1_at(img, mids)

res = {}
for name, fn in (('M2_aligned_overlap', f'maps_overlap_aligned_g8_s0{SUF}.npy'),
                 ('M8_context_plus_aligned_overlap', f'maps_overlap_aligned_M3_g8_s0{SUF}.npy'),
                 ('B4_original_overlap', f'maps_overlap_original_g8_s0{SUF}.npy')):
    maps = np.load(GEN / fn)[:40]
    r0 = [ratio(m, 56, 0) for m in maps]; r8 = [ratio(m, 56, 8) for m in maps]
    res[name] = dict(median_ratio_at_56k=float(np.median(r0)), mean_ratio_at_56k=float(np.mean(r0)),
                     median_ratio_at_56k_plus_8=float(np.median(r8)), mean_ratio_at_56k_plus_8=float(np.mean(r8)))
    print(name, {k: round(v, 3) for k, v in res[name].items()})
m1 = np.load(GEN / f'maps_M1_g8_s0{SUF}.npy')[:40]
res['M1_check_stride64'] = float(np.median([ratio(m, 64, 0) for m in m1]))
print('M1 stride 64 (reported 8.65 mean):', round(res['M1_check_stride64'], 3))
(HERE / 'results').mkdir(exist_ok=True)
json.dump(res, open(HERE / 'results' / 'seam_offset.json', 'w'), indent=1)
