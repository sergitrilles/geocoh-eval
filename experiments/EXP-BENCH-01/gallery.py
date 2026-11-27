"""Example 8x8-tile maps (512x512 px, about 5 km) for each method, with median statistics.
Output: results/gallery_maps.png"""
import sys, csv
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import bench
R = HERE / 'results'; GEN = bench.GEN; SUF = '_cos2_v'
rows = list(csv.DictReader(open(R / 'per_map.csv'))) + list(csv.DictReader(open(R / 'per_map_extra.csv')))
med = lambda m, k: np.nanmedian([float(r[k]) for r in rows if r['method'] == m and r.get(k) not in ('', None)])
real = [im for im, _ in bench.real_maps('calib')]
ARMS = [('Real (calibration blocks)', 'REAL_calib', None),
        ('Original configuration (ε, cos)', 'M1_original_config_eps_cos', 'maps_M1_g8_s0.npy'),
        ('M1 independent tiles', 'B5_M1_independent', f'maps_M1_g8_s0{SUF}.npy'),
        ('M2 aligned overlap', 'M2_M1_aligned_overlap', f'maps_overlap_aligned_g8_s0{SUF}.npy'),
        ('M3 causal context', 'M3_context', f'maps_M3_g8_s0{SUF}.npy'),
        ('M8 context + overlap', 'M8_context_plus_aligned_overlap', f'maps_overlap_aligned_M3_g8_s0{SUF}.npy')]
IDX = [0, 7, 19, 33]
fig, ax = plt.subplots(len(ARMS), len(IDX), figsize=(2.3 * len(IDX) + 2.6, 2.3 * len(ARMS)))
for i, (lab, key, fn) in enumerate(ARMS):
    maps = real if fn is None else np.load(GEN / fn)
    for j, k in enumerate(IDX):
        a = ax[i, j]; a.imshow(np.asarray(maps[k * (len(maps) // 40) if fn is None else k])); a.set_xticks([]); a.set_yticks([])
    txt = f"{lab}\nseam ratio {med(key, 'ratio_L1'):.2f}\nMoran's I {med(key, 'moran_tile'):.2f}\nvariogram L1 {med(key, 'vario_tile_1'):.0f}"
    ax[i, -1].text(1.05, 0.5, txt, transform=ax[i, -1].transAxes, va='center', fontsize=8.5)
fig.suptitle('Generated 8×8-tile maps (512×512 px ≈ 5.1 km); four maps per method, seed 0, medians over 40 maps', fontsize=10)
plt.tight_layout(rect=(0, 0, 0.86, 0.97)); fig.savefig(R / 'gallery_maps.png', dpi=130); print('ok')
