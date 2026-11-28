"""Per-mosaic statistics for the benchmark arms whose rows are missing from EXP-BENCH-01/results/per_map.csv:
M8 (context + aligned overlap) and the training seeds ts1/ts2 of M1 and M3. Committee revision, 2026-11-27.

Uses exactly the per-mosaic code of EXP-BENCH-01/bench.py (per_map(), same proxy classifier trained on the train
split with seed 0, same strides). The mosaics were copied from the GPU workspace (EXP-GEN-01/runs/*.npy).
Before computing the new rows it recomputes rows already in per_map.csv (REAL_calib maps 0-7, M3_context maps 0-3)
and reports the largest absolute difference, as a reproducibility check.
Writes EXP-BENCH-01/results/per_map_extra.csv (M8) and per_map_seeds.csv (ts1/ts2), the file names that
manuscript_v2/make_figures.py already looks for. per_map.csv is not modified.
"""
import csv, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'experiments' / 'EXP-BENCH-01'))
import bench  # noqa: E402
from geocoh import landcover_proxy as lcp  # noqa: E402
from geocoh.data import manifest, load_window, load_landcover  # noqa: E402

RES = ROOT / 'experiments' / 'EXP-BENCH-01' / 'results'
GEN = ROOT / 'experiments' / 'EXP-GEN-01' / 'runs'
t0 = time.time()
rows = manifest()
train = [r for r in rows if r['split'] == 'train']
clf = lcp.train_proxy([load_window(r) for r in train], [load_landcover(r) for r in train])
print('proxy trained', f'{time.time() - t0:.0f}s', flush=True)

# reproducibility check against existing rows
REF = Path(sys.argv[1]) if len(sys.argv) > 1 else RES / 'per_map.csv'   # per_map.csv behind Table 5
print('reference rows from', REF, flush=True)
old = list(csv.DictReader(open(REF)))
def old_row(method, k):
    return next(r for r in old if r['method'] == method and int(r['map']) == k)
calib = bench.real_maps('calib')
m3 = np.load(GEN / 'maps_M3_g8_s0_cos2_v.npy')[:4]
worst = 0.0; worst_key = None; check = []
for method, items, st in [('REAL_calib', [(calib[k][0], calib[k][1]) for k in range(8)], 64),
                          ('M3_context', [(m, None) for m in m3], 64)]:
    for k, (im, lc) in enumerate(items):
        new = bench.per_map(im, st, lc, clf); ref = old_row(method, k)
        check.append(dict(method=method, map=k, stride=st, **new))
        for key, v in new.items():
            if ref.get(key) not in (None, ''):
                d = abs(float(v) - float(ref[key])) / max(1e-9, abs(float(ref[key])))
                if d > worst: worst, worst_key = d, (method, k, key)
print('reproducibility: max relative difference vs', REF.name, '=', worst, worst_key, flush=True)
with open(RES / 'check_rows.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(check[0].keys())); w.writeheader(); w.writerows(check)

SUF = '_cos2_v'
todo = {'per_map_extra.csv': {'M8_context_plus_aligned_overlap': (f'maps_overlap_aligned_M3_g8_s0{SUF}.npy', 56)},
        'per_map_seeds.csv': {'B5_M1_independent_ts1': (f'maps_M1_g8_s0_ts1{SUF}.npy', 64), 'M3_context_ts1': (f'maps_M3_g8_s0_ts1{SUF}.npy', 64),
                              'B5_M1_independent_ts2': (f'maps_M1_g8_s0_ts2{SUF}.npy', 64), 'M3_context_ts2': (f'maps_M3_g8_s0_ts2{SUF}.npy', 64)}}
for out, gens in todo.items():
    per = []
    for name, (fn, st) in gens.items():
        if not (GEN / fn).exists():
            print('MISSING', fn); continue
        mp = np.load(GEN / fn)[:bench.NMAP]
        for k, m in enumerate(mp):
            rec = dict(method=name, map=k, stride=st); rec.update(bench.per_map(m, st, None, clf)); per.append(rec)
        print('metrics', name, mp.shape, f'{time.time() - t0:.0f}s', flush=True)
    if per:
        keys = []
        for p in per: keys += [k for k in p if k not in keys]
        with open(RES / out, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(per)
        print('written', RES / out)
