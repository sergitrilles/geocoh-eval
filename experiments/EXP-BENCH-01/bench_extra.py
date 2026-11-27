"""Adds M8 (context + aligned overlap) to the seed-0 benchmark without rerunning everything:
per-map metrics with the SAME land-cover proxy (deterministic retraining; accuracy must equal
landcover_proxy_accuracy.json) and a set-level sub-benchmark (KID/FD vs one shared calib reference sample) for
REAL_confirm, M2, M3 and M8, so these four are mutually comparable. Outputs: results/per_map_extra.csv,
results/extra_set_metrics.json"""
import csv
import json
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import bench  # noqa: E402
from geocoh import metrics, landcover_proxy as lcp  # noqa: E402
from geocoh.data import manifest, load_window, load_landcover  # noqa: E402

R = HERE / 'results'; GEN = bench.GEN
rows = manifest(); train = [r for r in rows if r['split'] == 'train']
clf = lcp.train_proxy([load_window(r) for r in train], [load_landcover(r) for r in train])
a, n = 0, 0
for r in [r for r in rows if r['split'] == 'confirm']:
    p = lcp.predict(clf, load_window(r)); t = load_landcover(r); m = t > 0; a += (p[m] == t[m]).sum(); n += m.sum()
acc = float(a / n); ref_acc = json.load(open(R / 'landcover_proxy_accuracy.json'))['confirm']
print('proxy acc', acc, 'original run', ref_acc, 'identical' if abs(acc - ref_acc) < 1e-9 else 'DIFFERENT')
M8 = np.load(GEN / 'maps_overlap_aligned_M3_g8_s0_cos2_v.npy')[:bench.NMAP]
per = []
for k, im in enumerate(M8):
    rec = dict(method='M8_context_plus_aligned_overlap', map=k, stride=56); rec.update(bench.per_map(im, 56, None, clf)); per.append(rec)
keys = list(per[0].keys())
with open(R / 'per_map_extra.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(per)
# shared-reference set metrics
rng = np.random.default_rng(123)
cal = bench.real_maps('calib'); conf = bench.real_maps('confirm')
sets = {'REAL_confirm': [m for m, _ in conf],
        'M2_M1_aligned_overlap': list(np.load(GEN / 'maps_overlap_aligned_g8_s0_cos2_v.npy')[:40]),
        'M3_context': list(np.load(GEN / 'maps_M3_g8_s0_cos2_v.npy')[:40]), 'M8_context_plus_aligned_overlap': list(M8)}
out = {'proxy_accuracy_check': [acc, ref_acc]}
for s in (64, 128, 256):
    X = np.concatenate([metrics.crops(m, s) for m, _ in cal]); X = X[rng.choice(len(X), min(1000, len(X)), replace=False)]
    fr = metrics.inception_features(X)
    for name, mp in sets.items():
        Y = np.concatenate([metrics.crops(m, s) for m in mp]); Y = Y[rng.choice(len(Y), min(1000, len(Y)), replace=False)]
        f = metrics.inception_features(Y)
        k, sd = metrics.kid_from_feats(fr, f, sub=min(len(f), len(fr), 1000) // 2)
        out.setdefault(name, {})[f'KID_{s}'] = [k, sd]; out[name][f'FID_{s}'] = metrics.fid_from_feats(fr, f); out[name][f'N_{s}'] = int(len(f))
    print(s, {k: round(v[f'KID_{s}'][0] * 1e3, 1) for k, v in out.items() if isinstance(v, dict)}, flush=True)
json.dump(out, open(R / 'extra_set_metrics.json', 'w'), indent=1)
