"""Find the scikit-learn version that reproduces the stored proxy-classifier accuracy (landcover_proxy_accuracy.json)."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import sklearn
from geocoh import landcover_proxy as lcp
from geocoh.data import manifest, load_window, load_landcover
train = [r for r in manifest() if r['split'] == 'train']
clf = lcp.train_proxy([load_window(r) for r in train], [load_landcover(r) for r in train])
a = n = 0
for r in [r for r in manifest() if r['split'] == 'confirm']:
    p = lcp.predict(clf, load_window(r)); t = load_landcover(r); m = t > 0
    a += (p[m] == t[m]).sum(); n += m.sum()
ref = json.load(open(ROOT / 'experiments/EXP-BENCH-01/results/landcover_proxy_accuracy.json'))['confirm']
print('sklearn', sklearn.__version__, 'numpy', np.__version__, 'acc', float(a / n), 'stored', ref, 'MATCH' if abs(float(a / n) - ref) < 1e-9 else 'differs')
