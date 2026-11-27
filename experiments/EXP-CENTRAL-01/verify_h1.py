"""H1 check: under pure permutations (C2,D4,D8,B,E) the multiset of 64-px tiles is identical to A, so ANY
statistic of the tile set (FID, KID, IS, precision/recall, histogram validator) is identical. Verified by
sorted SHA1 hashes per window, and numerically by computing FID on features of A vs. a permuted copy."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from run import conditions, T  # noqa: E402
from geocoh.data import manifest, load_window, load_landcover  # noqa: E402
from geocoh import metrics  # noqa: E402

res = {}
conf = [r for r in manifest() if r['split'] == 'confirm']
for wi, r in enumerate(conf):
    conds, _ = conditions(load_window(r), load_landcover(r), np.random.default_rng(wi))
    h = {c: sorted(hashlib.sha1(x.tobytes()).hexdigest() for x in metrics.crops(im, T)) for c, (im, _) in conds.items()}
    res[r['window_id']] = {c: h[c] == h['A'] for c in h}
# numerical: features of A tiles vs the same features permuted
img = load_window(conf[0]); a = metrics.crops(img, T)
fa = metrics.inception_features(a)
perm = np.random.default_rng(0).permutation(len(a))
fp = metrics.inception_features(a[perm])
ref = metrics.inception_features(metrics.crops(load_window(conf[1]), T))
out = dict(multiset_equal_by_condition={c: all(v[c] for v in res.values()) for c in next(iter(res.values()))},
           fid_A=metrics.fid_from_feats(ref, fa), fid_perm=metrics.fid_from_feats(ref, fp))
out['abs_diff'] = abs(out['fid_A'] - out['fid_perm'])
json.dump(out, open(HERE / 'results' / 'h1_verification.json', 'w'), indent=1)
print(out)
