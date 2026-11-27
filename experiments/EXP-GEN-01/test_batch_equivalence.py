"""Vectorised WindowBank.batch == per-sample context_from_canvas (the function also used at map generation)."""
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen  # noqa: E402

bank = gen.WindowBank('train')
rng = np.random.default_rng(0)
x, c = bank.batch(rng, 64, True, uncond_p=0.0)
rng = np.random.default_rng(0)
sel = [bank.valid[rng.integers(len(bank.valid))] for _ in range(64)]
mx = 0.0
for b, (k, i, j) in enumerate(sel):
    cc, mm = gen.context_from_canvas(bank.W[k], i, j, rng=None)
    ref = torch.cat([cc, mm], 0)
    mx = max(mx, float((ref - c[b]).abs().max()))
    assert torch.equal(x[b], bank.W[k][:, i * 64:(i + 1) * 64, j * 64:(j + 1) * 64])
print('max abs diff vectorised vs reference context:', mx)
assert mx < 1e-5
print('PASS')
