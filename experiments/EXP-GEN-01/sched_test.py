"""Pilot (not confirmatory): does a near-zero terminal-SNR schedule (cos^2) remove the random-colour failure?
Compares samples of M1 trained with the original schedule (25k-step checkpoint) and with cos^2 (20k steps)."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen  # noqa: E402

out = {}
bank = gen.WindowBank('train')
tr = torch.stack([bank.W[k][:, i * 64:(i + 1) * 64, j * 64:(j + 1) * 64] for k, i, j in bank.valid[::25]])
to8 = lambda x: (x + 1) * 127.5
def stats(x):
    m = to8(x).mean((2, 3)).cpu().numpy()
    tm = to8(tr).mean((2, 3)).cpu().numpy()
    # distance of each sample's mean colour to the nearest real tile mean colour
    d = np.sqrt(((m[:, None] - tm[None]) ** 2).sum(-1)).min(1)
    return dict(mean_RGB=m.mean(0).round(1).tolist(), share_B_gt_R=float(np.mean(m[:, 2] > m[:, 0])),
                median_dist_to_nearest_real_colour_DN=float(np.median(d)), p90=float(np.percentile(d, 90)))
out['real'] = stats(tr[:256]); out['real']['median_dist_to_nearest_real_colour_DN'] = None
imgs = {}
for sched, step in (('orig', 25000), ('cos2', None)):
    gen.SCHED = sched
    m = gen.load('M1', step)
    g = torch.Generator(device=gen.DEV).manual_seed(3)
    x = gen.sample_tiles(m, 128, None, 1000, g)
    out[sched] = stats(x); imgs[sched] = x
    print(sched, out[sched], flush=True)
import PIL.Image as I
row = torch.cat([torch.cat(list(v[:10]), 2) for v in (tr[:10], imgs['orig'], imgs['cos2'])], 1)
I.fromarray(to8(row).clamp(0, 255).permute(1, 2, 0).byte().cpu().numpy()).save(HERE / 'runs' / 'sched_test.png')
json.dump(out, open(HERE / 'runs' / 'sched_test.json', 'w'), indent=1)
