"""Pilot (not confirmatory): colour fidelity of samples for parameterisation x schedule (20k-step pilots + 150k eps)."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen  # noqa: E402

bank = gen.WindowBank('train')
tr = torch.stack([bank.W[k][:, i * 64:(i + 1) * 64, j * 64:(j + 1) * 64] for k, i, j in bank.valid[::25]])
to8 = lambda x: (x + 1) * 127.5
tm = to8(tr).mean((2, 3)).cpu().numpy()


def stats(x):
    m = to8(x).mean((2, 3)).cpu().numpy()
    d = np.sqrt(((m[:, None] - tm[None]) ** 2).sum(-1)).min(1)
    return dict(mean_RGB=m.mean(0).round(1).tolist(), sd_RGB=m.std(0).round(1).tolist(), share_B_gt_R=float(np.mean(m[:, 2] > m[:, 0])),
                median_colour_dist_DN=float(np.median(d)), frac_saturated_px=float((x.abs() > 0.98).float().mean()))


out = {'real': stats(tr[:256])}; imgs = [tr[:10]]
for param, sched in (('eps', 'orig'), ('v', 'orig'), ('v', 'cos2')):
    gen.PARAM, gen.SCHED, gen.CLIP_X0 = param, sched, True
    try:
        m = gen.load('M1')
    except Exception as e:
        print('skip', param, sched, e); continue
    g = torch.Generator(device=gen.DEV).manual_seed(3)
    x = gen.sample_tiles(m, 128, None, 1000, g)
    out[f'{param}_{sched}'] = stats(x); imgs.append(x[:10])
    print(param, sched, out[f'{param}_{sched}'], flush=True)
import PIL.Image as I
row = torch.cat([torch.cat(list(v), 2) for v in imgs], 1)
I.fromarray(to8(row).clamp(0, 255).permute(1, 2, 0).byte().cpu().numpy()).save(HERE / 'runs' / 'vpilot_test.png')
json.dump(out, open(HERE / 'runs' / 'vpilot_test.json', 'w'), indent=1)
