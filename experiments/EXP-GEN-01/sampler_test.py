"""Pilot (not confirmatory): effect of x0-clipping in the sampler, for both schedules, and context sensitivity of M3."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1]))
import gen  # noqa: E402
from geocoh.data import manifest, load_window  # noqa: E402

bank = gen.WindowBank('train')
tr = torch.stack([bank.W[k][:, i * 64:(i + 1) * 64, j * 64:(j + 1) * 64] for k, i, j in bank.valid[::25]])
to8 = lambda x: (x + 1) * 127.5
tm = to8(tr).mean((2, 3)).cpu().numpy()


def stats(x):
    m = to8(x).mean((2, 3)).cpu().numpy()
    d = np.sqrt(((m[:, None] - tm[None]) ** 2).sum(-1)).min(1)
    sat = float(((x.abs() > 0.98).float().mean()).item())
    return dict(mean_RGB=m.mean(0).round(1).tolist(), share_B_gt_R=float(np.mean(m[:, 2] > m[:, 0])),
                median_colour_dist_DN=float(np.median(d)), frac_saturated_px=sat)


out = {}; imgs = []
r = [r for r in manifest() if r['split'] == 'confirm'][0]
W = (torch.from_numpy(load_window(r).copy()).permute(2, 0, 1).float() / 127.5 - 1).to(gen.DEV)
ctx = torch.stack([torch.cat(gen.context_from_canvas(W, 5 + k // 8, 4 + k % 8), 0) for k in range(64)])
truth = torch.stack([W[:, (5 + k // 8) * 64:(6 + k // 8) * 64, (4 + k % 8) * 64:(5 + k % 8) * 64] for k in range(64)])
for sched, step in (('orig', None), ('cos2', None)):
    gen.SCHED = sched
    for clip in (False, True):
        gen.CLIP_X0 = clip
        m1 = gen.load('M1', step)
        g = torch.Generator(device=gen.DEV).manual_seed(3)
        x = gen.sample_tiles(m1, 64, None, 1000, g)
        out[f'M1_{sched}_clip{int(clip)}'] = stats(x); imgs.append(x[:10])
        print(sched, clip, out[f'M1_{sched}_clip{int(clip)}'], flush=True)
gen.SCHED = 'orig'; gen.CLIP_X0 = True
m3 = gen.load('M3')
g = torch.Generator(device=gen.DEV).manual_seed(5); a = gen.sample_tiles(m3, 64, ctx, 1000, g)
g = torch.Generator(device=gen.DEV).manual_seed(5); b = gen.sample_tiles(m3, 64, torch.zeros_like(ctx), 1000, g)
out['M3_orig_clip1_ctx_vs_zero_MAD_DN'] = float((to8(a) - to8(b)).abs().mean())
out['M3_orig_clip1_colour_err_vs_truth_DN'] = float((to8(a).mean((2, 3)) - to8(truth).mean((2, 3))).abs().mean())
out['M3_orig_clip1_zero_colour_err_vs_truth_DN'] = float((to8(b).mean((2, 3)) - to8(truth).mean((2, 3))).abs().mean())
out['M3_orig_clip1'] = stats(a)
imgs.append(a[:10])
print(json.dumps({k: v for k, v in out.items() if k.startswith('M3')}, indent=1))
import PIL.Image as I
row = torch.cat([torch.cat(list(tr[:10]), 2)] + [torch.cat(list(v), 2) for v in imgs], 1)
I.fromarray(to8(row).clamp(0, 255).permute(1, 2, 0).byte().cpu().numpy()).save(HERE / 'runs' / 'sampler_test.png')
json.dump(out, open(HERE / 'runs' / 'sampler_test.json', 'w'), indent=1)
