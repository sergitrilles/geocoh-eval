"""Diagnostics after the sampler fix: (1) similarity of M1 vs M3 samples from the same noise; (2) does M3 use its
context? (same noise, real context vs zeroed context); (3) colour statistics of samples vs training tiles;
(4) the terminal-SNR hypothesis: the implemented schedule leaves sqrt(abar_999) = 0.040 of signal at the first
sampling step, so the model expects x_T to carry the tile's low-frequency colour, which pure-noise initialisation
does not provide (cf. 'zero terminal SNR'). Test: initialise x_999 = sqrt(abar_999) * mean-colour(real tile) + noise
using the tile mean of real tiles (an oracle low-frequency hint) and compare colour error."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1]))
import gen  # noqa: E402
from geocoh.data import manifest, load_window  # noqa: E402

torch.manual_seed(0)
res = {}
m1 = gen.load('M1'); m3 = gen.load('M3')
g = torch.Generator(device=gen.DEV).manual_seed(5)
x1 = gen.sample_tiles(m1, 64, None, 1000, g)
g = torch.Generator(device=gen.DEV).manual_seed(5)
r = [r for r in manifest() if r['split'] == 'confirm'][0]
W = (torch.from_numpy(load_window(r).copy()).permute(2, 0, 1).float() / 127.5 - 1).to(gen.DEV)
ctx = torch.stack([torch.cat(gen.context_from_canvas(W, 5 + k // 8, 4 + k % 8), 0) for k in range(64)])
x3 = gen.sample_tiles(m3, 64, ctx, 1000, g)
g = torch.Generator(device=gen.DEV).manual_seed(5)
x3z = gen.sample_tiles(m3, 64, torch.zeros_like(ctx), 1000, g)
truth = torch.stack([W[:, (5 + k // 8) * 64:(6 + k // 8) * 64, (4 + k % 8) * 64:(5 + k % 8) * 64] for k in range(64)])
to8 = lambda x: (x + 1) * 127.5
res['MAD_M1_vs_M3_same_noise_DN'] = float((to8(x1) - to8(x3)).abs().mean())
res['MAD_M3_ctx_vs_M3_zeroctx_DN'] = float((to8(x3) - to8(x3z)).abs().mean())
res['tile_mean_colour_error_DN'] = {k: float((to8(v).mean((2, 3)) - to8(truth).mean((2, 3))).abs().mean()) for k, v in
                                    (('M1', x1), ('M3_ctx', x3), ('M3_zero', x3z))}
bank = gen.WindowBank('train')
tr = torch.stack([bank.W[k][:, i * 64:(i + 1) * 64, j * 64:(j + 1) * 64] for k, i, j in bank.valid[::50]])
def colstats(x):
    m = to8(x).mean((2, 3)).cpu().numpy()
    return dict(mean_RGB=m.mean(0).round(1).tolist(), sd_RGB=m.std(0).round(1).tolist(),
                share_B_gt_R=float(np.mean(m[:, 2] > m[:, 0])))
res['colour_train'] = colstats(tr); res['colour_M1'] = colstats(x1); res['colour_M3'] = colstats(x3)
# terminal-SNR oracle test
ab999 = gen.abar_t(torch.tensor([999], device=gen.DEV))[0]
g = torch.Generator(device=gen.DEV).manual_seed(5)
xT = torch.randn(64, 3, 64, 64, generator=g, device=gen.DEV)
low = truth.mean((2, 3), keepdim=True).expand_as(truth)
x_init = torch.sqrt(ab999) * low + torch.sqrt(1 - ab999) * xT
# run the same respaced sampler from a provided x_init
taus = torch.linspace(gen.T_STEPS - 1, 1, 1000).round().long().to(gen.DEV)
x = x_init.clone()
with torch.no_grad():
    for k, tau in enumerate(taus):
        ab = gen.abar_t(tau.view(1))[0]
        ab_prev = gen.abar_t(taus[k + 1].view(1))[0] if k + 1 < len(taus) else torch.tensor(1.0, device=gen.DEV)
        beta = (1 - ab / ab_prev).clamp(0, 0.999)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            eps = m1(x, tau.repeat(64)).float()
        mean = (x - beta / torch.sqrt(1 - ab) * eps) / torch.sqrt(1 - beta)
        x = mean + (torch.sqrt(beta) * torch.randn(x.shape, generator=g, device=gen.DEV) if k + 1 < len(taus) else 0)
x = x.clamp(-1, 1)
res['sqrt_abar_999'] = float(torch.sqrt(ab999))
res['oracle_lowfreq_init_M1_colour_error_DN'] = float((to8(x).mean((2, 3)) - to8(truth).mean((2, 3))).abs().mean())
res['colour_M1_oracle_init'] = colstats(x)
import PIL.Image as I
row = torch.cat([torch.cat(list(v[:8]), 2) for v in (truth, x1, x3, x)], 1)
I.fromarray(to8(row).permute(1, 2, 0).byte().cpu().numpy()).save(HERE / 'runs' / 'diagnose.png')
json.dump(res, open(HERE / 'runs' / 'diagnose.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
