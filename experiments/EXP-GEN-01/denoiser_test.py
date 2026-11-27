"""Pilot diagnostic: is the trained denoiser correct? For real tiles x0 and t in a grid, compute x0_hat from
eps_theta(x_t, t) and report (i) x0_hat MSE vs x0 and (ii) per-channel mean colour of x0_hat vs truth. At t near T
an MMSE denoiser must output ~ the dataset mean colour. Compares EMA vs raw weights, both schedules."""
import json
import sys
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen  # noqa: E402

bank = gen.WindowBank('confirm')
x0 = torch.stack([bank.W[k][:, i * 64:(i + 1) * 64, j * 64:(j + 1) * 64] for k, i, j in bank.valid[::40]])[:128]
to8 = lambda x: (x + 1) * 127.5
out = {'dataset_mean_RGB': to8(x0).mean((0, 2, 3)).tolist()}
for sched in ('orig', 'cos2'):
    gen.SCHED = sched
    d = gen.OUTD / gen.run_name('M1', 0)
    ck = torch.load(sorted(d.glob('ckpt_*.pt'))[-1], map_location='cpu')
    for w in ('ema', 'model'):
        m = gen.make_model('M1'); m.load_state_dict(ck[w]); m.to(gen.DEV).eval()
        res = {}
        g = torch.Generator(device=gen.DEV).manual_seed(0)
        for t in (1, 10, 100, 300, 500, 700, 900, 999):
            tt = torch.full((len(x0),), t, device=gen.DEV)
            ab = gen.abar_t(tt).view(-1, 1, 1, 1)
            eps = torch.randn(x0.shape, generator=g, device=gen.DEV)
            xt = torch.sqrt(ab) * x0 + torch.sqrt(1 - ab) * eps
            with torch.no_grad():
                e = m(xt, tt).float()
            x0h = ((xt - torch.sqrt(1 - ab) * e) / torch.sqrt(ab)).clamp(-1, 1)
            res[t] = dict(eps_mse=float(((e - eps) ** 2).mean()), x0_mse=float(((x0h - x0) ** 2).mean()),
                          x0hat_mean_RGB=[round(v, 1) for v in to8(x0h).mean((0, 2, 3)).tolist()],
                          colour_err_DN=float((to8(x0h).mean((2, 3)) - to8(x0).mean((2, 3))).abs().mean()))
        # pure-noise input at t=999
        xt = torch.randn(x0.shape, generator=g, device=gen.DEV); tt = torch.full((len(x0),), 999, device=gen.DEV)
        ab = gen.abar_t(tt).view(-1, 1, 1, 1)
        with torch.no_grad():
            e = m(xt, tt).float()
        x0h = ((xt - torch.sqrt(1 - ab) * e) / torch.sqrt(ab)).clamp(-1, 1)
        res['pure_noise_999'] = dict(x0hat_mean_RGB=[round(v, 1) for v in to8(x0h).mean((0, 2, 3)).tolist()],
                                     x0hat_tile_colour_sd=[round(v, 1) for v in to8(x0h).mean((2, 3)).std(0).tolist()])
        out[f'{sched}_{w}_step{ck["step"]}'] = res
        print(sched, w, ck['step'], {t: (round(v['eps_mse'], 4), round(v['colour_err_DN'], 1)) for t, v in res.items() if t != 'pure_noise_999'}, res['pure_noise_999'], flush=True)
json.dump(out, open(HERE / 'runs' / 'denoiser_test.json', 'w'), indent=1)
