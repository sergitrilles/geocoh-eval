"""
EXP-GEN-01: training and sampling of the diffusion arms of the benchmark.

All arms use the UNetModel of the original workflow (third_party/original_unet/unetG.py @4e84bcab,
model_channels=32, mults (1,2), 2 res-blocks, attention_resolutions=(32,16,8), which in practice gives a
single bottleneck attention block), T=1000.
  M1      in_channels=3 : unconditional tiles
  M1cap   in_channels=7 : like M3 but context and mask channels are always zero (capacity control)
  M3      in_channels=7 : noisy tile (3) + causal neighbourhood context (3) + known-mask (1).
          Context = 128x128 region centred on the tile (32-px margin), 2x average-pooled to 64x64 and
          multiplied by the mask of pixels already generated in raster order. 15% of training samples
          use an empty mask so that the first tile can be generated.

Options used for the paper:
  --param v --schedule cos2 --steps 100000 --bs 64 --lr 2e-4 --sample_steps 1000
  (v-prediction, cosine-squared schedule, x0-clipped ancestral sampler).
The original configuration is --param eps --schedule orig. Defaults (eps, 12k steps, 100 sampling steps)
are those of the first CPU pilot and are kept only so that older logs can be re-run; see INCIDENTS.md.
Common to all runs: Adam, EMA 0.999, train split only, tiles passing the original quality filter.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'third_party' / 'original_unet'))
from unetG import UNetModel  # noqa: E402  (original)
from geocoh.data import manifest, load_window, original_filter  # noqa: E402

T_STEPS = 1000
S = 1e-4
TILE = 64
OUTD = HERE / 'runs'
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
AMP = DEV.type == 'cuda'  # bf16 autocast on GPU only


PARAM = 'eps'  # 'eps' (original: noise prediction) or 'v' (Salimans & Ho 2022: v = sqrt(ab) eps - sqrt(1-ab) x0)
SCHED = 'orig'  # 'orig' = implemented cos schedule of models.py:30-33; 'cos2' = Nichol & Dhariwal (2021) cos^2


def abar_t(t):
    p = 1 if SCHED == 'orig' else 2
    f = lambda u: torch.cos(((u / T_STEPS + S) / (1 + S)) * (torch.pi / 2)) ** p
    return f(t.float()) / f(torch.zeros_like(t).float())


def make_model(kind):
    return UNetModel(image_size=64, in_channels=3 if kind == 'M1' else 7, model_channels=32, out_channels=3,
                     num_res_blocks=2, attention_resolutions=(32, 16, 8), channel_mult=(1, 2))


class WindowBank:
    """Holds train windows in memory as float tensors in [-1,1]; samples (tile, context, mask)."""
    def __init__(self, split='train'):
        rows = [r for r in manifest() if r['split'] == split]
        self.w = [load_window(r) for r in rows]
        self.valid = []
        for k, im in enumerate(self.w):
            for i in range(16):
                for j in range(16):
                    if original_filter(im[i * 64:(i + 1) * 64, j * 64:(j + 1) * 64]):
                        self.valid.append((k, i, j))
        self.W = [(torch.from_numpy(im.copy()).permute(2, 0, 1).float() / 127.5 - 1).to(DEV) for im in self.w]

    def batch(self, rng, B, with_ctx, uncond_p=0.15):
        """Same semantics as context_from_canvas (verified by test_batch_equivalence), vectorised:
        windows are pre-padded once; masks are built from tile indices without copying windows."""
        if not hasattr(self, 'P'):
            self.P = [Fn.pad(w, (32, 32, 32, 32)) for w in self.W]
            ar = torch.arange(128, device=DEV)
            self._ar = ar
        sel = [self.valid[rng.integers(len(self.valid))] for _ in range(B)]
        x = torch.stack([self.W[k][:, i * 64:(i + 1) * 64, j * 64:(j + 1) * 64] for k, i, j in sel])
        if not with_ctx:
            return x, None
        reg = torch.stack([self.P[k][:, i * 64:i * 64 + 128, j * 64:j * 64 + 128] for k, i, j in sel])
        I = torch.tensor([s[1] for s in sel], device=DEV).view(B, 1, 1); J = torch.tensor([s[2] for s in sel], device=DEV).view(B, 1, 1)
        yy = self._ar.view(1, 128, 1) + I * 64 - 32; xx = self._ar.view(1, 1, 128) + J * 64 - 32
        ty = torch.div(yy, 64, rounding_mode='floor'); tx = torch.div(xx, 64, rounding_mode='floor')
        known = (ty < I) | ((ty == I) & (tx < J))
        inside = (yy >= 0) & (yy < 1024) & (xx >= 0) & (xx < 1024)
        known = known & inside
        drop = torch.from_numpy(rng.random(B) < uncond_p).to(DEV).view(B, 1, 1)
        m = (known & ~drop).float().unsqueeze(1)
        c = Fn.avg_pool2d(reg * m, 2); mm = Fn.avg_pool2d(m, 2)
        return x, torch.cat([c, mm], 1)


def context_from_canvas(canvas, i, j, known_rows_cols=None, rng=None, uncond_p=0.15):
    """canvas: (3,H,W) in [-1,1]. Raster-causal known mask: pixels of tiles (a,b) with a<i, or a==i and b<j."""
    H, W = canvas.shape[1:]
    y0, x0 = i * 64 - 32, j * 64 - 32
    pad = Fn.pad(canvas, (32, 32, 32, 32))
    region = pad[:, y0 + 32:y0 + 32 + 128, x0 + 32:x0 + 32 + 128]
    yy = torch.arange(128, device=canvas.device) + y0; xx = torch.arange(128, device=canvas.device) + x0
    ty = torch.div(yy, 64, rounding_mode='floor'); tx = torch.div(xx, 64, rounding_mode='floor')
    known = (ty[:, None] < i) | ((ty[:, None] == i) & (tx[None, :] < j))
    inside = (yy[:, None] >= 0) & (yy[:, None] < H) & (xx[None, :] >= 0) & (xx[None, :] < W)
    known = known & inside
    if rng is not None and rng.random() < uncond_p:
        known = torch.zeros_like(known)
    m = known.float()[None]
    c = Fn.avg_pool2d((region * m)[None], 2)[0]
    mm = Fn.avg_pool2d(m[None], 2)[0]
    return c, mm


def train(kind, steps, seed=0, bs=32, lr=2e-4, log_every=100, max_minutes=None, ckpt_every=2000):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    torch.set_num_threads(20)
    bank = WindowBank('train')
    model = make_model(kind).to(DEV); ema = make_model(kind).to(DEV); ema.load_state_dict(model.state_dict())
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    log = []; t0 = time.time()
    out = OUTD / run_name(kind, seed); out.mkdir(parents=True, exist_ok=True)
    for step in range(1, steps + 1):
        x0, ctx = bank.batch(rng, bs, kind != 'M1')
        if kind == 'M1cap':
            ctx = torch.zeros_like(ctx)
        t = torch.randint(1, T_STEPS + 1, (bs,), device=DEV)                      # original: U{1..T} (models.py:64)
        ab = abar_t(t).view(-1, 1, 1, 1)
        eps = torch.randn_like(x0)
        xt = (torch.sqrt(ab.clamp(min=0)) + 1e-8) * x0 + (torch.sqrt((1 - ab).clamp(min=0)) + 1e-8) * eps
        inp = xt if ctx is None else torch.cat([xt, ctx], 1)
        with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=AMP):
            pred = model(inp, t)
        target = eps if PARAM == 'eps' else torch.sqrt(ab.clamp(min=0)) * eps - torch.sqrt((1 - ab).clamp(min=0)) * x0
        loss = Fn.mse_loss(pred.float(), target)
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(0.999).add_(pm, alpha=0.001)
        if step % log_every == 0:
            log.append(dict(step=step, loss=float(loss), sec=time.time() - t0))
            print(kind, log[-1], flush=True)
        stop = max_minutes is not None and (time.time() - t0) > 60 * max_minutes
        if step % ckpt_every == 0 or step == steps or stop:
            torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), step=step, kind=kind), out / f'ckpt_{step:06d}.pt')
        if stop:
            break
    steps = step
    json.dump(dict(kind=kind, steps=steps, wall_sec=time.time() - t0, seed=seed, bs=bs, lr=lr, log=log,
                   params=sum(p.numel() for p in model.parameters())), open(out / 'train_log.json', 'w'), indent=1)



CLIP_X0 = True  # standard DDPM sampling (Ho et al. 2020; guided-diffusion clip_denoised=True). The original code did not clip.


def to_eps(out, x, ab):
    """Convert the network output to an eps prediction (identity for PARAM='eps')."""
    return out if PARAM == 'eps' else torch.sqrt(1 - ab) * x + torch.sqrt(ab) * out


def reverse_step(model_out_eps, x, ab, ab_prev, gen, last):
    """One reverse step from abar=ab to abar=ab_prev. With CLIP_X0, uses the posterior q(x_prev | x, x0_hat) with
    x0_hat = clip((x - sqrt(1-ab) eps)/sqrt(ab), -1, 1) and posterior variance beta_tilde; otherwise the original
    eps-form mean with variance beta (models.py:73-84)."""
    beta = (1 - ab / ab_prev).clamp(0, 0.999)
    if not CLIP_X0:
        mean = (x - beta / torch.sqrt(1 - ab) * model_out_eps) / torch.sqrt(1 - beta)
        return mean if last else mean + torch.sqrt(beta) * torch.randn(x.shape, generator=gen, device=DEV)
    x0 = ((x - torch.sqrt(1 - ab) * model_out_eps) / torch.sqrt(ab)).clamp(-1, 1)
    if last:
        return x0
    c0 = torch.sqrt(ab_prev) * beta / (1 - ab)
    ct = torch.sqrt(1 - beta) * (1 - ab_prev) / (1 - ab)
    var = beta * (1 - ab_prev) / (1 - ab)
    return c0 * x0 + ct * x + torch.sqrt(var.clamp(min=1e-20)) * torch.randn(x.shape, generator=gen, device=DEV)

@torch.no_grad()
def sample_tiles(model, n, ctx=None, n_sample_steps=100, gen=None):
    """Respaced ancestral sampler over timesteps tau_k (evenly spaced in {1..1000}); betas recomputed from the
    implemented abar so that the marginals q(x_tau) are unchanged (Nichol & Dhariwal 2021, respacing)."""
    taus = torch.linspace(T_STEPS - 1, 1, n_sample_steps).round().long().to(DEV)  # start at t=T-1 as the original sampler (trainer.py:400); t=T has abar~0 and diverges
    x = torch.randn(n, 3, 64, 64, generator=gen, device=DEV)
    for k, tau in enumerate(taus):
        ab = abar_t(tau.view(1))[0]
        ab_prev = abar_t(taus[k + 1].view(1))[0] if k + 1 < len(taus) else torch.tensor(1.0, device=DEV)
        inp = x if ctx is None else torch.cat([x, ctx], 1)
        with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=AMP):
            eps = to_eps(model(inp, tau.repeat(n)).float(), x, ab)
        x = reverse_step(eps, x, ab, ab_prev, gen, k + 1 == len(taus))
    return x.clamp(-1, 1)


def run_name(kind, seed=0):
    """Training-seed 0 keeps the historical directory name (runs/M1, runs/M3)."""
    base = kind if seed == 0 else f'{kind}_ts{seed}'
    base = base if SCHED == 'orig' else base + '_cos2'
    return base if PARAM == 'eps' else base + '_v'


def load(kind, step=None, model_seed=0):
    d = OUTD / run_name(kind, model_seed)
    ck = sorted(d.glob('ckpt_*.pt'))[-1] if step is None else d / f'ckpt_{step:06d}.pt'
    m = make_model(kind); m.load_state_dict(torch.load(ck, map_location='cpu')['ema']); m.to(DEV).eval()
    return m


@torch.no_grad()
def generate_maps(kind, n_maps, grid, n_sample_steps=100, seed=0, ckpt_step=None, model_seed=0):
    """M1/M1cap: independent tiles (no context) -> B5 assembly. M3: raster-order conditioned generation."""
    torch.set_num_threads(20)
    model = load(kind, ckpt_step, model_seed); gen = torch.Generator(device=DEV).manual_seed(seed)
    H = grid * 64
    canvas = torch.zeros(n_maps, 3, H, H, device=DEV)
    for i in range(grid):
        for j in range(grid):
            if kind == 'M1':
                ctx = None
            else:
                cm = [context_from_canvas(canvas[b], i, j, rng=None) for b in range(n_maps)]
                ctx = torch.stack([torch.cat([c, m], 0) for c, m in cm])
                if kind == 'M1cap':
                    ctx = torch.zeros_like(ctx)
            canvas[:, :, i * 64:(i + 1) * 64, j * 64:(j + 1) * 64] = sample_tiles(model, n_maps, ctx, n_sample_steps, gen)
    return ((canvas + 1) * 127.5).round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()


def _q(x0, tau, eps):
    ab = abar_t(tau.view(1))[0]
    return (torch.sqrt(ab.clamp(min=0)) + 1e-8) * x0 + (torch.sqrt((1 - ab).clamp(min=0)) + 1e-8) * eps


@torch.no_grad()
def sample_tiles_replace(model, n, left=None, top=None, mode='original', n_sample_steps=100, gen=None, ctx=None):
    """Replacement conditioning inside the reverse process.
    mode='original': faithful port of trainer.py:399-426 (alpha=linspace(0,1,w) weights, the SAME initial noise
                     xT reused to noise the strips, replacement applied BEFORE each reverse step).
    mode='aligned' : corrected M2 - the strips are the true overlap pixels and replace the overlap with weight 1
                     (RePaint-style, fresh noise each step)."""
    taus = torch.linspace(T_STEPS - 1, 1, n_sample_steps).round().long().to(DEV)  # start at t=T-1 as the original sampler (trainer.py:400); t=T has abar~0 and diverges
    xT = torch.randn(n, 3, 64, 64, generator=gen, device=DEV); x = xT.clone()
    for k, tau in enumerate(taus):
        if left is not None:
            w = left.shape[-1]
            eps = xT[:, :, :, :w] if mode == 'original' else torch.randn(left.shape, generator=gen, device=DEV)
            nl = _q(left, tau, eps)
            a = torch.linspace(0, 1, w, device=DEV).view(1, 1, 1, w) if mode == 'original' else torch.ones(1, 1, 1, w, device=DEV)
            x[:, :, :, :w] = x[:, :, :, :w] * (1 - a) + nl * a
        if top is not None:
            h = top.shape[-2]
            eps = xT[:, :, :h, :] if mode == 'original' else torch.randn(top.shape, generator=gen, device=DEV)
            nt = _q(top, tau, eps)
            a = torch.linspace(0, 1, h, device=DEV).view(1, 1, h, 1) if mode == 'original' else torch.ones(1, 1, h, 1, device=DEV)
            x[:, :, :h, :] = x[:, :, :h, :] * (1 - a) + nt * a
        ab = abar_t(tau.view(1))[0]
        ab_prev = abar_t(taus[k + 1].view(1))[0] if k + 1 < len(taus) else torch.tensor(1.0, device=DEV)
        with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=AMP):
            inp = x if ctx is None else torch.cat([x, ctx], 1)
            eps_hat = to_eps(model(inp, tau.repeat(n)).float(), x, ab)
        x = reverse_step(eps_hat, x, ab, ab_prev, gen, k + 1 == len(taus))
    if mode == 'aligned':  # final overlap = known pixels exactly
        if left is not None:
            x[:, :, :, :left.shape[-1]] = left
        if top is not None:
            x[:, :, :top.shape[-2], :] = top
    return x.clamp(-1, 1)


@torch.no_grad()
def ctx_from_known(canvas, known, sy, sx):
    """M3 context for a tile at pixel (sy, sx) on an arbitrary canvas: 128x128 region centred on the tile, pixels
    known so far (the tile's own 64x64 area is always treated as unknown, as in training), 2x average-pooled."""
    pc = Fn.pad(canvas, (32, 32, 32, 32)); pk = Fn.pad(known, (32, 32, 32, 32))
    reg = pc[:, :, sy:sy + 128, sx:sx + 128]; m = pk[:, :, sy:sy + 128, sx:sx + 128].clone()
    m[:, :, 32:96, 32:96] = 0
    return torch.cat([Fn.avg_pool2d(reg * m, 2), Fn.avg_pool2d(m, 2)], 1)


def generate_maps_overlap(n_maps, grid, mode, ov=8, seed=0, n_sample_steps=100, model_seed=0, kind='M1'):
    """Overlap assembly with M1 weights. 'original' mirrors create_map.py (strips taken OUTSIDE the overlap,
    i.e. displaced by `ov`; dead post-hoc blend omitted since it has no effect; last-writer-wins placement).
    'aligned' takes the true overlap strips. Output side = grid*(64-ov)+ov."""
    torch.set_num_threads(20)
    model = load(kind, None, model_seed); gen = torch.Generator(device=DEV).manual_seed(seed)
    step = 64 - ov; S = grid * step + ov
    M = torch.zeros(n_maps, 3, S, S, device=DEV); K = torch.zeros(n_maps, 1, S, S, device=DEV)
    for r in range(grid):
        for c in range(grid):
            sy, sx = r * step, c * step
            if mode == 'original':
                top = M[:, :, sy - ov:sy, sx:sx + 64].clone() if r > 0 else None
                left = M[:, :, sy:sy + 64, sx - ov:sx].clone() if c > 0 else None
            else:
                top = M[:, :, sy:sy + ov, sx:sx + 64].clone() if r > 0 else None
                left = M[:, :, sy:sy + 64, sx:sx + ov].clone() if c > 0 else None
            ctx = ctx_from_known(M, K, sy, sx) if kind != 'M1' else None
            M[:, :, sy:sy + 64, sx:sx + 64] = sample_tiles_replace(model, n_maps, left, top, mode, n_sample_steps, gen, ctx)
            K[:, :, sy:sy + 64, sx:sx + 64] = 1
    return ((M + 1) * 127.5).round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd'); ap.add_argument('--kind', default='M1'); ap.add_argument('--steps', type=int, default=12000)
    ap.add_argument('--n_maps', type=int, default=32); ap.add_argument('--grid', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--ckpt', type=int, default=None)
    ap.add_argument('--model_seed', type=int, default=0)
    ap.add_argument('--schedule', default='orig', choices=['orig', 'cos2'])
    ap.add_argument('--no_clip', action='store_true', help='original sampler without x0 clipping')
    ap.add_argument('--param', default='eps', choices=['eps', 'v'])
    ap.add_argument('--max_minutes', type=float, default=None)
    ap.add_argument('--bs', type=int, default=32); ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--ckpt_every', type=int, default=2000); ap.add_argument('--sample_steps', type=int, default=100)
    ap.add_argument('--log_every', type=int, default=100)
    a = ap.parse_args()
    SCHED = a.schedule
    CLIP_X0 = not a.no_clip
    PARAM = a.param
    if a.cmd == 'train':
        train(a.kind, a.steps, a.seed, bs=a.bs, lr=a.lr, log_every=a.log_every, max_minutes=a.max_minutes, ckpt_every=a.ckpt_every)
    elif a.cmd in ('overlap_original', 'overlap_aligned'):
        maps = generate_maps_overlap(a.n_maps, a.grid, a.cmd.split('_')[1], seed=a.seed, n_sample_steps=a.sample_steps, model_seed=a.model_seed, kind=a.kind)
        np.save(OUTD / (f'maps_{a.cmd}' + ('' if a.kind == 'M1' else f'_{a.kind}') + f'_g{a.grid}_s{a.seed}' + ('' if a.sample_steps == 1000 else f'_k{a.sample_steps}') + ('' if a.model_seed == 0 else f'_ts{a.model_seed}') + ('' if SCHED == 'orig' else '_cos2') + ('' if PARAM == 'eps' else '_v') + '.npy'), maps); print('saved', maps.shape)
    elif a.cmd == 'maps':
        maps = generate_maps(a.kind, a.n_maps, a.grid, n_sample_steps=a.sample_steps, seed=a.seed, ckpt_step=a.ckpt, model_seed=a.model_seed)
        tag = f'{a.kind}_g{a.grid}_s{a.seed}' + (f'_c{a.ckpt}' if a.ckpt else '') + ('' if a.sample_steps == 1000 else f'_k{a.sample_steps}') + ('' if a.model_seed == 0 else f'_ts{a.model_seed}') + ('' if SCHED == 'orig' else '_cos2') + ('' if PARAM == 'eps' else '_v')
        np.save(OUTD / f'maps_{tag}.npy', maps); print('saved', maps.shape)
