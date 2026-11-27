"""Data access, tiling, original quality filter and spatial partitions for the dataset."""
import csv
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
SPLIT_SEED = 7


def manifest():
    rows = [r for r in csv.DictReader(open(DATA / 's2_windows' / 'manifest.csv')) if r['status'] in ('ok', 'exists')]
    for r in rows:
        r['lon'] = float(r['lon']); r['lat'] = float(r['lat'])
        r['month'] = int(r['datetime'][5:7]) if r['datetime'] else -1
        r['block'] = block_of(r)
    assign_splits(rows)
    return rows


def block_of(r):
    if r['region'] != 'EA':
        return r['region']
    bx = int(np.floor((r['lon'] - 35.3699) / 1.0)); by = int(np.floor((r['lat'] - 1.7908) / 1.0))
    return f'EA_{bx}_{by}'


def assign_splits(rows):
    """EA: spatially blocked split on 1x1 degree blocks (2x2 windows of the 0.5-degree grid). Blocks are
    ordered by a seeded hash and allocated greedily so that the cumulative window share reaches 60% train,
    20% calib (held-out real calibration), 20% confirm (confirmatory test); a block is never split.
    SAH / KAL: whole region = out-of-region test ('ood_sah', 'ood_kal')."""
    ea = [r for r in rows if r['region'] == 'EA']
    blocks = sorted({r['block'] for r in ea}, key=lambda b: hashlib.sha1(f'{SPLIT_SEED}-{b}'.encode()).hexdigest())
    cnt = {b: sum(r['block'] == b for r in ea) for b in blocks}
    cum, lab = 0, {}
    for b in blocks:
        frac = cum / len(ea)
        lab[b] = 'train' if frac < 0.6 else ('calib' if frac < 0.8 else 'confirm')
        cum += cnt[b]
    for r in rows:
        r['split'] = lab[r['block']] if r['region'] == 'EA' else 'ood_' + r['region'].lower()


def load_window(r):
    return np.asarray(Image.open(DATA / 's2_windows' / r['region'] / f"{r['window_id']}.png").convert('RGB'))


def load_landcover(r):
    p = DATA / 'worldcover' / r['region'] / f"{r['window_id']}.png"
    return np.asarray(Image.open(p)) if p.exists() else None


def to_grid(img, t=64):
    """(H,W,...) -> (n,n,t,t,...) tile grid (row-major)."""
    n = img.shape[0] // t
    img = img[:n * t, :n * t]
    s = img.shape[2:]
    return img.reshape(n, t, n, t, *s).swapaxes(1, 2)


def from_grid(g):
    n, m, t, u = g.shape[:4]
    return g.swapaxes(1, 2).reshape(n * t, m * u, *g.shape[4:])


def original_filter(tile, thr=0.0005):
    """Original QC (manuscript Sec. 3.1; thesis 4.1.2): reject tiles with > 0.05% black or > 0.05% white
    pixels. 'Black'/'white' are interpreted as (0,0,0)/(255,255,255); the exact original definition is not
    released (assumption, documented)."""
    flat = tile.reshape(-1, 3)
    black = np.mean(np.all(flat == 0, axis=1)); white = np.mean(np.all(flat == 255, axis=1))
    return (black <= thr) and (white <= thr)
