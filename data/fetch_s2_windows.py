"""
Dataset: Sentinel-2 L2A true-colour (TCI, 8-bit, 10 m) windows of 1024x1024 px.

IMPORTANT: this is NOT the original dataset (Sentinel Hub requests, 2023, <=5% cloud, 1024x1024 TIFF,
134,292 tiles after filtering; not released). It is an independent, documented re-acquisition from the
public AWS Earth Search STAC (element84, collection sentinel-2-l2a, asset 'visual' = ESA TCI product).
Differences to the original that cannot be removed: TCI radiometric scaling (ESA L2A TCI) vs. the
unknown Sentinel Hub evalscript used originally; per-window single acquisition (no mosaicking).

Regions
  EA  : original bbox (lat 1.7908-5.6358 N, lon 35.3699-45.6054 E)  -> development + spatial splits
  SAH : Sahel, lat 13.0-16.0 N, lon -6.0-2.0 E                       -> out-of-region test 1
  KAL : Kalahari, lat 24.0-20.0 S, lon 21.0-26.0 E                    -> out-of-region test 2
Design: regular lon/lat grid of window centres; for each centre one acquisition is drawn (seeded) among
2023 items with eo:cloud_cover < 5 and s2:nodata_pixel_percentage < 1 whose footprint contains the
centre; a 1024x1024 window centred on it is read from the COG.
Usage: python -I fetch_s2_windows.py [--regions EA SAH KAL] [--workers 8]
Outputs: data/s2_windows/<REGION>/<id>.png and data/s2_windows/manifest.csv
"""
import argparse
import csv
import hashlib
import os
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

os.environ.setdefault('GDAL_DISABLE_READDIR_ON_OPEN', 'EMPTY_DIR')
os.environ.setdefault('AWS_NO_SIGN_REQUEST', 'YES')
os.environ.setdefault('GDAL_HTTP_MAX_RETRY', '4')
os.environ.setdefault('GDAL_HTTP_RETRY_DELAY', '2')

import rasterio  # noqa: E402
from rasterio.windows import Window  # noqa: E402
from pyproj import Transformer  # noqa: E402
from pystac_client import Client  # noqa: E402
from shapely.geometry import Point, shape  # noqa: E402

STAC = 'https://earth-search.aws.element84.com/v1'
OUT = Path(__file__).resolve().parent / 's2_windows'
REGIONS = {
    'EA': dict(lat=(1.7908, 5.6358), lon=(35.3699, 45.6054), step=0.5),
    'SAH': dict(lat=(13.0, 16.0), lon=(-6.0, 2.0), step=1.0),
    'KAL': dict(lat=(-24.0, -20.0), lon=(21.0, 26.0), step=1.0),
}
SIZE = 1024
SEED = 20261126


def centres(reg):
    r = REGIONS[reg]
    s = r['step']
    lats = np.arange(r['lat'][0] + s / 2, r['lat'][1], s)
    lons = np.arange(r['lon'][0] + s / 2, r['lon'][1], s)
    return [(round(float(lo), 4), round(float(la), 4)) for la in lats for lo in lons]


def fetch_one(client, reg, lon, lat):
    wid = f'{reg}_{lat:+08.4f}_{lon:+09.4f}'.replace('+', 'p').replace('-', 'm')
    png = OUT / reg / f'{wid}.png'
    rec = dict(window_id=wid, region=reg, lon=lon, lat=lat, status='', item_id='', datetime='', epsg='',
               cloud_cover='', nodata_pct='', col_off='', row_off='', zero_px_frac='', sha1='')
    if png.exists():
        rec['status'] = 'exists'
    try:
        items = list(client.search(collections=['sentinel-2-l2a'], intersects=Point(lon, lat).__geo_interface__,
                                   datetime='2023-01-01/2023-12-31',
                                   query={'eo:cloud_cover': {'lt': 5}, 's2:nodata_pixel_percentage': {'lt': 1}},
                                   max_items=200).items())
        items = [it for it in items if shape(it.geometry).buffer(-0.06).contains(Point(lon, lat))]
        if not items:
            rec['status'] = 'no_item'
            return rec
        items.sort(key=lambda it: it.id)
        rng = random.Random(f'{SEED}-{wid}')
        it = rng.choice(items)
        href = it.assets['visual'].href
        with rasterio.open(href) as src:
            tr = Transformer.from_crs('EPSG:4326', src.crs, always_xy=True)
            x, y = tr.transform(lon, lat)
            r0, c0 = src.index(x, y)
            r0, c0 = r0 - SIZE // 2, c0 - SIZE // 2
            if r0 < 0 or c0 < 0 or r0 + SIZE > src.height or c0 + SIZE > src.width:
                rec['status'] = 'window_outside'
                return rec
            arr = src.read(window=Window(c0, r0, SIZE, SIZE))  # (3,H,W) uint8
            epsg = src.crs.to_epsg()
        img = np.transpose(arr, (1, 2, 0))
        zero = float(np.mean(np.all(img == 0, axis=-1)))
        rec.update(item_id=it.id, datetime=it.properties.get('datetime'), epsg=epsg,
                   cloud_cover=it.properties.get('eo:cloud_cover'), nodata_pct=it.properties.get('s2:nodata_pixel_percentage'),
                   col_off=c0, row_off=r0, zero_px_frac=round(zero, 6))
        if not png.exists():
            from PIL import Image
            png.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(img).save(png)
        rec['sha1'] = hashlib.sha1(png.read_bytes()).hexdigest()
        rec['status'] = 'ok'
    except Exception as e:  # network or read failure: recorded, not hidden
        rec['status'] = f'error:{type(e).__name__}:{str(e)[:80]}'
    return rec


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--regions', nargs='+', default=['EA', 'SAH', 'KAL'])
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    client = Client.open(STAC)
    jobs = [(r, lo, la) for r in a.regions for lo, la in centres(r)]
    print('windows requested:', len(jobs))
    recs = []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(fetch_one, client, *j) for j in jobs]
        for i, f in enumerate(as_completed(futs)):
            r = f.result(); recs.append(r)
            if i % 20 == 0:
                print(i, r['window_id'], r['status'], flush=True)
    recs.sort(key=lambda r: r['window_id'])
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'manifest.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys())); w.writeheader(); w.writerows(recs)
    from collections import Counter
    print(Counter((r['region'], r['status'].split(':')[0]) for r in recs))
