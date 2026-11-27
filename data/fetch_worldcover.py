"""
Independent semantic layer for every Sentinel-2 window: ESA WorldCover 2021 v200 (10 m, 11 classes),
nearest-neighbour resampled onto the exact UTM pixel grid of the window (same 1024x1024 footprint).
Source: public COGs https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/
Note: WorldCover is a model product (reported overall accuracy ~76.7%); it is used as an *independent*
semantic reference, not as ground truth. It is 2021, the imagery is 2023.
Outputs: data/worldcover/<REGION>/<window_id>.png (uint8 class codes) + data/worldcover/manifest.csv
"""
import csv
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault('GDAL_DISABLE_READDIR_ON_OPEN', 'EMPTY_DIR')
os.environ.setdefault('AWS_NO_SIGN_REQUEST', 'YES')
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
from rasterio.vrt import WarpedVRT  # noqa: E402
from rasterio.enums import Resampling  # noqa: E402
from rasterio.windows import Window  # noqa: E402
from rasterio.merge import merge  # noqa: E402
from rasterio.transform import array_bounds  # noqa: E402
from rasterio.warp import transform_bounds, reproject  # noqa: E402
from pystac_client import Client  # noqa: E402
from PIL import Image  # noqa: E402

D = Path(__file__).resolve().parent
WC = 'https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{}_Map.tif'


def wc_tile_name(lat, lon):
    la = int(math.floor(lat / 3) * 3); lo = int(math.floor(lon / 3) * 3)
    return f"{'N' if la >= 0 else 'S'}{abs(la):02d}{'E' if lo >= 0 else 'W'}{abs(lo):03d}"


def one(client, rec):
    out = D / 'worldcover' / rec['region'] / f"{rec['window_id']}.png"
    res = dict(window_id=rec['window_id'], status='')
    if out.exists():
        res['status'] = 'exists'; return res
    try:
        item = client.get_collection('sentinel-2-l2a').get_item(rec['item_id'])
        with rasterio.open(item.assets['visual'].href) as src:
            win = Window(int(rec['col_off']), int(rec['row_off']), 1024, 1024)
            dst_tr = src.window_transform(win); dst_crs = src.crs
        b = transform_bounds(dst_crs, 'EPSG:4326', *array_bounds(1024, 1024, dst_tr), densify_pts=21)
        names = sorted({wc_tile_name(la, lo) for la in (b[1], b[3]) for lo in (b[0], b[2])})
        dst = np.zeros((1024, 1024), np.uint8)
        for n in names:
            tmp = np.zeros((1024, 1024), np.uint8)
            with rasterio.open(WC.format(n)) as wsrc:
                reproject(rasterio.band(wsrc, 1), tmp, dst_transform=dst_tr, dst_crs=dst_crs,
                          resampling=Resampling.nearest, src_nodata=0, dst_nodata=0)
            dst = np.where(dst == 0, tmp, dst)
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(dst).save(out)
        res['status'] = f"ok:{'+'.join(names)}:nodata={float(np.mean(dst == 0)):.4f}"
    except Exception as e:
        res['status'] = f'error:{type(e).__name__}:{str(e)[:80]}'
    return res


if __name__ == '__main__':
    recs = [r for r in csv.DictReader(open(D / 's2_windows' / 'manifest.csv')) if r['status'] in ('ok', 'exists')]
    client = Client.open('https://earth-search.aws.element84.com/v1')
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda r: one(client, r), recs))
    with open(D / 'worldcover' / 'manifest.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['window_id', 'status']); w.writeheader(); w.writerows(res)
    from collections import Counter
    print(Counter(r['status'].split(':')[0] for r in res))
