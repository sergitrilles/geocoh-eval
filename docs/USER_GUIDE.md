# User guide

Images are numpy arrays of shape (H, W, 3), dtype uint8, square, with a side that is a multiple of the tile size (64 px by default). Land-cover maps are optional (H, W) integer arrays, for example ESA WorldCover codes; when given, they are rearranged together with the tiles.

## geocoh.evaluate

### make_controls(img, tile=64, seed=0, landcover=None, blocks=(2, 4, 8))

Builds the conditions used in the paper from one real image and returns a dict `name -> image` (or `name -> (image, landcover)`).

- `A`: original arrangement.
- `A-flip`: every tile mirrored in place. Seams appear, but tile positions and tile means do not change.
- `C2`, `D4`, `D8`: tiles shuffled inside 2x2, 4x4 and 8x8 blocks.
- `B`: all tiles shuffled.
- `E`: the same tiles placed greedily in raster order so that edges match.
- `F`: `E` with the seams blended (4-px triangular cross-fade towards a Gaussian-smoothed copy, sigma 2 px).

All conditions except `F` are pure permutations, so the set of tiles is exactly the same as in `A` (this is checked in `tests/test_core.py`). The same seed always gives the same result.

### evaluate_map(img, tile=64, landcover=None)

Returns a flat dict of per-map statistics.

Boundary statistics (`L1`, `L2`, `grad_disc`, `xcorr`, `radiom_disc`, `texture_disc`, `border_ssim`) are computed twice: on the tile seams (`seam_*`) and on the tile mid-lines (`int_*`), which are ordinary boundaries inside real image content. `ratio_*` is seam divided by mid-line, so it is around 1 for real contiguous imagery, larger than 1 for visible seams and smaller than 1 when seams have been smoothed more than real boundaries.

Organisation: `moran_tile` is Moran's I of tile-mean luminance with rook weights (its expected value under random shuffling is -1/(n-1)); `vario_tile_h` is the tile variogram at lag h tiles; `vario_px_h` the pixel variogram at h px.

With a land-cover map you also get `ratio_sem_mismatch` (how often the class changes across seams, relative to mid-lines), `like_adj_tile`, `n_patches`, `mean_patch_px`, `edge_density`, component counts `comp_10`, `comp_50`, `comp_80` (tree cover, built-up, water) and class proportions `prop_*`.

### compare_to_reference(candidate, reference, stats=None, alpha=0.01)

Runs a two-sample Kolmogorov-Smirnov test for each statistic between two lists of `evaluate_map` results and returns, per statistic, `D`, `p`, both medians and whether p >= alpha. By default it uses `ratio_L1`, `ratio_grad_disc`, `ratio_border_ssim`, `moran_tile`, `vario_tile_1`, `vario_tile_2` and `ratio_sem_mismatch` (`DEFAULT_STATS`). It is worth running the same comparison between two independent sets of real maps, to see how large D can be between real data.

### set_distance(images_a, images_b, crop=64, n_max=1000, seed=0)

FID and KID (x1e3) between two lists of images on aligned crops of size `crop`, with InceptionV3 and the pytorch-fid 0.3.0 preprocessing. Weights are downloaded the first time. Report the sample size `n` with the result: with fewer than about 1000 crops FID is dominated by sample size (in the paper, two independent sets of 50-100 real tiles already gave FID 79-102).

## Other modules

- `geocoh.metrics`: the statistics above, Inception features, FID, KID. The formulas are in the module docstring.
- `geocoh.arrange`: permutation indices, greedy edge matching, seam smoothing.
- `geocoh.encoders`: features from Inception, SSL4EO-S12 and DINOv2. Weights are loaded from the pinned URLs in the file. For SSL4EO the TCI values are converted to approximate reflectance.
- `geocoh.data`: window manifest, spatial splits (1 degree blocks), `to_grid` / `from_grid`, and the tile quality filter of the original workflow.
- `geocoh.landcover_proxy`: pixel classifier that predicts WorldCover from the imagery, used for generated maps that have no land-cover layer.
- `geocoh.baselines`: random mosaics, edge-matched retrieval, image quilting and probabilistic PCA.

## Things that change the results

- Tile size. The effect of shuffling on Moran's I is much larger for small tiles (in the paper, -0.67 for 32-px tiles against -0.15 for 128-px tiles).
- Crop size in `set_distance`. Metrics on single tiles cannot see the arrangement at all. In our landscapes blocks of about 8 tiles (512 px, around 5 km) were needed to see most of the spatial dependence.
- Encoder. Inception, SSL4EO-S12 and DINOv2 did not rank methods in the same way, so it is safer to use more than one.
