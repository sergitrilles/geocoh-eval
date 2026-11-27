# EXP-CENTRAL-01: same tiles, different spatial organisation

This file was written on 2026-11-26 **before** any confirmatory result was computed. It may not be edited after the run. Deviations go in `DEVIATIONS.md`.

## Data
- Real Sentinel-2 L2A TCI windows (1024×1024 px, 10 m) from the dataset (`data/`).
- Confirmatory set: split `confirm` (20 EA windows, spatially blocked).
- Reference set for set-level metrics: split `calib` (23 EA windows, different 1° blocks). It is never used to tune anything in this experiment.
- `train` windows may be used for debugging only.
- Tile size t = 64 px, so each window is a 16×16 grid of tiles. All 256 tiles of a window are used: no filtering, so that every condition holds exactly the same tile set.

## Conditions (per window, seed 0)
| Code | Description | Tile values preserved? |
|---|---|---|
| A | original organisation | yes |
| A-flip | **control**: every tile mirrored horizontally in place. Seams are created but tile positions, tile means and tile composition are unchanged | pixel values preserved, positions within tile mirrored |
| C2, D4, D8 | permutation within b×b blocks of tiles, b = 2, 4, 8 | yes |
| B | full permutation within the window (b = 16) | yes |
| E | greedy edge-similarity re-organisation of the same 256 tiles | yes |
| F | E followed by seam smoothing (triangular half-width 4 px, σ = 2 px) | no (changes quantified) |

## Hypotheses (directional, fixed in advance)
- **H1 (known property, sanity check):** tile-level FID and KID against `calib` are identical for A, C2, D4, D8, B, E (|Δ| < 1e-6). They differ for A-flip only through Inception's lack of mirror invariance, and for F.
- **H2:** pixel-seam ratios (L1, grad_disc, 1 − border_SSIM, radiometric, texture) are ≈ 1 for A and > 1 for B, C2, D4, D8, A-flip.
- **H3:** E reduces seam ratios relative to B (at least seam_L1 and grad_disc).
- **H4 (core):** tile-organisation metrics (Moran's I of tile means; tile variogram at lag 1) separate E and B from A. In paired comparisons, Moran_tile(E) < Moran_tile(A) in ≥ 80% of windows, **even though** E has lower seam ratios than B. In other words, pixel-level continuity does not imply restored organisation.
- **H5 (control):** A-flip raises seam metrics but leaves tile-organisation metrics exactly equal to A (Moran_tile, vario_tile: |Δ| < 1e-9). This shows the organisation metrics do not respond to artificial edges as such.
- **H6 (scale):** set-level perceptual distance (KID vs `calib`) on aligned crops of size s rises with the permutation radius b only when s ≥ 2·64 (crops contain ≥ 2×2 tiles). For s = 64 aligned, it is identical across permutations (H1). For 64-px crops offset by 32 px (seam-straddling), KID responds to B/C2/D4/D8.
- **H7 (semantic, WorldCover, re-arranged with the tiles):** B raises the seam semantic-mismatch ratio above 1, lowers like_adj_tile and raises n_patches relative to A. Class proportions are identical (implementation check).
- **H8 (blending):** F lowers seam_L1/grad_disc relative to E. It leaves Moran_tile within ±0.02 of E (smoothing a 4-px band barely changes tile means) and reports the fraction of modified pixels and the mean absolute change.

## Statistics
- Unit of inference: the window (n = 20). Report the mean and a 95% percentile bootstrap CI over windows (10,000 resamples).
- Paired differences against A use the paired bootstrap and a sign test (two-sided).
- Holm correction across H2–H8 primary contrasts. Primary contrasts: B−A seam_L1 ratio; E−B seam_L1 ratio; E−A Moran_tile; A-flip−A seam_L1 ratio; B−A ratio_sem_mismatch; F−E seam_L1 ratio.
- Set metrics (FID/KID) are computed on the pooled confirm set per condition. KID uncertainty comes from 50 subsets; FID is reported with its sample size N.

## Falsification criteria
- H4 is rejected if Moran_tile(E) ≥ Moran_tile(A) in > 20% of windows, or if the paired bootstrap CI of E−A includes 0.
- H5 is rejected if any organisation metric differs between A-flip and A by more than 1e-9.
- A rejected hypothesis is reported as rejected. The scientific question is then reconsidered, not the analysis.
