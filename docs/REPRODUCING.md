# Reproducing the paper

Run everything from the repository root.

## Data

```
python data/fetch_s2_windows.py --regions EA SAH KAL --workers 8
python data/fetch_worldcover.py
python data/verify_checksums.py
```

The first script downloads the Sentinel-2 L2A true-colour windows from the Earth Search STAC, the second the ESA WorldCover 2021 map on the same pixel grid. `verify_checksums.py` compares every window with the SHA-1 stored in `data/s2_windows/manifest.csv`. The train / calibration / confirmatory splits are recomputed by `geocoh.data.manifest()` and are also stored in `data/splits.csv`.

## Experiments

Each script writes to a `results/` folder inside its experiment directory, and the figure scripts only read those results. The `results/` folders in the repository contain the outputs used in the paper (CSV and JSON, about 5 MB), so tables and figures can be checked or redrawn without re-running the experiments.

```
EXP-CENTRAL-01   central permutation experiment (Table 4, Fig. 3): run.py, analyse.py, figures.py
EXP-CENTRAL-02   replication in the Sahel and the Kalahari (Fig. 4)
EXP-FID-01       FID against sample size and reference (Fig. 5)
EXP-MATH-01/02   scale law and positive control (Fig. 6)
EXP-CTX-01       predictability of a tile from its context (Fig. 7)
EXP-ABL-01       factorial ablation of tile size and overlap (Supplementary S6)
EXP-ENC-01       SSL4EO-S12 and DINOv2 encoders (GPU recommended)
EXP-GEN-01       training and sampling of the diffusion models (GPU)
EXP-BENCH-01     benchmark (Table 5, Fig. 8): bench.py, bench_extra.py, table.py;
                 training seeds: bench_seeds.py; longer variogram lags: vario_lags.py;
                 example maps: gallery.py
EXP-GENABL-01    generation ablations and error propagation (GPU)
EXP-E1-CLUSTER   window-level re-test of the benchmark decisions (Supplementary S6):
                 run.py; per-mosaic rows of M8 and of the training seeds: per_map_missing.py
EXP-REVIEW-02    v1.0.2 re-analyses (Supplementary S2, S6; Table 5): seam_offset.py (position of the
                 seams of overlap mosaics), overlap_fix.py (M2 and M8 on their true tile grid),
                 equal_support.py (real references on the same 56-px support; Holm and BH over
                 Table 5), aligned_grid.py (first, superseded sensitivity check), kid_equal.py (KID with
                 equal crops per mosaic), proxy_version_check.py (scikit-learn version of the proxy)
figures/         make_fig0_framework.py (Fig. 1), make_figures_rev.py (Figs. 2-8; Fig. 2 needs
                 geopandas<1.0 for the Natural Earth borders), make_figS1_gallery.py (Fig. S1)
```

The land-cover proxy classifier is reproduced exactly with scikit-learn 1.6.1 (numpy 1.26.4, scipy 1.14.1,
scikit-image 0.24.0); other scikit-learn versions give slightly different pixel predictions. Inception features
(pytorch-fid 0.3.0) were reproduced on CPU to the stored KID values.

## Diffusion models

Configuration used in the paper:

```
G=experiments/EXP-GEN-01/gen.py
O="--schedule cos2 --param v"
for M in M1 M3; do
  python $G train --kind $M --steps 100000 --bs 64 --lr 2e-4 --ckpt_every 50000 --log_every 1000 --seed 0 $O
  python $G maps  --kind $M --n_maps 40 --grid 8 --sample_steps 1000 --model_seed 0 $O
done
```

For the two extra training seeds use `--seed 1` / `--model_seed 1` and `--seed 2` / `--model_seed 2`. The original configuration of the audited workflow is `--schedule orig --param eps`. Failed and repeated runs are described in `experiments/EXP-GEN-01/INCIDENTS.md`.

## Preregistration

Hypotheses, metrics and tests were written down before the confirmatory data were analysed: `experiments/EXP-CENTRAL-01/PREREGISTRATION.md`, `experiments/EXP-CTX-01/PREREGISTRATION.md` and `experiments/EXP-GEN-01/PREREG_M8.md`. Deviations are in the `DEVIATIONS.md` files.
