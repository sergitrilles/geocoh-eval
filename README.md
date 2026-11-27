# geocoh-eval

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24583205.svg)](https://doi.org/10.5281/zenodo.24583205)

Code for the paper "Same tiles, different territories: what evaluation metrics detect about spatial organisation in synthetic Sentinel-2 mosaics" (submitted to Computers & Geosciences).

Generative models of satellite imagery are usually trained on small tiles, and large synthetic areas are then built by putting tiles next to each other. The usual metrics (FID, KID) are computed over sets of tiles, so they cannot tell whether the tiles are arranged like a real landscape. This repository contains the tools we used to test that: controls built by rearranging real Sentinel-2 tiles, a set of edge, organisation and land-cover statistics, and the scripts for all the experiments in the paper, including a small diffusion benchmark.

## Install

Python 3.10 or newer.

```
git clone https://github.com/sergitrilles/geocoh-eval.git
cd geocoh-eval
pip install -r requirements.txt
```

`requirements-gpu.txt` is only needed to train the diffusion models (`experiments/EXP-GEN-01`).

## Quick start

These run on a laptop and do not download anything:

```
python examples/make_synthetic.py
python tutorials/01_quickstart.py
python tutorials/02_evaluate_your_maps.py --control
python -m pytest tests
```

`make_synthetic.py` writes 12 small synthetic scenes with a known spatial structure. `01_quickstart.py` builds the controls from them and prints the statistics for each one. You should see a seam ratio close to 1 for the original arrangement and well above 1 for the shuffled ones, and Moran's I unchanged when tiles are only mirrored. The second tutorial compares two folders of maps; to use it on your own data:

```
python tutorials/02_evaluate_your_maps.py --generated my_maps/ --reference real_maps/ --tile 64 --control
```

## Using the library

```python
from geocoh.evaluate import make_controls, evaluate_map, compare_to_reference

controls = make_controls(img, tile=64, seed=0)    # A, A-flip, C2, D4, D8, B, E, F
stats = {name: evaluate_map(im, tile=64) for name, im in controls.items()}
report = compare_to_reference(generated_stats, real_stats)
```

Images are square uint8 RGB arrays whose side is a multiple of the tile size. See `docs/USER_GUIDE.md` for the inputs, outputs and options of each function.

## Reproducing the paper

The Sentinel-2 and WorldCover windows (about 420 MB) are not in the repository. `data/fetch_s2_windows.py` and `data/fetch_worldcover.py` download them again from public sources, and `data/verify_checksums.py` checks them against the SHA-1 values in `data/s2_windows/manifest.csv`. `docs/REPRODUCING.md` lists the script behind each table and figure. The outputs used in the paper are included in the `results/` folder of each experiment. The preregistration and the deviations from it are in the `PREREGISTRATION.md`, `DEVIATIONS.md` and `INCIDENTS.md` files of each experiment.

Everything except the diffusion training runs on CPU. For training we used one RTX 5090; any NVIDIA GPU with 24 GB should work.

## Layout

```
geocoh/        metrics, controls (arrange.py), high-level API (evaluate.py), data access,
               feature encoders, land-cover proxy, non-generative baselines
data/          download scripts, manifest with checksums, spatial splits
experiments/   one folder per experiment in the paper
third_party/   U-Net of the original workflow (MIT)
examples/      synthetic test data
tutorials/     example scripts
tests/         unit tests
docs/          user guide, reproduction notes
```

## License

MIT. Sentinel-2 data are under the Copernicus open data licence and ESA WorldCover under CC-BY 4.0. If you use the code, please cite the paper and the archived release used in it, v1.0.1, doi:10.5281/zenodo.24583299 (see `CITATION.cff`).

Contact: Sergio Trilles, INIT, Universitat Jaume I (strilles@uji.es).
