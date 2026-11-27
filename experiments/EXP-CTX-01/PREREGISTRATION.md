# EXP-CTX-01: how much spatial context determines a tile? (written before running, 2026-11-26)

**Question:** For real Sentinel-2 landscapes, how much of a 64-px tile's content (radiometry, texture, independent land-cover composition) is predictable from different kinds and amounts of spatial context? How does this depend on the landscape's correlation length?

This is a property of the data, not of a generator. It sets an upper bound on what any context-conditioned generator can gain from each context type, and a lower bound on what independent generation must lose.

**Descriptor of a tile** d ∈ R^18:
- mean RGB (3)
- log SD RGB (3)
- mean |∇Y| (1)
- ESA WorldCover class proportions (11)

Descriptors are standardised on the train split.

**Contexts** (descriptors of context regions, concatenated):

| Code | Context |
|---|---|
| c0 | none (marginal) |
| edge | 4-px strips just outside the tile on 4 sides (mean RGB + SD RGB per strip) |
| LT | left and top neighbour tiles (the causal context of the original raster sampler) |
| N4 | 4 rook neighbours |
| N8 | 8 neighbours |
| R2 | N8 plus the Chebyshev ring at radius 2 (24 tiles) |
| R2+reg | R2 plus the window mean outside the 5×5 neighbourhood |

**Model:** ridge regression, with α selected on `calib` from {0.1, 1, 10, 100, 1000}. Trained on interior tiles (rows and columns 2..13) of `train`. Evaluated on `confirm`, `ood_sah` and `ood_kal`.

**Outcomes:**
- R² averaged over the 18 descriptor dimensions, and separately for the radiometric (7) and land-cover (11) blocks.
- Linear-Gaussian predictive information I_c = ½ log det Σ_res(c0) / det Σ_res(c), in nats, on standardised descriptors.
- Uncertainty: window-cluster bootstrap (2,000 resamples).

**Hypotheses:**
- **C1:** R²(N4) > R²(edge) > R²(c0) on `confirm` (whole neighbouring tiles carry more than their boundary strips).
- **C2:** R²(N8) − R²(N4) and R²(R2) − R²(N8) are positive but decreasing (diminishing returns of radius).
- **C3:** LT captures less than N4 (the original causal context is incomplete).
- **C4:** the gain from widening context, R²(R2) − R²(N4), is larger in windows with a longer variogram range of tile-mean luminance (Spearman ρ > 0 across confirm + ood windows).
- **C5:** models trained on EA transfer to SAH and KAL with lower R²; context gains stay positive.

**Falsification:** C4 is rejected if ρ ≤ 0 or its bootstrap CI includes 0. Results are reported whatever their sign.
