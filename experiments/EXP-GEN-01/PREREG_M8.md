# Prediction for M8 (context + aligned overlap), written before its maps were generated (2026-11-26)

**Observation that motivated M8.** In EXP-BENCH-01 (seed 0, per-map statistics, two-sample KS against 92 real calibration maps) the two diffusion mechanisms fail on complementary dimensions:
- **M2** (aligned overlap replacement) is indistinguishable from real data on edges (seam-L1 KS D = 0.11) and semantics (0.21), but not on tile-scale organisation (tile-variogram lag-1 D = 0.86, p < 0.01).
- **M3** (causal context) is indistinguishable on organisation (D = 0.20) and semantics (0.23), but not on edges (seam-L1 D = 1.00, p < 0.01).

**M8.** Sample with the M3 model (no retraining). For each tile, condition on the already generated neighbourhood (M3 context), and replace the true 8-px overlap with the known pixels at every reverse step (M2 mechanism). Layout: 8 × 8 tiles, stride 56, 40 maps, seed 0, same sampler.

**Prediction (directional, fixed now).** For M8 against REAL_calib, the KS test is not significant (p ≥ 0.01) for both seam-L1 ratio and tile-variogram lag 1, and semantic mismatch remains not significant.

**Falsification.** If either edge or organisation is significant at p < 0.01, the prediction is rejected and reported as such.

**Note.** M8 is a training-free combination of two known mechanisms (conditional diffusion; RePaint-style replacement). It is not claimed as a novel architecture.

## Outcome (added after the run; the prediction above was not edited)
KS against REAL_calib (92 maps), M8 with 40 maps (`EXP-BENCH-01/results/m8_ks.json`):

| Statistic | M8 mean | D | Significant at p < 0.01? |
|---|---|---|---|
| Seam-L1 ratio | 1.01 | 0.31 | yes |
| Tile variogram lag 1 | 42.4 | 0.25 | no |
| Semantic-mismatch ratio | 1.00 | 0.31 | yes |
| Moran's I | 0.60 | 0.42 | yes (not part of the prediction) |

**Verdict: prediction rejected.**
- The edge criterion failed.
- The semantic criterion failed.
- The organisation criterion held.

**Context for interpretation.** The real-vs-real control (confirm vs calib) reaches D = 0.20 on seams and semantics, and D = 0.27 (p < 0.01) on gradient discontinuity. M8 is the only method close to real on both edges (mean ratio 1.01) and organisation, but its distribution of per-map statistics remains distinguishable on two of the three predicted dimensions.
