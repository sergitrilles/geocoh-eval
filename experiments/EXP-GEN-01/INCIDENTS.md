# EXP-GEN-01: incident log

Each entry was recorded when the issue was found, before any benchmark result was computed.

## I-1 (2026-11-26, 13:40 UTC): sampler started at t = T, producing saturated samples
- **Symptom.** The first 40 maps of M1 consisted of saturated primary colours (`runs/preview_M1.png`).
- **Cause.** Our respaced ancestral sampler (written for this study) began at τ = 1000. Under the implemented schedule ᾱ_1000 ≈ 0, so β is clipped to 0.999 and the first update divides by √(1 − β) ≈ 0.032. The original sampler starts at t = T − 1 = 999 (`trainer.py:400`).
- **Fix.** `taus = linspace(T-1, 1, K)`.
- **Consequences.** Training was unaffected. All maps produced before the fix were moved to `runs/broken_sampler_v1/` on the workspace and are not used. The CPU pilot code (`gen_cpu_v1.py`) had the same defect; no result from it is reported.

## I-2 (2026-11-26, 13:55 UTC): random colours and context-blindness under the original schedule
- **Symptoms after I-1.** Samples of M1 and M3 have implausible colours: mean RGB 133/116/135 vs 152/112/77 in the training tiles, and blue > red in 50% of samples vs 1.5% of real tiles. Given the same noise, M3's output barely changes when its real context is replaced by an empty one (mean absolute difference 0.23 DN). M1 and M3 produce almost the same images from the same noise (4.3 DN). See `runs/diagnose.json` and `runs/diagnose.png`.
- **Hypothesis.** The implemented schedule (cos instead of cos², see the audit in the paper) leaves √ᾱ_999 = 0.040 of signal at the first sampling step. The network learns to read the low-frequency colour of the tile from x_T, but at sampling x_T is pure noise, so colour is drawn at random. Once it is fixed early in the reverse process, neither the tile content nor the context can correct it. This is the non-zero terminal SNR failure, and it matches the pink, purple and blue samples of the original thesis.
- **Evidence so far.** Initialising x_999 with the true low-frequency colour at its expected amplitude makes the palette plausible: mean RGB 157/86/83, blue > red in 20% of samples. The colour error falls from 62 to 49 DN.
- **Decision.** The generative comparison is run with the published cos² schedule (Nichol & Dhariwal 2021), which leaves √ᾱ_999 ≈ 0.0016. This applies to every model (M1, M3, overlap variants and seeds), so they remain comparable. The original-schedule models are kept as an explicit *schedule ablation* that documents the failure. A 20k-step pilot (`sched_test.py`) checks the colour behaviour before committing GPU time; it is a pilot, not a confirmatory test.

## I-3 (2026-11-26, ~14:00–14:20 UTC): the terminal-SNR hypothesis is refuted; mechanism located in the ε-parameterisation
1. **The cos² pilot made things worse.** M1 trained with cos² for 20k steps produced fully saturated colours: 94% of pixels saturated, median distance to the nearest real tile colour 125–129 DN, against 57–62 with the original schedule (`runs/sched_test.json`). Hypothesis I-2 (non-zero terminal SNR as the main cause) is therefore **not supported**.
2. **x₀ clipping removed the saturation but not the colour error.** The sampler, both the original and our port, computed the mean in ε-form without clipping x̂₀. Standard implementations (guided-diffusion `clip_denoised=True`) clip it. With clipping and posterior variance β̃, saturation fell from 94% to 5% (cos²) and from 4.4% to 1.0% (original schedule), but the colours stayed implausible: median distance 60–94 DN (`runs/sampler_test.json`). With clipping, M3 still ignores its context (0.24 DN).
3. **Denoiser test** (`runs/denoiser_test.json`). On real tiles the trained ε-networks are accurate at every noise level. The colour error of x̂₀ is ≤ 3.6 DN up to t = 900 with the original schedule (9.7 DN with cos²). At t = 999 it reaches 36 DN (82 DN with cos²). From pure noise at t = 999 the predicted tile colours are grey on average and spread ±49 DN (±88 DN with cos²) across tiles. An MMSE denoiser would return close to the dataset mean colour with little spread.
   - **Mechanism.** Under ε-prediction, x̂₀ = (x_t − √(1−ᾱ)ε̂)/√ᾱ amplifies the ε-error by 1/√ᾱ: about 25 with the original schedule and about 630 with cos² at t = 999. The DC (mean-colour) component of x̂₀ is therefore essentially random in the first steps. Once the chain has committed to a colour, later steps treat it as signal and preserve it.
   - **Explanation of the observations.** This accounts for random hues, for cos² being worse (larger amplification), and plausibly for the context-blindness of M3: colour is fixed before the context can act.
4. **Next test.** v-parameterisation (Salimans & Ho, 2022), whose x̂₀ = √ᾱ x_t − √(1−ᾱ) v̂ does not amplify errors at high noise. Two 20k-step pilots (v + original schedule; v + cos²) are compared against the 150k-step ε model (`vpilot_test.py`). If v-prediction restores plausible colour, the generative benchmark is run with v-prediction for all models, and the ε/original-schedule configuration is reported as an ablation documenting the failure mode of the original workflow.

## I-4 (2026-11-26, ~14:50 UTC): v-prediction restores colour; final configuration
- **Pilot results** (`runs/vpilot_test.json`, `runs/vpilot_test.png`; 128 samples each, 1000-step sampler with x0 clipping):

  | Model | Median colour distance to nearest real tile | Share blue > red | Mean RGB |
  |---|---|---|---|
  | ε / original schedule, 150k steps | 59.4 DN | 50% | 131/129/130 |
  | **v / cos², 20k steps** | **3.9 DN** | **0%** | **155/109/74** |
  | Training tiles (reference) | – | 1.5% | 152/112/77 |

  The colour failure is resolved by the parameterisation, which supports the mechanism of I-3.
- **Excluded pilot.** The v / original-schedule pilot diverged to NaN. Cause: our v-target used √ᾱ without clamping, and float32 cos(π/2) is slightly negative at t = 1000. This was fixed by clamping. That pilot is excluded and not reported as evidence.
- **Final configuration for every generative arm** (M1, M3, B4, M2, seeds): v-prediction, cos² schedule, 1000-step ancestral sampler with x̂₀ clipping and posterior variance β̃, 100k steps, batch 64, Adam lr 2e-4, EMA 0.999, bf16.
- **Original configuration arm.** ε / original schedule, 150k steps, same sampler; kept to document the failure of the original workflow.
- **Storage.** Pilots are archived in `runs/pilots/` on the workspace.
- **Budget.** 100k rather than 150k steps per model, chosen to keep three training seeds within the shared-GPU budget (two models train concurrently on one RTX 5090 shared with an unidentified external job). The training-duration ablation (25k / 50k / 75k / 100k) quantifies the consequence.
