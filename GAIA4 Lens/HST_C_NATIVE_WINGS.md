# HE 0435−1223: does a PSF-wing correction transfer to image C?

**A common PSF correction does not explain C robustly. The treatment of the extended light has a bigger effect than the correction.** This native-frame test does not uniquely assign the residual to the host, lens galaxy, or an image-specific PSF error.

## Test

The eight WFC3/IR F160W short exposures were sorted by time and split alternately into two groups of four. The analysis uses native detector samples, not re-drizzled pixels. In each half, fix each image's centroid and per-exposure flux from good full-ramp pixels within 0.22″. Fit six smooth log-multiplicative terms to the position-dependent STScI PSF on A/B/D wings (0.34–0.67″); use those corrections to predict C in the other half. For A/B/D comparison scores, leave the scored image out as well as the scored half. D's stamp has no full-ramp core in exposure ibyg01kuq and was excluded for that image only. Neither C's wings nor Gaia entered the calibration.

The primary extended-light model uses the earlier frozen HST mass geometry, but refits the host and foreground light on 1,066 drizzled pixels **outside** the quasar footprints (1.02″ around C and 0.90″ around A/B/D). As a sensitivity check, repeat with the earlier fixed-core extended-light model, originally fit on a less restrictive mask. Both models are treated as fixed across the native halves; the reported replication is conditional on that shared subtraction and the shared library PSF. Extended light is sampled from the predicted drizzled image with a pixel-area correction, not independently convolved on each native detector. The same earlier 25 drizzled test pixels are not the scoring region here: the native check uses its own pre-set annulus.

## Results

| Extended-light subtraction | Half A C RMS, nominal → calibrated | Half B C RMS, nominal → calibrated | Residual map correlation |
|---|---:|---:|---:|
| Off-stamp fit (primary) | 0.599 → 0.593 | 0.579 → 0.571 | 0.888 |
| Earlier fixed-core model (sensitivity) | 0.488 → 0.437 | 0.469 → 0.434 | 0.503 |

RMS is in e⁻/s per equivalent drizzled pixel, computed over the native wing samples (254 in A, 246 in B). Map correlation is descriptive and computed only over jointly covered cells after identical smoothing. It is not a significance test.

- With the off-stamp background, calibration also *worsens* held-out A, B and D RMS in both halves. C has a repeatable residual and the mean near the previously flagged C-wing site is positive in both halves (+0.20 and +0.10 e⁻/s per equivalent drizzled pixel). C is not the only image with residuals; the off-stamp host template correlates with the calibrated C residual at 0.41 and 0.49, but a similar correlation occurs for B.
- With the earlier foreground subtraction, the same procedure improves all four images somewhat, and the mean near the flagged site has opposite signs in the two halves. The nominal summed C-wing data after background subtraction are **1.62–1.64×** the library prediction with off-stamp light but only **0.15–0.22×** with the earlier light model. Even the C core flux moves from roughly **276–277 e⁻/s** to **306–309 e⁻/s** between the two subtractions. This shift is larger than the earlier working width of 17 e⁻/s; that width was conditional on a narrower set of background choices and should not be used as a final uncertainty.

**Decision:** Do not promote the shared wing correction or run scientific MCMC with the current treatment of C. A bounded next fit can compare a conservative C mask against an extended-light alternative, using unchanged test regions around the other images to check for loss of predictive accuracy. If the main lens is stable but G1 is not, report that model dependence rather than tuning away the C residual. Gaia remains held out.

[Residual comparison figure](figures/hst_c_native_wings.png) · [Numerical results](figures/hst_c_native_wings.json) · [Reproduction code](hst_c_native_wings.py) · [Previous flux check](HST_C_FLUX_UNCERTAINTY.md) · [STScI WFC3 PSFs](https://www.stsci.edu/hst/instrumentation/wfc3/data-analysis/psf)
