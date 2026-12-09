# HE 0435−1223: paired test of G1's mass contribution

**Freeing G1's mass improves predictions under the original mask, but the gain is almost entirely in one arc sector and does not survive a wider C mask.** Neither setup supports a robust stand-alone G1 mass estimate. This does not say the known galaxy is massless.

## Matched comparison

Re-fit the same HST F160W model twice for each mask and each of the five existing non-C arc folds. In one fit G1's SIS Einstein radius is exactly zero; in the other it is free and nonnegative. G1's **light template and fitted light amplitude** are present in both. Other degrees of freedom, the fitted sky, library PSF, fixed C wing normalization (286.27 e⁻/s as a controlled input), and the tapered covariance are treated identically. Use the original mask (which already excluded everything within 1.00″ of C) and the 1.40″ sensitivity mask. Use the same 165 scored non-C pixels across all cases, one held-out sector at a time, with the four-pixel covariance guard. Check the nested optimization by starting the free fit from the zero-mass solution, from that solution with positive G1, and from the previous fit on the same training pixels. Gaia was not opened or used.

| Mask around C | Pooled non-C RMS, G1 off → free | Raw non-C RMS, off → free (e⁻/s per pixel) | Main Einstein radius, off → free | G1 when free, full fit |
|---|---:|---:|---:|---:|
| Original (1.00″) | 13.49 → 12.14 | 0.297 → 0.270 | 1.224″ → 1.206″ | 0.283″ |
| Wider (1.40″) | 13.50 → 13.52 | 0.299 → 0.300 | 1.228″ → 1.228″ | ≈0 |

Non-C RMS is measured in nominal whitened-noise units, not parameter uncertainty. The main and G1 Einstein radii in the table come from the full fit for each mask, not an average of the fold estimates.

- With the original mask, **99% of the net reduction in held-out squared error comes from one sector**. Its RMS improves from 20.66 to 17.58, still far above the nominal noise. G1's preferred full-fit radius is 0.283″ but the fold fits range from effectively zero to 0.56″; a different sector worsens even with a similarly large fitted G1.
- With the wider mask, the fully fitted G1 term returns to zero and the non-C scores are tied to within 0.02 RMS. The sector that drove the improvement with the original mask actually scores slightly worse when G1 is free at this wider mask.
- In the original-mask full fit, freeing G1 reduces training χ² by 22.95 on the *same* 1,423 pixels, but worsens the old, separate C-wing test from 11.53 to 12.60. The approximate likelihood and structured residuals make the training χ² change unsuitable as a formal detection significance.

**Decision:** Keep mass-off and mass-free reference fits rather than use the best-looking fold to pick a G1 mass. The next useful diagnostic is to locate the residuals that drive the sector-3 gain and check whether they follow the arc or simply reflect the noise model, before longer sampling. Gaia stays held out.

[Fold scores and fitted parameters](figures/hst_g1_paired.json) · [Reproduction code](hst_g1_paired.py) · [Prior mask test](HST_C_MASK_ROBUSTNESS.md)
