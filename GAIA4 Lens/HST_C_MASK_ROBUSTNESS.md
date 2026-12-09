# HE 0435−1223: does the inference survive masking more of image C?

**The main-lens Einstein radius changes modestly (1.206″ to 1.228″). The inferred G1 mass contribution does not survive the mask change.** The larger mask also makes prediction on the same five non-C arc sectors worse overall. Do not treat the largest mask as a better default model or interpret the near-zero G1 amplitude as evidence that the known companion has no mass.

## Design

Keep the frozen HST F160W imaging, multipane SIE + shear + G1 SIS geometry, one Sérsic host, foreground light family, PSF and tapered covariance. Gaia is not used. The 25 old C-wing test pixels remain outside all fits. The existing square covariance guard already excludes **all original training pixels within 1.00″** of the preflight C centre. Thus the 1.00″ row is exactly the existing mask, not a new cut. Enlarge it to 1.15″, 1.30″ and 1.40″, excluding 24, 87 and 130 additional pixels. Larger circles also remove some nearby arc information; this is a masking stress test, not just a point-source excision.

For the main comparison, fix C's PSF amplitude at the earlier 286.27 e⁻/s reference **as a controlled input, not a precise prior**. Refit each mask twice from distinct training-only solutions. Independently use five of the existing angular arc sector definitions, excluding the original C sector and intersecting each sector with the common area outside the 1.40″ cut. Each fold removes its test sector and the full four-pixel covariance guard from that fit. This gives 165 identical scored pixels across radii, measured out-of-fold one sector at a time. These are previously studied regions, not independent discovery data. The PSF, covariance and input parameter bounds are common.

## Results

| C mask (″) | Pixels in full refit | Main θE (″) | G1 θE (″) | Non-C pooled test RMS | Old C test RMS |
|---|---:|---:|---:|---:|---:|
| 1.00 (original) | 1,423 | 1.2061 | 0.2834 | 12.16 | 12.60 |
| 1.15 | 1,399 | 1.2222 | ≈0 | 13.12 | 11.88 |
| 1.30 | 1,336 | 1.2266 | ≈0 | 13.54 | 13.52 |
| 1.40 | 1,293 | 1.2284 | ≈0 | 13.52 | 13.98 |

Both RMS columns use their respective whitened residuals, but over different pixels: five held-out folds for non-C and the fixed 25-pixel test for C. Training χ² across different masks is not a predictive model comparison, because the pixels differ.

- The main radius changes by about **1.8%** across the full fits. Across all held-out sector fits it spans **1.188–1.233″**. These are sensitivity ranges, not statistical error bars.
- Removing just 24 pixels beyond the original C guard takes G1 from **0.283″ to the lower bound** in the full fit. At the 1.40″ mask this persists with a free C flux or fixing it at 260–315 e⁻/s. On the original mask, freeing C gives G1 ≈0.224″. Across the arc-sector validation fits, G1 is substantially more variable than the main-lens radius, reaching ≈0.56″ in some splits. The inferred contribution is driven by which pixels are included.
- The 1.40″ cut raises the pooled non-C validation RMS by about **11%** relative to the original mask. Some sectors improve, others worsen. Neither the enlarged mask nor the unchanged setup produces noise-level residuals in these tests.

**Decision:** Do not switch the default to the wider mask or report a stand-alone G1 estimate from this model. Keep the original and wide-mask solutions as HST-only sensitivity cases. Before propagating a model to Gaia, compare a small predeclared set of G1 treatments on the same non-C regions, then propagate the spread instead of using a single G1 point estimate. A longer chain around one of these optima would not resolve the demonstrated mask dependence.

[Diagnostics figure](figures/hst_c_mask_robustness.png) · [Numerical results](figures/hst_c_mask_robustness.json) · [Reproduction code](hst_c_mask_robustness.py) · [Prior native-frame test](HST_C_NATIVE_WINGS.md)

To run on Linux/Colab, use the existing PSO notebook dependencies and frozen input bundle. The script's path defaults assume execution from the project folder. For a sequential run use `--workers 1`.
