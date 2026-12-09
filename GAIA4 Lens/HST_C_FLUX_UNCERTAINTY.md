# HE 0435−1223: image C flux uncertainty

Eight independent calibrated WFC3/IR F160W short exposures (43.98 s each, program 12889) were fit in their native detector coordinates. We use only good, full-integration core pixels within 0.22″ of the HST preflight centre and exclude any native pixel whose square drizzle footprint could overlap one of the 25 held-out C wing pixels. Each exposure has one amplitude and the group shares a sky centroid. We use the position-dependent STScI ePSF, normalized within the equivalent 11-drizzled-pixel radius, with a fixed non-C light estimate from a training-only model. No Gaia data were used.

The nominal native-fit fluxes span **268.44–281.80 e⁻/s** (mean **276.49**, sample SD **4.26**). The alternating four-exposure groups give **277.17** and **276.37 e⁻/s**. Changes to aperture, non-C background, weighting, PSF normalization, and centroid treatment were assessed without using the held-out wings. The largest offset from the full-drizzle core estimate (**286.27 e⁻/s**) was **16.65 e⁻/s**, from forcing the native fits to use the full-drizzle centroid.

For the sensitivity refits, use the full-drizzle flux as the prior mean and a working Gaussian width of **17.18 e⁻/s**, the quadrature sum of the short-ramp scatter (not the standard error of the mean) and that largest offset. This is not a calibrated confidence interval. All reductions share the same PSF family, and the short ramps contribute to the full drizzle, so this width does not rule out a bias common to both. The prior and width were set before scoring the held-out pixels.

| Flux treatment | C fitted (e⁻/s) | Imaging χ² | Flux penalty χ² | Held-out C RMS | Main θE (″) | G1 θE (″) |
|---|---:|---:|---:|---:|---:|---:|
| Free, previous | 32.49 | 19703.35 | 0 | 22.38 | 1.20912 | 0.21959 |
| Half working width (8.59 e⁻/s) | 238.01 | 19837.55 | 31.55 | 8.19 | 1.20666 | 0.27188 |
| Working width (17.18 e⁻/s) | 163.37 | 19757.73 | 51.15 | 8.38 | 1.20749 | 0.25395 |
| Double working width (34.37 e⁻/s) | 85.91 | 19712.39 | 33.99 | 16.11 | 1.20829 | 0.23632 |
| Fixed core, previous | 286.27 | 19908.03 | 0 | 12.60 | 1.20612 | 0.28341 |

The PSF-wing amplitude pulled to **163.37 e⁻/s**, about **7.2 working widths** below the core estimate. At this setting the held-out residual is smaller than with either a completely free or a fixed amplitude, but its RMS is still **8.38** times the nominal whitened noise. That is evidence of a core-to-wing model mismatch, not evidence that the photometric flux is 163 e⁻/s or that G1's mass is measured to high precision. Quote no scientific MCMC intervals from this fit yet; the main radius is comparatively stable, whereas G1 still shifts with the width. The diagnostic cannot distinguish point-source PSF mismatch from mismodelled extended light. Keep Gaia held out.

[Code](hst_c_flux_uncertainty.py) · [Numerical results](figures/hst_c_flux_uncertainty.json) · [Previous fixed-flux experiment](HST_C_FLUX_ANCHOR.md) · [STScI WFC3 PSF library](https://www.stsci.edu/hst/instrumentation/wfc3/data-analysis/psf)

To reproduce: use the frozen HST bundle and PSO notebook, the previous anchor JSON, the HST archive drizzle product, STScI F160W ePSF library FITS and eight associated FLTs (filenames are identified by exposure time in the drizzle primary header). Supply paths using the script's `--help`.
