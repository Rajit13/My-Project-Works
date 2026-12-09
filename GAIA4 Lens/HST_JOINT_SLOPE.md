# HE 0435−1223: does freeing the main-lens density slope help?

**Somewhat, but the slope is not measured.** In the matched HST-only comparison, introducing a free slope improves the four fitted image positions modestly and improves out-of-fold arc prediction by about 7–8%. All six full fits hit the upper slope bound, and the two nominal full fits hit the bound again after it is relaxed. The remaining astrometric and arc residuals do not justify precision MCMC.

## One controlled change

Replace the fixed-slope singular isothermal ellipsoid (SIE) with [lenstronomy's elliptical power law (EPL)](https://lenstronomy.readthedocs.io/en/latest/lenstronomy.LensModel.Profiles.html#module-lenstronomy.LensModel.Profiles.epl); `gamma` is the three-dimensional density slope (the isothermal case is 2). At gamma = 2 the two profiles were numerically checked on the baseline joint solutions: the maximum ray-traced coordinate difference was about 1.1 × 10⁻¹⁰ arcsec, and the largest image-basis discrepancy was about 1.2 × 10⁻¹¹ e⁻/s per unit amplitude. Allow 1.60–2.40 for the primary comparison. Keep the same mass centre, shear, G1 light and mass treatments, AGN and host conventions, PSF, C flux normalization, 1,373 full-fit imaging pixels, four direct HST astrometric constraints, and 149 pixels in the five guarded non-C arc folds. Fit both the G1-off and G1-free hypotheses. The nominal astrometric floor is 5 mas per coordinate; 3 and 10 mas are full-fit sensitivity tests. No Gaia data were read or used.

| G1 treatment | Position RMS: SIE → free slope | Arc test RMS: SIE → free slope | Imaging training χ²: SIE → free slope | Fitted slope |
|---|---:|---:|---:|---:|
| Mass off | 29.49 → 26.44 mas | 10.12 → 9.34 | 15,672.06 → 15,229.76 | 2.40 (bound) |
| Mass free | 25.26 → 22.10 mas | 9.60 → 8.93 | 15,552.91 → 15,120.68 | 2.40 (bound) |

Position RMS is evaluated on the four fitted HST centroids. Arc RMS is evaluated out of fold on the identical validation pixels in nominal whitened-noise units. This is not a comparison of independently held-out astrometry or a calibrated model-selection significance.

- The 2.40 upper bound was reached in all six full fits across the three astrometric floors and in **nine of ten** nominal sector fits. The tenth preferred 2.384.
- A diagnostic widens the upper bound to **2.80** for the two nominal full fits only. Both hit the new bound. Imaging training χ² falls further, but the position RMS **worsens** relative to the 2.40-capped solutions: **26.44 → 28.08 mas** (G1 off) and **22.10 → 24.85 mas** (G1 free). No wide-bound prediction scores are claimed because this diagnostic did not repeat the validation folds.
- Leaving G1 free does not resolve the interpretation: its nominal full-fit radius is 0.571″ but ranges from about **0.004″ to 0.586″** across the five sector fits. Neither that number nor gamma at its bound should be read as a mass measurement.

**Decision:** Retain the bounded EPL as a useful sensitivity case rather than promote its slope to a measurement or use it as the sole MCMC model. More room in the slope does not resolve the tension between the arcs and the image positions. The next meaningful decision is whether to improve the Hubble forward model (especially extended-light and PSF systematics) or keep these results explicitly exploratory.

[Primary grid and out-of-fold scores](figures/hst_joint_slope.json) · [Wider-bound check](figures/hst_joint_slope_boundary.json) · [Reproduction code](hst_joint_slope.py) · [Fixed-slope baseline](HST_JOINT_ASTROMETRY.md)

Run from the project folder with the same dependencies as the joint fit. The supplemental full-fit stress test is the same command with `--boundary-check --out figures/hst_joint_slope_boundary.json`.
