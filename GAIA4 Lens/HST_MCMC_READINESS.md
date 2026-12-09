# HE 0435−1223: extended-light test and MCMC decision

**No-go for scientific MCMC with the current F160W model.** Changing the extended light lowers the fit error on the pixels used for training, but it does not improve the four HST image positions at the nominal uncertainty and does not materially improve the independent arc predictions. This is a model/likelihood limitation, not a request for more PSO iterations.

## Controlled comparison

The test changes the **foreground galaxy light only**: instead of fixing the two concentric Sérsic components at indices 3 and 1, allow the indices to vary in [1.5, 6.0] and [0.5, 2.5]. This addresses the earlier finding that subtraction of extended light changes C's inferred core and wing flux. The previous model is exactly nested: fixing the indices at 3 and 1 produces identical image basis arrays. Both models use the same fixed-slope main-lens mass profile, host model, shear, G1 light and mass-on/off treatments, library PSF, point-source templates, C flux normalization, imaging covariance, four direct native HST centroids and astrometry budget. The 1,373 full-fit imaging pixels and the same 149 non-C validation pixels across five guarded folds are unchanged. Gaia was not read or used.

The nominal comparison uses the 5 mas independent astrometric floor, with 3 and 10 mas for full-fit sensitivity. Three initial foreground shapes were refined on the exact image-plane position objective. A scientific pilot would require credible simultaneous position and out-of-fold arc predictions and consistency across exposure halves. The four position offsets here are in-sample; the arc scores are out-of-fold.

| G1 mass | Training image χ²: fixed → free indices | HST position RMS: fixed → free | Held-out arc RMS: fixed → free |
|---|---:|---:|---:|
| Off | 15,672.06 → 13,979.03 | 29.49 → 31.80 mas | 10.12 → 10.15 |
| Free | 15,552.91 → 13,872.04 | 25.26 → 27.96 mas | 9.60 → 9.51 |

Arc RMS is in units of the existing approximate whitened noise. Lower is better, but neither fit gets close to the nominal noise scale. The raw held-out RMS confirms the tiny relative difference: with G1 free it is 0.2163 → 0.2159 e⁻/s per output pixel. The second Sérsic index hits its lower bound of 0.5 in all six full fits and ten validation fits. This is another reason not to interpret the light-shape fit physically. At the tight 3 mas floor, the free-G1 position RMS is still 18.35 mas, essentially the fixed-index result (18.28 mas), not a rescue by stronger weighting. Since the candidate already fails the simultaneous-improvement test, no new exposure-split confirmation was attempted.

## Readiness decision

- **Do not schedule a new PSO run for this model.** The three starts for each nominal full fit converge to the same score, and the problem is prediction, not optimization.
- **Do not run scientific MCMC on this likelihood.** It would quantify uncertainty *conditional on a fit that still misses the measured image positions and arcs*. The earlier free-slope model is a useful sensitivity comparison, but its slope tracked whichever upper bound was supplied.
- **Keep the Gaia finding separate.** Direct native HST positions agreed much more closely with Gaia DR4 than the original lens predictions did. That static check is already done; adding Gaia as another constraint now would not solve the HST model discrepancy or create independent validation.

If precise mass inference is needed, the next substantive investment is an exposure-level forward model with calibrated per-exposure PSFs and a more flexible but validated source/foreground separation, or additional independent imaging. Do not keep changing one parameter at a time in this same drizzled-image setup. The current results are useful as sensitivity diagnostics, not a new G1 or perturbation measurement.

[Complete scores](figures/hst_joint_foreground.json) · [Code](hst_joint_foreground.py) · [Joint baseline](HST_JOINT_ASTROMETRY.md) · [Free-slope comparison](HST_JOINT_SLOPE.md) · [Gaia static comparison](HST_GAIA_STATIC_RESULT.md)
