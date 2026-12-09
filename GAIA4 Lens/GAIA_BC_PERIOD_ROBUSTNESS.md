# HE 0435−1223: sensitivity to omitting one Gaia observing period

**B–C stays the strongest of the six pairs in every omission. Its apparent statistical significance does not.** The injection-recovery sensitivity is much less affected by leaving out a period than the observed p-value is.

Remove each of the 39 original synchronized Gaia observing periods in turn from every pair. Preserve the original period labels for all retained visits; do not join or subdivide periods after a removal. Refit the intercept and geometric projection terms and the third-harmonic alternative. Recalculate the six-pair maximum threshold from 49,999 synchronized null sign flips. Recalculate the B–C injection curve over 40,000 phase draws and sign-flipped noise realizations. Use the same draws across omissions so differences largely reflect the deletion rather than Monte Carlo variation. The all-data path reproduces the [original injection test](GAIA_BC_INJECTION.md). The Hubble and lenstronomy models were not changed.

| Quantity | All observations | Range over the 39 single-period removals |
|---|---:|---:|
| Fitted B–C third-harmonic amplitude | 0.741 mas | 0.547–0.945 mas |
| B–C p-value, adjusted for the six-pair search | 0.0578 | 0.0171–0.3027 |
| Recovery of an injected 0.74 mas B–C harmonic | 56.1% | 49.7–60.8% |
| 50% phase-averaged B–C recovery amplitude | 0.685 mas | 0.642–0.743 mas |
| 90% phase-averaged B–C recovery amplitude | 1.220 mas | 1.151–1.352 mas |
| System-wide false-alarm fraction on separate zero-signal draws | 5.11% | 4.85–5.19% |

Eight omissions put the B–C p-value below 0.05, but the 39 runs share most of their data and are not independent tests or opportunities to choose a detection. The chronological period with the most leverage on the apparent support is period 2: removing it drops seven of 78 B–C visits, changes the fitted amplitude from 0.741 to 0.547 mas, and raises the adjusted p-value to 0.303. Removing the final period (two visits) gives the smallest adjusted p-value, 0.017. Those outcomes document sensitivity to the sampling; neither is a reason to exclude an otherwise usable period.

**Manuscript interpretation:** B–C consistently gave the largest third-harmonic improvement, but its threshold crossing was not robust to individual observing periods. Report the all-data adjusted p-value and retain the period-deletion range as an influence diagnostic, not a confidence interval. Sensitivity to an injected harmonic was comparatively stable within these single deletions: the 90%-recovery threshold stayed between 1.15 and 1.35 mas. This is detection sensitivity for the tested along-scan harmonic and resampling null, not independent evidence for an astrophysical cause or an upper limit on perturber mass.

[Influence figure](figures/gaia_bc_period_robustness.png) · [All 39 runs](figures/gaia_bc_period_robustness.json) · [Reproduction code](gaia_bc_period_robustness.py)
