# HE 0435−1223: joint Hubble imaging and point-position pilot

**Adding native Hubble positions helps both astrometry and held-out arcs, but the current lens family still misses the four image positions by 25–29 mas RMS at the nominal weighting. This is not ready for scientific MCMC.** Gaia was not loaded or used in the fit, uncertainty model, or scores below.

## What changed

- Use the mean of the two independent short-exposure, off-stamp-background native centroid fits for A/B/C/D. Their half-difference estimates the repeatability of the mean (up to 3.1 mas in a coordinate). The difference between the two background treatments contributes a coherent systematic term (up to 0.9 mas).
- Use a descriptive astrometric covariance: the outer products of those two signed vectors, a shared 5 mas translation term per axis to allow for uncertain core-to-lens registration, and an independent per-coordinate floor of 3, 5, or 10 mas. The 5 mas floor is the nominal choice; with all terms its marginal errors are 7.1–7.7 mas per coordinate, correlated across images. The floors are sensitivity choices, not calibrated confidence intervals.
- Mask all imaging pixels within 0.43″ of **any** quasar in both imaging-only and joint fits. This conservatively separates the native 0.22″ core samples from drizzled arc pixels to reduce double use of the same photons. There are 1,373 training pixels, 12 core-safe pixels from the older C test, and 149 scored pixels in the same five non-C spatial folds. Keep the original covariance guard. Since the masks and astrometric statistics changed, the image-only position errors below are not the older arc-only *versus Gaia* results.
- Retain the frozen imaging family, G1 photometry, HST PSF, fixed point-source templates, and the earlier C-wing amplitude as controlled inputs. Fit an independent AGN source position with the mass model, not the extended host centre. The imaging PSF centroids stay at their empirical locations; the exact ray-traced image centres are scored through a separate astrometric term. A linearized position fit initializes the optimizer, but the reported joint fits use exact image-plane roots, with all four branches checked.

## Matched comparison

| G1 mass case | Astrometry in fit? | Four-image HST position RMS | Imaging training χ² | Pooled held-out arc RMS |
|---|---|---:|---:|---:|
| Off | No | 82.91 mas | 15,536.39 | 11.42 |
| Off | Yes, nominal | 29.49 mas | 15,672.06 | 10.12 |
| Free | No | 76.63 mas | 15,421.69 | 11.32 |
| Free | Yes, nominal | 25.26 mas | 15,552.91 | 9.60 |

The image-only rows optimize only the pixels; for their astrometric score, optimize just the AGN source with all four HST positions and leave the lens mass unchanged. The arc RMS is in units of the working whitened noise and remains far above one. The nominal joint fits have astrometric χ² ≈77 across eight coordinate components, a descriptive mismatch rather than a formal significance.

Tightening the per-coordinate floor to 3 mas lowers the remaining full-fit position RMS to 24.59 mas (G1 off) or 18.28 mas (G1 free), with a larger imaging penalty. Loosening it to 10 mas leaves 44.53 and 41.87 mas. At the nominal weighting, the free-G1 full fit prefers 0.549″, but the corresponding five spatial folds span effectively zero to 0.563″. That is model sensitivity, not a measurement of G1. The nominal fit with G1 mass free has its largest individual error is C at 35.88 mas.

**MCMC gate:** Do not interpret a long chain around this optimum as precise mass or substructure inference. The next useful change is a small HST-only model comparison that tests one additional physical degree of freedom at a time (for example a constrained mass-centre offset or a free density slope), while holding the same astrometric budget and validation folds fixed. The criterion is improved simultaneous prediction of image positions and held-out arcs, not just lower training χ².

[Numerical results](figures/hst_joint_astrometry.json) · [Reproduction code](hst_joint_astrometry.py) · [Earlier static comparison](HST_GAIA_STATIC_RESULT.md)
