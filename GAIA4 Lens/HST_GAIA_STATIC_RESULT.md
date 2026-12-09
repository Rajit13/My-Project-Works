# HE 0435−1223: direct Hubble positions agree much better with Gaia than the lens predictions do

The two lens models, the sensitivity cases, and the comparison rule were frozen in commit [5832cdc](https://github.com/Rajit13/My-Project-Works/commit/5832cdccf5ff2a6cb3878dacedde3d708e6ab5c6) before the Gaia positions were read for this comparison. The HST-only prediction file has SHA-256 `126e49439f213e52dc31d7c2daf29d77277d93907ce26cd98ce500d383b1ce4f`. All 48 HST model/centroid combinations returned four distinct image solutions. No HST lens, source, or registration was tuned to the Gaia data.

Gaia positions are the four matched [ESA DR4 main-catalogue](https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_main_source_catalogue/ssec_dm_gaia_source.html) coordinates at DR4's J2017.5 reference epoch, returned by TAP. They match the source reference coordinates in the four archived [epoch astrometry](https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_astrometry/ssec_dm_epoch_astrometry.html) files exactly; the per-transit residuals were not used. This is a static geometry check, not a proper-motion or scan-angle test. The positions query did not supply formal catalogue covariance; no Gaussian significances are quoted.

## Six separations, independent of registration

Positive numbers mean the HST geometry has a longer separation than Gaia. All differences are in mas.

| Pair | Gaia separation | Direct HST minus Gaia | Lens prediction minus Gaia, G1 off | Lens prediction minus Gaia, G1 free | Lens-model sensitivity range |
|---|---:|---:|---:|---:|---:|
| AB | 1576.56 | -2.11 | +44.79 | +43.50 | +5.3 to +109.8 |
| AC | 2539.22 | -0.67 | +26.33 | +34.01 | +20.0 to +200.2 |
| AD | 1866.79 | -1.26 | -15.64 | -14.50 | -131.3 to -13.1 |
| BC | 1522.03 | +1.67 | -24.64 | -20.54 | -31.7 to +26.1 |
| BD | 2232.96 | +0.78 | +1.91 | +2.88 | -48.0 to +5.2 |
| CD | 1832.86 | +1.73 | +36.94 | +46.74 | +34.9 to +236.1 |

Fitting only a common translation across all four images gives **1.22 mas** vector RMS for the direct native HST centroids, versus **25.29 mas** and **27.23 mas** for the original-mask lens predictions with G1 off and free. The direct primary separations differ from Gaia by at most **2.11 mas**; across the four individual native-core checks, the largest absolute pair difference is **3.68 mas**. The older drizzle-based centroid stress test deviates by up to **25.52 mas**, so the primary agreement does not establish a universal two-mas HST astrometric precision. Neither the centroid ranges nor the deliberately varied lens fits are posterior intervals.

**What this rules out:** The tens-of-mas residuals in the frozen predictions are not comparably large disagreements between the direct native HST and Gaia positions. For example, both reference models overpredict C–D by 37–47 mas while the direct native HST comparison differs by 1.73 mas. The model-based B–C offset even changes sign across the broader HST sensitivity grid. The current arc-only mass models, even after registering an AGN source with A/B/D, are not adequate as a precision astrometric null. This is not evidence for a new perturber, nor does it confirm or refute the separate scan-angle result.

If precision lens astrometry is the goal, the next model should incorporate the four native HST quasar centroids, with an explicit centroid/PSF systematic budget, alongside the extended light. Gaia has now been inspected for this endpoint; rechecking against these same catalogue positions after a new model is useful, but is no longer a blind test.

[Comparison figure](figures/gaia_static_vs_hst.png) · [Full comparison](figures/gaia_static_vs_hst.json) · [Comparison code](compare_gaia_static.py) · [Frozen protocol](HST_GAIA_STATIC_PROTOCOL.md)
