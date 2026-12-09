# HE 0435−1223: Gaia DR4 B–C scan-angle detectability

**A 0.74 mas signal of the tested shape would be recovered about 56% of the time.** The phase-averaged 50% and 90% recovery amplitudes are 0.69 and 1.22 mas at a nominal 5% system-wide false-alarm rate. These are sensitivity estimates for a directed third harmonic of the differential along-scan positions, not for a perturber mass.

## Preserved inputs and test

Use the same four [Gaia DR4 epoch astrometry](https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_astrometry/ssec_dm_epoch_astrometry.html) products and A–D identifications as the earlier notebook. Match detections from the same field of view within 1 s, then use common accepted astrometric-field CCD slots, projecting both source tangent planes into one frame and averaging with the original formal CCD weights. For B–C this gives 78 matched visits and 677 paired CCD samples. At the visit level, use the original unweighted test: intercept plus east/north projection terms under the null, with sine and cosine of three times the directed relative scan angle under the alternative. The statistic is the decrease in visit mean squared error, compared across the six image pairs.

Assign one sign per observing period, synchronized across every source pair, and multiply the reduced-model residuals by those signs. Period boundaries are time gaps greater than one day in the shared union of all visit times; there are 39. This preserves the simultaneous residual products within a block, including cross-pair dependence, rather than treating the six pairs as independent. Calibrate the maximum statistic over all pairs from 49,999 null sign draws and use a separate 40,000-draw set for the recovery calculation.

For each signal amplitude sample a uniform unknown phase. Inject the directed third harmonic at source CCD level with opposite signs and half-amplitude in B and C. Thus a 1 mas injection means a **1 mas differential B–C amplitude**; it also changes the four other pairs containing B or C, and not A–D. Propagate the unit sine and cosine through the real source tangent planes and CCD combiner before injecting them into the synchronized null trials. A direct nonlinear projection check agrees with the linear injection to better than 5 × 10⁻¹³ mas for the tested input. Count B–C as recovered only if its own statistic exceeds the system-wide threshold; separately count trials in which it is also the strongest pair. The HST lens model is not fitted or used to shape the injected signal. Changing a static lens-image separation is a first-harmonic effect accounted for in the pair null, not the third harmonic tested here.

## Results

| Calibration or recovery metric | Result |
|---|---:|
| Six-pair false-alarm rate in separate zero-signal trials | 5.11% |
| 95th percentile of six-pair maximum MSE gain | 0.1876 mas² |
| Actual B–C MSE gain; six-pair adjusted p | 0.1818 mas²; 0.05778 |
| B–C recovery at injected 0.74 mas | 56.13% |
| B–C recovered and strongest pair at 0.74 mas | 53.95% |
| Any pair exceeds threshold at 0.74 mas | 59.48% |
| B–C 50% recovery, averaged over phase | 0.69 mas |
| B–C 90% recovery, averaged over phase | 1.22 mas |

At 0.74 mas the recovery fraction ranges from **32% to 78%** across 12 phase bins. The corresponding 90% recovery thresholds range from **0.87 to 1.55 mas**. The binomial Monte Carlo interval at 0.74 mas is **55.64–56.62%**, conditional on the adopted resampling model; it is not a systematic uncertainty interval on Gaia's astrometry.

These results reproduce the earlier adjusted p-value rather than convert it into a detection. The period-flip null assumes blockwise sign symmetry; it uses residuals from the observed quad and can retain correlated systematics and remnants of real signals in the noise amplitudes. The six-pair calibration covers these specific third-harmonic tests, not a search over all harmonic orders, samples, or analyst choices. This is **a sensitivity result for these observations and this signature**. It does not provide a posterior probability that the observed feature is real and does not show whether blending, calibration, or lensing caused it.

[Recovery curve](figures/gaia_bc_injection.png) · [All trials summarized by amplitude and phase](figures/gaia_bc_injection.json) · [Reproduction code](gaia_bc_injection.py) · [Lens-model versus Gaia static positions](HST_GAIA_STATIC_RESULT.md)
