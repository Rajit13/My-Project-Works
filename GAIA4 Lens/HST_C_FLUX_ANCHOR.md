# HE 0435−1223: Hubble-only image C flux test

The same 1,423 training pixels, 25 held-out C-wing pixels, masked quasar cores, PSF, source and lens model, and frozen correlated-noise objective were used in all four refits. Gaia was not used. Each fixed-flux case was locally optimized from two training-only starting vectors. The independent anchor is the **286.27 e⁻/s** estimated from C's HST core; the wings scored below did not set that flux. The ±20% cases probe sensitivity, not an uncertainty interval or a data-driven flux selection.

| Flux treatment | C amplitude (e⁻/s) | Training χ² | Held-out C RMS | Main lens θE (″) | G1 θE (″) |
|---|---:|---:|---:|---:|---:|
| Free | 32.49 | 19,703.35 | 22.38 | 1.2091 | 0.2196 |
| 80% of core | 229.02 | 19,826.05 | 7.63 | 1.2068 | 0.2697 |
| Core estimate | 286.27 | 19,908.03 | 12.60 | 1.2061 | 0.2834 |
| 120% of core | 343.52 | 20,010.89 | 19.04 | 1.2055 | 0.2969 |

The independent anchor improves held-out C RMS by **44%** with a **1.0%** increase in training χ². Significant residuals remain, notably outside the C region as well. The 80% sensitivity row gives the lowest held-out score, but adopting it *because* it scored best would tune against the test. The main lens radius is more stable than G1's; these are model sensitivity results, not parameter error bars. Estimate C's flux uncertainty outside its scored wings and propagate it before treating any G1 constraint or MCMC interval as scientific.

[Diagnostic plot](figures/hst_c_flux_anchor.png) · [Exact fit results](figures/hst_c_flux_anchor.json) · [Refit script](hst_c_flux_anchor.py)

To reproduce in the pinned Python environment documented in the [PSO notebook](GAIA4_Lens_PSO.ipynb):

```bash
python hst_c_flux_anchor.py \
  --notebook GAIA4_Lens_PSO.ipynb \
  --inputs data/hst_pso_inputs_v1.npz \
  --core-results figures/hst_c_core_centroid.json
```
