# Image C centroid check

The HST-only preflight is complete. Re-estimating C's center improved the prediction on the same **25 untouched wing pixels**, but did not remove the residual. Exploratory HST optimization can start; a final inference is not justified yet.

[Diagnostic figure](figures/hst_c_core_centroid.png) · [Numerical results](figures/hst_c_core_centroid.json) · [Analysis cell](hst_c_core_centroid.py)

## Method

Keep the STScI F160W reference PSF, simple host + multi-plane G1, and the fixed extended and neighboring-light estimate from the previous diagnostic. On the combined image, estimate position and scalar flux from the nine good pixels within 0.22″ of C's initial center. Reducing the aperture to 0.19″ selects exactly the same pixels here, so it is not an independent sensitivity test. As a separate sampling check, estimate one sky position from native core pixels in all eight short F160W exposures, requiring full integration and good DQ, with individual exposure fluxes and a detector-sampled library PSF. Also fit alternating groups of four short exposures. For every position, use the same drizzled-core-only rule for its comparison flux, then score the same 25 untouched wings under the same covariance. Gaia is not used.

| Center estimate | Δx (pixel) | Δy (pixel) | Held-out wing RMS |
|---|---:|---:|---:|
| Initial center | +0.000 | +0.000 | 13.27 |
| Drizzled core | +0.022 | -0.051 | 11.76 |
| Drizzled smaller core | +0.022 | -0.051 | 11.76 |
| Native short exposures | +0.111 | -0.107 | 12.06 |
| Native short A | +0.100 | -0.087 | 11.94 |
| Native short B | +0.127 | -0.132 | 12.49 |

The combined-stack core fit lowers held-out RMS by **11.4%**. Native short exposures give a larger downward shift and a different x shift; their wing prediction also improves, but less. These are diagnostic shifts, not calibrated astrometric offsets. Neither method eliminates the structured residual.

## Handoff to a first exploratory PSO run

- Start from the simple Sérsic host + SIE/shear + multi-plane G1 with the projected STScI PSF. Keep the HST quasar core mask and Gaia holdout. Treat the drizzled- and native-core C centers as HST-only sensitivity variants, not as Gaia constraints.
- Run multiple independent seeds and save each best parameter vector, objective history, and predicted HST image/residual map under identical scoring conditions. Preserve the withheld C-wing score as a separate diagnostic. A first run is exploratory even if the optimization converges.
- Compare the independent PSO outcomes and residual maps before committing to MCMC, and freeze the HST model and astrometric registration before comparing with Gaia. Do not interpret C's remaining structure as a mass detection.

## Reproduce

Run the HST-only sections of [the main notebook](GAIA4_Lens.ipynb) through the local-PSF check, then use this cell in the same runtime (or execute the linked script in that namespace):

```python
from hashlib import sha256
from urllib.request import urlopen

url = "https://raw.githubusercontent.com/Rajit13/My-Project-Works/main/GAIA4%20Lens/hst_c_core_centroid.py"
with urlopen(url, timeout=60) as response:
    code = response.read()
assert sha256(code).hexdigest() == "99933d894112d229d96611651287bcfa43e157ce014e2b41c6c231fb24e643a7"
exec(compile(code, "hst_c_core_centroid.py", "exec"))
```
