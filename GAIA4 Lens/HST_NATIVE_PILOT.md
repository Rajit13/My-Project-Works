# HE 0435−1223: reciprocal native-exposure pilot

## Matched design

This is a pilot, not a claim of a calibrated precision likelihood. The eight HST pointings are sorted by time and split alternately into groups A and B, with four pointings per half. Take the short ramp and the first long ramp of each pointing, chosen by exposure time/order, so each half contributes four short frames and four long frames. The second long ramp is not used. The short native cores are fit independently within each half with the position-dependent F160W effective PSF (ePSF), a local background plane, and only good full-ramp samples. D lacks clean short-core samples in one pointing of half A, leaving three there.

In each direction, fit the **same training long frames** two ways: directly as detector pixels, or coadded onto the archive output grid first. Both fits condition on only that direction's training short-core positions and median C-core flux, share the original HST SIE, shear, foreground and host family, and are repeated with G1's mass zero or free. The native renderer uses each frame's WCS and its detector-position-specific ePSF sampled from the STScI library, with a detector-midpoint approximation for extended light. The training-only sum uses its own exposure-mixed PSF and short-range sky covariance. Both retain the same pre-existing archive geometry and smooth G1 light template, so this is a split prediction check conditional on shared preprocessing, not a fully blind experiment or an independent PSF calibration. The published full-stack lens parameters are **not** used to initialize the fits.

Render **both** predictions through the same native forward operator into the other half's long-exposure frames; compare the same good arc pixels and use no held-out lens pixels to tweak background, amplitudes, PSF, or alignment. A predetermined detector sky estimate from off-object pixels is used in every frame. Compare the four predicted image positions directly with separately extracted short-core centroids in the other half, in the same HST coordinate frame. Gaia was not used. Native arc scores below are raw detector-rate RMS, not interchangeable with earlier whitened drizzle scores.

| Train → test | G1 mass | Matched arc pixels | Held-out arc RMS, coadd → native (e⁻/s) | Held-out position RMS, coadd → native (mas) |
|---|---|---:|---:|---:|
| A → B | Off | 1,082 | 0.1670 → 0.1628 | 29.62 → 25.40 |
| A → B | Free | 1,082 | 0.1657 → 0.1611 | 23.50 → 19.50 |
| B → A | Off | 988 | 0.1474 → 0.1367 | 27.36 → 29.45 |
| B → A | Free | 988 | 0.1455 → 0.1352 | 24.70 → 26.68 |

**What replicated:** fitting detector pixels reduced the held-out arc RMS in all four matched comparisons, by about 2.5–7.2%. Normalizing by the same FLT errors and fixed rate floor preserves the direction of all four gains. This is a real predictive benefit in this pilot, not merely a lower training residual.

**What did not replicate:** the position predictions improved when training on A and testing on B, but worsened when training on B and testing on A. Direct short-core centroids differ between the halves by only **6.0 mas vector RMS**, whereas the native model predictions miss the independently measured positions by **19.5–29.5 mas**. The reciprocal prediction gate requiring improvement in both observables in both directions is not met. The successful arc prediction alone neither establishes a G1 mass nor rules out further improvements from PSF/foreground calibration.

**Decision:** keep detector-frame modelling as a useful upgrade for the arcs, but do not promote this pilot to a precision astrometric model or start scientific MCMC. If precision inference is required, tackle the astrometric discrepancy with a separately validated exposure-level PSF/alignment model or an independent imaging band, rather than extending the chain on this pilot. The 24-exposure archive has more depth than used here, and the fixed light family, library ePSF, and midpoint approximation are specific limitations of this test. Keep Gaia DR4 external to the HST fits.

[Score comparison figure](figures/hst_native_pilot.png) · [Numerical results and file IDs](figures/hst_native_pilot.json) · [Reproduction code](hst_native_pilot.py) · [Earlier MCMC decision](HST_MCMC_READINESS.md)

Run from the project folder using the previous HST pilot environment, including the frozen input bundle, tiled archive image, calibrated FLT files, and STScI WFC3 F160W effective PSF reference. File and argument options are shown in the script's help.
