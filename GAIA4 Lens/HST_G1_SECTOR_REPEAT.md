# HE 0435−1223: does the sector-3 improvement replicate?

**No. The residual pattern repeats, but allowing G1's mass to vary improves the held-out sector in only one of the two HST exposure halves.**

## Controlled split

Start from the sector-3 comparison that supplied almost all of the original-mask G1 improvement. Keep the three exposures at each telescope pointing together. Split the eight pointings by alternating chronological order into two disjoint groups of four pointings (12 calibrated exposures and 4,969.79 s in each). Regrid onto the same archive output WCS. Each half has its own exposure-weighted STScI PSF and noise covariance estimated using its own blank-sky pixels. The reductions share the same instrument, PSF library, model family, and grid, so the halves are not tests against shared modelling systematics.

All models use the original C guard and the same fixed C amplitude as the paired fit. Keep G1's photometric template in both models and fit its light amplitude in both. Each half is separately fitted to the same 1,070 training pixels, with the entire old sector-3 footprint and its four-pixel covariance guard outside training. Score the 42 common sector pixels with at least 78% exposure weight in both halves (42 of the original 48). Refit the archive stack on those exact train/test masks as a control for coverage alone. Gaia was not used.

| HST data | Held-out whitened RMS, mass off → free | Raw RMS, mass off → free (e⁻/s per output pixel) | G1 Einstein radius when free |
|---|---:|---:|---:|
| Half A | 21.57 → 20.07 | 0.655 → 0.612 | 0.569″ |
| Half B | 20.41 → 20.41 | 0.591 → 0.591 | ≈0 |
| Archive stack, same 42 pixels | 29.46 → 27.21 | 0.635 → 0.593 | 0.569″ |

Even without G1 mass, the signed residual maps correlate at **r = 0.926** over the same 42 pixels. This shows a repeatable spatial mismatch, not just a one-half fluctuation. In half A the biggest squared-error reduction is at output pixel (22, 29), roughly 0.43″ from image A; the four highest-gain pixels account for 59% of the positive gain and sit 0.33–0.61″ from A. In half B, freeing G1 produces effectively no change, so the location of its largest numerical gain has no physical meaning. The residual maps alone cannot tell whether the mismatch is unmodelled extended light, a PSF error shared by both halves, or some other modelling error. No pixel-level significance is assigned to the map correlation or to the retrospectively identified sector.

**Decision:** Do not use the full-stack gain as evidence for a F160W-only G1 mass measurement. Keep G1-off and G1-free as sensitivity cases rather than tune another fit to sector 3. A longer PSO or MCMC run would not resolve this disagreement.

[Residual maps](figures/hst_g1_sector_repeat.png) · [Numerical results](figures/hst_g1_sector_repeat.json) · [Reproduction code](hst_g1_sector_repeat.py) · [Previous paired fit](HST_G1_PAIRED.md)

Run with the existing PSO notebook dependencies plus drizzle 3.1.0, the archived HST drizzle product, the 24 calibrated FLT exposures named in its FITS header, and the STScI F160W ePSF FITS. Portable paths are listed in the script's help.
