# HE 0435−1223: manuscript figures

This folder is separate from the exploratory plots in [`../figures/`](../figures/).
The visual reference is the [AstroBridge BDLensing paper source](https://github.com/AstroBridge/BDLensing/tree/8a3c7b2fbdffcbc967af5816af07f8ebfa7d0c80/paper)
and the [published A&A paper](https://doi.org/10.1051/0004-6361/202453239).
The HST panels follow its square data / reconstruction / normalized-residual
layout, with a common data/model stretch, orientation arrows, angular scale, and
a zero-centered residual color bar. The Gaia panels use the same serif typography
and are sized for the full two-column text width. All panels use this project's data.

| PDF | Contents |
|---|---|
| `figures/fig01_hst_model.pdf` | HST F160W cutout (A–D), frozen HST-only lenstronomy image-plane reconstruction, and per-pixel normalized residual. |
| `figures/fig02_static_astrometry.pdf` | HST–Gaia DR4 separation differences for six pairs, with translation-aligned position RMS for the four images. |
| `figures/fig03_gaia_scan_angle.pdf` | Six-pair adjusted p-values, leave-one-period-out sensitivity, and B–C injection–recovery. |

Use `\input{figures.tex}` from a manuscript in this folder. The figure blocks
are A&A `figure*` environments, with labels and draft captions.
For the standalone preview, use the A&A `aa.cls` (also available from the
BDLensing paper directory above) and TeX Live with `graphicx` and `txfonts`;
run `pdflatex figure_preview.tex` twice from this folder.

To regenerate, run `python paper/make_figures.py` from the `GAIA4 Lens` project
with NumPy, SciPy, Matplotlib, and the HST analysis environment
(`lenstronomy==1.14.3`, `astropy==8.0.3`). The plotting script reads the frozen
HST bundle and paired-model results, reproduces the training chi-square by
solving only the linear flux/background coefficients (lens parameters fixed),
and plots the existing Gaia result JSONs. It does not rerun PSO, MCMC, or Gaia
calibration. The scan-angle figure uses the K3/K5 cross-check results
(`../figures/gaia_k35_crosscheck.json`, from commit
[`bee5418`](https://github.com/Rajit13/My-Project-Works/commit/bee54187f84cbcf9fba5cbf4402fad122042cfd0)).
The recovery curves are sensitivity to an injected instrumental harmonic,
not to an astrophysical lens perturbation.
