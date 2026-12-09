# HE 0435−1223 HST/Gaia DR4 reproducibility files

Companion to *Milliarcsecond agreement between HST and Gaia DR4 astrometry
of HE 0435−1223*, Fahim R. Shwadhin. No access to any private repository is
required. This directory supplements the immutable
[baseline snapshot](https://github.com/Rajit13/My-Project-Works/tree/caf719b950d9c652a00889c82c7628ba2371952e/GAIA4%20Lens);
the baseline is preserved alongside it. The companion files correspond to
the arXiv v1 analysis, not a new fit or an external JWST comparison.

## Run the main comparisons and rebuild the figures

Download a ZIP or clone the **public repository version containing this
directory**. From its `GAIA4 Lens` directory, create a Python 3.12 environment
with `pip install -r reproducibility-v1/tested-versions.txt`, then run:

```bash
bash reproducibility-v1/replay.sh ../he0435-replay
```

The output directory must not already exist. This rebuilds the direct and
fixed-model HST/Gaia comparison, original harmonic test with recovery,
period omission test, third/fifth-harmonic extension, and source-anchor
sensitivity, comparing all five outputs to the frozen results. It also
regenerates the evidence tables and figure PDFs without refitting any mass
model. The three exact four-source Gaia TAP extracts are included here
under the terms in [DATA-CREDIT.md](DATA-CREDIT.md). The documented ADQL
queries allow readers to retrieve them separately.

## Archive inputs for the native detector checks

The full detector exposures and PSF are not needed to replay the main
comparisons above. For redoing the native exposure analysis, download the
24 calibrated HST files listed in [hst_exposures.tsv](hst_exposures.tsv) to
`exposures/`. Get `PSFSTD_WFC3IR_F160W.fits` from the
[STScI WFC3 PSF library](https://www.stsci.edu/hst/instrumentation/wfc3/data-analysis/psf),
put it in `data/hst/`, and check it against [hst_psf_sha256.txt](hst_psf_sha256.txt).
The F160W mosaic and cutout and the frozen native-pilot output are in the
baseline. See [reproduction.txt](reproduction.txt) and the
[original pilot notes](../HST_NATIVE_PILOT.md). The detector optimizations
are separate from the quick frozen-results replay.

The arXiv LaTeX source bundle compiles the paper without needing to run
Python or download data. Raw archive inputs are not required to compile it.
