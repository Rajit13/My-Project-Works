#!/usr/bin/env bash
# Run from this public release checkout. Writes only to the supplied new directory.
set -euo pipefail
s=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname "$s")
out=${1:?Usage: bash reproducibility-v1/replay.sh NEW_OUTPUT_DIRECTORY}
mkdir -- "$out"
out=$(cd "$out" && pwd)
work="$out/work"
mkdir -p "$work/paper"
cp -R "$root/data" "$root/figures" "$work/"
cp "$root/"*.py "$root/"*.ipynb "$root/HST_GAIA_STATIC_PROTOCOL.md" "$work/"
cp "$s/"{gaia_k35_crosscheck.py,hek_source_anchor_test.py} "$work/"
cp "$s/"gaia_dr4_k35_{esa,ari,snr}.csv "$work/data/"
cp "$s/"{make_figures.py,make_evidence.py} "$work/paper/"
cd "$work"
sha256sum --check "$s/input_sha256.txt"
export OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
mkdir "$out/replayed"
python compare_gaia_static.py --out "$out/replayed/gaia_static_vs_hst.json"
python gaia_bc_injection.py --out "$out/replayed/gaia_bc_injection.json"
python gaia_bc_period_robustness.py --out "$out/replayed/gaia_bc_period_robustness.json"
python gaia_k35_crosscheck.py --out "$out/replayed/gaia_k35_crosscheck.json"
python hek_source_anchor_test.py --out "$out/replayed/source_anchor_results.json"
python paper/make_evidence.py
python paper/make_figures.py
python - "$out" "$s" <<'PY'
import json, math, pathlib, sys
out,s=map(pathlib.Path,sys.argv[1:])
names=("gaia_static_vs_hst", "gaia_bc_injection", "gaia_bc_period_robustness",
       "gaia_k35_crosscheck", "source_anchor_results")
def close(a,b):
    if isinstance(a, bool) or isinstance(b, bool): return a is b
    if isinstance(a,(float,int)) and isinstance(b,(float,int)):
        return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-9)
    if isinstance(a,dict) and isinstance(b,dict):
        return a.keys()==b.keys() and all(close(v,b[k]) for k,v in a.items())
    if isinstance(a,list) and isinstance(b,list):
        return len(a)==len(b) and all(close(v,w) for v,w in zip(a,b))
    return a==b
for n in names:
    where=s if n=="source_anchor_results" else out/"work"/"figures"
    ref=(where/(n+".json")).read_bytes()
    got=(out/"replayed"/(n+".json")).read_bytes()
    if ref==got: print(n+": byte-identical")
    else:
        assert close(json.loads(ref),json.loads(got)), n
        print(n+": numerical match")
PY
echo "Regenerated tables and figures are under $work/paper."
