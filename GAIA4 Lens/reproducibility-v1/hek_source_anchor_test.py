"""Exploratory source-anchor check using committed HE 0435 HST mass fits.
Run from the GAIA4-Lens repository root, python /path/hek_source_anchor_test.py --out /path/result.json
Requires the same environment as hst_static_predictions.py.
"""
import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from astropy.coordinates import SkyCoord
from astropy import units as u
from threadpoolctl import threadpool_limits
import hst_static_predictions as pred

LABELS = "ABCD"
IDX = range(4)
PAIRS = list(combinations(IDX, 2))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def registered(q, g, training):
    delta = q - g
    return delta - delta[training].mean(axis=0)

def rms(q):
    return float(np.sqrt(np.mean(np.sum(q**2, axis=1))))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    paths = SimpleNamespace(notebook=Path("GAIA4_Lens_PSO.ipynb"),
                            inputs=Path("data/hst_pso_inputs_v1.npz"),
                            anchor=Path("figures/hst_c_flux_anchor.json"))
    frozen, paired_path, gaia_path, original = map(Path, ["figures/hst_static_predictions.json",
        "figures/hst_g1_paired.json", "data/gaia_static_centroids.json","figures/gaia_static_vs_hst.json"])
    freeze, paired, cat, baseline = [json.loads(f.read_text()) for f in (frozen,paired_path,gaia_path,original)]
    assert not freeze["gaia_used"] and not paired["gaia_used"]
    assert digest(paired_path)==freeze["input_hashes"]["hst_g1_paired.json"]
    assert digest(frozen)==baseline["predictions_sha256"] and digest(gaia_path)==baseline["gaia_input_sha256"]
    gc = SkyCoord([cat["images"][k]["ra_deg"] for k in LABELS],
                  [cat["images"][k]["dec_deg"] for k in LABELS],unit="deg")
    east,north = gc[0].spherical_offsets_to(gc)
    g = np.column_stack([east.to_value(u.mas),north.to_value(u.mas)])
    ds = np.array([gc[i].separation(gc[j]).mas for i,j in PAIRS])
    assert np.max(np.abs(ds - [x["gaia_separation_mas"] for x in baseline["pairs"]])) < 1e-8
    rows=[]
    with threadpool_limits(limits=1,user_api="blas"):
        pred.common.configure(paths)
        pair = next(x for x in paired["full_fits"] if x["radius_arcsec"]==1)
        for mod in ("mass_off","mass_free"):
            pars=pair[mod]["nonlinear_parameters"]
            for label,y in freeze["empirical_core_EN_mas"].items():
                h=np.asarray(y,dtype=float)
                for held in IDX:
                    train=[i for i in IDX if i!=held]
                    # predict fits the two source coordinates only; the reused helper calls
                    # this training-set global ABD. The omitted centroid only locates a branch.
                    pred.ABD=train
                    v=pred.predict(pars, h/1000.)
                    xy=np.asarray(v["EN_mas"])
                    if held==2:
                        check=next(x for x in freeze["predictions"] if x["cores"]==label and x["model"]=="1.00_"+mod)
                        assert np.max(np.abs(xy-check["EN_mas"]))<1e-5
                        cb=next(x for x in baseline["model_predictions"] if x["cores"]==label and x["model"]=="1.00_"+mod)
                        assert abs(rms(registered(xy,g,list(IDX)))-cb["translation_only_vector_rms_mas"])<1e-6
                    rr=registered(xy,g,train)
                    drr=registered(h,g,train)
                    sep=np.array([np.linalg.norm(xy[i]-xy[j]) for i,j in PAIRS])-ds
                    rows.append(dict(mass=mod, centroids=label, omitted=LABELS[held],
                        source_anchors="".join(LABELS[i] for i in train), source_EN_arcsec=v["AGN_source_EN_arcsec"],
                        training_HST_fit_rms_mas=v["ABD_fit_rms_mas"], omitted_predicted_minus_HST_mas=float(np.linalg.norm(xy[held]-h[held])),
                        omitted_predicted_minus_Gaia_anchor_registered_mas=float(np.linalg.norm(rr[held])),
                        omitted_direct_HST_minus_Gaia_anchor_registered_mas=float(np.linalg.norm(drr[held])),
                        four_image_prediction_Gaia_rms_mas=rms(registered(xy,g,list(IDX))),
                        four_image_direct_HST_Gaia_rms_mas=rms(registered(h,g,list(IDX))),
                        pair_prediction_minus_Gaia_mas=dict(zip((LABELS[i]+LABELS[j] for i,j in PAIRS),sep.tolist()))))
    assert len(rows)==48 and all(np.isfinite(x["four_image_prediction_Gaia_rms_mas"]) for x in rows)
    for x in rows:
        if x["centroids"]=="native_primary":
            print(*(x[k] for k in ("mass","omitted","four_image_prediction_Gaia_rms_mas","omitted_predicted_minus_Gaia_anchor_registered_mas","omitted_direct_HST_minus_Gaia_anchor_registered_mas","omitted_predicted_minus_HST_mas")))
    result={"scope":"Post hoc source-anchor sensitivity, not a new mass fit, a blind test, or an independent published model. For a held image only the source-coordinate fit omits its HST centroid; the centroid supplies the branch seed. The four-image registration uses all four; the separate omitted-image metric uses a translation from the other three.",
            "inputs_sha256":{str(f):digest(f) for f in (frozen,paired_path,gaia_path,original,paths.inputs,paths.notebook,paths.anchor)},
            "rows":rows}
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    with a.out.with_suffix(".csv").open("w",newline="") as f:
        flat=[{**{k:v for k,v in row.items() if k!="pair_prediction_minus_Gaia_mas"},**row["pair_prediction_minus_Gaia_mas"]} for row in rows]
        cw=csv.DictWriter(f,fieldnames=list(flat[0]))
        cw.writeheader();cw.writerows(flat)
if __name__=="__main__":
    main()
