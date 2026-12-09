"""Freeze AGN image predictions from HST-only masses and HST core astrometry."""
import argparse,hashlib,json
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares,root
from threadpoolctl import threadpool_limits
import hst_c_mask_robustness as common

LABELS="ABCD"
ABD=[0,1,3]

def predict(par,xy):
    f=common.f
    xg,yg=f.d["g1_xy"]
    kw=[dict(theta_E=par['theta_E'],e1=par['e1_mass'],e2=par['e2_mass'],center_x=0.,center_y=0.),
        dict(gamma1=par['gamma1'],gamma2=par['gamma2'],ra_0=0.,dec_0=0.),
        dict(theta_E=par['g1_theta_E'],center_x=float(xg),center_y=float(yg))]
    def bs(x):
        return np.asarray(f.lens.ray_shooting(x[0],x[1],kw))
    def jac(x):
        length=1e-5
        return np.column_stack([(bs(x+e)-bs(x-e))/(2*length) for e in np.eye(2)*length])
    # Inverse local Jacobian converts source errors to a first-order image-plane residual.
    J=[np.linalg.inv(jac(x)) for x in xy]
    beta0=np.linalg.lstsq(np.concatenate([J[i] for i in ABD]),
                         np.concatenate([J[i]@bs(xy[i]) for i in ABD]),rcond=None)[0]
    def image(beta,i):
        x=xy[i]
        target=lambda q:bs(q)-beta
        p=root(target,x,jac=jac,tol=1e-10)
        if np.linalg.norm(target(p.x))<=1e-8 and np.linalg.norm(p.x-x)<.60:
            return p.x
        raise ValueError(f"{LABELS[i]} branch not found from HST position")
    def images(beta,indices):
        return np.array([image(beta,i) for i in indices])
    def residual(beta):
        return (images(beta,ABD)-xy[ABD]).ravel()
    # Fit two coordinates of the point source, not the mass model.
    fit=least_squares(residual,beta0,ftol=1e-10,gtol=1e-9,xtol=1e-10,max_nfev=80)
    if not fit.success:raise ValueError("point-source optimization did not converge")
    pred=images(fit.x,range(4))
    assert np.linalg.norm(pred[:,None]-pred[None,:],axis=2)[np.triu_indices(4,1)].min()>.5
    err=1000*np.linalg.norm(pred-xy,axis=1)
    return dict(AGN_source_EN_arcsec=fit.x.tolist(),EN_mas=(1000*pred).tolist(),
                predicted_minus_HST_core_norm_mas=err.tolist(),
                ABD_fit_rms_mas=float(np.sqrt(np.mean(err[ABD]**2))))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--notebook",type=Path,default=Path("GAIA4_Lens_PSO.ipynb"))
    p.add_argument("--inputs",type=Path,default=Path("data/hst_pso_inputs_v1.npz"))
    p.add_argument("--anchor",type=Path,default=Path("figures/hst_c_flux_anchor.json"))
    p.add_argument("--paired",type=Path,default=Path("figures/hst_g1_paired.json"))
    p.add_argument("--repeat",type=Path,default=Path("figures/hst_g1_sector_repeat.json"))
    p.add_argument("--cores",type=Path,default=Path("figures/hst_c_native_wings.json"))
    p.add_argument("--protocol",type=Path,default=Path("HST_GAIA_STATIC_PROTOCOL.md"))
    p.add_argument("--out",type=Path,default=Path("figures/hst_static_predictions.json"))
    a=p.parse_args()
    with threadpool_limits(limits=1,user_api="blas"):
        common.configure(a)
        f=common.f
        paired,repeat,cores=[json.loads(x.read_text()) for x in (a.paired,a.repeat,a.cores)]
        assert not any(x["gaia_used"] for x in (paired,repeat,cores))
        ref=dict((f"{q['radius_arcsec']:.2f}_{n}",q[n]["nonlinear_parameters"])
                 for q in paired["full_fits"] for n in ("mass_off","mass_free"))
        for i,q in enumerate(repeat["splits"]):
            for n in ("mass_off","mass_free"):
                ref[f"split_{'AB'[i]}_{n}"]=q[n]["parameters"]
        q0=f.d["centers_preflight"]
        sky=lambda X:(X@f.d["jac"].T+f.d["origin"])
        hst={}
        for s,group in cores["results"].items():
            for i,q in enumerate(group["splits"]):
                d=np.array([q["core_normalizations"][k]["shift"] for k in LABELS])
                hst[f"{s}_{'AB'[i]}"]=sky(q0+d)
        hst["native_primary"]=(hst["guarded_A"]+hst["guarded_B"])/2
        hst["drizzle_preflight"]=sky(f.d["centers"])
        rows=[];failed=[]
        for name,m in ref.items():
            for source,xy in hst.items():
                try:
                    v=predict(m,xy)
                    rows.append(dict(model=name,cores=source,**v))
                except (ValueError,np.linalg.LinAlgError) as err:
                    failed.append(dict(model=name,cores=source,message=str(err)))
        assert all(any(q["model"]==f"1.00_mass_{label}" and q["cores"]=="native_primary"
                       for q in rows) for label in ("off","free"))
    digest=dict(gaia_used=False,labels=list(LABELS),primary_models=["1.00_mass_off","1.00_mass_free"],
       primary_cores="native_primary",protocol_sha256=hashlib.sha256(a.protocol.read_bytes()).hexdigest(),
       input_hashes={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in [a.inputs,a.paired,a.cores,a.repeat]},
       empirical_core_EN_mas={k:(1000*v).tolist() for k,v in hst.items()},predictions=rows,failures=failed)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    a.out.write_text(json.dumps(digest,indent=2,allow_nan=False)+"\n")
    print(len(rows),len(failed))
    for k in rows:
        if k["cores"]=="native_primary":print(k["model"],k["predicted_minus_HST_core_norm_mas"])
    print("sha256",hashlib.sha256(a.out.read_bytes()).hexdigest())

if __name__=="__main__":
    main()
