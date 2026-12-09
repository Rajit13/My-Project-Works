"""Paired HST fits with G1 mass set to zero or free; G1 photometry stays in both."""
import argparse,json,multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.linalg import cholesky
from scipy.ndimage import maximum_filter
from scipy.optimize import least_squares,nnls
from threadpoolctl import threadpool_limits
import hst_c_mask_robustness as mask

def compare(key):
    radius,sector=key
    f=mask.f
    valid=f.train&(mask.rr>=radius)
    h=None if sector==0 else mask.scores[sector]
    if h is not None:
        valid &= ~maximum_filter(h,size=2*mask.cut+1,mode="constant",cval=0)
        assert not np.any(valid&h)
        assert not np.any(mask.V[np.ix_(valid[f.train],h[f.train])])
    assert not np.any(valid&f.holdout)
    L=cholesky(mask.V[np.ix_(valid[f.train],valid[f.train])],lower=True)
    y=mask.whitening(L,f.observed[valid])
    t=mask.whitening(L,np.ones(valid.sum()))
    t2=t@t
    E=mask.whitening(L,f._extra[:,valid].T)
    z=y-mask.core*E[:,mask.IC-3]
    z-=t*((t@z)/t2)
    ids=np.arange(8)
    ids=ids[ids!=mask.IC]
    q0=reference[key]
    previous=np.array([q0["nonlinear_parameters"][k] for k in f.names])
    assert q0["C_flux_mode"]=="core" and q0["n_train"]==valid.sum()
    if h is not None:
        h0=h[f.train]
        Lh=cholesky(mask.V[np.ix_(h0,h0)],lower=True)
        assert q0["n_held"]==h.sum()

    def linear(v):
        main=f._design(v)
        D=np.column_stack((mask.whitening(L,main[:,valid].T),E))
        A=D[:,ids];M=A-np.outer(t,(t@A)/t2)
        norm=np.maximum(np.linalg.norm(M,axis=0),1e-15)
        weights=np.zeros(8)
        weights[ids]=nnls(M/norm,z,maxiter=400)[0]/norm
        residual=z-M@weights[ids]
        weights[mask.IC]=mask.core
        sky=float(t@(y-D@weights)/t2)
        return residual,main,weights,sky

    def optimize(g1_fixed,starts):
        active=np.arange(len(f.names)) if g1_fixed is None else np.arange(len(f.names)-1)
        def full(p):
            return p if g1_fixed is None else np.r_[p,g1_fixed]
        tries=[least_squares(lambda p:linear(full(p))[0],start[active],
                   bounds=(f.lo[active],f.hi[active]),max_nfev=220,diff_step=1e-4,ftol=1e-7)
                for start in starts]
        best=min(tries,key=lambda opt:opt.cost)
        if not best.success:
            trials=least_squares(lambda p:linear(full(p))[0],best.x,bounds=(f.lo[active],f.hi[active]),
                                 max_nfev=260,diff_step=1e-4,ftol=1e-7)
            tries.append(trials)
            best=min(tries,key=lambda opt:opt.cost)
        assert best.success
        v=full(best.x)
        r,ims,weights,sky=linear(v)
        res=f.observed-np.einsum("i,ijk->jk",weights,np.concatenate([ims,f._extra]))-sky
        assert np.allclose(r,mask.whitening(L,res[valid]),atol=1e-8)
        wc=mask.whitening(f._LC,res[f.holdout])
        out=dict(chi2=float(r@r),nonlinear_parameters=dict(zip(f.names,v.tolist())),
                 G1_light_amplitude=float(weights[3]),old_C_whitened_rms=float(np.sqrt(np.mean(wc**2))),
                 attempts=[dict(chi2=float(2*x.cost),nfev=x.nfev,status=x.status) for x in tries])
        if h is not None:
            w=mask.whitening(Lh,res[h])
            out.update(heldout_whitened_sse=float(w@w),heldout_whitened_rms=float(np.sqrt(np.mean(w*w))),
                       heldout_raw_rms=float(np.sqrt(np.mean(res[h]**2))))
        return v,out

    with threadpool_limits(limits=1,user_api="blas"):
        v0,off=optimize(0.,[previous,mask.theta0,mask.theta1])
        trial=v0.copy()
        trial[-1]=.25
        v1,on=optimize(None,[previous,v0,trial])
        assert v0[-1]==0 and on["chi2"]<=off["chi2"]+.05
        assert on["chi2"]<=q0["train_chi2"]+.05
    out=dict(radius_arcsec=radius,sector=sector,n_train=int(valid.sum()),
             n_test=0 if h is None else int(h.sum()),mass_off=off,mass_free=on,
             training_chi2_gain_for_free=off["chi2"]-on["chi2"])
    if h is not None:out["holdout_sse_gain_for_free"]=off["heldout_whitened_sse"]-on["heldout_whitened_sse"]
    print("PAIR",radius,sector,on["nonlinear_parameters"]["theta_E"],on["nonlinear_parameters"]["g1_theta_E"],
          out["training_chi2_gain_for_free"],out.get("holdout_sse_gain_for_free"),flush=True)
    return out

def main():
    global reference
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--notebook",type=Path,default=Path("GAIA4_Lens_PSO.ipynb"))
    p.add_argument("--inputs",type=Path,default=Path("data/hst_pso_inputs_v1.npz"))
    p.add_argument("--anchor",type=Path,default=Path("figures/hst_c_flux_anchor.json"))
    p.add_argument("--mask-results",type=Path,default=Path("figures/hst_c_mask_robustness.json"))
    p.add_argument("--out",type=Path,default=Path("figures/hst_g1_paired.json"))
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    init=json.loads(args.mask_results.read_text())
    assert not init["gaia_used"]
    reference={(q["mask_radius_arcsec"],q["sector"]):q for q in init["full_fits"]+init["fold_fits"]
               if q["C_flux_mode"]=="core"}
    with threadpool_limits(limits=1,user_api="blas"):mask.configure(args)
    assert init["inputs_sha"]==mask.f.input_sha and init["core_anchor_e_s"]==mask.core
    # Same five pre-existing validation regions. Scores are never used to choose starts.
    pairs=[(r,i) for i in [0,*mask.scores] for r in (mask.RADII[0],mask.RADII[-1])]
    if args.workers==1: rows=list(map(compare,pairs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context("fork")) as ex:
            rows=list(ex.map(compare,pairs))
    validation=[]
    for radius in (mask.RADII[0],mask.RADII[-1]):
        cv=[x for x in rows if x["radius_arcsec"]==radius and x["sector"]]
        n=sum(q["n_test"] for q in cv)
        assert n==165
        val=dict(radius_arcsec=radius,n_test=n)
        for name in ("mass_off","mass_free"):
            val[name+"_pooled_rms"]=float(np.sqrt(sum(q[name]["heldout_whitened_sse"] for q in cv)/n))
            val[name+"_pooled_raw_rms"]=float(np.sqrt(sum(q[name]["heldout_raw_rms"]**2*q["n_test"] for q in cv)/n))
        val["wins_for_mass_free"]=sum(q["holdout_sse_gain_for_free"]>0 for q in cv)
        val["sector_gains"]=[q["holdout_sse_gain_for_free"] for q in cv]
        validation.append(val)
    digest=dict(gaia_used=False,inputs_sha=mask.f.input_sha,same_G1_light_template=True,C_flux_reference_e_s=mask.core,
                exact_zero_in_off_case=True,full_fits=[q for q in rows if not q["sector"]],
                validation=validation,validation_folds=[q for q in rows if q["sector"]])
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(digest,indent=2,allow_nan=False)+"\n")
    print("RESULT",json.dumps(validation),flush=True)

if __name__=="__main__":
    main()
