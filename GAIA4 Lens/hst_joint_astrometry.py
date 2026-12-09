"""HST-only pilot: fit extended light and four native-frame AGN positions jointly."""
import argparse,json,multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.linalg import cholesky,solve_triangular
from scipy.ndimage import maximum_filter
from scipy.optimize import least_squares,nnls
from threadpoolctl import threadpool_limits
import hst_c_mask_robustness as old

CORE_STAMP_EXCLUDE=.43
COMMON_FRAME_MAS=5.
FLOORS=[0.,3.,5.,10.]
NOMINAL=5.
IC=6

def configure(args):
    global hst_emp,rep,bg,guard,tests,paper
    old.configure(args)
    q=old.f.d["centers_preflight"]
    j=old.f.d["jac"]
    c=json.loads(args.cores.read_text())
    paper=json.loads(args.paired.read_text())
    assert not (c["gaia_used"] or paper["gaia_used"])
    groups={}
    for k0,s in c["results"].items():
        groups[k0]=[1000*((q+np.array([item["core_normalizations"][k]["shift"] for k in "ABCD"]))@j.T+old.f.d["origin"])
                    for item in s["splits"]]
    hst_emp=np.mean(groups["guarded"],axis=0)
    # Difference/2 estimates repeatability of the mean of two equal halves.
    # Background shift is kept coherent across images, rather than divided by sqrt(n).
    rep=(groups["guarded"][0]-groups["guarded"][1]).ravel()/2
    bg=(np.mean(groups["fixed"],axis=0)-hst_emp).ravel()
    Y,X=np.indices(old.f.observed.shape)
    diff=np.stack([X-q[:,0,None,None],Y-q[:,1,None,None]],axis=0)
    sep=np.linalg.norm(np.einsum("ij,jklm->iklm",j,diff),axis=0)
    guard=np.min(sep,axis=0)>=CORE_STAMP_EXCLUDE
    tests={i:s&guard for i,s in old.scores.items()}
    assert min(s.sum() for s in tests.values())>=10
    print("astrometry budget, mas",rep.tolist(),bg.tolist(),"training",int((old.f.train&guard).sum()),
          "Ctest",int((old.f.holdout&guard).sum()),"folds",[int(s.sum()) for s in tests.values()],flush=True)

def covariance(fw):
    return fw**2*np.eye(8)+np.outer(rep,rep)+np.outer(bg,bg)+COMMON_FRAME_MAS**2*np.kron(np.ones((4,4)),np.eye(2))

def predict_points(g,xy,beta,approx=False):
    f=old.f
    gx,gy=f.d["g1_xy"]
    l=[dict(theta_E=g[0],e1=g[1],e2=g[2],center_x=0.,center_y=0.),
       dict(gamma1=g[3],gamma2=g[4],ra_0=0.,dec_0=0.),
       dict(theta_E=g[-1],center_x=float(gx),center_y=float(gy))]
    def shoot(q):
        a,b=f.lens.ray_shooting(q[:,0],q[:,1],l)
        return np.column_stack((a,b))
    def valjac(q):
        h=1e-5
        z=shoot(np.concatenate([q,q+[h,0],q-[h,0],q+[0,h],q-[0,h]]))
        z,d1,d2,d3,d4=np.split(z,5,axis=0)
        A=np.stack(((d1-d2)/(2*h),(d3-d4)/(2*h)),axis=2)
        return z,A
    if beta is None:
        z,A=valjac(xy)
        inv=np.linalg.inv(A)
        beta=np.linalg.lstsq(inv.reshape(-1,2),np.einsum("nij,nj->ni",inv,z).ravel(),rcond=None)[0]
        return beta
    x=xy.copy()
    for _ in range(1 if approx else 12):
        z,A=valjac(x)
        dz=z-beta
        if not approx and np.max(np.abs(dz))<2e-10:break
        dx=np.linalg.solve(A,dz[...,None])[...,0]
        if approx:return x-dx
        damp=np.maximum(1.,np.linalg.norm(dx,axis=1)/.12)
        x-=dx/damp[:,None]
    check=shoot(x)-beta
    good=bool(np.max(np.abs(check))<1e-8 and np.max(np.linalg.norm(x-xy,axis=1))<.45 and
              np.min(np.linalg.norm(x[:,None]-x[None,:],axis=2)[np.triu_indices(4,1)])>.5)
    return x,good,float(np.max(np.abs(check)))

def job(spec):
    sector,free,floor=spec
    f=old.f
    s=f.train&guard
    t=tests.get(sector)
    if t is not None:
        s &= ~maximum_filter(old.scores[sector],size=2*old.cut+1,mode="constant",cval=0)
        assert not np.any(old.V[np.ix_(s[f.train],t[f.train])])
    assert not np.any(s&f.holdout)
    L=cholesky(old.V[np.ix_(s[f.train],s[f.train])],lower=True)
    W=lambda a:solve_triangular(L,a,lower=True,check_finite=False)
    E=W(f._extra[:,s].T)
    y=W(f.observed[s])
    sky=W(np.ones(s.sum()));den=sky@sky
    y0=y-E[:,IC-3]*old.core
    y0-=sky*((sky@y0)/den)
    ids=[0,1,2,3,4,5,7]
    anc=cholesky(covariance(floor if floor else NOMINAL),lower=True)
    wa=lambda r:solve_triangular(anc,r.ravel(),lower=True,check_finite=False)
    xy=hst_emp/1000.
    def profile(v):
        im=f._design(v)
        D=np.column_stack((W(im[:,s].T),E))
        A=D[:,ids];A=A-np.outer(sky,(sky@A)/den)
        norm=np.maximum(np.linalg.norm(A,axis=0),1e-15)
        p=nnls(A/norm,y0,maxiter=400)[0]/norm
        r=y0-A@p
        c=np.zeros(8);c[ids]=p;c[IC]=old.core
        b=float(sky@(y-D@c)/den)
        return r,im,c,b

    names=list(f.names)
    ref=next(q for q in paper["full_fits"]+paper["validation_folds"]
             if q["radius_arcsec"]==1. and q["sector"]==sector)
    p0=np.array([ref["mass_off"]["nonlinear_parameters"][k] for k in names])
    p1=np.array([ref["mass_free"]["nonlinear_parameters"][k] for k in names])
    if not free:
        p0[-1]=p1[-1]=0.
    n=17 if free else 16
    def lift(a):return a[:17] if free else np.r_[a[:16],0.]
    def ast(v,b,exact):
        if not exact:return wa((predict_points(v,xy,b,approx=True)-xy)*1000.)
        q,valid,residual=predict_points(v,xy,b)
        if not valid: # a finite deterrent for a trial that exits the quad branch
            p=predict_points(v,xy,b,approx=True)
            r=wa((p-xy)*1000.)
            return np.sign(r+1e-12)*(100+np.abs(r))
        return wa((q-xy)*1000.)
    def opt(start,exact=False):
        if floor:
            a=np.r_[start[:n],predict_points(start,xy,None)] if len(start)==17 else start
            lo=np.r_[f.lo[:n],[-.5,-.5]];hi=np.r_[f.hi[:n],[.5,.5]]
        else:
            a=start[:n];lo=f.lo[:n];hi=f.hi[:n]
        def fun(z):
            v=lift(z);r=profile(v)[0]
            if not floor:return r
            return np.r_[r,ast(v,z[-2:],exact)]
        return least_squares(fun,a,bounds=(lo,hi),max_nfev=145,diff_step=1e-4,ftol=2e-7)

    with threadpool_limits(limits=1,user_api="blas"):
        starts=[p0,p1] if free else [p0, np.r_[old.theta1[:-1],0.]]
        # Use a linearized image-plane residual only to enter the right basin.
        # All published joint minima are then refined on exact image branches.
        rough=[opt(p) for p in starts]
        if floor:
            exact=[]
            for q in rough:
                # A zero-mass joint vector has 18 parameters; by construction it
                # is passed directly to opt, not mistaken for a 17-D lens vector.
                exact.append(opt(q.x,exact=True))
            best=min(exact,key=lambda q:q.cost)
        else:
            exact=[]
            best=min(rough,key=lambda q:q.cost)
        v=lift(best.x)
        if floor:b=best.x[-2:]
        else:
            b0=predict_points(v,xy,None)
            # For the image-only reference, use the *same four* HST points to
            # register only the AGN source. The mass parameters stay unchanged.
            b=least_squares(lambda z:ast(v,z,True),b0,ftol=1e-10,gtol=1e-10,xtol=1e-10).x
        pred,valid,closure=predict_points(v,xy,b)
        assert best.success and valid and closure<1e-8
        r,I,w,z=profile(v)
        image=np.einsum("i,ijk->jk",w,np.concatenate([I,f._extra]))+z
        pix=f.observed-image
        assert np.allclose(r,W(pix[s]),atol=1e-8)
        ares=(pred-xy)*1000.
        pos_chi=float(np.sum(wa(ares)**2))
        assert np.isclose(2*best.cost,r@r+(pos_chi if floor else 0.),rtol=1e-9)
        result=dict(sector=sector,free_G1=free,astrometry_floor_mas=floor,n_train=int(s.sum()),
                    imaging_chi2=float(r@r),astrometry_chi2=pos_chi,
                    per_image_position_norm_mas=np.linalg.norm(ares,axis=1).tolist(),
                    position_vector_rms_mas=float(np.sqrt(np.mean(np.sum(ares**2,axis=1)))),
                    main_theta_E_arcsec=float(v[0]),G1_theta_E_arcsec=float(v[-1]),C_amp_e_s=old.core,
                    AGN_source_EN_arcsec=b.tolist(),prediction_EN_mas=(1000*pred).tolist(),
                    exact_branch_error_arcsec=closure,nonlinear_parameters=dict(zip(names,v.tolist())),
                    starts_chi2=[float(2*q.cost) for q in (exact or rough)])
        ct=f.holdout&guard
        kc=ct[f.holdout]
        Vc=f._LC@f._LC.T
        cw=solve_triangular(cholesky(Vc[np.ix_(kc,kc)],lower=True),pix[ct],lower=True)
        result["old_C_core_safe_whitened_rms"]=float(np.sqrt(np.mean(cw*cw)))
        if t is not None:
            j=t[f.train]
            mw=solve_triangular(cholesky(old.V[np.ix_(j,j)],lower=True),pix[t],lower=True)
            result.update(n_holdout=int(t.sum()),heldout_whitened_sse=float(mw@mw),heldout_raw_sse=float(pix[t]@pix[t]))
    print("FIT",spec,result["imaging_chi2"],result["position_vector_rms_mas"],result["G1_theta_E_arcsec"],result.get("heldout_whitened_sse"),flush=True)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--notebook",type=Path,default=Path("GAIA4_Lens_PSO.ipynb"))
    p.add_argument("--inputs",type=Path,default=Path("data/hst_pso_inputs_v1.npz"))
    p.add_argument("--anchor",type=Path,default=Path("figures/hst_c_flux_anchor.json"))
    p.add_argument("--cores",type=Path,default=Path("figures/hst_c_native_wings.json"))
    p.add_argument("--paired",type=Path,default=Path("figures/hst_g1_paired.json"))
    p.add_argument("--out",type=Path,default=Path("figures/hst_joint_astrometry.json"))
    p.add_argument("--workers",type=int,default=5)
    a=p.parse_args()
    with threadpool_limits(limits=1,user_api="blas"):configure(a)
    jobs=[(0,g,z) for z in FLOORS for g in (False,True)]
    jobs += [(i,g,z) for i in tests for z in (0.,NOMINAL) for g in (False,True)]
    results=[]
    if a.workers==1:results=list(map(job,jobs))
    else:
        with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context("fork")) as p:
            results=list(p.map(job,jobs))
    val=[]
    for g in (False,True):
        for z in (0.,NOMINAL):
            rows=[q for q in results if q["sector"] and q["free_G1"]==g and q["astrometry_floor_mas"]==z]
            n=sum(q["n_holdout"] for q in rows)
            val.append(dict(free_G1=g,astrometry_floor_mas=z,n_holdout=n,
              pooled_whitened_arc_rms=float(np.sqrt(sum(q["heldout_whitened_sse"] for q in rows)/n)),
              pooled_raw_arc_rms=float(np.sqrt(sum(q["heldout_raw_sse"] for q in rows)/n)),
              fold_position_rms_mas=[q["position_vector_rms_mas"] for q in rows],
              fold_G1_arcsec=[q["G1_theta_E_arcsec"] for q in rows]))
    out=dict(gaia_used=False,core_exclusion_arcsec=CORE_STAMP_EXCLUDE,nominal_floor_mas=NOMINAL,
             added_common_translation_mas=COMMON_FRAME_MAS,direct_HST_centroids_EN_mas=hst_emp.tolist(),
             repeatability_of_mean_EN_mas=rep.tolist(),background_shift_EN_mas=bg.tolist(),
             astrometry_covariance_nominal_mas2=covariance(NOMINAL).tolist(),
             full=[q for q in results if not q["sector"]],validation=val,
             folds=[q for q in results if q["sector"]])
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print("VALIDATION",json.dumps(val),flush=True)

if __name__=="__main__":
    main()
