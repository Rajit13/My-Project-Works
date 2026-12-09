"""HST-only matched test of free vs. fixed foreground Sérsic indices."""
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
FLOORS=[3.,5.,10.]
N_BOUNDS=((1.5,6.),(.5,2.5))
NOMINAL=5.
IC=6

def configure(args):
    global hst_emp,rep,bg,guard,tests,paper,reference,nesting
    old.configure(args)
    q=old.f.d["centers_preflight"]
    j=old.f.d["jac"]
    c=json.loads(args.cores.read_text())
    paper=json.loads(args.paired.read_text())
    reference=json.loads(args.joint.read_text())
    assert not (c["gaia_used"] or paper["gaia_used"] or reference["gaia_used"])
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

    f=old.f; engine=f.engine
    xg,yg=map(float,f.d["g1_xy"])
    original=f._design

    def design(v):
        t,e1,e2,g1,g2,sx,sy,sr,se1,se2,gr,ge1,ge2,r2,e12,e22,n1,n2,tg1=map(float,v)
        kl=[dict(theta_E=t,e1=e1,e2=e2,center_x=0.,center_y=0.),
            dict(gamma1=g1,gamma2=g2,ra_0=0.,dec_0=0.),
            dict(theta_E=tg1,center_x=xg,center_y=yg)]
        ks=[dict(amp=1.,R_sersic=sr,n_sersic=1.,e1=se1,e2=se2,center_x=sx,center_y=sy)]
        gm=[dict(amp=1.,R_sersic=gr,n_sersic=n1,e1=ge1,e2=ge2,center_x=0.,center_y=0.)]
        gn=[dict(amp=1.,R_sersic=r2,n_sersic=n2,e1=e12,e2=e22,center_x=0.,center_y=0.)]
        return np.array([engine.image(kwargs_lens=kl,kwargs_source=ks,lens_light_add=False,point_source_add=False),
                         engine.image(kwargs_lens_light=gm,source_add=False,point_source_add=False),
                         engine.image(kwargs_lens_light=gn,source_add=False,point_source_add=False)])
    f.names=[*f.names[:-1],"n_foreground_1","n_foreground_2",f.names[-1]]
    f.lo=np.r_[f.lo[:-1],*[k[0] for k in N_BOUNDS],f.lo[-1]]
    f.hi=np.r_[f.hi[:-1],*[k[1] for k in N_BOUNDS],f.hi[-1]]
    values=[]
    for g in (False,True):
        q=next(q for q in reference["full"] if q["astrometry_floor_mas"]==NOMINAL and q["free_G1"]==g)
        v=vec(q,(3.,1.))
        old_im=original(np.r_[v[:-3],v[-1]])
        new_im=design(v)
        values.append(dict(free_G1=g,image_max_e_per_s_per_unit_amplitude=float(np.max(np.abs(old_im-new_im)))))
        assert np.array_equal(old_im,new_im)
    nesting=values
    print("NESTING",nesting,flush=True)
    f._design=design

def vec(q,n):
    m={**q["nonlinear_parameters"],"n_foreground_1":n[0],"n_foreground_2":n[1]}
    return np.array([m[k] for k in old.f.names])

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
    pool=reference["full"] if sector==0 else reference["folds"]
    ref=next(q for q in pool if q["sector"]==sector and q["free_G1"]==free and q["astrometry_floor_mas"]==floor)
    assert ref["n_train"]==s.sum()
    if t is not None:assert ref["n_holdout"]==t.sum()
    n=len(names) if free else len(names)-1
    def lift(a):return a[:len(names)] if free else np.r_[a[:n],0.]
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
            a=np.r_[start[:n],predict_points(start,xy,None)] if len(start)==len(names) else start
            lo=np.r_[f.lo[:n],[-.5,-.5]];hi=np.r_[f.hi[:n],[.5,.5]]
        else:
            a=start[:n];lo=f.lo[:n];hi=f.hi[:n]
        def fun(z):
            v=lift(z);r=profile(v)[0]
            if not floor:return r
            return np.r_[r,ast(v,z[-2:],exact)]
        return least_squares(fun,a,bounds=(lo,hi),max_nfev=145,diff_step=1e-4,ftol=2e-7)

    with threadpool_limits(limits=1,user_api="blas"):
        starts=[vec(ref,n) for n in ((3.,1.),(2.,1.7),(4.5,.8))]
        rough=[opt(p) for p in starts]
        exact=[opt(q.x,exact=True) for q in rough]
        best=min(exact,key=lambda q:q.cost)
        if not best.success:
            exact.append(opt(best.x,exact=True))
            best=min(exact,key=lambda q:q.cost)
        v=lift(best.x)
        b=best.x[-2:]
        pred,valid,closure=predict_points(v,xy,b)
        assert best.success and valid and closure<1e-8
        r,I,w,z=profile(v)
        image=np.einsum("i,ijk->jk",w,np.concatenate([I,f._extra]))+z
        pix=f.observed-image
        assert np.allclose(r,W(pix[s]),atol=1e-8)
        ares=(pred-xy)*1000.
        pos_chi=float(np.sum(wa(ares)**2))
        assert np.isclose(2*best.cost,r@r+pos_chi,rtol=1e-9)
        assert 2*best.cost<=ref["imaging_chi2"]+ref["astrometry_chi2"]+.05
        result=dict(sector=sector,free_G1=free,astrometry_floor_mas=floor,n_train=int(s.sum()),
                    imaging_chi2=float(r@r),astrometry_chi2=pos_chi,
                    per_image_position_norm_mas=np.linalg.norm(ares,axis=1).tolist(),
                    position_vector_rms_mas=float(np.sqrt(np.mean(np.sum(ares**2,axis=1)))),
                    main_theta_E_arcsec=float(v[0]),foreground_Sersic_n=v[-3:-1].tolist(),
                    foreground_index_at_bound=[bool(min(abs(z-p) for p in q)<1e-4) for z,q in zip(v[-3:-1],N_BOUNDS)],
                    G1_theta_E_arcsec=float(v[-1]),C_amp_e_s=old.core,
                    fixed_n_position_vector_rms_mas=ref["position_vector_rms_mas"],
                    fixed_n_imaging_chi2=ref["imaging_chi2"],fixed_n_astrometry_chi2=ref["astrometry_chi2"],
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
            result.update(n_holdout=int(t.sum()),heldout_whitened_sse=float(mw@mw),heldout_raw_sse=float(pix[t]@pix[t]),fixed_n_heldout_whitened_sse=ref["heldout_whitened_sse"])
    print("FIT",spec,result["imaging_chi2"],result["position_vector_rms_mas"],result["foreground_Sersic_n"],result["G1_theta_E_arcsec"],result.get("heldout_whitened_sse"),flush=True)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--notebook",type=Path,default=Path("GAIA4_Lens_PSO.ipynb"))
    p.add_argument("--inputs",type=Path,default=Path("data/hst_pso_inputs_v1.npz"))
    p.add_argument("--anchor",type=Path,default=Path("figures/hst_c_flux_anchor.json"))
    p.add_argument("--cores",type=Path,default=Path("figures/hst_c_native_wings.json"))
    p.add_argument("--paired",type=Path,default=Path("figures/hst_g1_paired.json"))
    p.add_argument("--joint",type=Path,default=Path("figures/hst_joint_astrometry.json"))
    p.add_argument("--out",type=Path,default=Path("figures/hst_joint_foreground.json"))
    p.add_argument("--workers",type=int,default=5)
    a=p.parse_args()
    with threadpool_limits(limits=1,user_api="blas"):configure(a)
    jobs=[(0,g,z) for z in FLOORS for g in (False,True)]
    jobs += [(i,g,NOMINAL) for i in tests for g in (False,True)]
    results=[]
    if a.workers==1:results=list(map(job,jobs))
    else:
        with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context("fork")) as p:
            results=list(p.map(job,jobs))
    val=[]
    for g in (False,True):
        for z in (NOMINAL,):
            rows=[q for q in results if q["sector"] and q["free_G1"]==g and q["astrometry_floor_mas"]==z]
            n=sum(q["n_holdout"] for q in rows)
            val.append(dict(free_G1=g,astrometry_floor_mas=z,n_holdout=n,
              pooled_whitened_arc_rms=float(np.sqrt(sum(q["heldout_whitened_sse"] for q in rows)/n)),
              pooled_raw_arc_rms=float(np.sqrt(sum(q["heldout_raw_sse"] for q in rows)/n)),
              fixed_n_pooled_whitened_arc_rms=float(np.sqrt(sum(q["fixed_n_heldout_whitened_sse"] for q in rows)/n)),
              fold_foreground_indices=[q["foreground_Sersic_n"] for q in rows],
              fold_position_rms_mas=[q["position_vector_rms_mas"] for q in rows],
              fold_G1_arcsec=[q["G1_theta_E_arcsec"] for q in rows]))
    out=dict(gaia_used=False,foreground_Sersic_index_bounds=list(N_BOUNDS),fixed_index_nesting=nesting,core_exclusion_arcsec=CORE_STAMP_EXCLUDE,nominal_floor_mas=NOMINAL,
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
