"""HST-only paired slope test: EPL replaces the fixed-slope SIE in the joint fit."""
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
SLOPE_BOUNDS=(1.60,2.40)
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

    from astropy.cosmology import FlatLambdaCDM
    from lenstronomy.LensModel.lens_model import LensModel
    from lenstronomy.Data.imaging_data import ImageData
    from lenstronomy.Data.psf import PSF
    from lenstronomy.ImSim.image_model import ImageModel
    from lenstronomy.LightModel.light_model import LightModel
    f=old.f
    d=f.d
    g1x,g1y=map(float,d["g1_xy"])
    z_l,z_g,z_s=map(float,d["redshifts"])
    lens=LensModel(["EPL","SHEAR","SIS"],z_source=z_s,
                   lens_redshift_list=[z_l,z_l,z_g],multi_plane=True,
                   cosmo=FlatLambdaCDM(H0=70,Om0=.3),observed_convention_index=[2])
    prior_lens=f.lens
    prior_design=f._design
    img=ImageData(image_data=f.observed,noise_map=d["err"],ra_at_xy_0=float(d["origin"][0]),
                  dec_at_xy_0=float(d["origin"][1]),transform_pix2angle=d["jac"])
    light=LightModel(["SERSIC_ELLIPSE"])
    engine=ImageModel(img,PSF(psf_type="PIXEL",kernel_point_source=d["kernel"]),
                     lens,light,light,kwargs_numerics=dict(supersampling_factor=2))

    def params(v):
        t,e1,e2,g1,g2,*_=v
        return [dict(theta_E=t,e1=e1,e2=e2,gamma=v[-2],center_x=0.,center_y=0.),
                dict(gamma1=g1,gamma2=g2,ra_0=0.,dec_0=0.),
                dict(theta_E=v[-1],center_x=g1x,center_y=g1y)]

    def design(v):
        t,e1,e2,g1,g2,sx,sy,sr,se1,se2,gr,ge1,ge2,r2,e12,e22,slope,tg1=map(float,v)
        ks=[dict(amp=1.,R_sersic=sr,n_sersic=1.,e1=se1,e2=se2,center_x=sx,center_y=sy)]
        gm=[dict(amp=1.,R_sersic=gr,n_sersic=3.,e1=ge1,e2=ge2,center_x=0.,center_y=0.)]
        gn=[dict(amp=1.,R_sersic=r2,n_sersic=1.,e1=e12,e2=e22,center_x=0.,center_y=0.)]
        return np.array([engine.image(kwargs_lens=params(v),kwargs_source=ks,lens_light_add=False,point_source_add=False),
                         engine.image(kwargs_lens_light=gm,source_add=False,point_source_add=False),
                         engine.image(kwargs_lens_light=gn,source_add=False,point_source_add=False)])
    f.names=[*f.names[:-1],"gamma_main",f.names[-1]]
    f.lo=np.r_[f.lo[:-1],SLOPE_BOUNDS[0],f.lo[-1]]
    f.hi=np.r_[f.hi[:-1],SLOPE_BOUNDS[1],f.hi[-1]]
    values=[]
    for g in (False,True):
        q=next(q for q in reference["full"] if q["astrometry_floor_mas"]==NOMINAL and q["free_G1"]==g)
        v=vec(q,2.)
        po=[dict(z) for z in params(v)];po[0].pop("gamma")
        src0=np.asarray(prior_lens.ray_shooting(*(hst_emp/1000.).T,po))
        src1=np.asarray(lens.ray_shooting(*(hst_emp/1000.).T,params(v)))
        old_im=prior_design(np.r_[v[:-2],v[-1]])
        new_im=design(v)
        values.append(dict(free_G1=g,ray_trace_max_arcsec=float(np.max(np.abs(src0-src1))),
                           image_max_e_per_s_per_unit_amplitude=float(np.max(np.abs(old_im-new_im)))))
        assert np.max(np.abs(src0-src1))<1e-6 and np.allclose(old_im,new_im,atol=1e-5,rtol=1e-4)
    nesting=values
    print("NESTING",nesting,flush=True)
    f.lens=lens
    f.engine=engine
    f._design=design

def vec(q,slope):
    return np.array([slope if k=="gamma_main" else q["nonlinear_parameters"][k] for k in old.f.names])

def covariance(fw):
    return fw**2*np.eye(8)+np.outer(rep,rep)+np.outer(bg,bg)+COMMON_FRAME_MAS**2*np.kron(np.ones((4,4)),np.eye(2))

def predict_points(g,xy,beta,approx=False):
    f=old.f
    gx,gy=f.d["g1_xy"]
    l=[dict(theta_E=g[0],e1=g[1],e2=g[2],gamma=g[-2],center_x=0.,center_y=0.),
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
        starts=[vec(ref,s) for s in (2.,1.86,2.14)]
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
                    main_theta_E_arcsec=float(v[0]),density_slope_gamma=float(v[-2]),
                    slope_at_bound=bool(min(abs(v[-2]-p) for p in SLOPE_BOUNDS)<1e-4),
                    G1_theta_E_arcsec=float(v[-1]),C_amp_e_s=old.core,
                    SIE_position_vector_rms_mas=ref["position_vector_rms_mas"],
                    SIE_imaging_chi2=ref["imaging_chi2"],SIE_astrometry_chi2=ref["astrometry_chi2"],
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
            result.update(n_holdout=int(t.sum()),heldout_whitened_sse=float(mw@mw),heldout_raw_sse=float(pix[t]@pix[t]),SIE_heldout_whitened_sse=ref["heldout_whitened_sse"])
    print("FIT",spec,result["imaging_chi2"],result["position_vector_rms_mas"],result["density_slope_gamma"],result["G1_theta_E_arcsec"],result.get("heldout_whitened_sse"),flush=True)
    return result

def main():
    global SLOPE_BOUNDS
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--notebook",type=Path,default=Path("GAIA4_Lens_PSO.ipynb"))
    p.add_argument("--inputs",type=Path,default=Path("data/hst_pso_inputs_v1.npz"))
    p.add_argument("--anchor",type=Path,default=Path("figures/hst_c_flux_anchor.json"))
    p.add_argument("--cores",type=Path,default=Path("figures/hst_c_native_wings.json"))
    p.add_argument("--paired",type=Path,default=Path("figures/hst_g1_paired.json"))
    p.add_argument("--joint",type=Path,default=Path("figures/hst_joint_astrometry.json"))
    p.add_argument("--out",type=Path,default=Path("figures/hst_joint_slope.json"))
    p.add_argument("--workers",type=int,default=5)
    p.add_argument("--boundary-check",action="store_true",
                   help="Widen upper gamma bound to 2.8; nominal full fits only, not a new CV ranking.")
    a=p.parse_args()
    if a.boundary_check:SLOPE_BOUNDS=(SLOPE_BOUNDS[0],2.80)
    with threadpool_limits(limits=1,user_api="blas"):configure(a)
    jobs=[(0,g,z) for z in ((NOMINAL,) if a.boundary_check else FLOORS) for g in (False,True)]
    if not a.boundary_check:
        jobs += [(i,g,z) for i in tests for z in (NOMINAL,) for g in (False,True)]
    results=[]
    if a.workers==1:results=list(map(job,jobs))
    else:
        with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context("fork")) as p:
            results=list(p.map(job,jobs))
    val=[]
    for g in (() if a.boundary_check else (False,True)):
        for z in (NOMINAL,):
            rows=[q for q in results if q["sector"] and q["free_G1"]==g and q["astrometry_floor_mas"]==z]
            n=sum(q["n_holdout"] for q in rows)
            val.append(dict(free_G1=g,astrometry_floor_mas=z,n_holdout=n,
              pooled_whitened_arc_rms=float(np.sqrt(sum(q["heldout_whitened_sse"] for q in rows)/n)),
              pooled_raw_arc_rms=float(np.sqrt(sum(q["heldout_raw_sse"] for q in rows)/n)),
              SIE_pooled_whitened_arc_rms=float(np.sqrt(sum(q["SIE_heldout_whitened_sse"] for q in rows)/n)),
              fold_slope_gamma=[q["density_slope_gamma"] for q in rows],
              fold_position_rms_mas=[q["position_vector_rms_mas"] for q in rows],
              fold_G1_arcsec=[q["G1_theta_E_arcsec"] for q in rows]))
    out=dict(gaia_used=False,boundary_check=a.boundary_check,slope_bounds=list(SLOPE_BOUNDS),gamma2_nesting=nesting,core_exclusion_arcsec=CORE_STAMP_EXCLUDE,nominal_floor_mas=NOMINAL,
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
