"""HST-only wide-mask sensitivity with common non-C validation sectors."""
import argparse,json,multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.linalg import cholesky,solve_triangular
from scipy.optimize import nnls,least_squares
from scipy.ndimage import maximum_filter
from threadpoolctl import threadpool_limits

P=argparse.ArgumentParser(description=__doc__)
P.add_argument("--notebook",type=Path,default=Path("GAIA4_Lens_PSO.ipynb"))
P.add_argument("--inputs",type=Path,default=Path("data/hst_pso_inputs_v1.npz"))
P.add_argument("--anchor",type=Path,default=Path("figures/hst_c_flux_anchor.json"))
P.add_argument("--out",type=Path,default=Path("figures/hst_c_mask_robustness.json"))
P.add_argument("--workers",type=int,default=4)

RADII=[1.00,1.15,1.30,1.40]
IC=6

def configure(a):
    global f,anchor,theta0,theta1,rr,wing_r,scores,cut,V,core
    nb=json.loads(a.notebook.read_text())
    code=next("".join(c["source"]) for c in nb["cells"] if "class HSTFit:" in "".join(c["source"]))
    ns={"__name__":"psomodel"}
    exec(compile(code,str(a.notebook),"exec"),ns)
    f=ns["HSTFit"](a.inputs)
    assert f.input_sha=="fdc3835a795e7155259a6a0c917ffc57d627698ee0a3a5db9f74d9348d1eb4c2"
    anchor=json.loads(a.anchor.read_text())
    assert not anchor["gaia_used"]
    core=anchor["core_flux_e_per_s"]
    theta0,theta1=(np.array([anchor["results"][i]["parameters"][n] for n in f.names]) for i in (0,2))
    y,x=np.indices(f.observed.shape)
    jac=f.d["jac"]
    c=f.d["centers_preflight"][2]
    rr=np.hypot(*(jac@np.array([x.ravel()-c[0],y.ravel()-c[1]]))).reshape(x.shape)
    lens=-np.linalg.solve(jac,f.d["origin"])
    wing_r=np.hypot(*(jac@np.array([x.ravel()-lens[0],y.ravel()-lens[1]]))).reshape(x.shape)
    phi=np.rad2deg(np.arctan2(y-lens[1],x-lens[0]))
    scores={i:f.train&(rr>=max(RADII))&(wing_r>=.75)&(wing_r<1.80)&
            (np.abs((phi-60*i+180)%360-180)<17) for i in range(1,6)}
    assert min(q.sum() for q in scores.values())>=14
    print("Sector counts", {i:int(q.sum()) for i,q in scores.items()},flush=True)
    V=f._cov_train
    cut=(f.d["lag_corr"].shape[0]-1)//2

def whitening(L,z):
    return solve_triangular(L,z,lower=True,check_finite=False)

def job(spec):
    radius,fold,mode=spec
    sel=f.train&(rr>=radius)
    if np.isclose(radius,RADII[0]):
        assert np.array_equal(sel,f.train)
    h=None if fold==0 else scores[fold]
    if h is not None:
        sel=sel&~maximum_filter(h,size=2*cut+1,mode="constant",cval=0)
        assert not np.any(sel&h)
        assert not np.any(V[np.ix_(sel[f.train],h[f.train])])
    assert sel.sum()>=700 and not np.any(sel&f.holdout)
    subset=sel[f.train]
    L=cholesky(V[np.ix_(subset,subset)],lower=True)
    Fs=f._extra
    fixed={"core":core,"free":None,"low":260.,"high":315.}[mode]
    extra=whitening(L,Fs[:,sel].T)
    y=whitening(L,f.observed[sel])
    k=whitening(L,np.ones(sel.sum()))
    b=y if fixed is None else y-extra[:,IC-3]*fixed
    k2=k@k
    b=b-k*((k@b)/k2)
    ids=np.arange(8)
    if fixed is not None: ids=ids[ids!=IC]

    def fit(v):
        imgs=f._design(v)
        D=np.column_stack((whitening(L,imgs[:,sel].T),extra))
        A=D[:,ids]
        M=A-np.outer(k,(k@A)/k2)
        norm=np.maximum(np.linalg.norm(M,axis=0),1e-15)
        amp=np.zeros(D.shape[1])
        amp[ids]=nnls(M/norm,b,maxiter=400)[0]/norm
        r=b-M@amp[ids]
        if fixed is not None:amp[IC]=fixed
        sky=float(k@(y-D@amp)/k2)
        return r,imgs,amp,sky
    with threadpool_limits(limits=1,user_api="blas"):
        def optimizer(x):
            return least_squares(lambda z:fit(z)[0],x,bounds=(f.lo,f.hi),
                      max_nfev=170,diff_step=1e-4,ftol=1e-6)
        runs=[optimizer(theta1),optimizer(theta0)]
        p=min(runs,key=lambda q:q.cost)
        if not p.success:
            p=optimizer(p.x)
            runs.append(p)
        r,I,l,sky=fit(p.x)
        residual=f.observed-np.einsum("i,ijk->jk",l,np.concatenate((I,Fs)))-sky
        assert np.allclose(r,whitening(L,residual[sel]),atol=1e-8)
        rc=whitening(f._LC,residual[f.holdout])
        item=dict(mask_radius_arcsec=radius,sector=fold,C_flux_mode=mode,C_flux_e_s=float(l[IC]),
             n_train=int(sel.sum()),train_chi2=float(r@r),heldout_old_C_whitened_rms=float(np.sqrt(np.mean(rc**2))),
             main_theta_E_arcsec=float(p.x[0]),G1_theta_E_arcsec=float(p.x[-1]),
             mass_e1=float(p.x[1]),mass_e2=float(p.x[2]),
             shear_gamma1=float(p.x[3]),shear_gamma2=float(p.x[4]),
             nonlinear_parameters=dict(zip(f.names,p.x.tolist())),
             optimization=[dict(nfev=q.nfev,status=q.status,chi2=float(2*q.cost)) for q in runs],
             converged=bool(p.success),bounds_touched=[n for n,b in zip(f.names,p.active_mask) if b])
        if h is not None:
            hv=h[f.train]
            w=whitening(cholesky(V[np.ix_(hv,hv)],lower=True),residual[h])
            item.update(n_held=int(h.sum()),non_C_holdout_whitened_sse=float(w@w),
                        non_C_holdout_raw_rms=float(np.sqrt(np.mean(residual[h]**2))))
    print("FIT",spec,item["n_train"],item["main_theta_E_arcsec"],item["G1_theta_E_arcsec"],
          item.get("non_C_holdout_whitened_sse"),item["converged"],flush=True)
    return item

def main():
    a=P.parse_args()
    with threadpool_limits(limits=1,user_api="blas"):
        configure(a)
    jobs=[(RADII[0],0,"free"),(RADII[-1],0,"free"),(RADII[-1],0,"low"),(RADII[-1],0,"high")]
    jobs += [(r,i,"core") for i in [0,*scores] for r in RADII]
    if a.workers==1:
        ans=list(map(job,jobs))
    else:
        with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context("fork")) as ex:
            ans=list(ex.map(job,jobs))
    assert all(v["converged"] for v in ans)
    all_fit=[z for z in ans if z["sector"]==0]
    ref=next(z for z in all_fit if z["mask_radius_arcsec"]==RADII[0] and z["C_flux_mode"]=="free")
    assert np.isclose(ref["train_chi2"],anchor["results"][0]["train_chi2"],rtol=8e-5)
    fold_scores=[]
    for r in RADII:
        m=[x for x in ans if x["sector"]!=0 and x["mask_radius_arcsec"]==r]
        n=sum(q["n_held"] for q in m)
        fold_scores.append(dict(radius=r,n_held=n,pooled_whitened_rms=float(np.sqrt(sum(q["non_C_holdout_whitened_sse"] for q in m)/n)),
             fold_whitened_rms=[float(np.sqrt(q["non_C_holdout_whitened_sse"]/q["n_held"])) for q in m],
             fold_main_theta_E=[q["main_theta_E_arcsec"] for q in m],
             fold_G1_theta_E=[q["G1_theta_E_arcsec"] for q in m]))
    result=dict(gaia_used=False,inputs_sha=f.input_sha,core_anchor_e_s=core,
       non_C_sector_indices=list(scores),mask_pixel_counts={i:int(q.sum()) for i,q in scores.items()},
       full_fits=all_fit,validation=fold_scores,fold_fits=[z for z in ans if z["sector"]])
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    plot(result,a.out.with_suffix(".png"))
    print("RESULT",json.dumps(fold_scores),flush=True)

def plot(result,path):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from matplotlib.lines import Line2D
    from PIL import Image
    fig,ax=plt.subplots(1,4,figsize=(12,3.45),layout="constrained",
                       gridspec_kw={"width_ratios":[1.23,1,1,1.05]})
    base=f.train
    masked=(rr<RADII[-1])&base
    key=np.zeros((*base.shape,3))+1
    key[base]=[.88,.90,.93]
    key[masked]=[.96,.71,.52]
    key[np.logical_or.reduce(list(scores.values()))]=[.23,.57,.59]
    key[f.holdout]=[.55,.38,.69]
    ax[0].imshow(key,origin="lower")
    for j,(x,y) in enumerate(f.d["centers_preflight"]):
        ax[0].text(x,y+.5,"ABCD"[j],ha="center",va="center",fontsize=8,weight="bold")
    ax[0].add_patch(Circle(f.d["centers_preflight"][2],RADII[-1]/abs(f.d["jac"][0,0]),
                          fill=False,color="#914822",lw=1))
    ax[0].set(xlim=(10,57),ylim=(7,47),title="Training and test pixels",xlabel="Cutout x (pixels)",ylabel="Cutout y (pixels)")
    ax[0].legend(handles=[Line2D([],[],marker="s",ls="",color=c,label=t) for c,t in
                         (("#f5ad81","Extra C mask"),("#3a9196","Non-C tests"),("#8b61b0","Old C test"))],
                 loc="upper left",fontsize=6.6,handletextpad=.3,labelspacing=.25)
    full=[r for r in result["full_fits"] if r["C_flux_mode"]=="core"]
    cv=result["validation"];rad=np.array([r["radius"] for r in cv])
    for i,(name,field,fold) in enumerate((("Main lens","main_theta_E_arcsec","fold_main_theta_E"),
                                           ("G1 companion","G1_theta_E_arcsec","fold_G1_theta_E")),1):
        for r,v in zip(rad,cv):
            ax[i].scatter(np.full(len(v[fold]),r),v[fold],s=16,color="#598d99",alpha=.58,zorder=2)
        ax[i].plot(rad,[r[field] for r in full],marker="o",color="#234f86",lw=2,zorder=3)
        ax[i].set(title=name,ylabel="Einstein radius (arcsec)")
    ax[3].plot(rad,[r["pooled_whitened_rms"] for r in cv],marker="o",color="#7a3d67",lw=2)
    ax[3].set(title="Non-C arc prediction",ylabel="Held-out whitened RMS")
    for p in ax[1:]:
        p.set_xlabel("C mask radius (arcsec)")
        p.set_xticks(rad)
        p.grid(axis="y",alpha=.2)
    fig.legend(handles=[Line2D([],[],marker="o",lw=2,color="#234f86",label="All retained pixels"),
                        Line2D([],[],marker="o",ls="",color="#598d99",label="Leave one arc sector out")],
               loc="outside lower center",ncol=2,fontsize=8,frameon=False)
    fig.suptitle("HE 0435−1223 · sensitivity to masking image C",fontweight="semibold")
    fig.savefig(path,dpi=145)
    plt.close(fig)
    with Image.open(path) as raw:
        im=raw.convert("RGB").quantize(colors=200,method=Image.Quantize.MEDIANCUT)
    im.save(path,optimize=True)

if __name__=="__main__":
    main()
