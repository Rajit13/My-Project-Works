"""HE 0435−1223: anchor C wing amplitude at the separate HST core estimate."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares,nnls
from scipy.linalg import solve_triangular
from threadpoolctl import threadpool_limits

P=argparse.ArgumentParser(description=__doc__)
P.add_argument("--notebook",default="pso.ipynb",help="Published GAIA4_Lens_PSO notebook")
P.add_argument("--inputs",default="inputs.npz")
P.add_argument("--core-results",default="core.json")
args=P.parse_args()
nb=json.loads(Path(args.notebook).read_text())
code=[c for c in nb["cells"] if c["cell_type"]=="code" and "class HSTFit:" in "".join(c["source"])]
assert len(code)==1
namespace={"__name__":"hst_pso_model"}
exec(compile("".join(code[0]["source"]),"<published HST PSO objective>","exec"),namespace)
f=namespace["HSTFit"](args.inputs)
assert f.input_sha=="fdc3835a795e7155259a6a0c917ffc57d627698ee0a3a5db9f74d9348d1eb4c2"
core=json.loads(Path(args.core_results).read_text())
assert not core["gaia_used"] and core["wing_pixels"]==25
core_flux=next(q["flux"] for q in core["results"] if q["name"]=="Drizzled core")
ic=6 # 3 extended components, G1 light, then A/B/C/D point-source wings

def design(v,anchor):
    nonlin=f._design(v)
    arrays=np.concatenate([nonlin,f._extra])
    D=np.column_stack((f._white(nonlin[:,f.train].T),f._white_extra))
    base_obs=f._obs
    keep=np.arange(D.shape[1])
    if anchor is not None:
        base_obs=base_obs-D[:,ic]*anchor
        keep=keep[keep!=ic]
    t=f._sky
    a=D[:,keep]
    B=a-np.outer(t,(t@a)/f._sky_norm)
    y=base_obs-t*((t@base_obs)/f._sky_norm)
    norm=np.maximum(np.linalg.norm(B,axis=0),1e-15)
    q=nnls(B/norm,y,maxiter=400)[0]/norm
    co=np.zeros(D.shape[1]);co[keep]=q
    if anchor is not None:co[ic]=anchor
    offset=float(t@(f._obs-D@co)/f._sky_norm)
    r=y-B@q
    return r,arrays,co,offset

def optimize(anchor,seed,alt):
    options=[least_squares(lambda v:design(v,anchor)[0],x,bounds=(f.lo,f.hi),
                max_nfev=75,diff_step=1e-4,ftol=1e-7,gtol=1e-7) for x in (seed,alt)]
    opt=min(options,key=lambda x:x.cost)
    assert np.all(np.isfinite(opt.x))
    r,A,l,bg=design(opt.x,anchor)
    pred=np.einsum("i,ijk->jk",l,A)+bg
    resid=f.observed-pred
    cw=solve_triangular(f._LC,resid[f.holdout],lower=True,check_finite=False)
    ww=f._white(resid[f.train])
    assert np.allclose(r,ww,atol=1e-8)
    return opt.x,resid,dict(anchor_e_per_s=anchor,fitted_C_e_per_s=float(l[ic]),
          train_chi2=float(r@r),holdout_C_rms=float(np.sqrt(np.mean(cw**2))),
          holdout_raw_rms_e_per_s=float(np.sqrt(np.mean(resid[f.holdout]**2))),
          repeat_peak_e_per_s=float(resid[24,46]),
          g1_thetaE=float(opt.x[-1]),thetaE=float(opt.x[0]),
          parameters=dict(zip(f.names,opt.x.tolist())),
          optimizer_status=int(opt.status),training_score_by_start=[float(2*o.cost) for o in options])

with threadpool_limits(limits=1,user_api="blas"):
    ref=f.local_reference()
    x0=np.array([ref["parameters"][k] for k in f.names])
    x1=f.d["initial"]
    configs=[("Free C",None),("80% of core",.8*core_flux),("Core flux",core_flux),("120% of core",1.2*core_flux)]
    results=[];maps=[]
    for name,anchor in configs:
        xx,r,q=optimize(anchor,x0,x1)
        q["case"]=name;results.append(q);maps.append(r)
        print(json.dumps(q),flush=True)
    assert np.isclose(results[0]["train_chi2"],ref["training_chi2"],rtol=1e-4)
digest=dict(gaia_used=False,training_pixels=int(f.train.sum()),C_holdout_pixels=int(f.holdout.sum()),
            core_flux_e_per_s=core_flux,results=results)
Path("hst_c_flux_anchor.json").write_text(json.dumps(digest,indent=2)+"\n")
fig,axes=plt.subplots(2,4,figsize=(13.5,6.1),layout="constrained")
for i,(q,r) in enumerate(zip(results,maps)):
    ax=axes[0,i]
    im=ax.imshow(np.ma.masked_where(~(f.train|f.holdout),r/f.d["err"]),origin="lower",cmap="RdBu_r",vmin=-12,vmax=12)
    ax.contour(f.holdout,levels=[.5],colors=["#d4bc20"],linewidths=.8)
    ax.set_title(f"{q['case']} · χ² {q['train_chi2']:.0f}")
    ax=axes[1,i]
    im=ax.imshow(np.ma.masked_where(~f.holdout,r/f.d["err"]),origin="lower",cmap="RdBu_r",vmin=-12,vmax=12)
    ax.set(title=f"Held-out C RMS {q['holdout_C_rms']:.2f}",xlim=(36,51),ylim=(18,33),xlabel="Cutout x (pixels)")
for ax in (axes[0,0],axes[1,0]):ax.set_ylabel("Cutout y (pixels)")
fig.colorbar(im,ax=axes.ravel().tolist(),label="Residual / marginal pixel RMS",shrink=.8)
fig.get_layout_engine().set(h_pad=.17,w_pad=.08,hspace=.13)
fig.savefig("hst_c_flux_anchor.png",dpi=150,bbox_inches="tight",pad_inches=.14)
plt.close(fig)
