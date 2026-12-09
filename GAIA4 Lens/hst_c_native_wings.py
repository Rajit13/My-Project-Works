"""Transfer A/B/D PSF-wing calibration to C in separate HST short exposures."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import nnls,least_squares
from scipy.linalg import cholesky,solve_triangular
from scipy.interpolate import RegularGridInterpolator
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
from astropy.nddata import Cutout2D
import astropy.units as u
from threadpoolctl import threadpool_limits

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--notebook",type=Path,default=Path("GAIA4_Lens_PSO.ipynb"))
p.add_argument("--inputs",type=Path,default=Path("data/hst_pso_inputs_v1.npz"))
p.add_argument("--anchor-results",type=Path,default=Path("figures/hst_c_flux_anchor.json"))
p.add_argument("--hst-dir",type=Path,default=Path("data/hst"))
p.add_argument("--exposures",type=Path,default=Path("exposures"))
p.add_argument("--output",type=Path,default=Path("figures/hst_c_native_wings.json"))
a=p.parse_args()
source=next("".join(c["source"]) for c in json.loads(a.notebook.read_text())["cells"] if "class HSTFit:" in "".join(c["source"]))
ns={"__name__":"pso"}
exec(compile(source,str(a.notebook),"exec"),ns)
f=ns["HSTFit"](a.inputs)
assert f.input_sha=="fdc3835a795e7155259a6a0c917ffc57d627698ee0a3a5db9f74d9348d1eb4c2"
anchor=json.loads(a.anchor_results.read_text())
assert not anchor["gaia_used"] and anchor["C_holdout_pixels"]==25

def foreground(row):
    v=np.array([row["parameters"][k] for k in f.names])
    images=np.concatenate([f._design(v),f._extra])
    c=f._white(images[:,f.train].T)
    y=f._obs.copy()
    if row["anchor_e_per_s"] is not None:
        y-=c[:,6]*row["anchor_e_per_s"]
        c=c[:,[0,1,2,3,4,5,7]]
    t=f._sky
    y-=t*((t@y)/f._sky_norm)
    c-=np.outer(t,(t@c)/f._sky_norm)
    n=np.maximum(np.linalg.norm(c,axis=0),1e-15)
    coef=nnls(c/n,y,maxiter=400)[0]/n
    return np.einsum("i,ijk->jk",coef[:4],images[:4]),coef[0]*images[0]

with threadpool_limits(limits=1,user_api="blas"):
    bg_fixed,host=foreground(anchor["results"][2])

with fits.open(a.hst_dir/"hst_12889_01_wfc3_ir_f160w_ibyg01_drz.fits.gz") as h:
    cut=Cutout2D(h["SCI"].data,SkyCoord(69.56208333333,-12.28733333333,unit="deg"),
                 8*u.arcsec,wcs=WCS(h["SCI"].header).celestial,mode="strict")
    dates=h[0].header
    names=[(dates[f"D{i:03d}DATA"].split("[")[0],float(dates[f"D{i:03d}DEXP"]))
           for i in range(1,int(dates["NDRIZIM"])+1)]
    assert h[0].header["PROPOSID"]==12889 and cut.shape==f.observed.shape
    delta=cut.data-f.observed
    assert np.nanstd(delta)<1e-5
with fits.open(a.hst_dir/"PSFSTD_WFC3IR_F160W.fits") as h:
    th=h[0].header;lib=h[0].data.astype(float)
    gx=[th[f"IPSFX{i+1:02d}"] for i in range(th["NXPSFS"])]
    gy=[th[f"JPSFY{i+1:02d}"] for i in range(th["NYPSFS"])]
    assert lib.shape==(9,101,101)
interp=RegularGridInterpolator((gy,gx),lib.reshape(3,3,101,101),bounds_error=True)

from collections import defaultdict
import matplotlib.pyplot as plt

LABELS="ABCD"
CAL="ABD"
SCALE=abs(f.d["jac"][0,0])
Q=f.d["centers_preflight"]
WORLD=cut.wcs.pixel_to_world(Q[:,0],Q[:,1])
CORE=.22
WLO,WHI=.34,.67
# Soft bound on the common fractional wing correction (not a prior on C).
RIDGE=.4
# Fit the primary foreground off-stamp. Neither C's calibration pixels
# nor A/B/D wing test pixels enter this foreground fit. Retain the frozen
# training mask/guard as well, then trim around each quasar.
iy,ix=np.indices(f.observed.shape)
outside=f.train.copy()
for j,(x,y) in enumerate(Q):
    outside &= SCALE*np.hypot(ix-x,iy-y) >= (1.02 if j==2 else .90)
assert outside.sum()>500 and not np.any(outside&f.holdout)
s0=outside[f.train]
L=cholesky(f._cov_train[np.ix_(s0,s0)],lower=True)
def white(vals):
    return solve_triangular(L,vals,lower=True,check_finite=False)
y0=white(f.observed[outside]);t0=white(np.ones(outside.sum()))
tt=t0@t0
E=f._extra[0:1]
def off_model(v):
    arr=np.concatenate((f._design(v),E))
    D=white(arr[:,outside].T)
    mat=D-np.outer(t0,(t0@D)/tt)
    y=y0-t0*((t0@y0)/tt)
    n=np.maximum(np.linalg.norm(mat,axis=0),1e-15)
    c=nnls(mat/n,y,maxiter=400)[0]/n
    return y-mat@c, np.einsum("i,ijk->jk",c,arr),c[0]*arr[0]

with threadpool_limits(limits=1,user_api="blas"):
    # Freeze the previously selected main lens and G1 mass geometry; refit
    # host and lens-light shapes and linear levels using off-stamp pixels only.
    v0=np.array([anchor["results"][2]["parameters"][k] for k in f.names])
    start2=np.array([anchor["results"][0]["parameters"][k] for k in f.names])
    shape=np.arange(5,16)
    def merge(x):
        v=v0.copy()
        v[shape]=x
        return v
    opts=[least_squares(lambda x:off_model(merge(x))[0],v[shape],
            bounds=(f.lo[shape],f.hi[shape]),max_nfev=220,diff_step=1e-4,ftol=5e-6)
          for v in (v0,start2)]
    best=min(opts,key=lambda q:q.cost)
    print("Off-stamp fit",outside.sum(),[(q.status,q.nfev,2*q.cost) for q in opts],flush=True)
    assert best.success
    _,bg_guarded,host=off_model(merge(best.x))
records=[]
skipped=[]
for name,et in names:
    if et>=60:continue
    with fits.open(a.exposures/name,memmap=False) as h:
        hdr=h[0].header; sci=h["SCI",1]; w=WCS(sci.header,h).celestial
        assert hdr["FILTER"]=="F160W" and hdr["PROPOSID"]==12889 and np.isclose(hdr["EXPTIME"],et)
        raw=sci.data; dq=h["DQ",1].data
        sample=raw[50:-50:9,50:-50:9]
        sky=float(np.median(sample[(dq[50:-50:9,50:-50:9]==0)&np.isfinite(sample)]))
        rec=dict(root=hdr["ROOTNAME"],mjd=float(hdr["EXPSTART"]),stamps={})
        for j,s in enumerate(LABELS):
            cx,cy=map(float,w.world_to_pixel(WORLD[j]))
            yy,xx=np.mgrid[round(cy)-7:round(cy)+8,round(cx)-7:round(cx)+8]
            xp,yp=cut.wcs.world_to_pixel(w.pixel_to_world(xx,yy))
            rr=SCALE*np.hypot(xp-Q[j,0],yp-Q[j,1])
            tx,ty=cut.wcs.world_to_pixel(w.pixel_to_world([cx,cx+1,cx],[cy,cy,cy+1]))
            J=np.array([[tx[1]-tx[0],tx[2]-tx[0]],[ty[1]-ty[0],ty[2]-ty[0]]])
            area=abs(np.linalg.det(J))
            p=(rr<=.80)&(dq[yy,xx]==0)&(h["TIME",1].data[yy,xx]>=et-.01)
            p&=np.isfinite(raw[yy,xx])&np.isfinite(h["ERR",1].data[yy,xx])&(h["ERR",1].data[yy,xx]>0)
            core=(rr[p]<=CORE)
            wing=(rr[p]>=WLO)&(rr[p]<=WHI)
            if core.sum()<5 or wing.sum()<25:
                skipped.append([hdr["ROOTNAME"],s,int(core.sum()),int(wing.sum())])
                continue
            assert not np.any(core&wing)
            rec["stamps"][s]=dict(w=w,J=J,area=area,x=xx[p],y=yy[p],xp=xp[p],yp=yp[p],
                sep=rr[p],core=core,wing=wing,obs=raw[yy[p],xx[p]].astype(float)-sky,
                err=h["ERR",1].data[yy[p],xx[p]].astype(float),
                fixed=area*map_coordinates(bg_fixed,[yp[p],xp[p]],order=1,mode="nearest"),
                guarded=area*map_coordinates(bg_guarded,[yp[p],xp[p]],order=1,mode="nearest"),
                host=map_coordinates(host,[yp[p],xp[p]],order=1,mode="nearest"))
        records.append(rec)
records.sort(key=lambda d:d["mjd"])
assert len(records)==8 and len(set(d["root"] for d in records))==8
halves=[records[::2],records[1::2]]

def profile(stamp,j,shift,only_core=False):
    x,y=map(float,stamp["w"].world_to_pixel(cut.wcs.pixel_to_world(*(Q[j]+shift))))
    plane=interp([[y+1,x+1]])[0]
    def sample(dx,dy):
        return map_coordinates(plane,[50+4*dy,50+4*dx],order=3,mode="constant",cval=0.).clip(min=0.)
    yy,xx=np.mgrid[round(y)-12:round(y)+13,round(x)-12:round(x)+13]
    kx,ky=stamp["J"]@np.array([(xx-x).ravel(),(yy-y).ravel()])
    den=sample(xx-x,yy-y).ravel()[np.hypot(kx,ky)<=11].sum()
    pick=stamp["core"] if only_core else slice(None)
    p=sample(stamp["x"][pick]-x,stamp["y"][pick]-y)/den
    az=np.arctan2(stamp["y"][pick]-y,stamp["x"][pick]-x)
    return p,az

def fit_core(stamps,j,bg):
    def evaluate(shift):
        data=[]
        for z in stamps:
            m=z["core"]; y=(z["obs"]-z[bg])[m]
            err=np.hypot(z["err"][m],np.hypot(.02*np.maximum(y,0),.035))
            ps,_=profile(z,j,shift,True)
            amp=float((y/err)@(ps/err)/((ps/err)@(ps/err)))
            data.append((amp,(y-amp*ps)/err))
        return data
    opt=least_squares(lambda x:np.concatenate([r for _,r in evaluate(x)]),[0.,0.],
        bounds=(-.5,.5),loss="soft_l1",f_scale=2.,diff_step=1e-3)
    assert opt.success and not np.any(opt.active_mask)
    amps=[v for v,_ in evaluate(opt.x)]
    assert all(v>0 for v in amps)
    return opt.x,amps

def prepare(group,bg):
    out={};summary={}
    for j,s in enumerate(LABELS):
        available=[r for r in group if s in r["stamps"]]
        assert len(available)>=3
        stamps=[r["stamps"][s] for r in available]
        shift,amp=fit_core(stamps,j,bg)
        summary[s]=dict(shift=shift.tolist(),flux=amp,exposures=[r["root"] for r in available])
        sub=defaultdict(list)
        for z,F in zip(stamps,amp):
            mask=z["wing"]
            p,t=profile(z,j,shift)
            rr=z["sep"][mask];t=t[mask]
            # Low-order, bounded log-multiplicative correction to the library wings.
            # Angle is in the native detector frame. Normalize with core only.
            k=np.stack([np.ones(len(rr)),(rr-(WLO+WHI)/2)/((WHI-WLO)/2),
                       np.cos(t),np.sin(t),np.cos(2*t),np.sin(2*t)],axis=1)
            data=(z["obs"]-z[bg])[mask]; pred=F*p[mask]
            for name,vals in dict(data=data,pred=pred,err=z["err"][mask],K=k,
                   r=rr,x=z["xp"][mask],y=z["yp"][mask],host=z["host"][mask],
                   area=np.full(len(rr),z["area"])).items():sub[name].append(vals)
        out[s]={k:np.concatenate(v,axis=0) for k,v in sub.items()}
    return out,summary

def calibrate(source,labels):
    assert labels and "C" not in labels
    opt=least_squares(lambda c:np.r_[np.concatenate([
        (source[t]["data"]-source[t]["pred"]-source[t]["pred"]*np.expm1(source[t]["K"]@c))/source[t]["err"] for t in labels]),c/RIDGE],
        np.zeros(6),bounds=([-.60,-.40,-.30,-.30,-.30,-.30],[.60,.40,.30,.30,.30,.30]),
        loss="soft_l1",f_scale=2.,max_nfev=100)
    assert opt.success
    return opt.x

def score(z,correction):
    base=z["data"]-z["pred"]
    adj=base-z["pred"]*np.expm1(z["K"]@correction)
    pix=z["area"]
    sn=z["err"]
    rms=lambda x:float(np.sqrt(np.mean(x*x)))
    arc=z["host"]
    base_sum=z["pred"].sum()
    return dict(n=len(base),nominal_raw_rms=rms(base/pix),calibrated_raw_rms=rms(adj/pix),
        nominal_marginal_rms=rms(base/sn),calibrated_marginal_rms=rms(adj/sn),
        observed_over_nominal_wing_sum=float(z["data"].sum()/base_sum),
        corrected_over_nominal_wing_sum=float((z["pred"]*np.exp(z["K"]@correction)).sum()/base_sum),
        corrected_mean_e_per_s_per_output_pixel=float(np.mean(adj/pix)),
        correlation_with_fixed_host_proxy=float(np.corrcoef(adj/pix,arc)[0,1]))

def map_grid(z,correction):
    # Show both independent detector samplings in common sky coordinates.
    xg,yg=np.meshgrid(np.arange(38,54,.25),np.arange(17,34,.25))
    dist2=(z["x"][:,None,None]-xg)**2+(z["y"][:,None,None]-yg)**2
    W=np.exp(-.5*dist2/.70**2);W[dist2>1.5**2]=0
    den=W.sum(axis=0)
    v=(z["data"]-z["pred"]*np.exp(z["K"]@correction))/z["area"]
    image=np.divide(np.einsum("i,ijk->jk",v,W),den,out=np.full_like(den,np.nan),where=den>1.3)
    return xg,yg,image

result={"gaia_used":False,"native_core_radius_arcsec":CORE,"native_wing_range_arcsec":[WLO,WHI],
        "cross_calibrators":CAL,"skipped_exposure_images":skipped,
        "foreground_off_stamp_train_n":int(outside.sum()),"foreground_off_stamp_chi2":float(2*best.cost),"results":{}}
all_maps={}
for bg in ("guarded","fixed"):
    group=[prepare(g,bg) for g in halves]
    cross=[]
    corrections=[calibrate(g[0],CAL) for g in group]
    maps=[]
    for i,((target,phot),correct) in enumerate(zip(group,corrections[::-1])):
        source=group[1-i][0]
        cross.append(dict(exposures=[r["root"] for r in halves[i]],
          core_normalizations=phot,trained_on_other_half=correct.tolist(),
          peers_out_of_image_and_exposure={s:score(target[s],calibrate(source,CAL.replace(s,""))) for s in CAL},
          C_out_of_exposure=score(target["C"],correct),
          C_in_half_but_out_of_image=score(target["C"],corrections[i])))
        maps.append(map_grid(target["C"],correct))
    x,y,A=maps[0];B=maps[1][2]
    common=np.isfinite(A)&np.isfinite(B)
    # Common grid RMS and Pearson are descriptive, with no independent-pixel p-value.
    pear=float(np.corrcoef(A[common],B[common])[0,1])
    # Previously reported full-stack residual location, specified before fitting.
    d=np.hypot(x-46,y-24)<=.7
    near=[float(np.nanmean(z[d])) if np.any(np.isfinite(z[d])) else None for z in (A,B)]
    result["results"][bg]=dict(splits=cross,smoothed_map_common_grid_n=int(common.sum()),
                  smoothed_map_pearson=pear,prior_residual_site_46_24_e_per_s_per_output_pixel=near)
    all_maps[bg]=(x,y,A,B)
fig,axes=plt.subplots(2,2,figsize=(8.3,7.3),layout="constrained")
cap=max(.2,float(np.nanpercentile(np.abs(np.concatenate([z.ravel() for p in all_maps.values() for z in p[2:]])),95)))
Y,X=np.indices(host.shape)
for row,(bg,(x,y,A,B)) in enumerate(all_maps.items()):
    for i,(ax,z) in enumerate(zip(axes[row],(A,B))):
        im=ax.pcolormesh(x,y,z,vmin=-cap,vmax=cap,cmap="RdBu_r",shading="nearest")
        ax.contour(X,Y,host,colors="#454545",levels=[.06,.12,.24,.48],linewidths=.65,alpha=.65)
        ax.plot(*Q[2],marker="+",color="#18806c",ms=9,label="C centre")
        ax.plot(46,24,marker="s",mfc="none",mec="#895307",ms=7,label="Prior residual site")
        ax.set(title=f"{'Off-stamp light' if row==0 else 'Earlier light model'} · half {'AB'[i]}",
               aspect="equal",xlim=(39,51),ylim=(18,31))
        if row==1:ax.set_xlabel("Output x (pixels)")
    axes[row,0].set_ylabel("Output y (pixels)")
axes[0,0].legend(fontsize=7,loc="lower left")
fig.colorbar(im,ax=axes,label="Calibrated residual (e⁻/s per output pixel)")
fig.suptitle("C wing residuals · grey contours: off-stamp host model",fontweight="semibold")
a.output.parent.mkdir(exist_ok=True,parents=True)
fig.savefig(a.output.with_suffix(".png"),dpi=140)
plt.close(fig)
a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
for b,q in result["results"].items():
    print(b,q["smoothed_map_pearson"],q["prior_residual_site_46_24_e_per_s_per_output_pixel"])
    for s in q["splits"]:print(s["exposures"],s["C_out_of_exposure"],s["peers_out_of_image_and_exposure"])
