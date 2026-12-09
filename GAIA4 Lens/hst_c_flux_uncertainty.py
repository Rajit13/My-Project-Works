"""Core-only image C flux stress test and guarded HST-only soft-constraint refit."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import nnls,least_squares
from scipy.interpolate import RegularGridInterpolator
from scipy.linalg import solve_triangular
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
from astropy.nddata import Cutout2D
import astropy.units as u
from threadpoolctl import threadpool_limits

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--notebook",type=Path,default=Path("pso.ipynb"))
p.add_argument("--inputs",type=Path,default=Path("inputs.npz"))
p.add_argument("--anchor-results",type=Path,default=Path("hst_c_flux_anchor.json"))
p.add_argument("--hst-dir",type=Path,default=Path("data/hst"))
p.add_argument("--exposures",type=Path,default=Path("exposures"))
p.add_argument("--output",type=Path,default=Path("hst_c_flux_uncertainty.json"))
a=p.parse_args()
source=next("".join(c["source"]) for c in json.loads(a.notebook.read_text())["cells"] if "class HSTFit:" in "".join(c["source"]))
ns={"__name__":"pso"}
exec(compile(source,str(a.notebook),"exec"),ns)
f=ns["HSTFit"](a.inputs)
assert f.input_sha=="fdc3835a795e7155259a6a0c917ffc57d627698ee0a3a5db9f74d9348d1eb4c2"
anchor=json.loads(a.anchor_results.read_text())
assert not anchor["gaia_used"] and anchor["C_holdout_pixels"]==25
mu=anchor["core_flux_e_per_s"]
ic=6

def imaging(v,fixed=None,prior=None):
    img=f._design(v)
    allimg=np.concatenate([img,f._extra])
    D=np.column_stack((f._white(img[:,f.train].T),f._white_extra))
    t=f._sky
    ids=np.arange(D.shape[1])
    y=f._obs.copy()
    if fixed is not None:
        ids=ids[ids!=ic]
        y-=D[:,ic]*fixed
    A=D[:,ids]
    B=A-np.outer(t,(t@A)/f._sky_norm)
    y-=t*((t@y)/f._sky_norm)
    if prior:
        sigma=prior
        k=np.zeros(len(ids));k[ic]=1/sigma
        B=np.vstack((B,k));y=np.r_[y,mu/sigma]
    norm=np.maximum(np.linalg.norm(B,axis=0),1e-15)
    co=np.zeros(D.shape[1]);co[ids]=nnls(B/norm,y,maxiter=400)[0]/norm
    if fixed is not None:co[ic]=fixed
    sky=float(t@(f._obs-D@co)/f._sky_norm)
    r=y-B@co[ids]
    return r,allimg,co,sky

def vector(row):
    return np.array([row["parameters"][k] for k in f.names])

def extended(row):
    _,stack,co,_=imaging(vector(row),fixed=row["anchor_e_per_s"])
    co[ic]=0
    return np.einsum("i,ijk->jk",co,stack)

with threadpool_limits(limits=1,user_api="blas"):
    bg0,bg1=extended(anchor["results"][0]),extended(anchor["results"][2])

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
q0=f.d["centers_preflight"][2]
scale=abs(f.d["jac"][0,0])
C=cut.wcs.pixel_to_world(*q0)
test_y,test_x=np.where(f.holdout)
rows=[]
for name,et in names:
    if et>=60:continue
    with fits.open(a.exposures/name,memmap=False) as h:
        hdr=h[0].header; sci=h["SCI",1];w=WCS(sci.header,h).celestial
        assert hdr["FILTER"]=="F160W" and np.isclose(hdr["EXPTIME"],et)
        cx,cy=map(float,w.world_to_pixel(C))
        yy,xx=np.mgrid[round(cy)-4:round(cy)+5,round(cx)-4:round(cx)+5]
        dx,dy=cut.wcs.world_to_pixel(w.pixel_to_world(xx,yy))
        rr=np.hypot(dx-q0[0],dy-q0[1])*scale
        good=(h["DQ",1].data[yy,xx]==0)&(h["TIME",1].data[yy,xx]>=et-.01)
        skyd=sci.data[50:-50:9,50:-50:9]
        sky=float(np.median(skyd[(h["DQ",1].data[50:-50:9,50:-50:9]==0)&np.isfinite(skyd)]))
        tx,ty=cut.wcs.world_to_pixel(w.pixel_to_world([cx,cx+1,cx],[cy,cy,cy+1]))
        J=np.array([[tx[1]-tx[0],tx[2]-tx[0]],[ty[1]-ty[0],ty[2]-ty[0]]])
        # Exclude even a possible intersection between any native unit
        # square drizzle drop and the scored output pixel footprints.
        pad=.505+np.sum(np.abs(J),axis=1)/2
        overlaps=np.any((np.abs(dx[...,None]-test_x)<=pad[0])&
                        (np.abs(dy[...,None]-test_y)<=pad[1]),axis=-1)
        mask=(rr<=.25)&good&~overlaps
        assert np.count_nonzero(mask&(rr<=.22))>=5
        area=abs(np.linalg.det(J))
        data=sci.data[yy[mask],xx[mask]]-sky
        bv=np.array([area*map_coordinates(q,[dy[mask],dx[mask]],order=1,mode="nearest") for q in (bg0,bg1)])
        rows.append(dict(root=hdr["ROOTNAME"],mjd=float(hdr["EXPSTART"]),w=w,J=J,
                         x=xx[mask],y=yy[mask],r=rr[mask],z=data,bg=bv,det=[cx,cy],
                         err=h["ERR",1].data[yy[mask],xx[mask]].astype(float)))
rows.sort(key=lambda q:q["mjd"])
assert len(rows)==8

def template(r,shift,normalization):
    x,y=map(float,r["w"].world_to_pixel(cut.wcs.pixel_to_world(*(q0+shift))))
    plane=interp([[y+1,x+1]])[0]
    def sample(dx,dy):
        return map_coordinates(plane,[50+4*dy,50+4*dx],order=3,mode="constant",cval=0.).clip(min=0.)
    yy,xx=np.mgrid[round(y)-12:round(y)+13,round(x)-12:round(x)+13]
    px,py=(r["J"]@np.array([(xx-x).ravel(),(yy-y).ravel()]))
    size=np.hypot(px,py).reshape(xx.shape)
    norm=sample(xx-x,yy-y)
    # Match the nominal 11-output-pixel PSF normalization; the full library
    # support is an explicit photometric normalization sensitivity check.
    den=norm[size<=11].sum() if normalization=="11px" else norm.sum()
    return sample(r["x"]-x,r["y"]-y)/den

def native(group,radius=.22,background=0,normalization="11px",weighting="floor",fixed=None):
    def profile(shift):
        result=[]
        for r in group:
            m=r["r"]<=radius
            y=(r["z"]-r["bg"][background])[m]
            e=r["err"][m]
            if weighting=="floor":e=np.hypot(e,np.hypot(.02*np.maximum(y,0),.035))
            else:e=np.ones_like(e)
            t=template(r,shift,normalization)[m]
            amp=float((y/e)@(t/e)/((t/e)@(t/e)))
            result.append((amp,(y-t*amp)/e))
        return result
    def residual(x):
        return np.concatenate([q[1] for q in profile(x)])
    if fixed is None:
        z=least_squares(residual,[0.,0.],bounds=(-.5,.5),loss="soft_l1" if weighting=="floor" else "linear",
                        f_scale=2.,diff_step=1e-3)
        assert z.success and not np.any(z.active_mask)
        shift=z.x
    else:shift=fixed
    vals=[x[0] for x in profile(shift)]
    return dict(centroid_shift_pix=shift.tolist(),fluxes_e_per_s=vals,median_e_per_s=float(np.median(vals)),
                mean_e_per_s=float(np.mean(vals)),n_core_pixels=[int((q["r"]<=radius).sum()) for q in group])

primary=native(rows)
groups={k:native(v) for k,v in dict(alternating_A=rows[::2],alternating_B=rows[1::2],early=rows[:4],late=rows[4:]).items()}
tests={"wider_0p25":native(rows,radius=.25),"narrower_0p19":native(rows,radius=.19),
       "alternative_background":native(rows,background=1),
       "unweighted_core":native(rows,weighting="flat"),
       "full_native_psf_support":native(rows,normalization="full"),
       "fixed_drizzled_centroid":native(rows,fixed=f.d["centers"][2]-q0)}
fl=np.array(primary["fluxes_e_per_s"])
repeat=float(np.std(fl,ddof=1))
# Keep the independent full-stack photometric estimate as the prior centre.
# Combine repeatability (not SEM) and the largest centre-level variation
# relative to that estimate in quadrature. This is a working width, not a
# statistically calibrated 68% interval or protection against shared PSF bias.
shifts=[abs(q["mean_e_per_s"]-mu) for q in [primary,*groups.values(),*tests.values()]]
systematic=max(shifts)
sigma=float(np.hypot(repeat,systematic))
core=dict(gaia_used=False,holdout_pixels_used_for_calibration=0,independent_exposures=[r["root"] for r in rows],
          full_drizzle_constraint_e_per_s=mu,native_primary=primary,split_native=groups,variants=tests,
          repeatability_sample_sd_e_per_s=repeat,sensitivity_max_deviation_e_per_s=systematic,
          working_sigma_e_per_s=sigma)
a.output.write_text(json.dumps(core,indent=2)+"\n")
print(json.dumps(core,indent=2),flush=True)

# No holdout data used for the prior or by the loss. Compare width sensitivity
# without selecting a width based on C's test performance.
def refit(sig):
    with threadpool_limits(limits=1,user_api="blas"):
        v=[vector(anchor["results"][i]) for i in (0,2)]
        opt=min((least_squares(lambda x:imaging(x,prior=sig)[0],x,bounds=(f.lo,f.hi),
                               max_nfev=110,diff_step=1e-4,ftol=1e-7) for x in v),key=lambda q:q.cost)
        res,images,coeffs,sky=imaging(opt.x,prior=sig)
        model=np.einsum("i,ijk->jk",coeffs,images)+sky
        rr=f.observed-model
        wh=f._white(rr[f.train])
        hold=solve_triangular(f._LC,rr[f.holdout],lower=True)
        assert np.allclose(wh,res[:-1],atol=1e-8)
        assert np.isclose(res[-1],(mu-coeffs[ic])/sig)
        assert opt.success
    return dict(prior_sigma_e_per_s=sig,fitted_C_e_per_s=float(coeffs[ic]),
                train_chi2=float(wh@wh),penalty_chi2=float(res[-1]**2),
                holdout_C_whitened_rms=float(np.sqrt(np.mean(hold**2))),
                holdout_C_raw_rms_e_per_s=float(np.sqrt(np.mean(rr[f.holdout]**2))),
                main_theta_E_arcsec=float(opt.x[0]),G1_theta_E_arcsec=float(opt.x[-1]),
                nonlinear_parameters=dict(zip(f.names,opt.x.tolist())))
core["guarded_refits"]=[refit(sigma*s) for s in (.5,1,2)]
a.output.write_text(json.dumps(core,indent=2)+"\n")
print(json.dumps(core["guarded_refits"],indent=2),flush=True)
