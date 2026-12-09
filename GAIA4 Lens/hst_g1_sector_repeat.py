"""Paired G1 test on two disjoint HST exposure stacks, with sector 3 held out."""
import argparse,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import Cutout2D
import astropy.units as u
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_area
from drizzle.resample import Drizzle
from scipy.interpolate import RegularGridInterpolator
from scipy.linalg import cholesky,solve_triangular
from scipy.ndimage import gaussian_filter,maximum_filter,map_coordinates
from scipy.optimize import least_squares,nnls
from scipy.signal import correlate2d
from threadpoolctl import threadpool_limits
import hst_c_mask_robustness as common

SECTOR=3
COVER=.78

def mad(x):
    return float(1.4826022185*np.median(np.abs(x-np.median(x))))

def flat_sky(wgt,img,wcs,center):
    valid=np.isfinite(img)&(wgt>0)&np.isfinite(wgt)
    med=np.median(wgt[center.slices_original][valid[center.slices_original]])
    deep=valid&(wgt>.85*med)&(wgt<1.15*med)
    cx,cy=center.origin_original
    num=[]
    for y in range(12,img.shape[0]-12,24):
        for x in range(12,img.shape[1]-12,24):
            if np.hypot(x-cx-31,y-cy-31)*.12825<10:continue
            box=np.s_[y-12:y+12,x-12:x+12]
            if not deep[box].all():continue
            z=img[box];s=mad(z)
            if s>0:num.append((x,y,s,(z.max()-np.median(z))/s,mad(gaussian_filter(z,2))/s))
    v=np.array(num)
    s=np.median(v[:,2])
    keep=v[(v[:,3]<5.5)&(v[:,4]<.45)&(v[:,2]>.7*s)&(v[:,2]<1.4*s),:2].astype(int)
    out=[]
    for x,y in keep[::4]:
        w=wcs.deepcopy()
        w.wcs.crpix-=[x-8,y-8]
        out.append(w)
    assert len(out)>=16
    return out

def regrid(wi,wo,shape,sci,dq,dr,et,sky):
    M,N=shape
    u,v=wi.world_to_pixel(wo.pixel_to_world(*np.meshgrid([0,(N-1)/2,N-1],[0,(M-1)/2,M-1])))
    if not (np.isfinite(u).all() and np.isfinite(v).all()):return
    x0=max(0,int(np.floor(u.min()))-4);x1=min(sci.shape[1],int(np.ceil(u.max()))+5)
    y0=max(0,int(np.floor(v.min()))-4);y1=min(sci.shape[0],int(np.ceil(v.max()))+5)
    if x1-x0<2 or y1-y0<2:return
    yy,xx=np.mgrid[y0:y1,x0:x1]
    xo,yo=wo.world_to_pixel(wi.pixel_to_world(xx,yy))
    pm=np.ascontiguousarray(np.stack((xo,yo),axis=-1))
    d=sci[y0:y1,x0:x1]-sky
    good=(dq[y0:y1,x0:x1]==0)&np.isfinite(d)
    sci0=np.ascontiguousarray(np.where(good,d,0),dtype=np.float32)
    wt=np.ascontiguousarray(good,dtype=np.float32)
    ratio=np.sqrt(abs(proj_plane_pixel_area(wo)/proj_plane_pixel_area(wi)))
    dr.add_image(sci0,et,pm,weight_map=wt,wht_scale=et,
                 iscale=ratio**2,pixel_scale_ratio=ratio,pixfrac=1.,in_units="cps")

def stacks(a):
    f=common.f
    pp=a.data/"hst_12889_01_wfc3_ir_f160w_ibyg01_drz.fits.gz"
    with fits.open(pp,memmap=False) as h:
        wcs=WCS(h["SCI"].header).celestial; header=h[0].header
        full=h["SCI"].data.astype(float)
        cut=Cutout2D(full,SkyCoord(69.56208333333,-12.28733333333,unit="deg"),8*u.arcsec,wcs=wcs,mode="strict")
        assert np.std(cut.data-f.observed)<1e-5 and header["PROPOSID"]==12889
        assert header["D001KERN"]=="square" and header["D001PIXF"]==1.
        skys=flat_sky(h["WHT"].data,full,wcs,cut)
        names=[(header[f"D{i:03d}DATA"].split("[")[0],float(header[f"D{i:03d}DEXP"]))
               for i in range(1,int(header["NDRIZIM"])+1)]
    with fits.open(a.data/"PSFSTD_WFC3IR_F160W.fits",memmap=False) as h:
        p=h[0].header;lib=h[0].data.astype(float)
        gx=[p[f"IPSFX{i+1:02d}"] for i in range(p["NXPSFS"])]
        gy=[p[f"JPSFY{i+1:02d}"] for i in range(p["NYPSFS"])]
    assert lib.shape==(9,101,101)
    interp=RegularGridInterpolator((gy,gx),lib.reshape(3,3,101,101),bounds_error=True)
    groups=defaultdict(list)
    for name,et in names:
        fp=a.exposures/name
        hdr=fits.getheader(fp,0)
        assert hdr["PROPOSID"]==12889 and hdr["FILTER"]=="F160W" and np.isclose(hdr["EXPTIME"],et)
        key=(round(hdr["POSTARG1"],4),round(hdr["POSTARG2"],4))
        groups[key].append((fp,et,float(hdr["EXPSTART"]),hdr["ROOTNAME"]))
    pointings=sorted(groups.values(),key=lambda g:min(x[2] for x in g))
    assert len(pointings)==8 and all(len(g)==3 and sum(q[1]<60 for q in g)==1 for g in pointings)
    spl=[[x for g in pointings[i::2] for x in g] for i in (0,1)]
    assert not set(q[3] for q in spl[0])&set(q[3] for q in spl[1])
    N=25;cc=12
    yy,xx=np.indices((N,N))
    kr=np.hypot(xx-cc,yy-cc)
    lens_world=cut.wcs.pixel_to_world(*(-np.linalg.solve(f.d["jac"],f.d["origin"])))
    def fresh(shape):return Drizzle(kernel="square",out_shape=shape,fillval=0.,disable_ctx=True)
    output=[]
    for group in spl:
        scene=fresh(cut.shape);tile=[fresh((16,16)) for _ in skys];ps=fresh((N,N))
        total=sum(r[1] for r in group)
        for file,et,mjd,root in sorted(group,key=lambda q:q[2]):
            with fits.open(file,memmap=False) as h:
                sci=h["SCI",1].data;dq=h["DQ",1].data;w=WCS(h["SCI",1].header,h).celestial
                z=sci[50:-50:7,50:-50:7];flag=dq[50:-50:7,50:-50:7]
                bg=float(np.median(z[(flag==0)&np.isfinite(z)]))
                regrid(w,cut.wcs,cut.shape,sci,dq,scene,et,bg)
                for target,d in zip(skys,tile):regrid(w,target,(16,16),sci,dq,d,et,bg)
                x,y=map(float,w.world_to_pixel(lens_world))
                ay,ax=np.mgrid[round(y)-14:round(y)+15,round(x)-14:round(x)+15]
                plane=interp([[y+1,x+1]])[0]
                P=map_coordinates(plane,[50+4*(ay-y),50+4*(ax-x)],order=3,mode="constant",cval=0.).clip(min=0.)
                px,py=cut.wcs.world_to_pixel(w.pixel_to_world(ax,ay))
                dx,dy=cut.wcs.world_to_pixel(w.pixel_to_world(x,y))
                pm=np.ascontiguousarray(np.stack((px-dx+cc,py-dy+cc),axis=-1))
                ps.add_image(np.ascontiguousarray(P/P.sum(),dtype=np.float32),et,pm,pixfrac=1.,
                       in_units="cps",weight_map=np.ones(P.shape,dtype=np.float32),wht_scale=et)
        tiles=[]
        for d in tile:
            z=np.asarray(d.out_img,dtype=float);w=np.asarray(d.out_wht,dtype=float)
            good=(w>=.74*total)&np.isfinite(z)
            if good.mean()<.8:continue
            z=z-np.median(z[good]);s=mad(z[good])
            if s>0 and z[good].max()<6*s and mad(gaussian_filter(np.where(good,z,0.),2))/s<.48:
                tiles.append(np.where(good,z,np.nan))
        assert len(tiles)>=8
        P=np.where(kr<=11,np.asarray(ps.out_img,dtype=float),0.).clip(min=0.)
        output.append(dict(obs=scene.out_img.astype(float),wht=scene.out_wht.astype(float),
                           kernel=P/P.sum(),tiles=tiles,total=total,roots=[q[3] for q in group]))
        print("STACK",output[-1]["roots"],total,len(tiles),flush=True)
    assert np.isclose(output[0]["total"],output[1]["total"])
    return output

def profile(group,train,test,previous):
    f=common.f
    obs=group["obs"];total=group["total"]
    k=common.cut
    if group.get("archive",False):
        err=f.d["err"]
        lag=f.d["lag_corr"]
        obs_err=None
    else:
        obs_err=float(np.median([mad(q[np.isfinite(q)]) for q in group["tiles"]]))
        w=np.maximum(group["wht"],.05*total)
        err=np.sqrt((obs_err**2*total+np.maximum(obs,0))/w)
        lags=[]
        for z in group["tiles"]:
            v=np.nan_to_num(z-np.nanmean(z))
            c=correlate2d(v,v,mode="full")
            y,x=np.array(v.shape)-1
            t0=c[y-k:y+k+1,x-k:x+k+1]
            lags.append(t0/t0[k,k])
        taper=1-np.abs(np.arange(-k,k+1))/(k+1)
        lag=np.mean(lags,axis=0)*np.outer(taper,taper)
    def L(sel):
        y,x=np.where(sel)
        dy=y[:,None]-y;dx=x[:,None]-x
        S=(np.abs(dx)<=k)&(np.abs(dy)<=k)
        R=np.zeros(dy.shape)
        R[S]=lag[dy[S]+k,dx[S]+k]
        return cholesky(R*np.outer(err[sel],err[sel]),lower=True)
    L0,L1=L(train),L(test)
    white=lambda z:solve_triangular(L0,z,lower=True,check_finite=False)
    wh1=lambda z:solve_triangular(L1,z,lower=True,check_finite=False)
    eng=f.engine
    try:
        from lenstronomy.Data.imaging_data import ImageData
        from lenstronomy.Data.psf import PSF
        from lenstronomy.ImSim.image_model import ImageModel
        from lenstronomy.LightModel.light_model import LightModel
        d=f.d;K=group["kernel"]
        imdat=ImageData(image_data=obs,noise_map=err,ra_at_xy_0=float(d["origin"][0]),
                        dec_at_xy_0=float(d["origin"][1]),transform_pix2angle=d["jac"])
        light=LightModel(["SERSIC_ELLIPSE"])
        f.engine=ImageModel(imdat,PSF(psf_type="PIXEL",kernel_point_source=K),f.lens,light,light,
                            kwargs_numerics=dict(supersampling_factor=2))
        Y,X=np.indices(obs.shape)
        cen=(K.shape[0]-1)/2
        ww=[map_coordinates(K,[Y-y+cen,X-x+cen],order=3,mode="constant",cval=0.).clip(min=0.)
            for x,y in d["centers"]]
        extra=np.asarray([d["g1_phot"]]+ww)
        e=white(extra[:,train].T)
        sky=white(np.ones(train.sum()));s2=sky@sky
        yv=white(obs[train])
        rhs=yv-common.core*e[:,3]
        rhs-=sky*((sky@rhs)/s2)
        ids=[0,1,2,3,4,5,7]
        def linear(v):
            im=f._design(v)
            D=np.column_stack((white(im[:,train].T),e))
            H=D[:,ids]
            B=H-np.outer(sky,(sky@H)/s2)
            norm=np.maximum(np.linalg.norm(B,axis=0),1e-15)
            x=nnls(B/norm,rhs,maxiter=400)[0]/norm
            coeff=np.zeros(8)
            coeff[ids]=x;coeff[6]=common.core
            b=float(sky@(yv-D@coeff)/s2)
            return rhs-B@x,np.einsum("i,ijk->jk",coeff,np.concatenate([im,extra]))+b
        starts=[np.array([previous[n]["nonlinear_parameters"][p] for p in f.names])
                for n in ("mass_off","mass_free")]
        def fit(free,guesses):
            def lift(x):return x if free else np.r_[x,0.]
            dims=slice(None) if free else slice(None,-1)
            def opt(x,n=240):
                return least_squares(lambda p:linear(lift(p))[0],x,bounds=(f.lo[dims],f.hi[dims]),
                                     max_nfev=n,diff_step=1e-4,ftol=1e-7)
            runs=[opt(v[dims]) for v in guesses]
            best=min(runs,key=lambda r:r.cost)
            if not best.success:
                runs.append(opt(best.x,320))
                best=min(runs,key=lambda r:r.cost)
            assert best.success
            v=lift(best.x)
            residual,model=linear(v)
            assert np.allclose(residual,white((obs-model)[train]),atol=1e-8)
            r=(obs-model)[test];W=wh1(r)
            return v,dict(training_chi2=float(residual@residual),G1_theta_E_arcsec=float(v[-1]),
                main_theta_E_arcsec=float(v[0]),holdout_sse=float(W@W),
                holdout_rms=float(np.sqrt(np.mean(W*W))),holdout_raw_rms=float(np.sqrt(np.mean(r*r))),
                optimization=[{"status":int(q.status),"chi2":float(2*q.cost)} for q in runs],
                parameters=dict(zip(f.names,v.tolist()))),r,model
        with threadpool_limits(limits=1,user_api="blas"):
            v,off,r0,m0=fit(False,starts+[common.theta1])
            vv=v.copy();vv[-1]=.25
            _,on,r1,m1=fit(True,starts+[v,vv])
        assert on["training_chi2"]<=off["training_chi2"]+.05
        diff=r0*r0-r1*r1
        summary=dict(exposures=group["roots"],total_exposure_s=total,blank_sky_tiles=len(group["tiles"]),
            sky_rms_e_s=obs_err,noise_corr_dx1=float(lag[k,k+1]),noise_corr_dy1=float(lag[k+1,k]),
            mass_off=off,mass_free=on,gain=float(off["holdout_sse"]-on["holdout_sse"]))
        return summary,(r0,r1,diff,obs,m0,m1)
    finally:
        f.engine=eng

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--notebook",type=Path,default=Path("GAIA4_Lens_PSO.ipynb"))
    p.add_argument("--inputs",type=Path,default=Path("data/hst_pso_inputs_v1.npz"))
    p.add_argument("--anchor",type=Path,default=Path("figures/hst_c_flux_anchor.json"))
    p.add_argument("--paired",type=Path,default=Path("figures/hst_g1_paired.json"))
    p.add_argument("--data",type=Path,default=Path("data/hst"))
    p.add_argument("--exposures",type=Path,default=Path("exposures"))
    p.add_argument("--out",type=Path,default=Path("figures/hst_g1_sector_repeat.json"))
    a=p.parse_args()
    common.configure(a)
    f=common.f
    prior=json.loads(a.paired.read_text())
    assert not prior["gaia_used"] and prior["inputs_sha"]==f.input_sha
    reference=next(q for q in prior["validation_folds"] if q["radius_arcsec"]==1. and q["sector"]==SECTOR)
    spl=stacks(a)
    permitted=np.logical_and.reduce([s["wht"]>=COVER*s["total"] for s in spl])
    test=common.scores[SECTOR]&permitted
    train=f.train&permitted&~maximum_filter(common.scores[SECTOR],size=2*common.cut+1,mode="constant",cval=0)
    assert test.sum()>=35 and train.sum()>=1000 and not np.any(train&f.holdout)
    for s in spl:
        print("TRAIN/TEST",int(train.sum()),int(test.sum()),flush=True)
    archive=dict(obs=f.observed,kernel=f.d["kernel"],tiles=[],roots=[],archive=True,
                 total=spl[0]["total"]+spl[1]["total"])
    control,_=profile(archive,train,test,reference)
    print("ARCHIVE COMMON",control["mass_off"]["holdout_rms"],control["mass_free"]["holdout_rms"],flush=True)
    yy,xx=np.where(test)
    result=[];vectors=[]
    for s in spl:
        item,v=profile(s,train,test,reference)
        result.append(item);vectors.append(v)
        print("FIT",item["mass_off"]["holdout_rms"],item["mass_free"]["holdout_rms"],item["mass_free"]["G1_theta_E_arcsec"],flush=True)
    gains=[v[2] for v in vectors];peaks=[int(np.argmax(q)) for q in gains]
    top=[np.argsort(g)[-4:] for g in gains]
    corr=lambda x,y:float(np.corrcoef(x,y)[0,1])
    stats=dict(raw_gain_cosine=float((gains[0]@gains[1])/(np.linalg.norm(gains[0])*np.linalg.norm(gains[1]))),
               raw_gain_pearson=corr(*gains),off_residual_pearson=corr(vectors[0][0],vectors[1][0]),
               on_residual_pearson=corr(vectors[0][1],vectors[1][1]),
               raw_gain_same_sign_n=int(np.count_nonzero(np.sign(gains[0])==np.sign(gains[1]))),
               peak_xy=[[int(xx[i]),int(yy[i])] for i in peaks],
               raw_sse_gains=[float(g.sum()) for g in gains],
               top4_positive_share=[float(g[i].sum()/np.clip(g,0,None).sum()) for g,i in zip(gains,top)],
               gains_excluding_4_selected_on_other_half=[float(np.delete(gains[i],top[1-i]).sum()) for i in (0,1)],
               pixel_xy=np.column_stack((xx,yy)).tolist(),pixels_raw_gains=[g.tolist() for g in gains])
    doc=dict(gaia_used=False,sector=SECTOR,min_exposure_weight_fraction=COVER,
             C_amp_e_s=common.core,train_n=int(train.sum()),test_n=int(test.sum()),
             full_drizzle_test_n=reference["n_test"],archive_drizzle_common_mask_control=control,
             splits=result,replication=stats)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    a.out.write_text(json.dumps(doc,indent=2,allow_nan=False)+"\n")
    plot(a.out.with_suffix(".png"),test,vectors,stats)
    print("REPEAT",stats,flush=True)

def plot(path,test,v,stats):
    import matplotlib.pyplot as plt
    from PIL import Image
    yy,xx=np.where(test)
    fig,axes=plt.subplots(2,3,figsize=(9.6,5.6),layout="constrained")
    rs=max(.05,np.max(np.abs(np.concatenate([z[i] for z in v for i in (0,1)]))))
    ds=max(.01,np.max(np.abs(np.concatenate([z[2] for z in v]))))
    for j,vec in enumerate(v):
        for i,title in enumerate(("Mass off residual","Mass free residual","Squared error reduced")):
            data=np.full(test.shape,np.nan);data[test]=vec[i]
            cap=rs if i<2 else ds
            ax=axes[j,i]
            im=ax.imshow(data,origin="lower",cmap="RdBu_r",vmin=-cap,vmax=cap,interpolation="nearest")
            ax.set(xlim=(xx.min()-2,xx.max()+2),ylim=(yy.min()-2,yy.max()+2),
                   title=f"Half {'AB'[j]} · {title}",xlabel="Output x (pixels)")
            if i==0:ax.set_ylabel("Output y (pixels)")
            if i==2:
                xp,yp=stats["peak_xy"][j];ax.plot(xp,yp,ms=7,mec="#256044",mfc="none",marker="s")
                fig.colorbar(im,ax=ax,label="Off² − free² (e⁻/s)²",shrink=.8)
            if i==1:fig.colorbar(im,ax=list(axes[j,:2]),label="Residual (e⁻/s)",shrink=.8)
    fig.suptitle("HE 0435−1223 · held-out arc sector 3 in disjoint exposures",fontweight="semibold")
    fig.savefig(path,dpi=145);plt.close(fig)
    with Image.open(path) as raw:
        im=raw.convert("RGB").quantize(colors=200,method=Image.Quantize.MEDIANCUT)
    im.save(path,optimize=True)

if __name__=="__main__":
    main()
