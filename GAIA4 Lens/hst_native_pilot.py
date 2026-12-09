"""Reciprocal split pilot: native FLT fit versus matched training-only drizzle fit."""
import argparse,json,multiprocessing
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
from astropy.nddata import Cutout2D
import astropy.units as u
from drizzle.resample import Drizzle
from scipy.linalg import cholesky,solve_triangular
from scipy.ndimage import map_coordinates,gaussian_filter
from scipy.optimize import least_squares,nnls
from scipy.interpolate import RegularGridInterpolator
from scipy.signal import fftconvolve,correlate2d
from threadpoolctl import threadpool_limits
from lenstronomy.Data.imaging_data import ImageData
from lenstronomy.Data.psf import PSF
from lenstronomy.ImSim.image_model import ImageModel
from lenstronomy.LightModel.light_model import LightModel
import hst_c_mask_robustness as cfg
import hst_joint_astrometry as astro
from hst_g1_sector_repeat import flat_sky,regrid,mad

IC=6
SITE_CUT=.45
SIG_POS=7.
EDGE=3.0
LENS_LIGHT=LightModel(["SERSIC_ELLIPSE"])

def psf_at(w,x,y):
    plane=lib([[y+1,x+1]])[0]
    def response(xoff,yoff):
        return map_coordinates(plane,[50+4*yoff,50+4*xoff],order=3,mode="constant",cval=0.).clip(min=0.)
    return response

def nominal_xy(w,sky):
    return tuple(map(float,w.world_to_pixel(sky)))

def sky_stat(sci,dq):
    r=sci[50:-50:7,50:-50:7];m=(dq[50:-50:7,50:-50:7]==0)&np.isfinite(r)
    assert m.sum()>2000
    return float(np.median(r[m]))

def groups_for(a):
    global f,CUT,lib,Q,jac,origin,LENS,groupdata
    cfg.configure(a);f=cfg.f; jac=f.d["jac"];origin=f.d["origin"]
    with fits.open(a.data/"hst_12889_01_wfc3_ir_f160w_ibyg01_drz.fits.gz") as h:
        w=WCS(h["SCI"].header).celestial
        CUT=Cutout2D(h["SCI"].data,SkyCoord(69.56208333333,-12.28733333333,unit="deg"),
                    8*u.arcsec,wcs=w,mode="strict")
        assert np.std(CUT.data-f.observed)<1e-5 and h[0].header["PROPOSID"]==12889
        blank=flat_sky(h["WHT"].data,h["SCI"].data,w,CUT)
        hdr=h[0].header
        files=[(a.exposures/hdr[f"D{i:03d}DATA"].split("[")[0],float(hdr[f"D{i:03d}DEXP"]))
               for i in range(1,int(hdr["NDRIZIM"])+1)]
    with fits.open(a.data/"PSFSTD_WFC3IR_F160W.fits") as h:
        t=h[0].header;d=h[0].data.astype(float)
        lib=RegularGridInterpolator(([t[f"JPSFY{i+1:02d}"] for i in range(3)],
                                     [t[f"IPSFX{i+1:02d}"] for i in range(3)]),d.reshape(3,3,101,101),bounds_error=True)
    Q=f.d["centers_preflight"]
    LENS=CUT.wcs.pixel_to_world(*(-np.linalg.solve(jac,origin)))
    p=defaultdict(list)
    for file,t in files:
        h=fits.getheader(file,0)
        assert h["FILTER"]=="F160W" and h["PROPOSID"]==12889 and np.isclose(h["EXPTIME"],t)
        p[(round(h["POSTARG1"],4),round(h["POSTARG2"],4))].append((file,t,float(h["EXPSTART"]),h["ROOTNAME"]))
    seq=sorted([sorted(v,key=lambda q:q[2]) for v in p.values()],key=lambda q:q[0][2])
    assert len(seq)==8 and all(len(s)==3 and sum(q[1]<60 for q in s)==1 for s in seq)
    groupdata=[]
    for i in range(2):
        s=seq[i::2]
        short=[next(x for x in g if x[1]<60) for g in s]
        long=[next(x for x in g if x[1]>=60) for g in s]
        core,detail=estimate_cores(short)
        native=[native_stamp(z) for z in long]
        dr=stack(long,blank)
        groupdata.append(dict(centroids=core,details=detail,C_flux=float(np.median(detail["C"]["core_flux_e_s"])),native=native,drizzle=dr,short=[r[3] for r in short],long=[r[3] for r in long]))
        print("GROUP",i,[r[3] for r in short],[r[3] for r in long],detail,flush=True)

def estimate_cores(records):
    by=defaultdict(list)
    qworld=CUT.wcs.pixel_to_world(Q[:,0],Q[:,1])
    for file,et,mjd,name in records:
        with fits.open(file,memmap=False) as h:
            sci=h["SCI",1].data
            d=h["DQ",1].data
            e=h["ERR",1].data
            t=h["TIME",1].data
            w=WCS(h["SCI",1].header,h).celestial
            g=sky_stat(sci,d)
            for j,sky in enumerate(qworld):
                x,y=nominal_xy(w,sky)
                Y,X=np.mgrid[round(y)-6:round(y)+7,round(x)-6:round(x)+7]
                px,py=CUT.wcs.world_to_pixel(w.pixel_to_world(X,Y))
                r=np.hypot(px-Q[j,0],py-Q[j,1])*.12825
                clean=(d[Y,X]==0)&(t[Y,X]>=et-.01)&np.isfinite(e[Y,X])&(e[Y,X]>0)
                use=(r<=.22)&clean
                ann=(r>=.57)&(r<=.75)&clean
                if use.sum()<6 or ann.sum()<9:continue
                plane=np.column_stack([np.ones(ann.sum()),(px-Q[j,0])[ann],(py-Q[j,1])[ann]])
                v=sci[Y[ann],X[ann]]-g
                bgfit=least_squares(lambda b:plane@b-v,[np.median(v),0.,0.],loss="soft_l1",f_scale=.3)
                bg=bgfit.x[0]+bgfit.x[1]*(px-Q[j,0])+bgfit.x[2]*(py-Q[j,1])
                z=sci[Y[use],X[use]]-g-bg[use]
                err=np.sqrt(e[Y[use],X[use]]**2+(.025*np.maximum(z,0))**2+.05**2)
                by[j].append(dict(w=w,x=X[use],y=Y[use],z=z,err=err,name=name))
    q=[];detail={}
    for j in range(4):
        S=by[j]
        assert len(S)>=3
        def residual(d):
            world=CUT.wcs.pixel_to_world(*(Q[j]+d))
            rows=[]
            for r in S:
                x,y=nominal_xy(r["w"],world)
                k=psf_at(r["w"],x,y)(r["x"]-x,r["y"]-y)/r["err"]
                v=r["z"]/r["err"]
                amp=(k@v)/(k@k)
                rows.extend(v-amp*k)
            return rows
        p=least_squares(residual,[0.,0.],bounds=(-.5,.5),loss="soft_l1",f_scale=2.,diff_step=1e-3)
        assert p.success and not np.any(p.active_mask)
        world=CUT.wcs.pixel_to_world(*(Q[j]+p.x));flux=[]
        for r in S:
            x,y=nominal_xy(r["w"],world)
            P=psf_at(r["w"],x,y)
            Y,X=np.mgrid[round(y)-12:round(y)+13,round(x)-12:round(x)+13]
            den=P(X-x,Y-y)[np.hypot(X-x,Y-y)<=11].sum()
            k=P(r["x"]-x,r["y"]-y)/(den*r["err"])
            flux.append(float((k@(r["z"]/r["err"]))/(k@k)))
        assert all(z>0 for z in flux)
        q.append(Q[j]+p.x);detail["ABCD"[j]]=dict(exposures=[v["name"] for v in S],shift_pixels=p.x.tolist(),core_flux_e_s=flux)
    return np.asarray(q)@jac.T+origin,detail

def native_stamp(rec):
    file,et,mjd,name=rec
    with fits.open(file,memmap=False) as h:
        z=h["SCI",1].data
        dq=h["DQ",1].data
        err=h["ERR",1].data
        time=h["TIME",1].data
        wi=WCS(h["SCI",1].header,h).celestial
        x,y=nominal_xy(wi,LENS)
        Y,X=np.mgrid[round(y)-34:round(y)+35,round(x)-34:round(x)+35]
        px,py=CUT.wcs.world_to_pixel(wi.pixel_to_world(X,Y))
        sx,sy=np.einsum("ij,jkl->ikl",jac,np.array([px,py]))+origin[:,None,None]
        l=np.hypot(sx,sy)
        r0=np.min(np.hypot(px-Q[:,0,None,None],py-Q[:,1,None,None]),axis=0)*.12825
        rc=np.hypot(px-Q[2,0],py-Q[2,1])*.12825
        good=(dq[Y,X]==0)&(time[Y,X]>=.95*et)&np.isfinite(z[Y,X])&np.isfinite(err[Y,X])&(err[Y,X]>0)
        train=good&(l<EDGE)&(r0>=SITE_CUT)&(rc>=1.)
        held=good&(l>=.75)&(l<1.8)&(r0>=SITE_CUT)&(rc>=1.)
        assert train.sum()>1000 and held.sum()>150
        Ix,Iy=np.mgrid[-11:12,-11:12]
        k=psf_at(wi,x,y)(Iy,Ix)
        area=abs(np.linalg.det([[sx[34,35]-sx[34,34],sx[35,34]-sx[34,34]],
                                [sy[34,35]-sy[34,34],sy[35,34]-sy[34,34]]]))
        g1=map_coordinates(f.d["g1_phot"],[py,px],order=1,mode="constant",cval=0.)*area/abs(np.linalg.det(jac))
        bkg=sky_stat(z,dq)
        return dict(name=name,w=wi,x=X,y=Y,sx=sx,sy=sy,area=area,train=train,held=held,
             kernel=k/k.sum(),obs=z[Y,X].astype(float)-bkg,err=err[Y,X].astype(float),
             g1=g1)

def stack(records,blank):
    ds=Drizzle(kernel="square",out_shape=CUT.shape,fillval=0.,disable_ctx=True)
    tiles=[Drizzle(kernel="square",out_shape=(16,16),fillval=0.,disable_ctx=True) for _ in blank]
    ps=Drizzle(kernel="square",out_shape=(25,25),fillval=0.,disable_ctx=True)
    etot=sum(r[1] for r in records)
    for file,et,mjd,name in records:
        with fits.open(file,memmap=False) as h:
            z=h["SCI",1].data;d=h["DQ",1].data;t=h["TIME",1].data
            fl=(d!=0)|(t<.95*et)
            w=WCS(h["SCI",1].header,h).celestial
            b=sky_stat(z,d)
            regrid(w,CUT.wcs,CUT.shape,z,fl,ds,et,b)
            for out,dr in zip(blank,tiles):regrid(w,out,(16,16),z,fl,dr,et,b)
            x,y=nominal_xy(w,LENS)
            Y,X=np.mgrid[round(y)-14:round(y)+15,round(x)-14:round(x)+15]
            k=psf_at(w,x,y)(X-x,Y-y)
            sx,sy=CUT.wcs.world_to_pixel(w.pixel_to_world(X,Y));cx,cy=CUT.wcs.world_to_pixel(LENS)
            pm=np.ascontiguousarray(np.stack((sx-cx+12,sy-cy+12),axis=-1))
            ps.add_image(np.ascontiguousarray(k/k.sum(),dtype=np.float32),et,pm,pixfrac=1.,
                         in_units="cps",weight_map=np.ones_like(k,dtype=np.float32),wht_scale=et)
    tt=[]
    for dr in tiles:
        z=np.asarray(dr.out_img,dtype=float);good=(dr.out_wht>.74*etot)&np.isfinite(z)
        if good.mean()<.8:continue
        z-=np.median(z[good]);s=mad(z[good])
        if s>0 and z[good].max()<6*s and mad(gaussian_filter(np.where(good,z,0.),2))/s<.48:
            tt.append(np.where(good,z,np.nan))
    assert len(tt)>=8
    k=cfg.cut
    ac=[]
    for z in tt:
        q=np.nan_to_num(z-np.nanmean(z));r=correlate2d(q,q,mode="full")
        i,j=np.array(q.shape)-1;r=r[i-k:i+k+1,j-k:j+k+1];ac.append(r/r[k,k])
    tap=1-np.abs(np.arange(-k,k+1))/(k+1)
    lag=np.mean(ac,axis=0)*np.outer(tap,tap)
    yy,xx=np.indices(CUT.shape)
    sx,sy=np.einsum("ij,jkl->ikl",jac,np.array([xx,yy]))+origin[:,None,None]
    rad=np.hypot(sx,sy)
    to_images=np.hypot(xx-Q[:,0,None,None],yy-Q[:,1,None,None])*.12825
    train=(ds.out_wht>=.78*etot)&(rad<EDGE)&(to_images.min(axis=0)>=SITE_CUT)&(to_images[2]>=1.)
    obs=np.asarray(ds.out_img,dtype=float)
    sigma=np.median([mad(z[np.isfinite(z)]) for z in tt])
    err=np.sqrt((sigma*sigma*etot+np.maximum(obs,0))/np.maximum(ds.out_wht,.05*etot))
    use_y,use_x=np.where(train)
    dy=use_y[:,None]-use_y;dx=use_x[:,None]-use_x
    ok=(np.abs(dy)<=k)&(np.abs(dx)<=k)
    A=np.zeros(dy.shape);A[ok]=lag[dy[ok]+k,dx[ok]+k]
    L=cholesky(A*np.outer(err[train],err[train]),lower=True)
    iy,ix=np.indices((25,25))
    K=np.where(np.hypot(ix-12,iy-12)<=11,np.asarray(ps.out_img,dtype=float),0.).clip(min=0.)
    assert train.sum()>1000
    return dict(K=K/K.sum(),obs=obs,err=err,L=L,train=train)

def components(v):
    t,e1,e2,g1,g2,sx,sy,sr,se1,se2,gr,ge1,ge2,r2,e12,e22,tg1=map(float,v)
    xg,yg=f.d["g1_xy"]
    kl=[dict(theta_E=t,e1=e1,e2=e2,center_x=0.,center_y=0.),
        dict(gamma1=g1,gamma2=g2,ra_0=0.,dec_0=0.),
        dict(theta_E=tg1,center_x=xg,center_y=yg)]
    ks=[dict(amp=1.,R_sersic=sr,n_sersic=1.,e1=se1,e2=se2,center_x=sx,center_y=sy)]
    gm=[dict(amp=1.,R_sersic=gr,n_sersic=3.,e1=ge1,e2=ge2,center_x=0.,center_y=0.)]
    gn=[dict(amp=1.,R_sersic=r2,n_sersic=1.,e1=e12,e2=e22,center_x=0.,center_y=0.)]
    return kl,ks,gm,gn

def pt_native(r,centroids):
    pts=[]
    q=np.linalg.solve(jac,(centroids-origin).T).T
    w=CUT.wcs.pixel_to_world(q[:,0],q[:,1])
    ax,ay=r["w"].world_to_pixel(w)
    for x,y in zip(ax,ay):
        Y,X=np.mgrid[round(y)-12:round(y)+13,round(x)-12:round(x)+13]
        P=psf_at(r["w"],x,y)
        norm=P(X-x,Y-y)[np.hypot(X-x,Y-y)<=11].sum()
        pts.append(P(r["x"]-x,r["y"]-y)/norm)
    return np.asarray([r["g1"]]+pts)

def native_extended(v,rs):
    lens,src,g1,g2=components(v)
    n=len(rs);sh=rs[0]["x"].shape
    x=np.concatenate([r["sx"].ravel() for r in rs]);y=np.concatenate([r["sy"].ravel() for r in rs])
    sx,sy=f.lens.ray_shooting(x,y,lens)
    arr=np.array([LENS_LIGHT.surface_brightness(sx,sy,src),
        LENS_LIGHT.surface_brightness(x,y,g1),LENS_LIGHT.surface_brightness(x,y,g2)]).reshape(3,n,*sh)
    return [np.array([fftconvolve(q,r["kernel"],mode="same")*r["area"] for q in arr[:,i]]) for i,r in enumerate(rs)]

def split_fit(spec):
    i,free,kind=spec
    tr,te=groupdata[i],groupdata[1-i]
    xy=tr["centroids"]
    native=tr["native"];nt=te["native"]
    e=[pt_native(r,xy) for r in native];etest=[pt_native(r,xy) for r in nt]
    if kind=="native":
        # Use the reported FLT errors, with a small fixed absolute repeatability
        # floor for the rates. A single shared fitted sky correction follows the split.
        weight=[np.hypot(r["err"][r["train"]],.012) for r in native]
        z=np.concatenate([r["obs"][r["train"]]/w for r,w in zip(native,weight)])
        E=np.concatenate([(q[:,r["train"]]/w).T for q,r,w in zip(e,native,weight)])
        sky=np.concatenate([np.full(r["train"].sum(),r["area"])/w for r,w in zip(native,weight)])
        def columns(v):
            out=native_extended(v,native)
            return np.concatenate([(im[:,r["train"]]/w).T for im,r,w in zip(out,native,weight)])
    else:
        d=tr["drizzle"]
        dat=ImageData(image_data=d["obs"],noise_map=d["err"],ra_at_xy_0=origin[0],
                      dec_at_xy_0=origin[1],transform_pix2angle=jac)
        # Same detector-midpoint surface-brightness approximation as the native
        # renderer. The training coadd instead has one mixed drizzle PSF.
        engine=ImageModel(dat,PSF(psf_type="PIXEL",kernel_point_source=d["K"]),f.lens,LENS_LIGHT,LENS_LIGHT,
                          kwargs_numerics=dict(supersampling_factor=1))
        # Recreate the stacked comparator using only this training half, not the archive fit.
        wmask=d["train"];K=d["K"]
        white=lambda x:solve_triangular(d["L"],x,lower=True,check_finite=False)
        p=np.linalg.solve(jac,(xy-origin).T).T
        Y,X=np.indices(CUT.shape)
        ex=[map_coordinates(K,[Y-y+12,X-x+12],order=3,mode="constant",cval=0.).clip(min=0.) for x,y in p]
        E=white(np.asarray([f.d["g1_phot"]]+ex)[:,wmask].T)
        z=white(d["obs"][wmask]);sky=white(np.full(wmask.sum(),abs(np.linalg.det(jac))))
        def columns(v):
            l,s,a,b=components(v)
            dim=np.array([engine.image(kwargs_lens=l,kwargs_source=s,lens_light_add=False,point_source_add=False),
                          engine.image(kwargs_lens_light=a,source_add=False,point_source_add=False),
                          engine.image(kwargs_lens_light=b,source_add=False,point_source_add=False)])
            return white(dim[:,wmask].T)
    sq=sky@sky
    # Derive C calibration from the training split's short cores only.
    C=tr["C_flux"]
    rhs=z-C*E[:,3];rhs-=sky*((sky@rhs)/sq)
    inc=[0,1,2,3,4,5,7]
    def light(v):
        D=np.column_stack((columns(v),E))
        B=D[:,inc];B=B-np.outer(sky,(sky@B)/sq)
        scale=np.maximum(np.linalg.norm(B,axis=0),1e-15)
        a=nnls(B/scale,rhs,maxiter=400)[0]/scale
        c=np.zeros(8);c[inc]=a;c[IC]=C
        return rhs-B@a,c,float(sky@(z-D@c)/sq)
    n=17 if free else 16
    def unpack(v):
        return v[:17] if free else np.r_[v[:16],0.]
    shared=np.kron(np.ones((4,4)),np.eye(2))
    skypos=cholesky(SIG_POS**2*np.eye(8)+5.**2*shared,lower=True)
    def pos(v,b,exact):
        if exact:
            points,good,_=astro.predict_points(v,xy,b)
            if not good:return np.full(8,1000)
        else:points=astro.predict_points(v,xy,b,approx=True)
        return solve_triangular(skypos,((points-xy)*1000.).ravel(),lower=True,check_finite=False)
    with threadpool_limits(limits=1,user_api="blas"):
        def optimize(x,exact,maxn=125):
            return least_squares(lambda a:np.r_[light(unpack(a))[0],pos(unpack(a),a[-2:],exact)],x,
                bounds=(np.r_[f.lo[:n],[-.5,-.5]],np.r_[f.hi[:n],[.5,.5]]),max_nfev=maxn,diff_step=1e-4,ftol=9e-7)
        init=f.d["initial"].copy()
        alt=np.array([1.22,-.11,-.12,.025,.020,-.12,-.12,.18,.03,-.02,.55,.01,.04,1.4,.02,.02,.15])
        if not free:init[-1]=alt[-1]=0.
        starts=[np.r_[x[:n],astro.predict_points(x,xy,None)] for x in (init,alt)]
        # Both starts see only the training objective; use cheap linearized positions to initialize.
        rough=[optimize(x,False) for x in starts]
        best0=min(rough,key=lambda r:r.cost)
        best=optimize(best0.x,True,maxn=160)
        if not best.success:best=optimize(best.x,True,maxn=200)
        assert best.success
        v=unpack(best.x);beta=best.x[-2:]
        points,good,closure=astro.predict_points(v,xy,beta)
        assert good and closure<1e-8
        r,c,bkg=light(v);ar=pos(v,beta,True)
        assert np.isclose(2*best.cost,r@r+ar@ar,rtol=1e-8)
        arr=native_extended(v,nt)
        ms=[]
        for q,x,r0 in zip(arr,etest,nt):
            # Predict held-out long detector pixels; no lens stamp, sky offset,
            # photometric scaling, or PSF amplitude is fit to those pixels.
            pred=np.einsum("i,ijk->jk",c,np.concatenate([q,x]))+bkg*r0["area"]
            use=r0["held"];res=r0["obs"][use]-pred[use]
            er=np.hypot(r0["err"][use],.012)
            ms.append(dict(exposure=r0["name"],n=int(use.sum()),raw_sse=float(res@res),
                           norm_sse=float((res/er)@(res/er))))
        delta=(points-te["centroids"])*1000
        tot=sum(x["n"] for x in ms)
        row=dict(train_half="AB"[i],test_half="AB"[1-i],fit_space=kind,free_G1=free,n_image_training=int(len(r)),
             training_C_flux_e_s=C,train_image_chi2=float(r@r),train_position_chi2=float(ar@ar),point_root_closure_arcsec=closure,
             train_centroid_rms_mas=float(np.sqrt(np.mean(np.sum(((points-xy)*1000)**2,axis=1)))),
             holdout_position_rms_mas=float(np.sqrt(np.mean(np.sum(delta**2,axis=1)))),
             holdout_position_residual_EN_mas=delta.tolist(),test_arc_pixels=tot,
             holdout_native_arc_raw_rms_e_s=float(np.sqrt(sum(x["raw_sse"] for x in ms)/tot)),
             holdout_native_arc_normalized_rms=float(np.sqrt(sum(x["norm_sse"] for x in ms)/tot)),
             per_exposure=ms,
             G1_theta_E_arcsec=float(v[-1]),main_theta_E_arcsec=float(v[0]),
             parameters=dict(zip(f.names,v.tolist())),AGN_source_EN_arcsec=beta.tolist(),fluxes=c.tolist(),
             rough_start_chi2=[float(2*q.cost) for q in rough],converged=bool(best.success))
    print("RESULT",spec,row["holdout_native_arc_raw_rms_e_s"],row["holdout_position_rms_mas"],row["G1_theta_E_arcsec"],flush=True)
    return row

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--notebook",type=Path,default=Path("GAIA4_Lens_PSO.ipynb"))
    p.add_argument("--inputs",type=Path,default=Path("data/hst_pso_inputs_v1.npz"))
    p.add_argument("--anchor",type=Path,default=Path("figures/hst_c_flux_anchor.json"))
    p.add_argument("--data",type=Path,default=Path("data/hst"))
    p.add_argument("--exposures",type=Path,default=Path("exposures"))
    p.add_argument("--out",type=Path,default=Path("figures/hst_native_pilot.json"))
    p.add_argument("--workers",type=int,default=5)
    a=p.parse_args()
    with threadpool_limits(limits=1,user_api="blas"):groups_for(a)
    jobs=[(i,g,k) for k in ("drizzle","native") for i in (0,1) for g in (False,True)]
    if a.workers==1:rows=list(map(split_fit,jobs))
    else:
        with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context("fork")) as e:
            rows=list(e.map(split_fit,jobs))
    d=dict(gaia_used=False,fitter_note="Exposure-branch pilot, native detector midpoint with effective pixel PSFs",
           input_sha=f.input_sha,position_floor_mas=SIG_POS,
           halves=[dict(centroids_EN_arcsec=q["centroids"].tolist(),short_frames=q["short"],
                     long_frames=q["long"],C_flux_e_s=q["C_flux"],core_details=q["details"]) for q in groupdata],
           results=rows)
    for i in "AB":
        for g in (False,True):
            a0,b0=[next(q for q in rows if q["train_half"]==i and q["free_G1"]==g and q["fit_space"]==v)
                   for v in ("drizzle","native")]
            assert a0["test_arc_pixels"]==b0["test_arc_pixels"]
            assert [(q["exposure"],q["n"]) for q in a0["per_exposure"]]==[(q["exposure"],q["n"]) for q in b0["per_exposure"]]
    a.out.parent.mkdir(exist_ok=True,parents=True)
    a.out.write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
    plot(d,a.out.with_suffix(".png"))

def plot(d,path):
    import matplotlib.pyplot as plt
    from PIL import Image
    fig,axes=plt.subplots(1,2,figsize=(9.5,3.7),layout="constrained")
    keys=[(s,g) for s in "AB" for g in (False,True)]
    x=np.arange(4)
    for ax,y,title,unit in zip(axes,["holdout_native_arc_raw_rms_e_s","holdout_position_rms_mas"],
                               ["Held-out long-exposure arc pixels","Held-out short-exposure positions"],["RMS (e⁻/s per detector pixel)","Four-image vector RMS (mas)"]):
        for t,dx,c,label in (("drizzle",-.17,"#465d81","Train on coadd"),("native",.17,"#178269","Train on detector pixels")):
            v=[next(r[y] for r in d["results"] if r["train_half"]==s and r["free_G1"]==g and r["fit_space"]==t)
               for s,g in keys]
            ax.bar(x+dx,v,width=.32,color=c,label=label)
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{s} → {'B' if s=='A' else 'A'}\nG1 {'free' if g else 'off'}" for s,g in keys])
        ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
    h,l=axes[0].get_legend_handles_labels()
    fig.legend(h,l,loc="outside lower center",ncol=2,frameon=False)
    fig.suptitle("HE 0435−1223 · reciprocal HST detector-frame test",fontweight="semibold")
    fig.savefig(path,dpi=150);plt.close(fig)
    with Image.open(path) as raw:
        im=raw.convert("RGB").quantize(colors=200,method=Image.Quantize.MEDIANCUT)
    im.save(path,optimize=True)

if __name__=="__main__":
    main()
