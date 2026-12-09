"""Cross-dither replication of the HST residual near image C."""
from collections import defaultdict
from astropy.wcs.utils import proj_plane_pixel_area
from scipy.linalg import cholesky,solve_triangular

# Do not use the target residuals to pick a split. Keep each three-exposure
# telescope pointing together, then alternate chronological pointing groups.
by_point=defaultdict(list)
for name,e in inputs:
    h=fits.getheader(all_paths[name],0)
    key=(round(h["POSTARG1"],4),round(h["POSTARG2"],4))
    by_point[key].append((name,e,float(h["EXPSTART"]),h["ROOTNAME"]))
pointings=sorted(by_point.values(),key=lambda p:min(x[2] for x in p))
assert len(pointings)==8 and all(len(p)==3 and sum(x[1]<60 for x in p)==1 for p in pointings)
sets=[[x for p in pointings[i::2] for x in p] for i in (0,1)]
assert len(set(x[0] for x in sets[0])&set(x[0] for x in sets[1]))==0
assert len(sets[0])==len(sets[1])==12
nominal_times=[sum(x[1] for x in group) for group in sets]
assert np.isclose(*nominal_times)

# Use a deterministic subset of the previously selected blank sky positions
# for stack noise diagnostics. All inputs in a split are independent of the other split.
sky_centres=sky[::4,:2].astype(int)
targets=[]
for x,y in sky_centres:
    w0=wcs.deepcopy()
    w0.wcs.crpix-=[x-8,y-8]
    targets.append(w0)
def regrid_region(w_in,w_out,shape,sci,dq,dr,exptime,bg):
    height,width=shape
    # Overscan the inverse-mapped footprint to capture drizzle drops.
    xx,yy=np.meshgrid([0,(width-1)/2,width-1],[0,(height-1)/2,height-1])
    u0,v0=w_in.world_to_pixel(w_out.pixel_to_world(xx,yy))
    if not np.isfinite(u0).all() or not np.isfinite(v0).all(): return
    x0=max(0,int(np.floor(u0.min()))-4);x1=min(sci.shape[1],int(np.ceil(u0.max()))+5)
    y0=max(0,int(np.floor(v0.min()))-4);y1=min(sci.shape[0],int(np.ceil(v0.max()))+5)
    if x1-x0<2 or y1-y0<2:return
    yy,xx=np.mgrid[y0:y1,x0:x1]
    u1,v1=w_out.world_to_pixel(w_in.pixel_to_world(xx,yy))
    pm=np.ascontiguousarray(np.stack((u1,v1),axis=-1),dtype=float)
    a0=sci[y0:y1,x0:x1].astype(float)-bg
    good=(dq[y0:y1,x0:x1]==0)&np.isfinite(a0)
    wgt=good.astype(np.float32)
    a0=np.where(good,a0,0).astype(np.float32)
    pixratio=np.sqrt(abs(proj_plane_pixel_area(w_out)/proj_plane_pixel_area(w_in)))
    dr.add_image(np.ascontiguousarray(a0),exptime,pm,iscale=pixratio**2,pixel_scale_ratio=pixratio,
                 weight_map=np.ascontiguousarray(wgt),wht_scale=exptime,pixfrac=1.,in_units="cps")

def stack_half(group):
    scene=Drizzle(kernel="square",out_shape=a.shape,fillval=0.,disable_ctx=True)
    tile_stacks=[Drizzle(kernel="square",out_shape=(16,16),fillval=0.,disable_ctx=True) for _ in targets]
    half_lib=new_drizzle()
    records=[]
    quasar_c = cut.wcs.pixel_to_world(*quad[2])
    for name,et,mjd,rootname in sorted(group,key=lambda p:p[2]):
        with fits.open(all_paths[name],memmap=False) as h:
            f=h["SCI",1]
            w0=WCS(f.header,h).celestial
            sci=f.data
            dq=h["DQ",1].data
            qbg=(dq[50:-50:7,50:-50:7]==0)&np.isfinite(sci[50:-50:7,50:-50:7])
            bg=float(np.median(sci[50:-50:7,50:-50:7][qbg]))
            regrid_region(w0,cut.wcs,a.shape,sci,dq,scene,et,bg)
            for d,tg in zip(tile_stacks,targets):
                regrid_region(w0,tg,(16,16),sci,dq,d,et,bg)
            px,py=map(float,w0.world_to_pixel(g_sky))
            gx,gy=grid_at(px,py)
            model=pixel_response(gx,gy,px,py)
            pm=detector_stamp(w0,gx,gy,px,py)
            insert(half_lib,model/model.sum(),pm,np.ones_like(model),et,method="exptime")
            cx_,cy_=map(float,w0.world_to_pixel(quasar_c))
            ix_,iy_=round(cx_),round(cy_)
            tim=h["TIME",1].data[iy_-1:iy_+2,ix_-1:ix_+2]
            dc=dq[iy_-1:iy_+2,ix_-1:ix_+2]
            records.append(dict(root=rootname,exptime=et,mjd=mjd,c_detector=[cx_,cy_],
                    c_effective_fraction_min=float(np.min(tim)/et),
                    c_saturated_dq_pixels=int(np.count_nonzero(dc&256)),background=bg))
    scene_data=np.array(scene.out_img,dtype=float)
    scene_wht=np.array(scene.out_wht,dtype=float)
    tiles=[]
    for dd in tile_stacks:
        z=np.asarray(dd.out_img,dtype=float); zw=np.asarray(dd.out_wht,dtype=float)
        ok=np.isfinite(z)&(zw>=.74*sum(r["exptime"] for r in records))
        if np.mean(ok)<.80:continue
        z=z-np.median(z[ok])
        sz=float(mad(z[ok]))
        if sz>0 and z[ok].max()<6*sz and mad(gaussian_filter(np.where(ok,z,0.),2))/sz<.48:
            tiles.append(np.where(ok,z,np.nan))
    assert len(tiles)>=8, f"insufficient split sky tiles: {len(tiles)}"
    return scene_data,scene_wht,as_kernel(half_lib.out_img),tiles,records

parts=[stack_half(group) for group in sets]
full_obs=observed.copy()
full_preerr=err.copy()
full_cov=cov_all.copy()
full_m=m.copy()
full_dcls=data_cls
full_extra=lin_extra.copy()
full_cols=cols.copy()
use=full_m & np.logical_and.reduce([p[1]>.78*t for p,t in zip(parts,nominal_times)])
test_split=held[0]&use
other=use&~guard_filter(test_split,size=2*cutoff+1)
assert test_split.sum()>=20 and other.sum()>1000
# Estimate cross-registration shift outside C, rather than match the target
# residual itself. Retain the common WCS grid for both fits and report shift.
from scipy.ndimage import map_coordinates
A,B=parts[0][0],parts[1][0]
good_align=use &(np.hypot(X-quad[2,0],Y-quad[2,1])*scale>1.)
def align_resid(p):
    x0,y0,am,bg=p
    w0=map_coordinates(B,[Y+y0,X+x0],order=3,mode="nearest")
    return (A-am*w0-bg)[good_align]
alignment=least_squares(align_resid,[0.,0.,1.,0.],
    bounds=([-.6,-.6,.85,-.1],[.6,.6,1.15,.1]),loss="soft_l1",f_scale=.04)
shift_pix=alignment.x[:2].tolist()

def corr_for_tiles(tiles):
    arr=[]
    for z in tiles:
        u=np.nan_to_num(z-np.nanmean(z))
        c=correlate2d(u,u,mode="full")
        j=np.array(u.shape)-1
        b=c[j[0]-cutoff:j[0]+cutoff+1,j[1]-cutoff:j[1]+cutoff+1]
        arr.append(b/b[cutoff,cutoff])
    return np.mean(arr,axis=0)*np.outer(taper,taper)
def assemble_spatial_corr(sel,lag):
    y,x=np.where(sel)
    dy=y[:,None]-y;dx=x[:,None]-x
    support=(np.abs(dx)<=cutoff)&(np.abs(dy)<=cutoff)
    R=np.zeros(support.shape)
    R[support]=lag[dy[support]+cutoff,dx[support]+cutoff]
    return R

responses=[]
residuals=[]
test_vectors=[]
for label,(z,wgt,k,tiles,rec),total in zip(("A","B"),parts,nominal_times):
    sig=float(np.median([mad(t[np.isfinite(t)]) for t in tiles]))
    observed=z.copy()
    m=use
    w=np.maximum(wgt,total*.05)
    err=np.sqrt(sig**2*total/w+np.maximum(z,0)/w)
    RR=assemble_spatial_corr(m,corr_for_tiles(tiles))
    cov_all=RR*np.outer(err[m],err[m])
    assert np.count_nonzero(cov_all[np.ix_(other[m],test_split[m])])==0
    data_cls=ImageData(image_data=z,noise_map=err,
      ra_at_xy_0=origin[0],dec_at_xy_0=origin[1],transform_pix2angle=jac)
    psf=PSF(psf_type="PIXEL",kernel_point_source=k)
    cols[False,False]=ImageModel(data_cls,psf,lens_single,light1,light1,kwargs_numerics=dict(supersampling_factor=2))
    cols[False,True]=ImageModel(data_cls,psf,lens_multi,light1,light1,kwargs_numerics=dict(supersampling_factor=2))
    lin_extra=np.array([phot]+[point_wing(k,*xy) for xy in quad]+[np.ones_like(a),-np.ones_like(a)])
    tw,hw=whitener(other),whitener(test_split)
    b,_,vb=fit_candidate(other,test_split,tw,hw,False,False,{})
    rr,pred,vv=fit_candidate(other,test_split,tw,hw,False,True,{"Baseline":vb})
    assert rr["train_sse"]<=b["train_sse"]+.05
    dif=z-pred
    residuals.append(dif)
    test_vectors.append(dif[test_split])
    py,px=np.unravel_index(np.argmax(np.where(test_split,np.abs(dif),-np.inf)),a.shape)
    responses.append(dict(half=label,exposure_seconds=total,blank_tiles=len(tiles),sky_rms=sig,
         test_rms=rr["test_rms"],train_n=int(other.sum()),raw_c_rms=float(np.sqrt(np.mean(dif[test_split]**2))),
         c_peak=[int(px),int(py)],c_peak_sign=int(np.sign(dif[py,px])),
         c_detector_x_range=[float(min(r["c_detector"][0] for r in rec)),float(max(r["c_detector"][0] for r in rec))],
         c_detector_y_range=[float(min(r["c_detector"][1] for r in rec)),float(max(r["c_detector"][1] for r in rec))],
         c_dq256_pixels=sum(r["c_saturated_dq_pixels"] for r in rec),
         c_min_ramp_fraction=min(r["c_effective_fraction_min"] for r in rec),
         roots=[r["root"] for r in rec],status=rr["best_fit_status"]))
    print(json.dumps(responses[-1]),flush=True)
r1,r2=test_vectors
from scipy.stats import spearmanr
# Sensitivity: remove the largest absolute residual in the two-half mean,
# not an arbitrary pixel chosen to maximize or minimize correlation.
peak_index=int(np.argmax(np.abs((r1+r2)/2)))
omit=np.arange(len(r1))!=peak_index
iy,ix=np.where(test_split)
common=dict(gaia_used=False,test_pixels=int(test_split.sum()),splits=responses,
            alignment_B_to_A_shift_pix=shift_pix,alignment_flux_scale=float(alignment.x[2]),
            pearson_r=float(np.corrcoef(r1,r2)[0,1]),signed_agreement_count=int(np.count_nonzero(r1*r2>0)),
            residual_difference_rms=float(np.sqrt(np.mean((r1-r2)**2))),
            residual_average_rms=float(np.sqrt(np.mean(((r1+r2)/2)**2))),
            peak_xy=[int(ix[peak_index]),int(iy[peak_index])],
            peak_pair_e_per_s=[float(r1[peak_index]),float(r2[peak_index])],
            pearson_without_largest_mean_pixel=float(np.corrcoef(r1[omit],r2[omit])[0,1]),
            spearman_r=float(spearmanr(r1,r2).statistic),
            matched_pixels=[dict(x=int(x),y=int(y),a=float(u),b=float(v)) for x,y,u,v in zip(ix,iy,r1,r2)])
(out/"hst_c_dither_replication.json").write_text(json.dumps(common,indent=2)+"\n")
print("DITHER COMPARISON",json.dumps(common),flush=True)
observed,err,cov_all,m,data_cls,lin_extra,cols=full_obs,full_preerr,full_cov,full_m,full_dcls,full_extra,full_cols

fig,axes=plt.subplots(1,4,figsize=(13,3.35),layout="constrained")
lo_,hi_=(-.55,.55)
for ax,p,label in zip(axes[:3],[residuals[0],residuals[1],residuals[0]-residuals[1]],
                      ["Dither A residual","Dither B residual","A minus B residual"]):
    im=ax.imshow(np.ma.masked_where(~test_split,p),origin="lower",cmap="RdBu_r",vmin=lo_,vmax=hi_)
    ax.contour(test_split,levels=[.5],colors=["#555555"],linewidths=.55)
    ax.set(title=label,xlabel="Cutout x (pixels)",xlim=(32,52),ylim=(16,37))
axes[0].set_ylabel("Cutout y (pixels)")
fig.colorbar(im,ax=list(axes[:3]),label="Residual (e⁻/s)",shrink=.7)
ax=axes[3]
ax.scatter(r1,r2,s=17,color="#33729c")
p=np.max(np.abs(np.r_[r1,r2]))*1.08
ax.plot([-p,p],[-p,p],":",color="#999999")
ax.set(xlim=(-p,p),ylim=(-p,p),xlabel="A residual (e⁻/s)",ylabel="B residual (e⁻/s)",
       title=f"Matched C pixels · r={common['pearson_r']:.2f}",aspect="equal")
fig.savefig(out/"hst_c_dither_replication.png",dpi=165)
plt.show()
