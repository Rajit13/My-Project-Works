"""Fit C's core without the held-out wing pixels using HST alone."""
from scipy.ndimage import map_coordinates
q0=qh["C"].copy()
z=stamp_signal("C",False)
core=(pr["C"]<=.22)&valid[cut.slices_original]
subcore=(pr["C"]<=.19)&valid[cut.slices_original]
test=c_eval
assert core.sum()>=7 and subcore.sum()>=5 and test.sum()==25 and not np.any(core&test)
def inner_w(mask):
    yy,xx=np.where(mask)
    dy=yy[:,None]-yy;dx=xx[:,None]-xx
    v=(abs(dx)<=cutoff)&(abs(dy)<=cutoff)
    R0=np.zeros(dy.shape);R0[v]=lagcorr[dy[v]+cutoff,dx[v]+cutoff]
    L=cholesky(R0*np.outer(err[mask],err[mask]),lower=True)
    return lambda r:solve_triangular(L,r,lower=True,check_finite=False)
def amp(p,d):
    return float(max(0,(p@d)/(p@p)))
def drizzle_fit(mask):
    W=inner_w(mask)
    yy=W(z[mask])
    def fun(v):
        t=W(template_at(lens_ref,q0+v)[mask])
        return yy-t*amp(t,yy)
    opt=least_squares(fun,[0.,0.],bounds=([-.45]*2,[.45]*2),ftol=1e-8)
    assert opt.success and not np.any(opt.active_mask)
    return opt.x
p1=drizzle_fit(core);p2=drizzle_fit(subcore)

# Native short ramps: keep only full-integration good detector pixels that
# project into the core. Fit a shared sky centre; profile flux per exposure.
native=[]
Cworld=cut.wcs.pixel_to_world(*q0)
bkg=observed-z
for name,e in inputs:
    if e>=60:continue
    with fits.open(all_paths[name],memmap=False) as h:
        sc=h["SCI",1];w0=WCS(sc.header,h).celestial
        px,py=map(float,w0.world_to_pixel(Cworld))
        yy,xx=np.mgrid[round(py)-4:round(py)+5,round(px)-4:round(px)+5]
        dx,dy=cut.wcs.world_to_pixel(w0.pixel_to_world(xx,yy))
        v=(np.hypot(dx-q0[0],dy-q0[1])*scale<=.22)&(h["DQ",1].data[yy,xx]==0)
        if v.sum()<5 or np.any(h["TIME",1].data[yy[v],xx[v]]<e-.01):continue
        yy,xx,dx,dy=yy[v],xx[v],dx[v],dy[v]
        d0=sc.data[50:-50:9,50:-50:9];dq0=h["DQ",1].data[50:-50:9,50:-50:9]
        sk=float(np.median(d0[(dq0==0)&np.isfinite(d0)]))
        tx,ty=cut.wcs.world_to_pixel(w0.pixel_to_world([px+1,px],[py,py+1]))
        bx,by=cut.wcs.world_to_pixel(w0.pixel_to_world(px,py))
        ratio=abs(np.linalg.det(np.array([tx-bx,ty-by])))
        d=sc.data[yy,xx]-sk-ratio*map_coordinates(bkg,[dy,dx],order=1,mode="nearest")
        st=np.sqrt(h["ERR",1].data[yy,xx]**2+(.02*np.maximum(d,0))**2+.035**2)
        native.append(dict(w=w0,x=xx,y=yy,z=d,s=st,mjd=float(h[0].header["EXPSTART"]),root=h[0].header["ROOTNAME"]))
assert len(native)>=5
native.sort(key=lambda r:r["mjd"])
def native_fit(group):
    def fun(v):
        sky_pos=cut.wcs.pixel_to_world(*(q0+v));r=[]
        for d in group:
            px,py=map(float,d["w"].world_to_pixel(sky_pos))
            t=pixel_response(d["x"],d["y"],px,py)/d["s"]
            yy=d["z"]/d["s"]
            r.extend(yy-t*amp(t,yy))
        return np.array(r)
    opt=least_squares(fun,[0.,0.],bounds=([-.50]*2,[.50]*2),loss="soft_l1",f_scale=2.)
    assert opt.success and not np.any(opt.active_mask)
    return opt.x
p3=native_fit(native);p4=native_fit(native[::2]);p5=native_fit(native[1::2])

W,Wt=inner_w(core),whitener(test)
images=[]
def score(label,v):
    P=template_at(lens_ref,q0+np.array(v))
    f=amp(W(P[core]),W(z[core]))
    r=z-P*f
    images.append(r)
    rms=lambda q:float(np.sqrt(np.mean(q*q)))
    row=dict(name=label,shift_pix=list(v),east_north_mas=(1000*jac@np.array(v)).tolist(),
             flux=f,core_rms=rms(W(r[core])),wing_rms=rms(Wt(r[test])),
             wing_raw_rms_e_per_s=rms(r[test]),original_peak_e_per_s=float(r[24,46]))
    print("CENTROID",json.dumps(row),flush=True)
    return row
rows=[score(label,v) for label,v in [("Initial center",[0.,0.]),("Drizzled core",p1),
   ("Drizzled smaller core",p2),("Native short exposures",p3),("Native short A",p4),("Native short B",p5)]]
assert rows[1]["core_rms"]<=rows[0]["core_rms"]+1e-5
result=dict(gaia_used=False,wing_pixels=int(test.sum()),drizzle_core_pixels=int(core.sum()),smaller_core_pixels=int(subcore.sum()),
    native_files=[d["root"] for d in native],native_core_pixels=[len(d["x"]) for d in native],results=rows)
(out/"hst_c_core_centroid.json").write_text(json.dumps(result,indent=2)+"\n")
fig,ax=plt.subplots(1,4,figsize=(13.2,3.45),layout="constrained")
ax[0].imshow(z,origin="lower",cmap="gray",norm=AsinhNorm(linear_width=.2,vmin=-.2,vmax=10))
ax[0].contour(core,levels=[.5],colors=["#ffca59"]);ax[0].contour(test,levels=[.5],colors=["#58def4"])
ax[0].set_title("Gold: fit · blue: holdout")
cap=max(float(np.max(np.abs(images[i][test]))) for i in (0,1,3))
for axis,i in zip(ax[1:],(0,1,3)):
    qr=rows[i]
    im=axis.imshow(np.ma.masked_where(~test,images[i]),origin="lower",cmap="RdBu_r",vmin=-cap,vmax=cap)
    axis.set_title(f"{qr['name']}\nWing RMS {qr['wing_rms']:.2f}")
fig.colorbar(im,ax=list(ax[1:]),label="Wing residual (e⁻/s)",shrink=.72)
for p in ax:p.set(xlim=(38,50),ylim=(19,33),xlabel="Cutout x (pixels)")
ax[0].set_ylabel("Cutout y (pixels)")
fig.savefig(out/"hst_c_core_centroid.png",dpi=165)
plt.show()
