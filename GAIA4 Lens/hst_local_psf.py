"""Train a bounded local HST PSF modification on A, B and D; score C's wings."""
from scipy.ndimage import map_coordinates, shift as imshift

train_names="ABD"
labels="ABCD"
qh={s:quad[i].copy() for i,s in enumerate(labels)}
pr={s:np.hypot(X-q[0],Y-q[1])*scale for s,q in qh.items()}
c_eval=held[0].copy()
# Fit host, lens light, and G1 only from arc/galaxy pixels outside all
# training stamps. Exclude the wider C neighborhood and the guarded test;
# evaluate the local PSF with this one extended-light background held fixed.
base_mask=m.copy()
for s in labels:
    base_mask &= pr[s]>= (.98 if s=="C" else .62)
base_mask &= ~guard_filter(c_eval,size=2*cutoff+1)
assert base_mask.sum()>800 and not np.any(base_mask & c_eval)
assert not np.any(cov_all[np.ix_(base_mask[m],c_eval[m])])
tw=whitener(base_mask);cw=whitener(c_eval)
# Set all PSF-dependent inputs back to the *unmodified* STScI reference.
pmodel=PSF(psf_type="PIXEL",kernel_point_source=lens_ref)
for use_g1,lm in ((False,lens_single),(True,lens_multi)):
    cols[False,use_g1]=ImageModel(data_cls,pmodel,lm,light1,light1,
              kwargs_numerics=dict(supersampling_factor=2))
lin_extra=np.array([phot]+[point_wing(lens_ref,*qh[s]) for s in labels]+[np.ones_like(a),-np.ones_like(a)])
n0,_,v0=fit_candidate(base_mask,c_eval,tw,cw,False,False,{})
n1,_,v1=fit_candidate(base_mask,c_eval,tw,cw,False,True,{"Baseline":v0})
assert n1["train_sse"]<=n0["train_sse"]+.05
kl,ks,kg=unpack(v1[:13])
kl.append(dict(theta_E=v1[-1],center_x=g1_e,center_y=g1_n))
rr,e1,e2=v1[13:16]
kg2=[dict(amp=1.,R_sersic=rr,n_sersic=1.,e1=e1,e2=e2,center_x=0.,center_y=0.)]
e=cols[False,True]
fixed=np.array([e.image(kwargs_lens=kl,kwargs_source=ks,lens_light_add=False,point_source_add=False),
    e.image(kwargs_lens_light=kg,source_add=False,point_source_add=False),
    e.image(kwargs_lens_light=kg2,source_add=False,point_source_add=False),phot,
    np.ones_like(a),-np.ones_like(a)])
wa=np.concatenate([fixed,lin_extra[1:5]])
M=tw(wa[:,base_mask].T)
norm_M=np.maximum(np.linalg.norm(M,axis=0),1e-15)
alpha=nnls(M/norm_M,tw(observed[base_mask]),maxiter=300)[0]/norm_M
extended=np.einsum("i,ijk->jk",alpha[:6],fixed)
# For calibration of a given A/B/D stamp, subtract estimated wings of the
# other calibrators only. C contributes no pixels or flux to the PSF fit.
def stamp_signal(s,calibrating=False):
    other=[i for i,t in enumerate(labels) if t!=s and (not calibrating or t in train_names)]
    wings=np.einsum("i,ijk->jk",alpha[6:][other],lin_extra[1:5][other])
    return observed-extended-wings

ky,kx=np.indices(lens_ref.shape,dtype=float)-(len(lens_ref)-1)/2
kg_r=np.hypot(kx,ky)
ke=(kg_r<=11)
modes=np.array([np.exp(-kg_r**2/(2*.88**2)),np.exp(-(kg_r-2.45)**2/(2*.85**2)),
    (kx*kx-ky*ky)*np.exp(-kg_r**2/6.0)/3.,
    (2*kx*ky)*np.exp(-kg_r**2/6.0)/3.,
    (kx**3-3*kx*ky**2)*np.exp(-kg_r**2/7.0)/6.,
    (3*kx**2*ky-ky**3)*np.exp(-kg_r**2/7.0)/6.])
reference_centroid=np.array([np.sum(lens_ref*ky),np.sum(lens_ref*kx)])
def kernel_from(theta):
    weight=lens_ref*np.exp(np.einsum("i,ijk->jk",theta,modes))
    weight=np.where(ke,weight,0.)
    weight/=weight.sum()
    cen=np.array([np.sum(weight*ky),np.sum(weight*kx)])
    if np.linalg.norm(cen-reference_centroid)>1e-10:
        weight=imshift(weight,reference_centroid-cen,order=3,mode="constant",cval=0.).clip(min=0.)
        weight=np.where(ke,weight,0.)
        weight/=weight.sum()
    return weight

def template_at(k,xy):
    x,y=xy
    return map_coordinates(k,[Y-y+(len(k)-1)/2,X-x+(len(k)-1)/2],
                           order=3,mode="constant",cval=0.).clip(min=0.)

def train_local(calibs):
    data={s:stamp_signal(s,True) for s in calibs}
    vm={s:(pr[s]<=.59)&valid[cut.slices_original] for s in calibs}
    initial=np.zeros(6+4*len(calibs))
    lo=[-.45]*6;hi=[.45]*6
    scales={}
    for i,s in enumerate(calibs):
        v=vm[s]
        assert v.sum()>45
        ys=data[s][v]
        a0=float(np.sum(np.maximum(data[s][pr[s]<=.23],0.)) /
                 np.sum(template_at(lens_ref,qh[s])[pr[s]<=.23]))
        assert a0>0
        scales[s]=a0
        lo.extend([-.42,-.42,-.45,-.12]);hi.extend([.42,.42,.45,.12])
    def loss(vec):
        k=kernel_from(vec[:6]);outlier=[]
        for i,s in enumerate(calibs):
            dx,dy,log_amp,bg=vec[6+4*i:10+4*i]
            v=vm[s];z=data[s][v]
            p=template_at(k,qh[s]+[dx,dy])[v]*scales[s]*np.exp(log_amp)+bg
            # Added floor reflects imperfect extended-light subtraction.
            # These are calibration weights, not exact per-pixel errors.
            st=np.sqrt(sky_rms**2+np.maximum(observed[v],0)/exposure+.045**2+(.02*np.maximum(z,0.))**2)
            outlier.extend((z-p)/st)
            outlier.extend([dx/.2,dy/.2,bg/.05])
        outlier.extend(vec[:6]/.20)
        return np.asarray(outlier)
    fit=least_squares(loss,initial,bounds=(lo,hi),loss="soft_l1",f_scale=2.0,
                       max_nfev=130,ftol=2e-7,diff_step=1e-4)
    k=kernel_from(fit.x[:6])
    summary=dict(calibrators="".join(calibs),nfev=int(fit.nfev),status=int(fit.status),
        kernel_half_L1=float(.5*np.sum(np.abs(k-lens_ref))),
        correction_modes=fit.x[:6].tolist(),bound_count=int(np.count_nonzero(fit.active_mask)),
        calibrator_offsets={s:fit.x[6+4*i:8+4*i].tolist() for i,s in enumerate(calibs)})
    return k,summary

def score_local(label,k,xy_shift=(0,0)):
    # No fitting of shape/centroid to this target. A disjoint inner HST
    # aperture provides the scalar flux normalizer for shape-only testing.
    # This is not an independent prediction of the target's total flux.
    z=stamp_signal(label,False)
    ap=(pr[label]<=.22)&valid[cut.slices_original]
    test=c_eval if label=="C" else (m&(pr[label]>=.30)&(pr[label]<=.60))
    assert not np.any(ap&test) and ap.sum()>=5 and test.sum()>=20
    prof=template_at(k,qh[label]+np.array(xy_shift))
    flux=float(np.sum(z[ap])/np.sum(prof[ap]))
    assert flux>0
    r=z-prof*flux
    matched=whitener(test)(r[test])
    p=np.unravel_index(np.argmax(np.where(test,np.abs(r),-np.inf)),r.shape)
    return dict(test_n=int(test.sum()),normalizer_n=int(ap.sum()),rms=float(np.sqrt(np.mean(matched**2))),
                raw_rms=float(np.sqrt(np.mean(r[test]**2))),normalizer_flux=flux,
                worst_xy=[int(p[1]),int(p[0])],worst_signed_e_per_s=float(r[p]),
                previous_peak_e_per_s=float(r[24,46])),r,test

loo=[]
for drop in train_names:
    k,shape=train_local([s for s in train_names if s!=drop])
    v_old,_,_=score_local(drop,lens_ref)
    v_new,_,_=score_local(drop,k)
    loo.append(dict(test_image=drop,fit=shape,reference=v_old,corrected=v_new))
    print("CALIBRATOR HOLDOUT",json.dumps(loo[-1]),flush=True)

local_k,shape=train_local(list(train_names))
ref_c,im0,mask_c=score_local("C",lens_ref)
new_c,im1,_=score_local("C",local_k)
# Sensitivity to plausible pre-estimated C centroid offsets, not a refit:
# every predetermined offset is shown and none is selected for final score.
sensitivity=[]
for dx,dy in [(0.,0.),(-.10,0.),(.10,0.),(0.,-.10),(0.,.10)]:
    d0,_,_=score_local("C",lens_ref,(dx,dy))
    d1,_,_=score_local("C",local_k,(dx,dy))
    sensitivity.append(dict(dx=dx,dy=dy,reference_rms=d0["rms"],corrected_rms=d1["rms"]))

report=dict(gaia_used=False,
    training_image_labels=list(train_names),c_flux_aperture_only=True,calibration=shape,
    outer_g1_pilot=dict(training_pixels=int(base_mask.sum()),status=n1["best_fit_status"]),
    calibrator_holdouts=loo,reference_C=ref_c,corrected_C=new_c,centroid_sensitivity=sensitivity)
(out/"hst_local_psf_holdout.json").write_text(json.dumps(report,indent=2)+"\n")
print("C PSF HOLDOUT",json.dumps(report),flush=True)

fig,axs=plt.subplots(1,4,figsize=(13,3.4),layout="constrained")
dk=local_k-lens_ref
p0=axs[0].imshow(dk,origin="lower",cmap="RdBu_r",vmin=-np.max(np.abs(dk)),vmax=np.max(np.abs(dk)))
axs[0].set(title="A/B/D kernel correction",xlabel="Kernel x (pixels)",ylabel="Kernel y (pixels)",xlim=(6,18),ylim=(6,18))
fig.colorbar(p0,ax=axs[0],label="Change in flux fraction",shrink=.7)
cap=max(float(np.max(np.abs(im0[mask_c]))),float(np.max(np.abs(im1[mask_c]))))
for ax,r,t in zip(axs[1:3],(im0,im1),("Reference PSF","A/B/D-corrected PSF")):
    p=ax.imshow(np.ma.masked_where(~mask_c,r),origin="lower",cmap="RdBu_r",vmin=-cap,vmax=cap)
    ax.set(title=t,xlim=(35,50),ylim=(18,34),xlabel="Cutout x (pixels)")
axs[1].set_ylabel("Cutout y (pixels)")
fig.colorbar(p,ax=list(axs[1:3]),label="C residual (e⁻/s)",shrink=.7)
x=np.arange(4)
axs[3].bar(x-.18,[j["reference"]["rms"] for j in loo]+[ref_c["rms"]],width=.36,label="Reference")
axs[3].bar(x+.18,[j["corrected"]["rms"] for j in loo]+[new_c["rms"]],width=.36,label="Corrected")
axs[3].set(title="Held-out wings",xticks=x,xticklabels=list(train_names)+["C"],ylabel="Whitened RMS")
axs[3].legend(fontsize=7)
fig.savefig(out/"hst_local_psf_holdout.png",dpi=165)
plt.show()
