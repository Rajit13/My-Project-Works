"""Check four Gaia DR4 source diagnostics and enrich the differential pair astrometry."""
import argparse,csv,json,hashlib
from pathlib import Path
import numpy as np
import gaia_bc_injection as earlier

J2017_5=7.5*365.25
GRID=np.unique(np.r_[np.arange(0.,3.0001,.025).round(3),.74])
MODES=[("original_K3",False,False,False),("PM_parallax_K3",True,False,False),
       ("PM_parallax_K3_given_K5",True,True,False),("PM_parallax_K3_plus_K5",True,False,True)]

def file_for(data,sid):
    p=data/f"DR4_epoch_astrometry_{sid}.csv"
    return p if p.exists() else data/f"{sid}.csv"

def inputs(p):
    x,sources=earlier.inputs(p)
    for k,sid in earlier.IDS.items():
        with file_for(p,sid).open() as f:d={int(q["transit_id"]):q for q in csv.DictReader(f)}
        for q in x[k]:
            r=d[q["tid"]]
            q["pf"]=float(r["parallax_factor_al"])
            q["bary_days"]=(q["time"]+float(r["obs_time_bary_corr"])*1e-9)/86400.
    return x,sources

def astrometric_columns(records,pair):
    first,second=pair
    ref=1000*np.subtract(earlier.HST[second],earlier.HST[first])
    out=[]
    for a in records[first]:
        bb=[b for b in records[second] if b["fov"]==a["fov"] and abs(b["tick"]-a["tick"])*.0002048<=1.]
        if not bb:continue
        assert len(bb)==1
        b=bb[0]
        xa,ua=earlier.frame(a);xb,ub=earlier.frame(b)
        u=(ua+ub)/np.linalg.norm(ua+ub,axis=1)[:,None]
        diff=np.sum((xb-xa-ref)*u,axis=1)
        good=a["good"]&b["good"]&np.isfinite(diff)
        if not np.any(good):continue
        ww=1/(a["std"][good]**2+b["std"][good]**2)
        t=(.5*(a["bary_days"][good]+b["bary_days"][good])-J2017_5)/365.25
        ta=np.sum(ww[:,None]*t[:,None]*u[good],axis=0)/ww.sum()
        out.append([ta[0],ta[1],.5*(a["pf"]+b["pf"])])
    out=np.asarray(out)
    assert np.isfinite(out).all()
    return out

def dataset(records):
    m={k:earlier.measure(records,k) for k in earlier.PAIRS}
    t=np.unique(np.concatenate([p[:,0] for p in m.values()]))
    g=np.cumsum(np.r_[0,np.diff(t)>1.])
    assert int(g.max()+1)==39
    groups={}
    for k,v in m.items():
        tcb,ang,e,n,y,nccd=v.T
        phi=np.radians(ang)
        X0=np.column_stack([np.ones(len(y)),e,n])
        dyn=astrometric_columns(records,k)
        h3=np.column_stack([np.cos(3*phi),np.sin(3*phi)])
        h5=np.column_stack([np.cos(5*phi),np.sin(5*phi)])
        proj=np.column_stack([earlier.measure(records,k,c)[:,4]-y for c in ((1.,0.),(0.,1.))])
        groups[k]=dict(X0=X0,dyn=dyn,K3=h3,K5=h5,y=y,projection=proj,group=g[np.searchsorted(t,tcb)])
    assert len(groups["BC"]["y"])==78
    return groups,int(g.max()+1)

def fit_mode(d,n,kind,calibr,rec,phase,omit=None):
    name,pm,cond,omni=kind
    qq=[]
    for pair,q in d.items():
        if omit is not None:
            keep=q["group"]!=omit
            q={key:v[keep] for key,v in q.items()}
        X=q["X0"]
        if pm:X=np.column_stack([X,q["dyn"]])
        if cond:X=np.column_stack([X,q["K5"]])
        h=np.column_stack([q["K3"],q["K5"]]) if omni else q["K3"]
        y=q["y"];nn=len(y);D=np.column_stack([X,h]);assert np.linalg.matrix_rank(D)==D.shape[1]
        q0=np.linalg.qr(X,mode="reduced")[0]
        Q=np.linalg.qr(h-q0@(q0.T@h),mode="reduced")[0]
        r=y-q0@(q0.T@y)
        S=np.zeros((n,h.shape[1]))
        np.add.at(S,q["group"],r[:,None]*Q)
        full=np.linalg.lstsq(D,y,rcond=None)[0]
        obs=float(np.sum((Q.T@r)**2)/nn)
        assert np.isclose(obs,np.mean(r*r-(y-D@full)**2),atol=1e-11)
        M=Q.T@q["projection"]
        amp5=None
        if cond:amp5=float(np.linalg.norm(full[-4:-2]))
        if omni:amp5=float(np.linalg.norm(full[-2:]))
        qq.append(dict(pair=pair,matched_visits=nn,observed_MSE_gain_mas2=obs,K3_mas=float(np.linalg.norm(full[X.shape[1]:X.shape[1]+2])),
                       K5_mas=amp5,design_condition=float(np.linalg.cond(D/np.linalg.norm(D,axis=0))),
                       sums=S,transfer=M))
    def trials(C):
        return np.stack([C@q["sums"]/np.sqrt(q["matched_visits"]) for q in qq],axis=1)
    null=np.max(np.sum(trials(calibr)**2,axis=2),axis=1)
    cutoff=float(np.sort(null)[int(np.ceil(.95*len(null)))-1])
    B=qq[earlier.TARGET]
    for item in qq:
        item["six_pair_p"]=float((1+np.count_nonzero(null>=item["observed_MSE_gain_mas2"]))/(len(null)+1))
    if rec is None:
        return dict(B_C=B, strongest_pair=max(qq,key=lambda q:q["observed_MSE_gain_mas2"])["pair"])
    draw=trials(rec)
    fwer=float(np.mean(np.max(np.sum(draw**2,axis=2),axis=1)>cutoff))
    bb=draw[:,earlier.TARGET,:]
    sig=phase@B["transfer"].T/np.sqrt(B["matched_visits"])
    s0=np.einsum("ij,ij->i",bb,bb);s1=2*np.einsum("ij,ij->i",bb,sig);s2=np.einsum("ij,ij->i",sig,sig)
    pow=np.array([np.mean(s0+a*s1+a*a*s2>cutoff) for a in GRID])
    return dict(model=name,relative_pm_parallax=pm,K5_in_null=cond,omnibus_K3_K5=omni,global_threshold_mas2=cutoff,
            independent_null_FWER=fwer,strongest_pair=max(qq,key=lambda q:q["observed_MSE_gain_mas2"])["pair"],
            BC_K3_recovery_at_074=float(pow[GRID==.74].item()),
            BC_K3_recovery_50_mas=earlier.crossing(GRID,pow,.5),
            BC_K3_recovery_90_mas=earlier.crossing(GRID,pow,.9),
            pairs=[{k:v for k,v in q.items() if k not in ("sums","transfer")} for q in qq])

def official(paths):
    E,A,U=paths
    def table(p):
        with p.open() as f:r={q["source_id"]:q for q in csv.DictReader(f)}
        assert set(r)==set(earlier.IDS.values())
        return r
    e=table(E);a=table(A)
    flds=[k for k in e[next(iter(e))] if k!="source_id"]
    for sid in e:
        for k in flds:
            assert np.isclose(float(e[sid][k] or "nan"),float(a[sid][k] or "nan"),equal_nan=True)
    if U is not None:
        ue=table(U)
        for sid in e:e[sid].update(ue[sid])
    return {k:{"source_id":sid,**{f:float(v) if v else None for f,v in e[sid].items() if f!="source_id"}} for k,sid in earlier.IDS.items()}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data/gaia_dr4_epochs"))
    p.add_argument("--esa",type=Path,default=Path("data/gaia_dr4_k35_esa.csv"))
    p.add_argument("--ari",type=Path,default=Path("data/gaia_dr4_k35_ari.csv"))
    p.add_argument("--snr",type=Path,default=Path("data/gaia_dr4_k35_snr.csv"))
    p.add_argument("--out",type=Path,default=Path("figures/gaia_k35_crosscheck.json"))
    a=p.parse_args()
    r,meta=inputs(a.data)
    d,n=dataset(r)
    signs=np.random.default_rng(20261209).choice([-1,1],size=(49999,n)).astype(np.int8)
    other=np.random.default_rng(27061209).choice([-1,1],size=(40000,n)).astype(np.int8)
    phi=np.random.default_rng(6101209).random(len(other))*2*np.pi
    phase=np.column_stack((np.cos(phi),np.sin(phi)))
    ans=[fit_mode(d,n,x,signs,other,phase) for x in MODES]
    assert np.isclose(ans[0]["pairs"][earlier.TARGET]["six_pair_p"],.05778),ans[0]["pairs"]
    assert np.isclose(ans[0]["BC_K3_recovery_90_mas"],1.2197826086956522)
    cat=official((a.esa,a.ari,a.snr))
    om=[]
    for mode in MODES[1:]:
        rows=[fit_mode(d,n,mode,signs,None,None,omit=i) for i in range(n)]
        vals=[q["B_C"]["six_pair_p"] for q in rows]
        om.append(dict(model=mode[0],p_range=[min(vals),max(vals)],
                       n_below_05=sum(v<.05 for v in vals),
                       BC_strongest_n=sum(q["strongest_pair"]=="BC" for q in rows),
                       omit_records=[dict(period_omitted=i+1,BC_six_pair_p=vals[i],
                                         BC_K3_mas=q["B_C"]["K3_mas"],strongest=q["strongest_pair"]) for i,q in enumerate(rows)]))
    B=d["BC"]
    q0=np.linalg.qr(np.column_stack([B["X0"],B["dyn"]]),mode="reduced")[0]
    b3=np.linalg.qr(B["K3"]-q0@(q0.T@B["K3"]),mode="reduced")[0]
    b5=np.linalg.qr(B["K5"]-q0@(q0.T@B["K5"]),mode="reduced")[0]
    overlap=np.linalg.svd(b3.T@b5,compute_uv=False).tolist()
    print("K3/K5 canonical overlap",overlap,flush=True)
    print("Deletion summaries",[(q["model"],q["p_range"],q["n_below_05"],q["BC_strongest_n"]) for q in om],flush=True)
    out=dict(input_products=meta,official_gaia_DR4_spurious_signal=cat,official_sources_ESA_and_ARI_agree=True,
             official_table_queries="SELECT matched IDs from gaiadr4.spurious_signal (ESA and Heidelberg ARI)",
             official_data_sha256={q.name:hashlib.sha256(q.read_bytes()).hexdigest() for q in (a.esa,a.ari,a.snr) if q},
             observing_periods=n,null_trials=len(signs),recovery_trials=len(other),
             Gaia_DR4_main_source_catalogue_positions_refit=False,HST_lens_used=False,models=ans,
             BC_K3_K5_canonical_correlations_after_astrometric_nuisance=overlap,
             expanded_models_leave_one_period_out=om)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(json.dumps(cat,indent=2))
    for x in ans:
        print(x["model"],x["strongest_pair"],x["pairs"][earlier.TARGET],
              x["BC_K3_recovery_90_mas"],x["BC_K3_recovery_at_074"],flush=True)

if __name__=="__main__":
    main()
