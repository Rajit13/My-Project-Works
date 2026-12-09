"""Gaia DR4 held-sampling injection/recovery for a B-C third-harmonic diagnostic."""
import argparse,csv,hashlib,json
from itertools import combinations
from pathlib import Path
import numpy as np

IDS=dict(A="3178020716638059264", B="3178020716640423680",
         C="3178020716638059136",D="3178020716638059392")
HST=dict(A=(0.,0.),B=(-1.476,.553),C=(-2.467,-.603),D=(-.939,-1.614))
ANGLES=np.arctan2(*np.subtract(HST["C"],HST["B"]))
MAS=np.degrees(1.)*3600000
PAIRS=["".join(x) for x in combinations("ABCD",2)]
TARGET=PAIRS.index("BC")
SIGN={"A":0.,"B":-.5,"C":.5,"D":0.}
N_NULL=49999
N_REC=40000
N_PHASE=12
OBSERVED_GRID=.74

def array(r,k):
    p=[x.strip().lower() for x in r[k].strip().strip("()[]").split(",")]
    assert len(p)==10
    if k=="used_by_agis_al":return np.array([x in ("1","true") for x in p])
    return np.array([float(x) if x not in ("","null","none") else np.nan for x in p])

def basis(r):
    a,d=np.radians([float(r["ra0"]),float(r["dec0"])])
    return np.array([[-np.sin(a),np.cos(a),0],
                     [-np.sin(d)*np.cos(a),-np.sin(d)*np.sin(a),np.cos(d)],
                     [np.cos(d)*np.cos(a),np.cos(d)*np.sin(a),np.sin(d)]])

def inputs(data):
    meta={};out={}
    for label,sid in IDS.items():
        p=data/f"DR4_epoch_astrometry_{sid}.csv"
        if not p.is_file():p=data/f"{sid}.csv"
        with p.open() as f: rows=list(csv.DictReader(f))
        assert rows and {q["source_id"] for q in rows}=={sid}
        assert len({q["transit_id"] for q in rows})==len(rows)
        if label=="A":frame=basis(rows[0])
        meta[label]=dict(source_id=sid,transits=len(rows),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        v=[]
        for r in rows:
            theta=np.radians(array(r,"scan_pos_angle"));al=array(r,"centroid_pos_al")
            t=array(r,"obs_time_tcb")*1e-9;s=array(r,"centroid_pos_error_al")
            ok=array(r,"used_by_agis_al")&np.isfinite(theta)&np.isfinite(t)&(t>0)&np.isfinite(al)&np.isfinite(s)&(s>0)
            ok[0]=False
            if not np.any(ok):continue
            tid=int(r["transit_id"])
            v.append(dict(label=label,tid=tid,good=ok,angle=theta,time=t,al=al,std=s,
                         ac=array(r,"calculated_pos_ac"),R=basis(r)@frame.T,
                         fov=1+((tid>>15)&3),tick=(tid>>17)&0x3ffffffffff))
        out[label]=v
        meta[label]["usable_transits"]=len(v)
    return out,meta

def frame(v,coef=(0.,0.)):
    th=v["angle"];al0=v["al"]
    if coef!=(0.,0.) and SIGN[v["label"]]:
        h=3*(th-ANGLES)
        al0=al0+SIGN[v["label"]]*(coef[0]*np.cos(h)+coef[1]*np.sin(h))
    al=al0/MAS;ac=v["ac"]/MAS
    s,c=np.sin(th),np.cos(th)
    p=np.column_stack((al*s-ac*c,al*c+ac*s,np.ones(10)))@v["R"]
    x=p[:,:2]/p[:,2:]*MAS
    U=np.column_stack((s,c,-al))@v["R"]
    u=U[:,:2]/np.linalg.norm(U[:,:2],axis=1)[:,None]
    return x,u

def measure(records,pair,coef=(0.,0.)):
    first,second=pair
    ref=1000*np.subtract(HST[second],HST[first])
    pa=np.degrees(np.arctan2(*ref))
    res=[]
    for a in records[first]:
        matches=[b for b in records[second] if b["fov"]==a["fov"] and abs(b["tick"]-a["tick"])*.0002048<=1.]
        if not matches:continue
        assert len(matches)==1
        b=matches[0]
        xa,ua=frame(a,coef);xb,ub=frame(b,coef)
        u=(ua+ub)/np.linalg.norm(ua+ub,axis=1)[:,None]
        diff=np.sum((xb-xa-ref)*u,axis=1)
        var=a["std"]**2+b["std"]**2
        good=a["good"]&b["good"]&np.isfinite(diff)
        if not np.any(good):continue
        W=1/var[good]
        e,n=np.average(u[good],axis=0,weights=W)
        theta=np.degrees(np.arctan2(e,n))
        res.append([np.mean(a["time"][good])/86400,(theta-pa)%360,e,n,
                    np.average(diff[good],weights=W),good.sum()])
    return np.asarray(res)

def prepare(records):
    d={k:measure(records,k) for k in PAIRS}
    t=np.unique(np.concatenate([z[:,0] for z in d.values()]))
    block=np.cumsum(np.r_[0,np.diff(t)>1.])
    n=int(block[-1]+1)
    prepared={}
    bound=0.
    for k,y in d.items():
        ts,phi0,e,north,res,nccd=y.T
        phi=np.radians(phi0)
        X=np.column_stack((np.ones(len(y)),e,north))
        H=np.column_stack((np.cos(3*phi),np.sin(3*phi)))
        D=np.column_stack((X,H))
        q0=np.linalg.qr(X,mode="reduced")[0]
        Q=np.linalg.qr(H-q0@(q0.T@H),mode="reduced")[0]
        assert np.linalg.matrix_rank(D)==5
        reduced=X@np.linalg.lstsq(X,res,rcond=None)[0];eps=res-reduced
        group=block[np.searchsorted(t,ts)]
        ss=np.zeros((n,2))
        np.add.at(ss,group,eps[:,None]*Q)
        cf=np.linalg.lstsq(D,res,rcond=None)[0]
        g=float(np.sum((Q.T@eps)**2)/len(y))
        assert np.isclose(g,np.mean(eps**2-(res-D@cf)**2),atol=1e-11)
        # Unit injections go through the actual CCD tangent-plane projection
        # and pair averaging. This includes leakage into the other pairs.
        M=np.column_stack([measure(records,k,c)[:,4]-res for c in ((1.,0.),(0.,1.))])
        test_amp=1.87;test_phase=.61
        c=test_amp*np.array([np.cos(test_phase),np.sin(test_phase)])
        exact=measure(records,k,tuple(c))[:,4]-res
        err=float(np.max(np.abs(exact-M@c)))
        bound=max(bound,err)
        assert err<1e-6
        prepared[k]=dict(n=len(y),ccd=int(nccd.sum()),sums=ss,obs=g,amp=float(np.hypot(*cf[-2:])),
            inj=Q.T@M,transit_injection=M,reference_phase_deg=float(np.degrees(np.arctan2(cf[-1],cf[-2]))))
    assert n==39 and prepared["BC"]["n"]==78
    assert np.max(np.abs(prepared["AD"]["inj"]))==0
    # Verify that the intended BC injection is a unit third harmonic at the
    # visit level, and that the other B/C-containing pairs really see leakage.
    P=prepared["BC"];y=d["BC"]
    ph=np.radians(y[:,1])
    base=np.column_stack((np.ones(len(y)),y[:,2],y[:,3],np.cos(3*ph),np.sin(3*ph)))
    coeff=np.linalg.lstsq(base,P["transit_injection"],rcond=None)[0][-2:]
    assert np.allclose(coeff,np.eye(2),atol=1e-4),coeff
    return prepared,n,bound,coeff

def nulldraw(pre,n,N,seed):
    s=np.random.default_rng(seed).choice([-1,1],size=(N,n)).astype(np.int8)
    return np.stack([s@pre[k]["sums"] / np.sqrt(pre[k]["n"]) for k in PAIRS],axis=1)

def crossing(a,y,target):
    # Enforce nondecreasing empirical power only for the grid interpolation.
    # Raw powers for each step are preserved in the JSON.
    v=np.maximum.accumulate(y)
    if max(v)<target:return None
    return float(np.interp(target,v,a))

def wilson(q,n):
    z=1.95996398454
    center=(q+z*z/(2*n))/(1+z*z/n)
    delta=z*np.sqrt(q*(1-q)/n+z*z/(4*n*n))/(1+z*z/n)
    return [float(center-delta),float(center+delta)]

def simulate(pre,n):
    fixture=nulldraw(pre,n,N_NULL,20261209)
    gains=np.sum(fixture**2,axis=2)
    maxg=np.max(gains,axis=1)
    crit=float(np.sort(maxg)[int(np.ceil(.95*len(maxg)))-1])
    base=nulldraw(pre,n,N_REC,27061209)
    rng=np.random.default_rng(6101209)
    phase=rng.random(N_REC)*2*np.pi
    pc=np.column_stack([np.cos(phase),np.sin(phase)])
    weights=np.stack([pc@pre[k]["inj"].T/np.sqrt(pre[k]["n"]) for k in PAIRS],axis=1)
    bins=np.minimum(N_PHASE-1,np.floor(phase/(2*np.pi)*N_PHASE).astype(int))
    bino=np.bincount(bins,minlength=N_PHASE)
    grid=np.unique(np.r_[np.arange(0.,3.0001,.025).round(3),OBSERVED_GRID])
    power=[]
    for amp in grid:
        T=np.sum((base+amp*weights)**2,axis=2)
        hit=T[:,TARGET]>crit
        lead=(T.argmax(axis=1)==TARGET)&hit
        power.append(dict(amplitude_mas=float(amp),BC=float(hit.mean()),
                          BC_bin=(np.bincount(bins,weights=hit,minlength=N_PHASE)/bino).tolist(),
                          BC_winner=float(lead.mean()),any_pair=float(np.mean(np.max(T,axis=1)>crit))))
    bc=np.array([q["BC"] for q in power])
    B=np.array([q["BC_bin"] for q in power])
    p0=power[0]
    assert .04<p0["any_pair"]<.06
    q74=next(q for q in power if q["amplitude_mas"]==OBSERVED_GRID)
    pp=[]
    for k,j in zip(PAIRS,range(len(PAIRS))):
        x=pre[k]
        p=(1+np.count_nonzero(maxg>=x["obs"]))/(N_NULL+1)
        pp.append(dict(pair=k,matched_visits=x["n"],paired_CCDs=x["ccd"],observed_amplitude_mas=x["amp"],
                       observed_MSE_gain_mas2=x["obs"],six_pair_adjusted_p=float(p),
                       injection_CCD_to_visit_RMS_per_unit=[float(r) for r in np.sqrt(np.mean(x["transit_injection"]**2,axis=0))]))
    assert abs(pp[TARGET]["six_pair_adjusted_p"]-.05778)<1e-5
    return dict(observing_periods=n,null_trials=N_NULL,recovery_trials=N_REC,nominal_global_false_alarm=.05,
        independent_null_false_alarm=p0["any_pair"],BC_zero_amplitude_false_alarm=p0["BC"],
        global_MSE_gain_threshold_mas2=crit,pairs=pp,phase_bins=N_PHASE,phase_bin_counts=bino.tolist(),
        BC_thresholds_mas={str(t):crossing(grid,bc,t) for t in (.5,.9)},
        BC_thresholds_by_phase_bin_mas={str(t):[crossing(grid,v,t) for v in B.T] for t in (.5,.9)},
        at_observed_amplitude={**q74,"BC_MC_95_Wilson":wilson(q74["BC"],N_REC)},recovery_curve=power)

def plot(d,png):
    import matplotlib.pyplot as plt
    from PIL import Image
    r=d["recovery_curve"]
    x=np.array([v["amplitude_mas"] for v in r])
    y=np.array([v["BC"] for v in r]);other=np.array([v["any_pair"] for v in r]);loc=np.array([v["BC_winner"] for v in r])
    ph=np.array([v["BC_bin"] for v in r]);q=d["at_observed_amplitude"]
    fig,ax=plt.subplots(figsize=(7.6,4.5),layout="constrained")
    ax.fill_between(x,ph.min(axis=1),ph.max(axis=1),alpha=.14,color="#127761",label="Range across 12 phase bins")
    ax.plot(x,y,color="#127761",lw=2.4,label="B–C recovered")
    ax.plot(x,loc,color="#934861",ls="--",lw=1.7,label="B–C strongest and detected")
    ax.plot(x,other,color="#4d67a2",ls=":",lw=2,label="Any pair detected")
    ax.axvline(.74,ls="--",lw=1,color="#86858a")
    for t in (.5,.9):
        ax.axhline(t,color="#8b9293",lw=.6,ls=":")
        v=d["BC_thresholds_mas"][str(t)]
        if v is not None:ax.scatter(v,t,s=38,color="#127761",zorder=4)
    ax.scatter(.74,q["BC"],s=40,zorder=5,color="#152532")
    ax.annotate(f"0.74 mas · {100*q['BC']:.0f}% recovered",(.74,q["BC"]),xytext=(9,-20),
                textcoords="offset points",fontsize=8)
    ax.set(title="Gaia DR4 · recovery of an injected B–C scan harmonic",
           xlabel="Injected differential along-scan amplitude (mas)",ylabel="Recovery probability",
           xlim=(0,2.6),ylim=(0,1.03))
    ax.legend(loc="lower right",fontsize=8,frameon=False)
    ax.grid(alpha=.13)
    fig.savefig(png,dpi=150)
    plt.close(fig)
    with Image.open(png) as im:q=im.convert("RGB").quantize(colors=200,method=Image.Quantize.MEDIANCUT)
    q.save(png,optimize=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data/gaia_dr4_epochs"))
    p.add_argument("--out",type=Path,default=Path("figures/gaia_bc_injection.json"))
    a=p.parse_args()
    records,meta=inputs(a.data)
    prep,n,err,coeff=prepare(records)
    d=simulate(prep,n)
    d.update(input_products=meta,HST_lens_used=False,CCD_injection_linearization_max_test_error_mas=err,
             BC_projected_unit_coefficients=coeff.tolist(),
             method="Shared period signs on pair null residuals; directed third-harmonic injections split equally with opposite sign on B and C CCDs.")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
    plot(d,a.out.with_suffix(".png"))
    print(json.dumps({k:v for k,v in d.items() if k!="recovery_curve"},indent=2))

if __name__=="__main__":
    main()
