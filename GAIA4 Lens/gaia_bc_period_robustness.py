"""Leave one shared Gaia observing period out, refitting all six pairs each time."""
import argparse,json
from pathlib import Path
import numpy as np
import gaia_bc_injection as original

def prep(data):
    records,metadata=original.inputs(data)
    measures={k:original.measure(records,k) for k in original.PAIRS}
    t=np.unique(np.concatenate([v[:,0] for v in measures.values()]))
    bins=np.cumsum(np.r_[0,np.diff(t)>1.])
    n=bins[-1]+1
    assert n==39
    d={}
    for k,v in measures.items():
        p=np.radians(v[:,1])
        X=np.column_stack((np.ones(len(v)),v[:,2],v[:,3]))
        H=np.column_stack((np.cos(3*p),np.sin(3*p)))
        M=np.column_stack([original.measure(records,k,x)[:,4]-v[:,4] for x in ((1.,0.),(0.,1.))])
        d[k]=(X,H,v[:,4],M,bins[np.searchsorted(t,v[:,0])])
    return n,d,{i:[float(t[bins==i].min()),float(t[bins==i].max())] for i in range(n)},metadata

def analyze(d,n,omit,cal,rec,pc,amps):
    scores={}
    for k,(X,H,y,M,g) in d.items():
        m=(g!=omit);m=np.ones(len(g),dtype=bool) if omit is None else m
        X,H,y,M,g=X[m],H[m],y[m],M[m],g[m]
        D=np.column_stack((X,H));assert np.linalg.matrix_rank(D)==5
        q0=np.linalg.qr(X,mode="reduced")[0]
        Q=np.linalg.qr(H-q0@(q0.T@H),mode="reduced")[0]
        r=y-q0@(q0.T@y)
        S=np.zeros((n,2))
        np.add.at(S,g,r[:,None]*Q)
        obs=float(np.sum((Q.T@r)**2)/len(y))
        h=np.linalg.lstsq(D,y,rcond=None)[0][-2:]
        scores[k]=dict(gain=obs,amp=float(np.linalg.norm(h)),n=len(y),sums=S,
                       signal=Q.T@M,phase_deg=float(np.degrees(np.arctan2(h[1],h[0]))))
    def draw(signs):
        return np.stack([signs@q["sums"]/np.sqrt(q["n"]) for q in scores.values()],axis=1)
    null=np.max(np.sum(draw(cal)**2,axis=2),axis=1)
    crit=float(np.sort(null)[int(np.ceil(.95*len(null)))-1])
    B=scores["BC"]
    p=(1+np.count_nonzero(null>=B["gain"]))/(len(null)+1)
    trial=draw(rec)
    check_null=float(np.mean(np.max(np.sum(trial**2,axis=2),axis=1)>crit))
    signal=pc@B["signal"].T/np.sqrt(B["n"])
    t=trial[:,original.TARGET,:]
    E0=np.einsum("ij,ij->i",t,t)
    E1=2*np.einsum("ij,ij->i",t,signal)
    E2=np.einsum("ij,ij->i",signal,signal)
    powers=np.array([np.mean(E0+a*E1+a*a*E2>crit) for a in amps])
    c74=float(powers[amps==.74].item())
    return dict(period_omitted=int(omit+1) if omit is not None else None,
                BC_visits=B["n"],BC_amplitude_mas=B["amp"],BC_phase_deg=B["phase_deg"],
                BC_gain_mas2=B["gain"],strongest_pair=max(scores,key=lambda k:scores[k]["gain"]),
                BC_six_pair_p=float(p),global_threshold_mas2=crit,tested_null_FWER=check_null,
                recovery_at_074_mas=c74,
                recovery_50_mas=original.crossing(amps,powers,.5),
                recovery_90_mas=original.crossing(amps,powers,.9),
                pair_visits={k:q["n"] for k,q in scores.items()})

def plot(d,p):
    import matplotlib.pyplot as plt
    from PIL import Image
    rows=d["leave_one_period_out"]
    allrow=d["all"]
    x=[q["period_omitted"] for q in rows]
    fig,ax=plt.subplots(2,1,figsize=(8.5,5.5),layout="constrained",sharex=True)
    v=[q["BC_six_pair_p"] for q in rows]
    ax[0].axhline(.05,color="#92526b",ls="--",lw=1,label="Nominal 5% line")
    ax[0].axhline(allrow["BC_six_pair_p"],color="#6b7983",lw=1,ls=":",label="All periods")
    ax[0].scatter(x,v,c=["#934861" if y<.05 else "#3f6186" for y in v],s=19,zorder=3)
    ax[0].set_ylabel("Six-pair adjusted B–C p")
    ax[0].legend(ncol=2,frameon=False,fontsize=8)
    for i,(k,c) in enumerate((("recovery_50_mas","#188272"),("recovery_90_mas","#47649e"))):
        ax[1].axhline(allrow[k],color=c,alpha=.45,ls=":",lw=1.2)
        ax[1].scatter(x,[q[k] for q in rows],color=c,s=19,label=f"{50 if i==0 else 90}% recovery")
    ax[1].set(xlabel="Chronological observing period omitted",ylabel="Required injected amplitude (mas)",xlim=(0,40))
    ax[1].legend(ncol=2,frameon=False,fontsize=8)
    for a in ax:a.grid(alpha=.12)
    fig.suptitle("HE 0435−1223 · Gaia DR4 leave-one-period-out",fontweight="semibold")
    fig.savefig(p,dpi=145);plt.close(fig)
    with Image.open(p) as q:i=q.convert("RGB").quantize(colors=200,method=Image.Quantize.MEDIANCUT)
    i.save(p,optimize=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data/gaia_dr4_epochs"))
    p.add_argument("--out",type=Path,default=Path("figures/gaia_bc_period_robustness.json"))
    a=p.parse_args()
    n,d,clock,metadata=prep(a.data)
    cal=np.random.default_rng(20261209).choice([-1,1],size=(49999,n)).astype(np.int8)
    rec=np.random.default_rng(27061209).choice([-1,1],size=(40000,n)).astype(np.int8)
    phi=np.random.default_rng(6101209).random(len(rec))*2*np.pi
    pc=np.column_stack((np.cos(phi),np.sin(phi)))
    amps=np.unique(np.r_[np.arange(0.,3.0001,.025).round(3),.74])
    full=analyze(d,n,None,cal,rec,pc,amps)
    assert full["BC_visits"]==78 and np.isclose(full["BC_six_pair_p"],.05778)
    assert np.isclose(full["recovery_50_mas"],.6850044365572315) and np.isclose(full["recovery_90_mas"],1.2197826086956522)
    omit=[]
    for i in range(n):
        q=analyze(d,n,i,cal,rec,pc,amps)
        q["time_range_days_since_J2010_TCB"]=clock[i]
        assert q["pair_visits"]=={k:int(np.count_nonzero(v[-1]!=i)) for k,v in d.items()}
        omit.append(q)
    summary={k:[min(q[k] for q in omit),max(q[k] for q in omit)]
             for k in ("BC_six_pair_p","BC_amplitude_mas","recovery_50_mas","recovery_90_mas","recovery_at_074_mas","tested_null_FWER")}
    out=dict(method="Delete a full original synchronized observing period across all pairs, rebuild the pair fits, null and injection calibration. Common draws across omissions.",
        n_periods=int(n),null_trials=len(cal),recovery_trials=len(rec),input_products=metadata,
        leave_one_period_out=omit,all=full,ranges=summary,n_p_below_05=sum(q["BC_six_pair_p"]<.05 for q in omit),
        n_BC_strongest=sum(q["strongest_pair"]=="BC" for q in omit))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    plot(out,a.out.with_suffix(".png"))
    print(json.dumps({k:v for k,v in out.items() if k not in ["leave_one_period_out","input_products"]},indent=2))

if __name__=="__main__":
    main()
