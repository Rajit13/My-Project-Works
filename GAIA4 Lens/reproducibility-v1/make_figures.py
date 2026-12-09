"""Render manuscript figures from frozen HE 0435-1223 results (no nonlinear refit)."""
from pathlib import Path
from types import SimpleNamespace
import argparse, json, sys

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, NullLocator
from scipy.optimize import nnls

P = argparse.ArgumentParser(description=__doc__)
P.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
               help="GAIA4 Lens project directory or flat analysis workspace")
ROOT = P.parse_args().root.resolve()
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT))
import hst_c_mask_robustness as hst

mpl.rcParams.update({"font.family":"STIXGeneral", "mathtext.fontset":"stix",
    "font.size":9, "axes.labelsize":9, "axes.titlesize":9.5, "axes.linewidth":.65,
    "xtick.direction":"in", "ytick.direction":"in", "xtick.labelsize":8,
    "ytick.labelsize":8, "legend.fontsize":8, "pdf.fonttype":42})
C = ["#27618d", "#855692", "#ae511d", "#087b71"]
NAMES = [r"Original $K_3$",r"PM, $\varpi$ + $K_3$",
         r"PM, $\varpi$: $K_3 \mid K_5$",r"PM, $\varpi$ + $K_3, K_5$"]
MARK = ["o", "s", "^", "D"]

def path(name, *aliases):
    candidates = [ROOT / f for f in (name, *aliases, "figures/"+name)]
    return next(p for p in candidates if p.is_file())

def read(name):
    return json.loads(path(name).read_text())

def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", dpi=350)
    plt.close(fig)

def ttl(ax, i, s):
    ax.set_title(f"({i}) {s}", loc="left", pad=6)

def lens():
    a = SimpleNamespace(notebook=path("GAIA4_Lens_PSO.ipynb","pso.ipynb"),
        inputs=path("data/hst_pso_inputs_v1.npz","inputs.npz"),
        anchor=path("hst_c_flux_anchor.json"))
    hst.configure(a)
    f = hst.f
    q = next(x for x in read("hst_g1_paired.json")["full_fits"] if x["radius_arcsec"] == 1)
    fit = q["mass_free"]
    nonlinear = np.array([fit["nonlinear_parameters"][k] for k in f.names])
    data = f.observed
    design = np.concatenate((f._design(nonlinear),f._extra))
    sel = f.train
    L = np.linalg.cholesky(f._cov_train)
    white = lambda z: hst.whitening(L,z)
    X, y, ones = white(design[:,sel].T), white(data[sel]), white(np.ones(sel.sum()))
    active = np.arange(len(design)) != hst.IC
    y = y - hst.core * X[:,hst.IC]
    A = X[:,active]
    t2 = ones @ ones
    M = A - np.outer(ones, ones @ A / t2)
    z = y - ones * (ones @ y / t2)
    norm = np.linalg.norm(M,axis=0)
    weights = np.zeros(len(design))
    weights[active] = nnls(M/norm,z,maxiter=400)[0]/norm
    weights[hst.IC] = hst.core
    sky = float(ones @ (y - A @ weights[active]) / t2)
    model = np.einsum("i,ijk->jk",weights,design) + sky
    chi2 = np.sum(white((data-model)[sel])**2)
    np.testing.assert_allclose(chi2,fit["chi2"],rtol=1e-8)
    # WCS is north-up/east-left to <0.001 deg; use the pixel grid without resampling.
    scale = np.abs(f.d["jac"][0,0])
    assert abs(f.d["jac"][0,1]/scale) < 1e-4 and f.d["jac"][1,1] > 0
    assert f.d["jac"][0,0] < 0
    cx, cy = -np.linalg.solve(f.d["jac"],f.d["origin"])
    eff = ((-.5-cx)*scale,(data.shape[1]-.5-cx)*scale,
           (-.5-cy)*scale,(data.shape[0]-.5-cy)*scale)
    valid = np.asarray(f.d["safe"],dtype=bool) & np.isfinite(f.d["err"]) & (f.d["err"] > 0)
    residual = np.divide(data-model,f.d["err"],out=np.full(data.shape,np.nan),where=valid)
    vmin,vmax = np.nanpercentile(data[valid],[20,99.8])
    fig = plt.figure(figsize=(7.05,2.80))
    g = fig.add_gridspec(1,4,width_ratios=[1,1,1,.045],
                         left=.035,right=.935,bottom=.20,top=.88,wspace=.14)
    axes = [fig.add_subplot(g[i]) for i in [0,1,2]]
    flux = AsinhNorm(linear_width=.08*(vmax-vmin),vmin=vmin,vmax=vmax,clip=True)
    extent = dict(origin="lower",extent=eff,interpolation="nearest")
    for ax, arr, letter, lab in zip(axes,[data,model,residual],"abc",
                ["HST WFC3/IR F160W","lenstronomy model",r"Pixel residual / $\sigma$"]):
        rr = letter == "c"
        im = ax.imshow(arr, **extent,cmap="RdBu_r" if rr else "magma",
                     norm=Normalize(-10,10) if rr else flux)
        ax.set(xlim=(-2.25,2.25),ylim=(-2.25,2.25),xticks=[],yticks=[])
        ttl(ax,letter,lab)
        col = "black" if rr else "white"
        ax.plot([-2.04,-1.04],[-1.96,-1.96],color=col,lw=1.25,solid_capstyle="butt")
        ax.text(-1.54,-1.85,r"$1^{\prime\prime}$",color=col,ha="center",va="bottom")
        if letter=="a":
            for lab,(x,y), (dx,dy) in zip("ABCD",f.d["centers"],
                [(-.46,.20),(.28,.30),(.32,.21),(.16,-.39)]):
                ax.text((x-cx)*scale+dx,(y-cy)*scale+dy,lab,color="white",
                        ha="center",va="center",weight="bold")
            ox,oy = 1.92,-1.94
            for dx,dy,s in [(0,.38,"N"),(-.38,0,"E")]:
                ax.annotate("",(ox+dx,oy+dy),(ox,oy),arrowprops={"arrowstyle":"->",
                             "color":col,"lw":.9,"shrinkA":0,"shrinkB":0})
                ax.text(ox+1.30*dx,oy+1.28*dy,s,ha="center",va="center",color=col,fontsize=7)
        if rr:
            ax.contour(f.holdout.astype(float),levels=[.5],colors=["#292929"],
                       linewidths=.65,linestyles="--",origin="lower",extent=eff)
            cb=fig.colorbar(im,cax=fig.add_subplot(g[3]),ticks=[-10,0,10],extend="both")
        elif letter=="b":
            cb=fig.colorbar(im,cax=fig.add_axes([.18,.115,.33,.032]),orientation="horizontal")
            cb.set_label(r"Flux ($\mathrm{e}^{-}\,\mathrm{s}^{-1}$)",labelpad=1)
            cb.set_ticks(np.linspace(np.ceil(vmin),np.floor(vmax),4).round(0))
            from matplotlib.ticker import StrMethodFormatter
            cb.ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))
            cb.ax.xaxis.set_minor_locator(NullLocator())
        if letter!="a":
            cb.ax.tick_params(labelsize=7,length=2,pad=2)
    print(f"Reproduced frozen training chi-square: {chi2:.6f}")
    save(fig,"fig01_hst_model")

def geometry():
    j = read("gaia_static_vs_hst.json")
    assert [r["pair"] for r in j["pairs"]] == ["AB","AC","AD","BC","BD","CD"]
    keys = ["1.00_mass_off","1.00_mass_free"]
    rows = [j["direct_cores"]["native_primary"]] + [
            next(r for r in j["model_predictions"] if r["model"]==k and
                 r["cores"]=="native_primary") for k in keys]
    labels = ["HST core centroids","Model: G1 mass off","Model: G1 mass free"]
    fig, (ax,bx) = plt.subplots(1,2,figsize=(7.05,2.66),
        gridspec_kw={"width_ratios":[1.52,1],"wspace":.35})
    fig.subplots_adjust(left=.092,right=.98,top=.85,bottom=.20)
    y = np.arange(6)
    for i,(r,lab) in enumerate(zip(rows,labels)):
        ax.scatter(r["pair_HST_minus_Gaia_mas"],y+(i-1)*.19,label=lab,s=24,
                   marker=MARK[i],facecolor=C[i] if i==0 else "white",
                   edgecolor=C[i],linewidth=.95,zorder=3)
    ax.axvline(0,color=".4",lw=.75,ls="--")
    ax.set(yticks=y,yticklabels=[p["pair"][0]+"–"+p["pair"][1] for p in j["pairs"]],ylim=(5.48,-.48),
           xlim=(-29,52),xlabel=r"Pair separation: HST or model $-$ Gaia (mas)")
    ax.grid(axis="y",color=".90",lw=.5)
    ttl(ax,"a","Six image-pair separations")
    vals=[r["translation_only_vector_rms_mas"] for r in rows]
    by=[2,1,0]
    bx.barh(by,vals,color=[*C[:3]],height=.46)
    for y_,v in zip(by,vals):
        bx.text(v+.6,y_,f"{v:.2f}",va="center",fontsize=8)
    bx.set(xlim=(0,33),ylim=(-.56,2.55),yticks=by,yticklabels=["HST cores","G1 off","G1 free"],
           xlabel="Aligned position RMS (mas)")
    bx.tick_params(axis="y",length=0)
    ttl(bx,"b","Four image positions")
    ax.legend(loc="lower left",bbox_to_anchor=(0,-.43),ncol=3,frameon=False,
              handletextpad=.22,columnspacing=1.25,borderaxespad=0.)
    fig.subplots_adjust(bottom=.25)
    save(fig,"fig02_static_astrometry")

def scans():
    j = read("gaia_k35_crosscheck.json")
    orig = read("gaia_bc_injection.json")
    leave = read("gaia_bc_period_robustness.json")["leave_one_period_out"]
    models = j["models"]
    assert len(models)==4 and len(leave)==39
    names = [r["pair"] for r in models[0]["pairs"]]
    fig, (ax,bx,cx) = plt.subplots(1,3,figsize=(7.05,2.9),
                                    gridspec_kw={"wspace":.43})
    fig.subplots_adjust(left=.077,right=.98,top=.77,bottom=.215)
    main = []
    for i,m in enumerate(models):
        p = [r["six_pair_p"] for r in m["pairs"]]
        main.append(p[names.index("BC")])
        ax.scatter(np.arange(6)+(i-1.5)*.16,p,s=15,marker=MARK[i],c=C[i],zorder=3)
    ax.axhline(.05,color=".35",lw=.75,ls="--")
    ax.set(yscale="log",ylim=(.003,1.35),xlim=(-.47,5.47),xticks=range(6),
           xticklabels=[n[0]+"–"+n[1] for n in names],ylabel=r"Six-pair adjusted $p$")
    ax.set_yticks([.01,.05,1],labels=["0.01","0.05","1"])
    ax.yaxis.set_minor_locator(NullLocator())
    ttl(ax,"a","All image pairs")
    for i, (p,recs) in enumerate(zip(main, [leave]+[
            r["omit_records"] for r in j["expanded_models_leave_one_period_out"]])):
        x=np.array([r["BC_six_pair_p"] for r in recs])
        assert len(x)==39 and all(r.get("strongest_pair",r.get("strongest"))=="BC" for r in recs)
        bx.plot([i,i],[x.min(),x.max()],color=C[i],lw=.95)
        bx.scatter(i+.072*np.sin(np.arange(39)*2.39996),x,c=C[i],s=6,alpha=.30,lw=0)
        bx.scatter(i,p,marker=MARK[i],s=31,c=C[i],edgecolor="white",lw=.6,zorder=4)
    bx.axhline(.05,color=".35",lw=.75,ls="--")
    bx.set(yscale="log",ylim=(.00018,.53),xlim=(-.45,3.45),xticks=range(4),
           xticklabels=["I","II","III","IV"],ylabel=r"B–C adjusted $p$")
    bx.set_yticks([.0003,.001,.005,.05,.3],labels=["0.0003","0.001","0.005","0.05","0.3"])
    bx.yaxis.set_minor_locator(NullLocator())
    ttl(bx,"b","Drop one period")
    curve=orig["recovery_curve"]
    x=np.array([r["amplitude_mas"] for r in curve])
    y=np.array([r["BC"] for r in curve])
    yy=np.array([r["BC_bin"] for r in curve])
    cx.fill_between(x,yy.min(axis=1),yy.max(axis=1),color=C[0],alpha=.15,lw=0)
    cx.plot(x,y,color=C[0],lw=1.2)
    for i,m in enumerate(models):
        for key,y_ in [("BC_K3_recovery_50_mas",.5),("BC_K3_recovery_90_mas",.9)]:
            cx.scatter(m[key],y_,marker=MARK[i],s=19,c=C[i],
                       edgecolor="white",lw=.35,zorder=3)
    cx.set(xlim=(0,1.82),ylim=(0,1.025),xticks=[0,.5,1,1.5],
           yticks=[0,.5,.9],xlabel=r"Injected B–C $K_3$ (mas)",ylabel="B–C recovery")
    cx.yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
    cx.grid(axis="y",linewidth=.45,color=".83")
    ttl(cx,"c","Injection–recovery")
    fig.legend([Line2D([],[],ls="",marker=m,color=c,ms=4) for m,c in zip(MARK,C)],
             [f"{k}  {n}" for k,n in zip(["I","II","III","IV"], NAMES)],
             ncol=4,loc="upper center",bbox_to_anchor=(.522,.97),frameon=False,
             handletextpad=.28,columnspacing=1.25)
    save(fig,"fig03_gaia_scan_angle")

if __name__=="__main__":
    lens()
    geometry()
    scans()
