"""Evaluate frozen HST predictions on labeled Gaia static centroids."""
import argparse,hashlib,json
from itertools import combinations
from pathlib import Path
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze",type=Path,default=Path("figures/hst_static_predictions.json"))
    p.add_argument("--protocol",type=Path,default=Path("HST_GAIA_STATIC_PROTOCOL.md"))
    p.add_argument("--gaia-static",type=Path,default=Path("data/gaia_static_centroids.json"))
    p.add_argument("--out",type=Path,default=Path("figures/gaia_static_vs_hst.json"))
    a=p.parse_args()
    H=json.loads(a.freeze.read_text());G=json.loads(a.gaia_static.read_text())
    assert not H["gaia_used"] and len(H["predictions"])>0
    assert H["protocol_sha256"]==hashlib.sha256(a.protocol.read_bytes()).hexdigest()
    labels=H["labels"]
    assert labels==list("ABCD") and set(G["images"])==set(labels)
    coords=SkyCoord([G["images"][m]["ra_deg"] for m in labels],[G["images"][m]["dec_deg"] for m in labels],unit="deg")
    dx,dy=coords[0].spherical_offsets_to(coords)
    gaia=np.column_stack((dx.mas,dy.mas))
    ii,jj=np.array(list(combinations(range(len(labels)),2))).T
    pairs=[labels[i]+labels[j] for i,j in zip(ii,jj)]
    def dist(a):return np.linalg.norm(a[jj]-a[ii],axis=1)
    dGaia=coords[ii].separation(coords[jj]).mas
    def compare(y):
        y=np.asarray(y)
        assert y.shape==(4,2) and np.isfinite(y).all()
        diff=y-gaia
        r=diff-diff.mean(axis=0)
        return dict(pair_distances_mas=dist(y).tolist(),pair_HST_minus_Gaia_mas=(dist(y)-dGaia).tolist(),
                    vector_HST_minus_Gaia_mas=r.tolist(),translation_only_vector_rms_mas=float(np.sqrt(np.mean(np.sum(r*r,axis=1)))))
    direct={k:compare(x) for k,x in H["empirical_core_EN_mas"].items()}
    model=[dict(model=q["model"],cores=q["cores"],**compare(q["EN_mas"])) for q in H["predictions"]]
    cross=[]
    d0=direct[H["primary_cores"]]
    m0=[next(q for q in model if q["model"]==m and q["cores"]==H["primary_cores"]) for m in H["primary_models"]]
    # Descriptive HST variation, not formal Gaussian errors.
    d_all=np.array([q["pair_HST_minus_Gaia_mas"] for q in direct.values()])
    m_all=np.array([q["pair_HST_minus_Gaia_mas"] for q in model])
    for j,k in enumerate(pairs):
        cross.append(dict(pair=k,gaia_separation_mas=float(dGaia[j]),
                          empirical_primary_delta_mas=d0["pair_HST_minus_Gaia_mas"][j],
                          empirical_sensitivity_range_mas=[float(d_all[:,j].min()),float(d_all[:,j].max())],
                          model_primary_mass_off_delta_mas=m0[0]["pair_HST_minus_Gaia_mas"][j],
                          model_primary_mass_free_delta_mas=m0[1]["pair_HST_minus_Gaia_mas"][j],
                          model_sensitivity_range_mas=[float(m_all[:,j].min()),float(m_all[:,j].max())]))
    result=dict(predictions_sha256=hashlib.sha256(a.freeze.read_bytes()).hexdigest(),
                gaia_input_sha256=hashlib.sha256(a.gaia_static.read_bytes()).hexdigest(),
                gaia=G,comparison="static position only; no Gaia fit of HST mass or source",
                pairs=cross,direct_cores=direct,model_predictions=model)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    plot(cross,d0,m0,a.out.with_suffix(".png"))
    for q in cross:print(q)
    print("translation-only",d0["translation_only_vector_rms_mas"],*[q["translation_only_vector_rms_mas"] for q in m0])

def plot(cross,cores,model,path):
    import matplotlib.pyplot as plt
    from PIL import Image
    fig,axes=plt.subplots(1,2,figsize=(10.7,4.9),layout="constrained")
    ax=axes[0];y=np.arange(len(cross))
    for i,q in enumerate(cross):
        a,b=q["model_sensitivity_range_mas"]
        ax.plot([a,b],[i,i],color="#97abc0",lw=3,alpha=.65,label="HST model sensitivity grid" if i==0 else None)
        a,b=q["empirical_sensitivity_range_mas"]
        ax.plot([a,b],[i+.14,i+.14],color="#88b6aa",lw=2.5,label="Direct HST centroid variants" if i==0 else None)
    ax.scatter([q["model_primary_mass_off_delta_mas"] for q in cross],y,marker="s",color="#28476a",s=30,label="Lens prediction · G1 off",zorder=3)
    ax.scatter([q["model_primary_mass_free_delta_mas"] for q in cross],y,marker="^",color="#794569",s=35,label="Lens prediction · G1 free",zorder=3)
    ax.scatter([q["empirical_primary_delta_mas"] for q in cross],y+.14,marker="o",color="#0e7863",s=27,label="Direct HST centroids",zorder=3)
    ax.set(yticks=y,yticklabels=[q["pair"] for q in cross],xlabel="HST minus Gaia separation (mas)",title="Six image-pair separations")
    ax.invert_yaxis();ax.axvline(0,color="#626871",lw=.8);ax.grid(axis="x",alpha=.15)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=7.5, frameon=False)
    ax=axes[1]
    pos=np.arange(3)
    vals=[q["translation_only_vector_rms_mas"] for q in [cores,*model]]
    bars=ax.bar(pos,vals,color=["#0e7863","#28476a","#794569"],width=.63)
    ax.bar_label(bars,fmt="%.2f",padding=4)
    ax.set(xticks=pos,xticklabels=["Direct HST\ncentroids","Lens prediction\nG1 off","Lens prediction\nG1 free"],
           ylabel="RMS residual (mas)",title="All four positions, translation only",ylim=(0,32))
    ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
    fig.suptitle("HE 0435−1223 · frozen Hubble predictions vs. Gaia DR4",fontweight="semibold")
    fig.savefig(path,dpi=145);plt.close(fig)
    with Image.open(path) as raw:
        im=raw.convert("RGB").quantize(colors=200,method=Image.Quantize.MEDIANCUT)
    im.save(path,optimize=True)

if __name__=="__main__":
    main()
