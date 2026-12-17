import json, glob, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
exec(open("make_figs.py").read().split("main = load")[0])
def leadcurve(files, b=0.99, Hs=(100,250,500,1000,2000)):
    out=[]
    for f in files:
        L=json.load(open(f))["log"]; tg=tfirst(L,"it")
        row=[tg-tfirst(L,f"ema{b}")]+[tg-tfirst(L,f"ex{b}_H{H}") for H in Hs]
        c=[x["coh"] for x in L if x["coh"] is not None and 300<=x["step"]<=tg]
        out.append(row+[np.mean(c)])
    return np.array(out,float)
Hx=np.array([-99,100,250,500,1000,2000])
sets=[("wd 0.3", glob.glob(R+"wd/*wd0.3*"), B, "-"),
      ("wd 1.0", glob.glob(R+"main/mlp_add_f0.45_*"), O, "-"),
      ("wd 3.0", glob.glob(R+"wd/*wd3.0*"), A, "-"),
      ("wd 1.0, batch 512", glob.glob(R+"bs/*"), O, "--"),
      ("Transformer", glob.glob(R+"tf/*"), T2, "-")]
fig,ax=plt.subplots(1,2,figsize=(6.8,2.5))
ax[0].plot([-100,2000],[-100,2000],color=G,ls=":",lw=1)
pts=[]
for lab,fs,c,ls in sets:
    a=leadcurve(fs); m=np.nanmean(a[:,:-1],0); ok=np.mean(~np.isnan(a[:,:-1]),0)>=0.5
    ax[0].plot(Hx[ok],m[ok],color=c,ls=ls,marker="o",ms=3.5,label=lab)
    pts.append((lab,np.nanmean(a[:,-1]),a,c))
ax[0].axhline(0,color="#cccccc",lw=0.8); ax[0].set_xlabel("signed horizon $H$ ($\\beta$=0.99)"); ax[0].set_ylabel("lead over iterate (steps)")
ax[0].legend(frameon=False,fontsize=6.5); ax[0].set_title("Addition, $f$=0.45 (Transformer: $f$=0.5)",fontsize=8)
# right: best achievable lead / T_grok vs coherence, per run, all settings + main sweep
import pandas as pd
allpts=[]
for f in glob.glob(R+"main/*")+glob.glob(R+"wd/*")+glob.glob(R+"bs/*")+glob.glob(R+"tf/*"):
    L=json.load(open(f))["log"]; tg=tfirst(L,"it")
    if np.isnan(tg): continue
    leads=[tg-tfirst(L,f"ex0.99_H{H}") for H in (100,250,500,1000,2000)]
    best=np.nanmax(leads) if not np.all(np.isnan(leads)) else 0
    c=np.mean([x["coh"] for x in L if x["coh"] is not None and 300<=x["step"]<=tg])
    kind="Transformer" if "/tf/" in f else ("minibatch" if "/bs/" in f else "MLP, full batch")
    allpts.append((c,best/tg,kind))
P=pd.DataFrame(allpts,columns=["coh","rel","kind"]); P.to_csv(R+"coh_vs_lead.csv",index=False)
for kind,c,mk in [("MLP, full batch",B,"o"),("minibatch",O,"s"),("Transformer",A,"^")]:
    q=P[P.kind==kind]; ax[1].scatter(q.coh,q.rel,s=14,color=c,marker=mk,label=kind,edgecolor="white",linewidth=0.5)
ax[1].set_xlabel("plateau coherence (raw 50-step cosine)"); ax[1].set_ylabel("best lead / $T_{grok}$")
ax[1].legend(frameon=False,fontsize=6.5); 
from scipy.stats import spearmanr
rho,pv=spearmanr(P.coh,P.rel); ax[1].set_title(f"Per-run coherence vs. lead (Spearman $\\rho$={rho:.2f}, p={pv:.2f})",fontsize=8)
plt.tight_layout(); plt.savefig(F+"fig4_robust.pdf"); plt.close()
print("spearman all", spearmanr(P.coh,P.rel)); print(P.groupby("kind")[["coh","rel"]].mean())
