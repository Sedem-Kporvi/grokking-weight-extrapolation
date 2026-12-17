import json, glob, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
B,O,A,G,T2 = "#257de0","#f47230","#00b894","#9a9a9a","#666666"
plt.rcParams.update({"font.size":8,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#bbbbbb",
  "axes.labelcolor":"#191919","xtick.color":T2,"ytick.color":T2,"lines.linewidth":1.6,"axes.grid":True,"grid.color":"#eeeeee","grid.linewidth":0.6,"savefig.dpi":300})
R="../results/"; F="../figs/"
def load(d): return [json.load(open(f)) for f in sorted(glob.glob(R+d+"/*.json"))]
def tfirst(L,k,idx=2,th=0.95):
    for r in L:
        if k in r and r[k][idx]>=th: return r["step"]
    return np.nan
main = load("main")
# ---- Fig1: example trajectory
D=[d for d in main if d["args"]["op"]=="add" and d["args"]["frac"]==0.45 and d["args"]["seed"]==0][0]; L=D["log"]
s=np.array([r["step"] for r in L])
fig,ax=plt.subplots(1,2,figsize=(6.8,2.3))
for k,c,lab in [("it",T2,"iterate $w_t$"),("ema0.999",B,"EMA ($\\beta$=0.999)"),("ex0.99_H1000",O,"forecast ($H$=1000)")]:
    ax[0].plot(s,[r[k][2] for r in L],color=c,label=lab)
ax[0].plot(s,[r["it"][0] for r in L],color=T2,ls=":",lw=1.2,label="iterate (train)")
ax[0].set_xlabel("step"); ax[0].set_ylabel("accuracy"); ax[0].legend(frameon=False,fontsize=7,loc="center right")
ax[0].set_title("Test accuracy (add, $f$=0.45)",fontsize=8)
for k,c,lab in [("it",T2,"iterate"),("ema0.999",B,"EMA"),("ex0.99_H1000",O,"forecast")]:
    ax[1].plot(s,[r[k][4] for r in L],color=c,label=lab)
ax[1].set_xlabel("step"); ax[1].set_ylabel("top-8 Fourier power fraction"); ax[1].set_title("Embedding Fourier concentration",fontsize=8)
ax[1].legend(frameon=False,fontsize=7)
for a_ in ax: a_.set_xlim(0, min(s.max(),6000))
plt.tight_layout(); plt.savefig(F+"fig1_example.pdf"); plt.close()
# ---- Fig2: lead vs signed horizon
rows=[]
for d in main:
    L=d["log"]; tg=tfirst(L,"it")
    if np.isnan(tg): continue
    for b in [0.99,0.999]:
        rows.append(dict(beta=b,H=-b/(1-b),lead=tg-tfirst(L,f"ema{b}"),op=d["args"]["op"]))
        for H in [100,250,500,1000,2000,4000]:
            t=tfirst(L,f"ex{b}_H{H}"); rows.append(dict(beta=b,H=H,lead=tg-t if not np.isnan(t) else np.nan,op=d["args"]["op"]))
lead=pd.DataFrame(rows); lead.to_csv(R+"lead_by_H.csv",index=False)
fig,ax=plt.subplots(figsize=(3.4,2.6))
xx=np.linspace(-1000,1000); ax.plot(xx,xx,color=G,ls="--",lw=1); ax.text(-950,-700,"lead = $H$",color=T2,fontsize=7)
for b,c in [(0.99,B),(0.999,O)]:
    g=lead[lead.beta==b].groupby("H").lead; m,sd,n=g.mean(),g.std(),g.count()
    ok=n>=0.5*n.max(); x=m.index[ok]
    ax.errorbar(x,m[ok],yerr=sd[ok],color=c,marker="o",ms=4,capsize=2,lw=1.6,label=f"$\\beta$={b}")
ax.axhline(0,color="#cccccc",lw=0.8); ax.set_xlim(-1100,2150)
ax.set_xlabel("signed horizon $H$ (steps; $H<0$ = EMA)"); ax.set_ylabel("lead over iterate (steps)")
ax.legend(frameon=False,fontsize=7,loc="upper left"); plt.tight_layout(); plt.savefig(F+"fig2_lead_vs_H.pdf"); plt.close()
# ---- Fig3: coherence + success fraction vs H
fig,ax=plt.subplots(1,2,figsize=(6.8,2.3))
for d in main:
    if d["args"]["op"]!="add" or d["args"]["seed"]!=0: continue
    L=d["log"]; tg=tfirst(L,"it"); f=d["args"]["frac"]
    x=[r["step"]/tg for r in L if r["coh"] is not None]; y=[r["coh"] for r in L if r["coh"] is not None]
    ax[0].plot(x,y,color={0.35:B,0.45:O,0.55:A}[f],lw=1.2,label=f"$f$={f}")
ax[0].axvline(1,color=G,ls="--",lw=1); ax[0].set_xlim(0,1.5)
ax[0].set_xlabel("step / $T_{grok}$"); ax[0].set_ylabel("cos(consecutive displacements)"); ax[0].legend(frameon=False,fontsize=7)
ax[0].set_title("Trajectory coherence (add)",fontsize=8)
for b,c in [(0.99,B),(0.999,O)]:
    sub=lead[(lead.beta==b)&(lead.H>0)&(lead.H<4000)].copy(); sub["eff"]=sub.lead/sub.H
    g=sub.groupby("H").eff; ax[1].errorbar(g.mean().index,g.mean(),yerr=g.std(),color=c,marker="o",ms=4,capsize=2,label=f"$\\beta$={b}")
ax[1].axhline(1,color=G,ls="--",lw=1); ax[1].set_xscale("log"); ax[1].set_xlabel("horizon $H$"); ax[1].set_ylabel("forecast efficiency (lead / $H$)"); ax[1].legend(frameon=False,fontsize=7)
ax[1].set_title("Efficiency decays with horizon",fontsize=8)
plt.tight_layout(); plt.savefig(F+"fig3_coherence.pdf"); plt.close()
print(lead.groupby(["beta","H"]).lead.agg(["count","mean","std"]).round(0))
