import json, glob, re, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
exec(open("make_figs.py").read().split("main = load")[0])
rows=[]
for f in glob.glob(R+"interv/*.json")+glob.glob(R+"main/mlp_add_f0.45_*")+glob.glob(R+"main/mlp_mul_f0.45_*"):
    D=json.load(open(f)); a=D["args"]; L=D["log"]
    if a.get("jumpK"): m=f"jump J={int(a['jumpH'])}"
    elif a.get("grokfast"): m=f"Grokfast λ={a['grokfast']:g}"
    else: m="baseline"
    rows.append(dict(op=a["op"],seed=a["seed"],method=m,t=D["grok_at"] if D["grok_at"] else np.nan,
                     final_test=L[-1]["it"][2], final_train=L[-1]["it"][0]))
df=pd.DataFrame(rows); df.to_csv(R+"interventions.csv",index=False)
order=["baseline","jump J=100","jump J=300","jump J=1000","Grokfast λ=0.5","Grokfast λ=1","Grokfast λ=2","Grokfast λ=5"]
order=[o for o in order if o in set(df.method)]
summ=df.groupby(["method","op"]).agg(n=("t","size"),grok=("t",lambda x:x.notna().sum()),mean=("t","mean"),sd=("t","std")).reset_index()
print(summ.to_string())
fig,ax=plt.subplots(figsize=(6.8,2.4))
for j,(op,c) in enumerate([("add",B),("mul",O)]):
    for i,mth in enumerate(order):
        q=df[(df.method==mth)&(df.op==op)]; y=q.t.values; x=i+(j-0.5)*0.28
        ok=~np.isnan(y)
        ax.scatter(np.full(ok.sum(),x)+np.random.default_rng(i).uniform(-0.05,0.05,ok.sum()),y[ok],s=12,color=c,edgecolor="white",linewidth=0.5,label=("addition" if op=="add" else "multiplication") if i==0 else None)
        if ok.any(): ax.plot([x-0.1,x+0.1],[np.mean(y[ok])]*2,color="#191919",lw=1.4)
        if (~ok).all() and j==0: ax.text(i,2400,"0/6 runs grokked\nwithin 15k steps",ha="center",va="center",fontsize=6.5,color=T2)
ax.set_xticks(range(len(order))); ax.set_xticklabels(order,fontsize=7,rotation=15)
ax.set_ylabel("steps to 95% test acc."); ax.legend(frameon=False,fontsize=7,loc="upper left"); ax.set_ylim(0,4800)
plt.tight_layout(); plt.savefig(F+"fig5_interv.pdf"); plt.close()
