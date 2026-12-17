import pandas as pd
df=pd.read_csv("../results/main_stats.csv")
rows=[]
for (op,f),g in df.groupby(["op","frac"]):
    sym={"add":"$+$","sub":"$-$","mul":"$\\times$","div":"$\\div$"}[op]
    rows.append(f"{sym} & {f} & {g.tg.mean():.0f} & {g.lead500.mean():.0f} $\\pm$ {g.lead500.std():.0f} & {g.lead1000.mean():.0f} $\\pm$ {g.lead1000.std():.0f} & {100*g.rel1000.mean():.1f}\\% & {g.coh.mean():.3f} \\\\")
s=open("../paper.tex").read().replace("%MAINTABLE%","\n".join(rows))
open("../paper.tex","w").write(s); print("\n".join(rows[:3]))
