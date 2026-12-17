import json, glob, sys, numpy as np, pandas as pd
TH = 0.95
def t_first(L, key, idx=2, th=TH):
    for r in L:
        if key in r and r[key][idx] >= th: return r["step"]
    return np.nan
rows = []
for f in sorted(glob.glob(sys.argv[1] + "/*.json")):
    D = json.load(open(f)); a = D["args"]; L = D["log"]
    row = dict(op=a["op"], frac=a["frac"], seed=a["seed"], arch=a["arch"], bs=a["bs"],
               t_mem=t_first(L, "it", 0, 0.99), t_grok=t_first(L, "it"))
    for k in L[1]:
        if k.startswith("ema") or k.startswith("ex"): row["t_"+k] = t_first(L, k)
    rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(sys.argv[2], index=False)
print(df.groupby(["op","frac"]).agg(n=("seed","count"), grok=("t_grok", lambda x: x.notna().sum()), t_mem=("t_mem","mean"), t_grok=("t_grok","mean")).to_string())
