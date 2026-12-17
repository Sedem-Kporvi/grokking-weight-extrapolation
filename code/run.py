import argparse, json, copy, os
from common import *
ap = argparse.ArgumentParser()
ap.add_argument("--arch", default="mlp"); ap.add_argument("--op", default="add")
ap.add_argument("--frac", type=float, default=0.4); ap.add_argument("--wd", type=float, default=1.0)
ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--steps", type=int, default=10000); ap.add_argument("--bs", type=int, default=0)
ap.add_argument("--every", type=int, default=50); ap.add_argument("--opt", default="adamw")
ap.add_argument("--p", type=int, default=97); ap.add_argument("--out", required=True)
a = ap.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed)
Xtr,ytr,Xte,yte = make_data(a.p, a.op, a.frac, a.seed)
m = MLP(a.p) if a.arch=="mlp" else Transformer(a.p)
if a.opt=="adamw": opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9,0.98))
else: opt = torch.optim.SGD(m.parameters(), lr=a.lr, momentum=0.9, weight_decay=a.wd)
BETAS = [0.9, 0.99, 0.999]
vec = lambda mod: torch.nn.utils.parameters_to_vector(mod.parameters()).detach().clone()
emas = {b: vec(m) for b in BETAS}
probe = copy.deepcopy(m)
def ev(v):
    torch.nn.utils.vector_to_parameters(v, probe.parameters())
    tr = acc_loss(probe, Xtr, ytr); te = acc_loss(probe, Xte, yte)
    return [tr[0], tr[1], te[0], te[1]]
log = []
g = torch.Generator().manual_seed(a.seed+1000)
for s in range(1, a.steps+1):
    if a.bs:
        idx = torch.randint(0, len(Xtr), (a.bs,), generator=g); xb, yb = Xtr[idx], ytr[idx]
    else: xb, yb = Xtr, ytr
    loss = nn.functional.cross_entropy(m(xb), yb); opt.zero_grad(); loss.backward(); opt.step()
    w = vec(m)
    for b in BETAS: emas[b].mul_(b).add_(w, alpha=1-b)
    if s % a.every == 0 or s == 1:
        rec = {"step": s, "it": ev(w), "wnorm": w.norm().item()}
        for b in BETAS:
            rec[f"ema{b}"] = ev(emas[b])
            for al in [1.0, 4.0]:
                rec[f"ex{b}_{al}"] = ev(w + al*(w - emas[b]))
        log.append(rec)
json.dump({"args": vars(a), "log": log}, open(a.out, "w"))
