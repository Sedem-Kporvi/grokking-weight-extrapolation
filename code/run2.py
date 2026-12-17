import argparse, json, copy
from common import *
ap = argparse.ArgumentParser()
ap.add_argument("--arch", default="mlp"); ap.add_argument("--op", default="add")
ap.add_argument("--frac", type=float, default=0.4); ap.add_argument("--wd", type=float, default=1.0)
ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--steps", type=int, default=12000); ap.add_argument("--bs", type=int, default=0)
ap.add_argument("--every", type=int, default=50); ap.add_argument("--p", type=int, default=97)
# intervention: every K steps, jump w <- w + J*v (v from EMA beta 0.99)
ap.add_argument("--jumpK", type=int, default=0); ap.add_argument("--jumpH", type=float, default=0)
ap.add_argument("--grokfast", type=float, default=0)  # lambda for Grokfast-EMA (alpha=0.98)
ap.add_argument("--relH", type=int, default=0)
ap.add_argument("--stop_after_grok", type=int, default=1)
ap.add_argument("--out", required=True)
a = ap.parse_args()
torch.manual_seed(a.seed)
Xtr,ytr,Xte,yte = make_data(a.p, a.op, a.frac, a.seed)
m = MLP(a.p) if a.arch=="mlp" else Transformer(a.p)
opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9,0.98))
P2V = torch.nn.utils.parameters_to_vector; V2P = torch.nn.utils.vector_to_parameters
vec = lambda mod: P2V(mod.parameters()).detach().clone()
BETAS = [0.99, 0.999]; HS = [100, 250, 500, 1000, 2000, 4000]
emas = {b: vec(m) for b in BETAS}; ema_noncorr = {}
probe = copy.deepcopy(m)
def fourier_conc(emb, p, k=8):
    E = emb[:p].detach()
    F = torch.fft.rfft(E - E.mean(0), dim=0).abs().pow(2).sum(1)[1:]
    return (F.sort(descending=True).values[:k].sum()/F.sum()).item()
def ev(v):
    V2P(v, probe.parameters())
    tr = acc_loss(probe, Xtr, ytr); te = acc_loss(probe, Xte, yte)
    return [round(tr[0],4), round(tr[1],5), round(te[0],4), round(te[1],5), round(fourier_conc(probe.emb.weight, a.p),4)]
gf = None; log = []; g = torch.Generator().manual_seed(a.seed+1000); grok_at=None
prev_w = vec(m); prev_d = None
for s in range(1, a.steps+1):
    if a.bs: idx = torch.randint(0, len(Xtr), (a.bs,), generator=g); xb, yb = Xtr[idx], ytr[idx]
    else: xb, yb = Xtr, ytr
    loss = nn.functional.cross_entropy(m(xb), yb); opt.zero_grad(); loss.backward()
    if a.grokfast:
        grads = [p.grad for p in m.parameters()]
        if gf is None: gf = [g_.detach().clone() for g_ in grads]
        for gi, g_ in zip(gf, grads): gi.mul_(0.98).add_(g_.detach(), alpha=0.02); g_.add_(gi, alpha=a.grokfast)
    opt.step()
    w = vec(m)
    for b in BETAS: emas[b].mul_(b).add_(w, alpha=1-b)
    if a.jumpK and s % a.jumpK == 0 and s > 1000:
        b = 0.99; vel = (w - emas[b]) * (1-b)/b
        w = w + a.jumpH*vel; V2P(w, m.parameters())
        emas[0.99] = emas[0.99] + a.jumpH*vel; emas[0.999] = emas[0.999] + a.jumpH*vel
    if s % a.every == 0 or s == 1:
        d = w - prev_w; coh = (torch.dot(d, prev_d)/(d.norm()*prev_d.norm()+1e-12)).item() if prev_d is not None else None
        prev_d = d; prev_w = w.clone()
        rec = {"step": s, "it": ev(w), "wnorm": w.norm().item(), "coh": coh}
        if a.relH:
            vel = (w - emas[0.99]) * 0.01/0.99
            for kap in [0.1, 0.2, 0.3, 0.5, 0.75, 1.0]: rec[f"rel{kap}"] = ev(w + kap*s*vel)
        elif not a.jumpK and not a.grokfast:
            for b in BETAS:
                rec[f"ema{b}"] = ev(emas[b])
                vel = (w - emas[b]) * (1-b)/b
                rec[f"vnorm{b}"] = vel.norm().item()
                for H in HS: rec[f"ex{b}_H{H}"] = ev(w + H*vel)
        log.append(rec)
        if grok_at is None and rec["it"][2] >= 0.95: grok_at = s
        if a.stop_after_grok and grok_at and s >= grok_at + 1500: break
json.dump({"args": vars(a), "grok_at": grok_at, "log": log}, open(a.out, "w"))
