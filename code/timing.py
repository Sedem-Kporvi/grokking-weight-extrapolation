from common import *
for arch in ["mlp","tf"]:
    torch.manual_seed(0)
    Xtr,ytr,Xte,yte = make_data(frac=0.3)
    m = MLP() if arch=="mlp" else Transformer()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1.0, betas=(0.9,0.98))
    t=time.time()
    for s in range(1,4001):
        loss = nn.functional.cross_entropy(m(Xtr), ytr); opt.zero_grad(); loss.backward(); opt.step()
        if s%500==0: print(arch, s, acc_loss(m,Xtr,ytr)[0], acc_loss(m,Xte,yte)[0], f"{time.time()-t:.0f}s", flush=True)
        if arch=="tf" and s==500: break
