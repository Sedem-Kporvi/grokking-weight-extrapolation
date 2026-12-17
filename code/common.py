import torch, torch.nn as nn, numpy as np, math, time
torch.set_num_threads(1)

def make_data(p=97, op="add", frac=0.3, seed=0):
    a, b = torch.meshgrid(torch.arange(p), torch.arange(p), indexing="ij")
    a, b = a.flatten(), b.flatten()
    if op == "add": y = (a + b) % p
    elif op == "sub": y = (a - b) % p
    elif op == "mul": y = (a * b) % p
    elif op == "sq": y = (a*a + b*b) % p
    elif op == "div":
        keep = b != 0; a, b = a[keep], b[keep]
        inv = torch.tensor([pow(int(x), p-2, p) for x in b])
        y = (a * inv) % p
    X = torch.stack([a, b], 1)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(X), generator=g)
    n = int(frac * len(X))
    tr, te = perm[:n], perm[n:]
    return X[tr], y[tr], X[te], y[te]

class MLP(nn.Module):
    def __init__(self, p=97, d=128, h=256):
        super().__init__()
        self.emb = nn.Embedding(p, d)
        self.l1 = nn.Linear(2*d, h)
        self.l2 = nn.Linear(h, p)
    def forward(self, x):
        e = self.emb(x).flatten(1)
        return self.l2(torch.relu(self.l1(e)))

class Transformer(nn.Module):
    def __init__(self, p=97, d=128, heads=4, layers=1):
        super().__init__()
        self.emb = nn.Embedding(p+1, d)
        self.pos = nn.Parameter(torch.randn(3, d)*0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4*d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Linear(d, p)
        self.p = p
    def forward(self, x):
        eq = torch.full((x.shape[0],1), self.p, dtype=x.dtype)
        h = self.emb(torch.cat([x, eq],1)) + self.pos
        return self.out(self.enc(h)[:, -1])

@torch.no_grad()
def acc_loss(model, X, y):
    out = model(X)
    return (out.argmax(1)==y).float().mean().item(), nn.functional.cross_entropy(out, y).item()
