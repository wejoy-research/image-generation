import json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
R="$ROOT/"; dev="cuda"; torch.manual_seed(42)
T=torch.from_numpy(np.load(R+"data/text_emb.npy")).float(); S=torch.from_numpy(np.load(R+"data/saliency.npy")).float()
sp=json.load(open(R+"data/split.json")); tr,va,te=[torch.tensor(sp[k]) for k in ("train","val","test")]
def corr(a,b): a=a-a.mean(1,keepdim=True); b=b-b.mean(1,keepdim=True); return (a*b).sum(1)/(a.norm(dim=1)*b.norm(dim=1)+1e-8)
g=nn.Sequential(nn.Linear(512,512),nn.ReLU(),nn.Dropout(0.1),nn.Linear(512,64)).to(dev)
opt=torch.optim.AdamW(g.parameters(),1e-3,weight_decay=1e-2); Tt,St=T[tr].to(dev),S[tr].to(dev); best=(-1,None)
for ep in range(60):
    g.train(); p=torch.randperm(len(Tt),device=dev)
    for i in range(0,len(p),256):
        b=p[i:i+256]; loss=F.mse_loss(g(Tt[b]),St[b]); opt.zero_grad(); loss.backward(); opt.step()
    g.eval()
    with torch.no_grad(): c=corr(g(T[va].to(dev)),S[va].to(dev)).mean().item()
    if c>best[0]: best=(c,{k:v.clone() for k,v in g.state_dict().items()})
g.load_state_dict(best[1]); g.eval()
with torch.no_grad(): P=g(T.to(dev)).cpu()
mean_map=S[tr].mean(0,keepdim=True).expand(len(va),64)
print("val pearson: head %.3f | constant mean-map baseline %.3f"%(corr(P[va],S[va]).mean(),corr(mean_map,S[va]).mean()))
print("test pearson head %.3f"%corr(P[te],S[te]).mean())
# order variability across test prompts: mean pairwise Spearman between predicted maps (rank corr), vs target maps
def spear(A):
    r=A.argsort(1).argsort(1).float(); r=r-r.mean(1,keepdim=True); r=r/r.norm(dim=1,keepdim=True); C=r@r.t(); n=len(A); return ((C.sum()-n)/(n*(n-1))).item()
print("mean pairwise Spearman among test orders: predicted %.3f | clip target %.3f"%(spear(P[te]),spear(S[te])))
print("fraction of variance in predicted maps explained by the mean map: %.3f"%(1-((P[tr]-P[tr].mean(0))**2).sum()/((P[tr])**2).sum()))
np.save(R+"data/pred_sal.npy",P.numpy()); torch.save(g.state_dict(),R+"ckpt/sal_head.pt"); print("HEAD_DONE")
