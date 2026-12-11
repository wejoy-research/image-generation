import json, sys, time, csv, math, argparse, numpy as np, torch, torch.nn.functional as F, torch.nn as nn
sys.path.insert(0,"$ROOT/src"); R="$ROOT/"; dev="cuda"
from ar import AR, K, N
ap=argparse.ArgumentParser(); ap.add_argument("--mode",required=True,choices=["en","mixed","hi","bn","null"]); ap.add_argument("--epochs",type=int,default=50); ap.add_argument("--seed",type=int,default=42); ap.add_argument("--tag",default=""); ap.add_argument("--train_subset",default="all",choices=["all","disjoint"]); a=ap.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed)
tk=torch.from_numpy(np.load(R+"data/tokens.npy").astype(np.int64)).to(dev); E=torch.from_numpy(np.load(R+"data/ml_text_emb.npy")).float().to(dev)  # [3,30000,512]
sp=json.load(open(R+"data/split.json"))
if a.train_subset=="disjoint":  # camera-ready: drop every training image whose caption occurs in the TEST split (caption-disjoint training set)
    caps=json.load(open(R+"data/captions.json")); tec=set(caps[i] for i in sp["test"]); sp["train"]=[i for i in sp["train"] if caps[i] not in tec]; print("caption-disjoint train size",len(sp["train"]),flush=True)
tr,va=torch.tensor(sp["train"]),torch.tensor(sp["val"])
perm=torch.arange(N).repeat(len(tk),1).to(dev); name=f"ml_{a.mode}{a.tag}_s{a.seed}"
m=AR().to(dev); opt=torch.optim.AdamW(m.parameters(),3e-4,weight_decay=0.01); bs=128; spe=len(tr)//bs; tot=a.epochs*spe
sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda i:min(1,(i+1)/200)*0.5*(1+math.cos(math.pi*i/tot)))
log=open(R+f"logs/ar_{name}.csv","w"); w=csv.writer(log); w.writerow(["epoch","train_nll","val_nll_en","val_nll_hi","val_nll_bn"])
def txt(idx):
    if a.mode=="null": return torch.zeros(len(idx),512,device=dev)
    if a.mode=="en": return E[0][idx]
    if a.mode=="hi": return E[1][idx]
    if a.mode=="bn": return E[2][idx]
    l=torch.randint(0,3,(len(idx),),device=dev); return E[l,idx]
for ep in range(a.epochs):
    m.train(); pr=tr[torch.randperm(len(tr))].to(dev); tl=0
    for i in range(spe):
        idx=pr[i*bs:(i+1)*bs]; x=tk[idx]; loss=F.cross_entropy(m(x,perm[idx],txt(idx)).reshape(-1,K),x.reshape(-1))
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step(); sched.step(); tl+=loss.item()
    m.eval(); v=[]
    with torch.no_grad():
        idx=va.to(dev); x=tk[idx]
        for l in range(3): v.append(F.cross_entropy(m(x,perm[idx],E[l][idx]*(0.0 if a.mode=="null" else 1.0)).reshape(-1,K),x.reshape(-1)).item())
    w.writerow([ep,tl/spe]+v); log.flush(); print(name,ep,round(tl/spe,4),[round(z,4) for z in v],flush=True)
torch.save(m.state_dict(),R+f"ckpt/ar_{name}.pt"); print("AR_DONE")
