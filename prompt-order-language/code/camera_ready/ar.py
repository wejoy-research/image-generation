import json, sys, time, csv, math, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
R="$ROOT/"; dev="cuda"; K=512; N=64
ap=argparse.ArgumentParser(); ap.add_argument("--order",required=True); ap.add_argument("--epochs",type=int,default=50); ap.add_argument("--seed",type=int,default=42)
ap.add_argument("--noposemb",action="store_true"); ap.add_argument("--tag",default="")
def make_orders(kind,sal,seed_perm=1234):
    n=len(sal)
    if kind=="raster": return torch.arange(N).repeat(n,1)
    if kind=="random": return torch.randperm(N,generator=torch.Generator().manual_seed(seed_perm)).repeat(n,1)
    if kind=="centre":
        yy,xx=np.divmod(np.arange(N),8); d=(yy-3.5)**2+(xx-3.5)**2+1e-3*np.arange(N)/N; return torch.from_numpy(np.argsort(d)).repeat(n,1)
    if kind=="pfirst": return torch.argsort(sal,dim=1,descending=True,stable=True)
    if kind=="plast": return torch.argsort(sal,dim=1,descending=False,stable=True)
    if kind in ("prand","prand_dyn"):  # per-example random permutation (maximal order variability, unrelated to the prompt); fixed per example
        return torch.argsort(torch.rand(n,N,generator=torch.Generator().manual_seed(seed_perm+1)),dim=1)
    if kind=="pshuf2":  # second, independent shuffle pairing (seed 8) to measure the variance due to the pairing
        pi=torch.randperm(n,generator=torch.Generator().manual_seed(8)); return torch.argsort(sal[pi],dim=1,descending=True,stable=True)
    if kind=="pshuf":  # same order distribution as prompt-first, but paired with the WRONG prompt (relevance control)
        pi=torch.randperm(n,generator=torch.Generator().manual_seed(7)); return torch.argsort(sal[pi],dim=1,descending=True,stable=True)
    if kind.startswith("kord"):  # K distinct fixed random permutations assigned to images uniformly at random (variability sweep)
        K_=int(kind[4:]); g=torch.Generator().manual_seed(seed_perm+2); perms=torch.argsort(torch.rand(K_,N,generator=g),dim=1); return perms[torch.randint(0,K_,(n,),generator=g)]
    if kind=="mfirst":  # ONE fixed order: cells sorted by the MEAN predicted relevance over all prompts (text-independent relevance prior)
        return torch.argsort(sal.mean(0,keepdim=True),dim=1,descending=True,stable=True).repeat(n,1)
    if kind=="pshufl":  # prompt-LAST order of a randomly paired other prompt (control for prompt-last; pairing seed 7)
        pi=torch.randperm(n,generator=torch.Generator().manual_seed(7)); return torch.argsort(sal[pi],dim=1,descending=False,stable=True)
    # camera-ready: CAPTION-level shuffled controls. The pairing is a random derangement of the distinct captions (all splits), so every image with
    # caption c gets the prompt-first (or prompt-last) order of the same other caption sigma(c): one order per caption, exactly as under prompt-first.
    if kind in ("pshufc","pshuflc"):
        return torch.argsort(sal[caption_pairing(n)],dim=1,descending=(kind=="pshufc"),stable=True)
    raise ValueError(kind)
def caption_pairing(n,seed=7):
    caps=json.load(open(R+"data/captions.json"))[:n]; uniq=sorted(set(caps)); cid={c:i for i,c in enumerate(uniq)}
    o=torch.randperm(len(uniq),generator=torch.Generator().manual_seed(seed)); nxt=torch.empty(len(uniq),dtype=torch.long); nxt[o]=o.roll(-1)  # random cyclic derangement
    rep=torch.full((len(uniq),),-1,dtype=torch.long)
    for i,c in enumerate(caps):
        if rep[cid[c]]<0: rep[cid[c]]=i
    ci=torch.tensor([cid[c] for c in caps]); return rep[nxt[ci]]   # for image i: index of an image whose caption is sigma(caption(i))
class AR(nn.Module):
    def __init__(s,d=int(__import__('os').environ.get('AR_D',128)),L=int(__import__('os').environ.get('AR_L',4)),H=int(__import__('os').environ.get('AR_H',4)),ff=int(__import__('os').environ.get('AR_FF',512)),dr=0.1,noposemb=False):
        super().__init__(); s.noposemb=noposemb
        s.tok=nn.Embedding(K+1,d); s.cell=nn.Embedding(N,d); s.step=nn.Embedding(N+1,d); s.txt=nn.Linear(512,d)
        s.dbl=__import__('os').environ.get('AR_DBL','0')=='1'
        if s.dbl: s.pcell=nn.Embedding(N+1,d)   # own-cell embedding of the previous token (sigma-GPT-style double position encoding); index N = start symbol
        l=nn.TransformerEncoderLayer(d,H,ff,dr,batch_first=True,norm_first=True,activation="gelu"); s.tf=nn.TransformerEncoder(l,L); s.ln=nn.LayerNorm(d); s.out=nn.Linear(d,K)
        s.register_buffer("mask",torch.triu(torch.ones(N+1,N+1,dtype=torch.bool),1))
    def forward(s,tokens_ordered,perm,t):  # tokens_ordered [B,N] in generation order; perm [B,N] cell ids; t [B,512]
        B=tokens_ordered.shape[0]; prev=torch.cat([torch.full((B,1),K,device=tokens_ordered.device),tokens_ordered[:,:-1]],1)
        x=s.tok(prev)+s.step(torch.arange(N,device=prev.device))[None]
        if not s.noposemb: x=x+s.cell(perm)
        if s.dbl: x=x+s.pcell(torch.cat([torch.full((B,1),N,device=perm.device,dtype=perm.dtype),perm[:,:-1]],1))
        x=torch.cat([s.txt(t)[:,None],x],1); h=s.tf(x,mask=s.mask)[:,1:]; return s.out(s.ln(h))
if __name__=="__main__":
    a=ap.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed)
    tk=torch.from_numpy(np.load(R+"data/tokens.npy").astype(np.int64)); T=torch.from_numpy(np.load(R+"data/text_emb.npy")).float(); P=torch.from_numpy(np.load(R+"data/pred_sal.npy")).float()
    sp=json.load(open(R+"data/split.json")); tr,va=torch.tensor(sp["train"]),torch.tensor(sp["val"])
    perm=make_orders(a.order,P); name=a.order+a.tag+f"_s{a.seed}"
    m=AR(noposemb=a.noposemb).to(dev); print("params",sum(p.numel() for p in m.parameters())/1e6,"M",flush=True)
    opt=torch.optim.AdamW(m.parameters(),3e-4,weight_decay=0.01); bs=128; spe=len(tr)//bs; tot=a.epochs*spe
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda i:min(1,(i+1)/200)*0.5*(1+math.cos(math.pi*i/tot)))
    tk,T,perm=tk.to(dev),T.to(dev),perm.to(dev); log=open(R+f"logs/ar_{name}.csv","w"); w=csv.writer(log); w.writerow(["epoch","train_nll","val_nll","val_acc","sec"])
    def batch(idx,train=False):
        p=torch.argsort(torch.rand(len(idx),N,device=dev),dim=1) if (train and a.order=="prand_dyn") else perm[idx]; return torch.gather(tk[idx],1,p),p,T[idx]
    for ep in range(a.epochs):
        t0=time.time(); m.train(); pr=tr[torch.randperm(len(tr))].to(dev); tl=0
        for i in range(spe):
            x,p,t=batch(pr[i*bs:(i+1)*bs],train=True); loss=F.cross_entropy(m(x,p,t).reshape(-1,K),x.reshape(-1))
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step(); sched.step(); tl+=loss.item()
        m.eval(); vl=va_acc=0
        with torch.no_grad():
            for i in range(0,len(va),500):
                x,p,t=batch(va[i:i+500].to(dev)); lg=m(x,p,t); vl+=F.cross_entropy(lg.reshape(-1,K),x.reshape(-1),reduction="sum").item(); va_acc+=(lg.argmax(-1)==x).sum().item()
        vl/=len(va)*N; va_acc/=len(va)*N; w.writerow([ep,tl/spe,vl,va_acc,round(time.time()-t0,1)]); log.flush()
        print(f"{name} ep{ep} train {tl/spe:.4f} val_nll {vl:.4f} acc {va_acc:.4f} {time.time()-t0:.0f}s",flush=True)
    torch.save(m.state_dict(),R+f"ckpt/ar_{name}.pt"); print("AR_DONE")
