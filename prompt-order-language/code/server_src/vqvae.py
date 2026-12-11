import json, time, csv, sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
R="$ROOT/"
dev="cuda"; torch.manual_seed(42); np.random.seed(42)
K,D,BETA=512,64,0.25
EPOCHS=int(sys.argv[1]) if len(sys.argv)>1 and sys.argv[1].isdigit() else 30
class Res(nn.Module):
    def __init__(s,c): super().__init__(); s.f=nn.Sequential(nn.ReLU(),nn.Conv2d(c,c,3,padding=1),nn.ReLU(),nn.Conv2d(c,c,1))
    def forward(s,x): return x+s.f(x)
class VQ(nn.Module):
    def __init__(s,K,D,decay=0.99,eps=1e-5):
        super().__init__(); s.K,s.D,s.decay,s.eps=K,D,decay,eps
        s.register_buffer("emb",torch.randn(K,D)*0.1); s.register_buffer("cs",torch.ones(K)); s.register_buffer("ea",s.emb.clone())
    def forward(s,z):  # z [B,D,H,W]
        B,Dd,H,W=z.shape; f=z.permute(0,2,3,1).reshape(-1,Dd)
        d=f.pow(2).sum(1,keepdim=True)-2*f@s.emb.t()+s.emb.pow(2).sum(1)[None]
        idx=d.argmin(1); q=s.emb[idx]
        if s.training:
            with torch.no_grad():
                oh=F.one_hot(idx,s.K).float(); s.cs.mul_(s.decay).add_(oh.sum(0),alpha=1-s.decay)
                n=s.cs.sum(); cs=(s.cs+s.eps)/(n+s.K*s.eps)*n
                s.ea.mul_(s.decay).add_(oh.t()@f,alpha=1-s.decay); s.emb.copy_(s.ea/cs[:,None])
                # restart dead codes
                dead=s.cs<1e-3
                if dead.any():
                    r=f[torch.randint(0,f.shape[0],(int(dead.sum()),),device=f.device)]
                    s.emb[dead]=r; s.ea[dead]=r; s.cs[dead]=1.0
        loss=BETA*F.mse_loss(f,q.detach()); q=f+(q-f).detach()
        return q.view(B,H,W,Dd).permute(0,3,1,2), loss, idx.view(B,H*W)
class VQVAE(nn.Module):
    def __init__(s):
        super().__init__()
        c=128
        s.enc=nn.Sequential(nn.Conv2d(3,64,4,2,1),nn.ReLU(),nn.Conv2d(64,c,4,2,1),nn.ReLU(),nn.Conv2d(c,c,4,2,1),Res(c),Res(c),nn.ReLU(),nn.Conv2d(c,D,1))
        s.vq=VQ(K,D)
        s.dec=nn.Sequential(nn.Conv2d(D,c,3,padding=1),Res(c),Res(c),nn.ReLU(),nn.ConvTranspose2d(c,c,4,2,1),nn.ReLU(),nn.ConvTranspose2d(c,64,4,2,1),nn.ReLU(),nn.ConvTranspose2d(64,3,4,2,1),nn.Tanh())
    def encode(s,x): z=s.enc(x); return s.vq(z)
    def forward(s,x): q,l,i=s.encode(x); return s.dec(q),l,i
    def decode_idx(s,idx): B=idx.shape[0]; q=s.vq.emb[idx.long()].view(B,8,8,D).permute(0,3,1,2); return s.dec(q)
def load():
    X=torch.from_numpy(np.load(R+"data/images64.npy")).permute(0,3,1,2).contiguous()
    sp=json.load(open(R+"data/split.json")); return X,sp
if __name__=="__main__":
    X,sp=load(); tr,va=sp["train"],sp["val"]
    m=VQVAE().to(dev); opt=torch.optim.Adam(m.parameters(),2e-4)
    steps=EPOCHS*(len(tr)//128); sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
    f=lambda b:(b.to(dev).float()/127.5-1)
    log=open(R+"logs/vqvae.csv","w"); w=csv.writer(log); w.writerow(["epoch","train_mse","commit","val_mse","usage","sec"])
    for ep in range(EPOCHS):
        t0=time.time(); m.train(); perm=np.random.permutation(tr); tm=tc=0;n=0
        for i in range(0,len(perm)-127,128):
            x=f(X[perm[i:i+128]])
            if np.random.rand()<0.5: x=x.flip(3)
            xr,l,_=m(x); mse=F.mse_loss(xr,x); loss=mse+l
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tm+=mse.item(); tc+=l.item(); n+=1
        m.eval(); vm=0;used=set();k=0
        with torch.no_grad():
            for i in range(0,len(va),250):
                x=f(X[va[i:i+250]]); xr,_,idx=m(x); vm+=F.mse_loss(xr,x).item(); k+=1; used|=set(idx.unique().tolist())
        w.writerow([ep,tm/n,tc/n,vm/k,len(used),round(time.time()-t0,1)]); log.flush()
        print(f"ep{ep} train_mse {tm/n:.4f} commit {tc/n:.4f} val_mse {vm/k:.4f} used {len(used)}/{K} {time.time()-t0:.0f}s",flush=True)
        torch.save(m.state_dict(),R+"ckpt/vqvae.pt")
    # tokens for all images
    m.eval(); toks=[]
    with torch.no_grad():
        for i in range(0,len(X),500): toks.append(m.encode(f(X[i:i+500]))[2].cpu().numpy().astype(np.int16))
    np.save(R+"data/tokens.npy",np.concatenate(toks)); print("TOKENS_SAVED"); 
    # recon grid + usage
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    te=sp["test"][:16]; x=f(X[te]); 
    with torch.no_grad(): xr=m(x)[0]
    fig,ax=plt.subplots(2,16,figsize=(20,3.2))
    for j in range(16):
        ax[0,j].imshow(((x[j].cpu().permute(1,2,0)+1)/2).clamp(0,1)); ax[1,j].imshow(((xr[j].cpu().permute(1,2,0)+1)/2).clamp(0,1)); ax[0,j].axis("off"); ax[1,j].axis("off")
    plt.tight_layout(); plt.savefig(R+"figs/vqvae_recon.png",dpi=80)
    tk=np.load(R+"data/tokens.npy"); cnt=np.bincount(tk.ravel(),minlength=K); print("final usage",int((cnt>0).sum()),"/",K)
    te_mse=0
    with torch.no_grad():
        for i in range(0,1000,250): xx=f(X[sp["test"][i:i+250]]); te_mse+=F.mse_loss(m(xx)[0],xx).item()/4
    print("TEST_MSE",te_mse); print("VQ_DONE")
