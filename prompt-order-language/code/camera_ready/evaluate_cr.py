import json, sys, time, argparse, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0,"$ROOT/src"); R="$ROOT/"; dev="cuda"
from vqvae import VQVAE, load
from ar import AR, make_orders, K, N
import clip_sal as C
from pytorch_fid.inception import InceptionV3
from scipy import linalg
ap=argparse.ArgumentParser(); ap.add_argument("--name",required=True); ap.add_argument("--order",required=True); ap.add_argument("--noposemb",action="store_true"); ap.add_argument("--reps",type=int,default=5); ap.add_argument("--temp",type=float,default=1.0); ap.add_argument("--tag",default=""); ap.add_argument("--samp_seed",type=int,default=0); ap.add_argument("--split",default="test")
a=ap.parse_args(); torch.manual_seed(a.samp_seed)
X,sp=load(); te=torch.tensor(sp[a.split]); tk=torch.from_numpy(np.load(R+"data/tokens.npy").astype(np.int64)); T=torch.from_numpy(np.load(R+"data/text_emb.npy")).float(); P=torch.from_numpy(np.load(R+"data/pred_sal.npy")).float()
perm_all=make_orders(a.order,P); caps=json.load(open(R+"data/captions.json"))
m=AR(noposemb=a.noposemb).to(dev); m.load_state_dict(torch.load(R+f"ckpt/ar_{a.name}.pt")); m.eval()
vq=VQVAE().to(dev); vq.load_state_dict(torch.load(R+"ckpt/vqvae.pt")); vq.eval()
res={"name":a.name,"split":a.split,"temp":a.temp,"samp_seed":a.samp_seed,"reps":a.reps}
with torch.no_grad():   # test NLL / acc (teacher-forced)
    x=torch.gather(tk[te],1,perm_all[te]).to(dev); lg=m(x,perm_all[te].to(dev),T[te].to(dev))
    res["test_nll"]=F.cross_entropy(lg.reshape(-1,K),x.reshape(-1)).item(); res["test_acc"]=(lg.argmax(-1)==x).float().mean().item()
# sampling: reps samples per test prompt
@torch.no_grad()
def sample(idx):
    B=len(idx); p=perm_all[idx].to(dev); t=T[idx].to(dev); toks=torch.zeros(B,N,dtype=torch.long,device=dev)
    for i in range(N):
        lg=m(toks,p,t)[:,i]; toks[:,i]=torch.multinomial(F.softmax(lg/a.temp,-1),1).squeeze(1)
    grid=torch.zeros(B,N,dtype=torch.long,device=dev); grid.scatter_(1,p,toks); return grid
t0=time.time(); imgs=[];ids=[]
for r in range(a.reps):
    for i in range(0,len(te),500):
        idx=te[i:i+500]; g=sample(idx)
        with torch.no_grad(): im=vq.decode_idx(g)
        imgs.append(((im.clamp(-1,1)+1)*127.5).round().byte().cpu()); ids.append(idx)
imgs=torch.cat(imgs); ids=torch.cat(ids); res["sample_sec_per_1000"]=(time.time()-t0)/len(imgs)*1000
# FID
inc=InceptionV3([3]).to(dev).eval(); fs=[]
with torch.no_grad():
    for i in range(0,len(imgs),250): fs.append(inc(F.interpolate(imgs[i:i+250].to(dev).float()/255,size=299,mode="bilinear",align_corners=False))[0].squeeze(-1).squeeze(-1).cpu().double())
f=torch.cat(fs).numpy(); mu,sg=f.mean(0),np.cov(f,rowvar=False); rr=np.load(R+"data/fid_real.npz")
cov,_=linalg.sqrtm(sg.dot(rr["sigma"]),disp=False); cov=cov.real if np.iscomplexobj(cov) else cov
res["fid"]=float(((mu-rr["mu"])**2).sum()+np.trace(sg)+np.trace(rr["sigma"])-2*np.trace(cov))
# CLIP score + attribute metrics
@torch.no_grad()
def clipimg(u8):
    out=[]
    for i in range(0,len(u8),250):
        x=u8[i:i+250].to(dev).float()/255; x=F.interpolate(x,size=224,mode="bicubic",align_corners=False).clamp(0,1); x=(x-C.mean)/C.std
        out.append(F.normalize(C.model.encode_image(x),dim=-1).cpu())
    return torch.cat(out)
E=clipimg(imgs); res["clip_score"]=100*(E*T[ids]).sum(-1).mean().item()
Y=torch.load(R+"data/attr_labels.pt")[ids]; probe=torch.nn.Linear(512,Y.shape[1]).to(dev); probe.load_state_dict(torch.load(R+"ckpt/attr_probe.pt"))
with torch.no_grad(): pr=(probe(E.to(dev)*10)>0).float().cpu()
names=json.load(open(R+"data/attr_names.json")); RELI=["smile","glasses","hat","beard","blond","male","female"]; ri=[names.index(n) for n in RELI]
res["attr_acc_all"]=(pr[:,ri]==Y[:,ri]).float().mean().item(); res["attr_recall_mentioned"]=((pr[:,ri]*Y[:,ri]).sum()/Y[:,ri].sum()).item()
res["attr_recall_by"]={n:float(((pr[:,j]*Y[:,j]).sum()/Y[:,j].sum().clamp(min=1)).item()) for j,n in enumerate(names)}
json.dump(res,open(R+f"logs/eval_{a.name}{a.tag}.json","w"),indent=1)
np.savez_compressed(R+f"logs/ps_eval_{a.name}{a.tag}.npz",ids=ids.numpy().astype(np.int32),pred=pr.numpy().astype(bool),clip=(100*(E*T[ids]).sum(-1)).numpy().astype(np.float16)); print(json.dumps({k:v for k,v in res.items() if k!="attr_recall_by"}))
# sample grid: first 8 prompts x 1 rep
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig,ax=plt.subplots(1,8,figsize=(16,2.4))
for j in range(8): ax[j].imshow(imgs[j].permute(1,2,0)); ax[j].axis("off")
plt.tight_layout(); plt.savefig(R+f"figs/samples_{a.name}{a.tag}.png",dpi=80)
