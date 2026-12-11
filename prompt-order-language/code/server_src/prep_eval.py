# real-image FID stats + caption-derived attribute probe (trained on VQ reconstructions of train images)
import json, re, sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0,R:="$ROOT/src"); R="$ROOT/"
from vqvae import VQVAE, load
import clip_sal as C
from pytorch_fid.inception import InceptionV3
from scipy import linalg
dev="cuda"
ATTR={"smile":r"\bsmil","glasses":r"glasses","hat":r"\bhat\b|\bcap\b","beard":r"beard|mustache","blond":r"blond","male":r"\bman\b","female":r"\bwoman\b","necklace":r"necklace","earrings":r"earring","tie":r"\btie\b"}
caps=json.load(open(R+"data/captions.json")); Y=torch.tensor([[1.0 if re.search(p,c.lower()) else 0.0 for p in ATTR.values()] for c in caps])
json.dump(list(ATTR.keys()),open(R+"data/attr_names.json","w")); torch.save(Y,R+"data/attr_labels.pt")
print("attr prevalence",dict(zip(ATTR.keys(),Y.mean(0).round(decimals=3).tolist())))
X,sp=load(); vq=VQVAE().to(dev); vq.load_state_dict(torch.load(R+"ckpt/vqvae.pt")); vq.eval()
inc=InceptionV3([3]).to(dev).eval()
@torch.no_grad()
def inc_feats(u8):  # uint8 [B,3,64,64]
    x=F.interpolate(u8.float().to(dev)/255,size=299,mode="bilinear",align_corners=False); return inc(x)[0].squeeze(-1).squeeze(-1).cpu().double()
def stats(f): f=f.numpy(); return f.mean(0),np.cov(f,rowvar=False)
tr=sp["train"]; real=torch.cat([inc_feats(X[tr[i:i+250]]) for i in range(0,10000,250)])
mu,sg=stats(real); np.savez(R+"data/fid_real.npz",mu=mu,sigma=sg); print("fid stats saved",real.shape)
# probe on CLIP features of reconstructions
@torch.no_grad()
def recon_u8(idx):
    x=X[idx].to(dev).float()/127.5-1; r=vq(x)[0]; return ((r.clamp(-1,1)+1)*127.5).round().byte().cpu()
@torch.no_grad()
def clipimg(u8):
    out=[]
    for i in range(0,len(u8),250):
        x=u8[i:i+250].to(dev).float()/255; x=F.interpolate(x,size=224,mode="bicubic",align_corners=False).clamp(0,1); x=(x-C.mean)/C.std
        out.append(F.normalize(C.model.encode_image(x),dim=-1).cpu())
    return torch.cat(out)
Ftr=torch.cat([clipimg(recon_u8(tr[i:i+1000])) for i in range(0,len(tr),1000)]); Ytr=Y[tr]
Fte=clipimg(recon_u8(sp["test"])); Yte=Y[sp["test"]]
probe=nn.Linear(512,len(ATTR)).to(dev); opt=torch.optim.Adam(probe.parameters(),1e-2)
for ep in range(300):
    loss=F.binary_cross_entropy_with_logits(probe(Ftr.to(dev)*10),Ytr.to(dev)); opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad(): pr=(probe(Fte.to(dev)*10)>0).float().cpu()
acc=(pr==Yte).float().mean(0); rec=((pr*Yte).sum(0)/Yte.sum(0).clamp(min=1))
print("probe test acc",dict(zip(ATTR.keys(),acc.round(decimals=3).tolist()))); print("probe test recall",dict(zip(ATTR.keys(),rec.round(decimals=3).tolist())))
torch.save(probe.state_dict(),R+"ckpt/attr_probe.pt"); print("PREP_EVAL_DONE")
