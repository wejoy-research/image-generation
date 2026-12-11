"""Camera-ready version of ml_eval.py (language and decoding study). Same metrics and sampling as ml_eval.py, plus:
--split test|val       prompts from the test split (default) or the validation split (used to SELECT decoding settings)
--subset all|unseen    all prompts of the split, or only those whose English caption never occurs in the training split
--samp_seed            sampling stream (ml_eval.py always used 0)
--no_fid               skip FID (recall-only runs, e.g. many samples of the unseen-caption prompts)
--save_feats           also store the Inception features of every sample (paired bootstrap of FID differences)
Per-sample probe predictions, prompt ids and CLIP scores are always written to logs/ps_mleval_<name>_<tag>_<lang>.npz."""
import json, sys, time, argparse, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0,"$ROOT/src"); R="$ROOT/"; dev="cuda"
from vqvae import VQVAE, load
from ar import AR, K, N
import clip_sal as C
from pytorch_fid.inception import InceptionV3
from scipy import linalg
ap=argparse.ArgumentParser(); ap.add_argument("--name",required=True); ap.add_argument("--temp",type=float,default=1.0); ap.add_argument("--adapt",default=""); ap.add_argument("--tag",default="t1"); ap.add_argument("--reps",type=int,default=5); ap.add_argument("--langs",default="en,hi,bn")
ap.add_argument("--embfile",default="ml_text_emb.npy"); ap.add_argument("--split",default="test"); ap.add_argument("--subset",default="all"); ap.add_argument("--samp_seed",type=int,default=0)
ap.add_argument("--no_fid",action="store_true"); ap.add_argument("--save_feats",action="store_true")
a=ap.parse_args(); torch.manual_seed(a.samp_seed)
X,sp=load(); caps=json.load(open(R+"data/captions.json")); trc=set(caps[i] for i in sp["train"])
te=torch.tensor([i for i in sp[a.split] if a.subset=="all" or caps[i] not in trc])
tk=torch.from_numpy(np.load(R+"data/tokens.npy").astype(np.int64)); E=torch.from_numpy(np.load(R+"data/"+a.embfile)).float(); Ten=torch.from_numpy(np.load(R+"data/text_emb.npy")).float()
m=AR().to(dev); m.load_state_dict(torch.load(R+f"ckpt/ar_{a.name}.pt")); m.eval(); vq=VQVAE().to(dev); vq.load_state_dict(torch.load(R+"ckpt/vqvae.pt")); vq.eval()
perm=torch.arange(N).repeat(len(tk),1); inc=InceptionV3([3]).to(dev).eval(); rr=np.load(R+"data/fid_real.npz")
Y=torch.load(R+"data/attr_labels.pt"); names=json.load(open(R+"data/attr_names.json")); probe=torch.nn.Linear(512,Y.shape[1]).to(dev); probe.load_state_dict(torch.load(R+"ckpt/attr_probe.pt"))
RELI=["smile","glasses","hat","beard","blond","male","female"]; ri=[names.index(n) for n in RELI]
ad=[float(z) for z in a.adapt.split(",")] if a.adapt else None
@torch.no_grad()
def sample(idx,t):
    B=len(idx); toks=torch.zeros(B,N,dtype=torch.long,device=dev); Ts=[]
    for i in range(N):
        lg=m(toks,perm[idx].to(dev),t)[:,i]
        if ad:
            p=F.softmax(lg,-1); ent=-(p*torch.log(p+1e-12)).sum(-1); T=ad[0]*torch.exp(-ent/ad[1])+ad[2]; lg=lg/T[:,None]; Ts.append(T)
        else: lg=lg/a.temp
        toks[:,i]=torch.multinomial(F.softmax(lg,-1),1).squeeze(1)
    return toks, (torch.stack(Ts,1).mean().item() if Ts else a.temp)
out={"_meta":{"split":a.split,"subset":a.subset,"n_prompts":len(te),"reps":a.reps,"samp_seed":a.samp_seed,"temp":a.temp,"adapt":a.adapt,"embfile":a.embfile}}
for li,lang in enumerate(a.langs.split(",")):
    L={"en":0,"hi":1,"bn":2}[lang]; r={}
    with torch.no_grad():
        x=tk[te].to(dev); lg=m(x,perm[te].to(dev),E[L][te].to(dev)); p=F.softmax(lg,-1)
        r["nll"]=F.cross_entropy(lg.reshape(-1,K),x.reshape(-1)).item(); r["entropy"]=(-(p*torch.log(p+1e-12)).sum(-1)).mean().item(); r["acc"]=(lg.argmax(-1)==x).float().mean().item()
    imgs=[];ids=[];mT=[]
    for rep in range(a.reps):
        for i in range(0,len(te),500):
            idx=te[i:i+500]; g,mt=sample(idx,E[L][idx].to(dev)); mT.append(mt)
            with torch.no_grad(): im=vq.decode_idx(g)
            imgs.append(((im.clamp(-1,1)+1)*127.5).round().byte().cpu()); ids.append(idx)
    imgs=torch.cat(imgs); ids=torch.cat(ids); r["mean_T"]=float(np.mean(mT)); f=None
    if not a.no_fid:
        fs=[]
        with torch.no_grad():
            for i in range(0,len(imgs),250): fs.append(inc(F.interpolate(imgs[i:i+250].to(dev).float()/255,size=299,mode="bilinear",align_corners=False))[0].squeeze(-1).squeeze(-1).cpu().double())
        f=torch.cat(fs).numpy(); mu,sg=f.mean(0),np.cov(f,rowvar=False); cov,_=linalg.sqrtm(sg.dot(rr["sigma"]),disp=False); cov=cov.real if np.iscomplexobj(cov) else cov
        r["fid"]=float(((mu-rr["mu"])**2).sum()+np.trace(sg)+np.trace(rr["sigma"])-2*np.trace(cov))
    with torch.no_grad():
        es=[]
        for i in range(0,len(imgs),250):
            xx=F.interpolate(imgs[i:i+250].to(dev).float()/255,size=224,mode="bicubic",align_corners=False).clamp(0,1); xx=(xx-C.mean)/C.std; es.append(F.normalize(C.model.encode_image(xx),dim=-1).cpu())
        Em=torch.cat(es); cl=100*(Em*Ten[ids]).sum(-1); r["clip_score_en"]=cl.mean().item()
        pr=(probe(Em.to(dev)*10)>0).float().cpu(); Yi=Y[ids]
    r["attr_recall"]=((pr[:,ri]*Yi[:,ri]).sum()/Yi[:,ri].sum()).item(); r["attr_acc"]=(pr[:,ri]==Yi[:,ri]).float().mean().item()
    r["attr_recall_by"]={n:float(((pr[:,j]*Yi[:,j]).sum()/Yi[:,j].sum().clamp(min=1)).item()) for j,n in enumerate(names) if n in RELI}
    r["attr_recall_macro"]=float(np.mean([r["attr_recall_by"][n] for n in RELI]))
    sv=dict(ids=ids.numpy().astype(np.int32),pred=pr.numpy().astype(bool),clip=cl.numpy().astype(np.float16))
    if a.save_feats and f is not None: sv["inc"]=f.astype(np.float32)
    np.savez_compressed(R+f"logs/ps_mleval_{a.name}_{a.tag}_{lang}.npz",**sv)
    out[lang]=r; print(a.name,a.tag,lang,{k:(round(v,4) if not isinstance(v,dict) else "") for k,v in r.items()},flush=True)
json.dump(out,open(R+f"logs/mleval_{a.name}_{a.tag}.json","w"),indent=1)
