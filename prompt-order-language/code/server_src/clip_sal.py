import json, sys, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, open_clip
R="$ROOT/"; dev="cuda"
N=int(sys.argv[1]) if len(sys.argv)>1 and sys.argv[1].isdigit() else 30000
model,_,_=open_clip.create_model_and_transforms("ViT-B-16-quickgelu",pretrained="openai"); model=model.to(dev).eval().float()
tok=open_clip.get_tokenizer("ViT-B-16-quickgelu"); V=model.visual
mean=torch.tensor([0.48145466,0.4578275,0.40821073],device=dev).view(1,3,1,1); std=torch.tensor([0.26862954,0.26130258,0.27577711],device=dev).view(1,3,1,1)
@torch.no_grad()
def dense(img):  # img uint8 [B,3,64,64] -> [B,196,512] MaskCLIP dense features
    x=(img.float()/255); x=F.interpolate(x,size=224,mode="bicubic",align_corners=False).clamp(0,1); x=(x-mean)/std
    x=V.conv1(x); x=x.reshape(x.shape[0],x.shape[1],-1).permute(0,2,1)
    cls=V.class_embedding.to(x.dtype)+torch.zeros(x.shape[0],1,x.shape[-1],device=x.device); x=torch.cat([cls,x],1)+V.positional_embedding.to(x.dtype)
    x=V.ln_pre(x); T=V.transformer; bf=getattr(T,"batch_first",False)
    if not bf: x=x.permute(1,0,2)
    for blk in T.resblocks[:-1]: x=blk(x)
    last=T.resblocks[-1]
    if not bf: x=x.permute(1,0,2)
    y=last.ln_1(x); a=last.attn; d=y.shape[-1]
    v=F.linear(y,a.in_proj_weight[2*d:],a.in_proj_bias[2*d:]); v=a.out_proj(v)   # MaskCLIP: value path, no q-k attention
    v=V.ln_post(v)@V.proj; return F.normalize(v[:,1:],dim=-1)
@torch.no_grad()
def textemb(caps):
    out=[]
    for i in range(0,len(caps),500): out.append(F.normalize(model.encode_text(tok(caps[i:i+500]).to(dev)),dim=-1).cpu())
    return torch.cat(out)
if __name__=="__main__":
    X=torch.from_numpy(np.load(R+"data/images64.npy")[:N]).permute(0,3,1,2).contiguous(); caps=json.load(open(R+"data/captions.json"))[:N]
    t0=time.time(); T=textemb(caps); print("text",T.shape,time.time()-t0,flush=True)
    S=[]
    for i in range(0,N,250):
        d=dense(X[i:i+250].to(dev)); s=(d*T[i:i+250].to(dev)[:,None,:]).sum(-1)   # [B,196]
        s=F.adaptive_avg_pool2d(s.view(-1,1,14,14),8).view(-1,64)
        mn,mx=s.min(1,keepdim=True)[0],s.max(1,keepdim=True)[0]; S.append(((s-mn)/(mx-mn+1e-8)).cpu())
    S=torch.cat(S); print("sal",S.shape,time.time()-t0,flush=True)
    np.save(R+"data/text_emb.npy",T.numpy().astype(np.float16)); np.save(R+"data/saliency.npy",S.numpy())
    # prompt probes: generic prompts on a few images
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    idx=[0,3,5,6,12,14]; fig,ax=plt.subplots(2,6,figsize=(13,4.6))
    for j,i in enumerate(idx):
        ax[0,j].imshow(X[i].permute(1,2,0)); ax[0,j].set_title(caps[i][17:50],fontsize=6); ax[0,j].axis("off")
        ax[1,j].imshow(S[i].view(8,8),cmap="viridis"); ax[1,j].axis("off")
    plt.tight_layout(); plt.savefig(R+"figs/saliency_check.png",dpi=90); print("SAL_DONE")
