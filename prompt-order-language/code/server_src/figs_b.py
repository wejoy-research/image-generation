import json, glob, re, os, sys, numpy as np, torch, torch.nn.functional as F, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0,"$ROOT/src"); R="$ROOT/"; O=R+"figs/"; dev="cuda"
from vqvae import VQVAE; from ar import AR, make_orders, K, N
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
ORD=["raster","random","centre","pfirst","plast","pshuf"]; LAB={"raster":"Raster","random":"Random","centre":"Centre-out","pfirst":"Prompt-first","plast":"Prompt-last","pshuf":"Prompt-shuffled"}
COL={"raster":"#4D4D4D","random":"#0072B2","centre":"#009E73","pfirst":"#D55E00","plast":"#CC79A7","pshuf":"#E69F00"}
TD={"raster":"No","random":"No","centre":"No","pfirst":"Yes","plast":"Yes","pshuf":"No (mismatched)"}
res={o:[json.load(open(f)) for f in sorted(glob.glob(R+f"logs/eval_{o}_s4*.json"))] for o in ORD}; res={o:v for o,v in res.items() if v}
# ---- sample grid (seed 42 models, same prompts, same RNG seed)
X=np.load(R+"data/images64.npy"); caps=json.load(open(R+"data/captions.json")); sp=json.load(open(R+"data/split.json")); st=json.load(open(R+"logs/order_stats.json"))
idx=st["pick_idx"]+sp["test"][40:42]; T=torch.from_numpy(np.load(R+"data/text_emb.npy")).float(); P=torch.from_numpy(np.load(R+"data/pred_sal.npy")).float()
vq=VQVAE().to(dev); vq.load_state_dict(torch.load(R+"ckpt/vqvae.pt")); vq.eval(); idt=torch.tensor(idx)
cols=[o for o in ORD if os.path.exists(R+f"ckpt/ar_{o}_s42.pt")]; imgs={}
for o in cols:
    m=AR(noposemb=False).to(dev); m.load_state_dict(torch.load(R+f"ckpt/ar_{o}_s42.pt")); m.eval(); perm=make_orders(o,P)[idt].to(dev); t=T[idt].to(dev); torch.manual_seed(0)
    with torch.no_grad():
        toks=torch.zeros(len(idx),N,dtype=torch.long,device=dev)
        for i in range(N): toks[:,i]=torch.multinomial(F.softmax(m(toks,perm,t)[:,i],-1),1).squeeze(1)
        g=torch.zeros_like(toks); g.scatter_(1,perm,toks); im=vq.decode_idx(g)
    imgs[o]=((im.clamp(-1,1)+1)/2).cpu().permute(0,2,3,1).numpy()
fig,ax=plt.subplots(len(idx),1+len(cols),figsize=(1.0*(1+len(cols)),1.05*len(idx)+0.4))
for r,i in enumerate(idx):
    ax[r,0].imshow(X[i]); ax[r,0].axis("off"); ax[r,0].text(-0.05,0.5,caps[i].replace("a photography of ","")[:34],transform=ax[r,0].transAxes,ha="right",va="center",fontsize=5)
    for c,o in enumerate(cols): ax[r,1+c].imshow(imgs[o][r]); ax[r,1+c].axis("off")
for c,t in enumerate(["Real"]+[LAB[o] for o in cols]): ax[0,c].set_title(t,fontsize=6.5)
plt.subplots_adjust(left=0.2,right=0.99,top=0.93,bottom=0.01,wspace=0.04,hspace=0.04); plt.savefig(O+"fig_samples.pdf"); plt.close()
# ---- per-seed strip plots
mets=[("test_nll","Test NLL ↓"),("fid","FID ↓"),("clip_score","CLIP score ↑"),("attr_recall_mentioned","Attribute recall ↑")]
fig,ax=plt.subplots(1,4,figsize=(7.2,2.3)); ro=[o for o in ORD if o in res]
for k,(mk,ml) in enumerate(mets):
    for j,o in enumerate(ro):
        v=[x[mk] for x in res[o]]; ax[k].scatter([j]*len(v),v,color=COL[o],s=14,zorder=3); ax[k].hlines(np.mean(v),j-0.3,j+0.3,color=COL[o],lw=1.8)
    ax[k].set_xticks(range(len(ro))); ax[k].set_xticklabels([LAB[o] for o in ro],rotation=60,ha="right",fontsize=6.5); ax[k].set_title(ml,fontsize=8)
plt.tight_layout(); plt.savefig(O+"fig_metrics.pdf"); plt.close()
# ---- table (latex) + markdown
conv=json.load(open(R+"logs/convergence.json"))["conv_epoch"]
def fmt(v,d=3): return f"{np.mean(v):.{d}f}" + (f"$\\pm${np.std(v):.{d}f}" if len(v)>1 else "")
best={mk:(min if mk in("test_nll","fid") else max)(np.mean([x[mk] for x in res[o]]) for o in res) for mk,_ in mets}
rows=[]
for o in ro:
    c=[]
    for mk,_ in mets:
        v=[x[mk] for x in res[o]]; s=fmt(v,2 if mk in("fid","clip_score") else 3); c.append(("\\textbf{"+s+"}") if abs(np.mean(v)-best[mk])<1e-9 else s)
    acc=fmt([x["test_acc"]*100 for x in res[o]],2); ce=conv.get(o); ce=">50" if ce is None else str(ce)
    rows.append(f"    {LAB[o]} & {TD[o]} & {c[0]} & {acc} & {c[1]} & {c[2]} & {c[3]} & {ce} \\\\")
open(R+"results_table.tex","w").write("\n".join(rows)); print("\n".join(rows)); json.dump({o:{mk:[x[mk] for x in v] for mk in ("test_nll","test_acc","fid","clip_score","attr_acc_all","attr_recall_mentioned")} for o,v in res.items()},open(R+"results_all.json","w"),indent=1)
print({o:len(v) for o,v in res.items()}); print("FIGS_B_DONE")
