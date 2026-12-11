import json, re, numpy as np, torch, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt; from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import sys; sys.path.insert(0,"$ROOT/src"); from ar import make_orders
R="$ROOT/"; O="$ROOT/figs/"
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,"font.family":"DejaVu Sans"})
import os
ORD=["raster","random","centre","pfirst","plast"]+(["pshuf"] if all(os.path.exists(R+f"logs/ar_pshuf_s{x}.csv") for x in (42,43,44)) and all(len(open(R+f"logs/ar_pshuf_s{x}.csv").readlines())==51 for x in (42,43,44)) else []); LAB={"pshuf":"Prompt-shuffled","raster":"Raster","random":"Random","centre":"Centre-out","pfirst":"Prompt-first","plast":"Prompt-last"}
COL={"pshuf":"#E69F00","raster":"#4D4D4D","random":"#0072B2","centre":"#009E73","pfirst":"#D55E00","plast":"#CC79A7"}
# ---- convergence
def curves(o):
    d=[pd.read_csv(R+f"logs/ar_{o}_s{s}.csv") for s in (42,43,44)]; return np.stack([x["val_nll"] for x in d]),np.stack([x["val_acc"] for x in d])
fig,ax=plt.subplots(1,2,figsize=(6.6,2.5)); conv={}
nl={o:curves(o) for o in ORD}; tgt=nl["raster"][0].mean(0)[24]
for o in ORD:
    n,a=nl[o]; ep=np.arange(1,n.shape[1]+1)
    for k,(arr,axx) in enumerate(((n,ax[0]),(a*100,ax[1]))):
        axx.plot(ep,arr.mean(0),color=COL[o],lw=1.6,label=LAB[o]); axx.fill_between(ep,arr.mean(0)-arr.std(0),arr.mean(0)+arr.std(0),color=COL[o],alpha=0.18,lw=0)
    hit=np.where(n.mean(0)<=tgt)[0]; conv[o]=int(hit[0])+1 if len(hit) else None
ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Val NLL (nats/token)"); ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("Token accuracy (%)")
ax[0].axhline(tgt,color="#888",lw=0.7,ls=":"); ax[0].legend(frameon=False,fontsize=7,loc="upper right")
plt.tight_layout(); plt.savefig(O+"fig_convergence.pdf"); plt.close()
json.dump({"target_nll":float(tgt),"conv_epoch":conv},open(R+"logs/convergence.json","w")); print("convergence",conv,"target",round(float(tgt),4))
# ---- orders + saliency
tk=None; P=torch.from_numpy(np.load(R+"data/pred_sal.npy")).float(); S=np.load(R+"data/saliency.npy"); X=np.load(R+"data/images64.npy")
caps=json.load(open(R+"data/captions.json")); sp=json.load(open(R+"data/split.json")); te=sp["test"]
want=[("hat",r"\bhat\b"),("blond",r"blond"),("beard",r"beard"),("smile",r"smil")]; pick=[]
for nm,pat in want:
    for i in te:
        if re.search(pat,caps[i].lower()) and i not in pick: pick.append(i); break
perm={o:make_orders(o,P) for o in ORD}
fig,ax=plt.subplots(len(pick),2+len(ORD),figsize=(7.2,1.2*len(pick)+0.5))
for r,i in enumerate(pick):
    ax[r,0].imshow(X[i]); ax[r,0].axis("off"); ax[r,0].set_title(caps[i].replace("a photography of ","")[:30],fontsize=5.5,loc="left") 
    ax[r,1].imshow(P[i].view(8,8),cmap="viridis"); ax[r,1].axis("off")
    for c,o in enumerate(ORD):
        step=np.zeros(64); step[perm[o][i].numpy()]=np.arange(64); ax[r,2+c].imshow(step.reshape(8,8),cmap="viridis_r"); ax[r,2+c].axis("off")
for c,t in enumerate(["Image + caption","Predicted\nrelevance"]+[LAB[o] for o in ORD]): ax[0,c].text(0.5,1.55 if c<1 else 1.25,t if c else "",transform=ax[0,c].transAxes,ha="center",fontsize=7) if c>0 else None
plt.tight_layout(); plt.savefig(O+"fig_orders.pdf"); plt.close()
# ---- order variability: pairwise Spearman among test prompts + mean map
def rank(A): return A.argsort(1).argsort(1).float()
pt=P[te]; r=rank(pt); r=(r-r.mean(1,keepdim=True)); r=r/r.norm(dim=1,keepdim=True); C=(r@r.t()).numpy(); iu=np.triu_indices(len(te),1); pw=C[iu]
fig,ax=plt.subplots(1,2,figsize=(5.4,2.2),gridspec_kw={"width_ratios":[1,1.5]})
im=ax[0].imshow(P[sp["train"]].mean(0).view(8,8),cmap="viridis"); ax[0].set_title("Mean predicted\nrelevance (train)",fontsize=7); ax[0].axis("off")
ax[1].hist(pw,bins=40,color="#D55E00",alpha=0.85); ax[1].set_xlabel("Rank correlation between two prompts' orders"); ax[1].set_ylabel("Prompt pairs"); ax[1].axvline(pw.mean(),color="k",lw=0.8,ls="--")
plt.tight_layout(); plt.savefig(O+"fig_variability.pdf"); plt.close()
meanmap=P[sp["train"]].mean(0); rho_mean=[float(np.corrcoef(rank(pt[j:j+1])[0].numpy(),rank(meanmap[None])[0].numpy())[0,1]) for j in range(len(te))]
stats={"mean_pairwise_spearman":float(pw.mean()),"p5":float(np.percentile(pw,5)),"p95":float(np.percentile(pw,95)),"mean_rank_corr_with_global_mean_order":float(np.mean(rho_mean)),"pick_idx":pick}
json.dump(stats,open(R+"logs/order_stats.json","w")); print(stats)
# ---- pipeline diagram
fig,ax=plt.subplots(figsize=(7.2,1.9)); ax.set_xlim(0,100); ax.set_ylim(0,26); ax.axis("off")
def box(x,y,w,h,t,c="#EAF1F8"): ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.3,rounding_size=1.2",fc=c,ec="#456",lw=0.8)); ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=6.5)
def arr(x1,y1,x2,y2): ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=8,lw=0.8,color="#345"))
box(1,16,13,7,"Caption"); box(18,16,14,7,"CLIP text\nencoder (frozen)"); box(36,16,15,7,"Saliency head\n→ relevance map"); box(55,16,11,7,"Sort\n→ order π",c="#FBE9DD")
box(1,3,13,7,"Image\n64×64"); box(18,3,14,7,"VQ-VAE\nencoder"); box(36,3,15,7,"8×8 tokens\npermute by π"); box(70,8,16,10,"Position-aware\nGPT (+text prefix)",c="#E3F2EA"); box(89,8,10,10,"Inverse π\n+ VQ-VAE\ndecoder")
arr(14,19.5,18,19.5); arr(32,19.5,36,19.5); arr(51,19.5,55,19.5); arr(14,6.5,18,6.5); arr(32,6.5,36,6.5)
arr(66,19.5,70,15); arr(51,6.5,70,11); arr(25,16,60,16.1) if False else None; arr(86,13,89,13)
ax.text(34,24.7,"text only: available at inference",fontsize=6,color="#A33",ha="center"); ax.text(30,0.2,"training only (image tokens)",fontsize=6,color="#555",ha="center")
plt.tight_layout(); plt.savefig(O+"fig_pipeline.pdf"); plt.close(); print("FIGS_A_DONE")
