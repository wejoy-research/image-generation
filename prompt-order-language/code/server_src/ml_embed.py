import json, numpy as np, torch, torch.nn.functional as F, open_clip, os
os.environ["HF_HOME"]="$ROOT/hf_cache"
R="$ROOT/"; dev="cuda"
m,_,_=open_clip.create_model_and_transforms("xlm-roberta-base-ViT-B-32",pretrained="laion5b_s13b_b90k",cache_dir=R+"hf_cache"); m=m.to(dev).eval()
tok=open_clip.get_tokenizer("xlm-roberta-base-ViT-B-32")
out=[]
for lang,f in [("en","captions.json"),("hi","captions_hi.json"),("bn","captions_bn.json")]:
    caps=json.load(open(R+"data/"+f)); 
    if isinstance(caps,dict): caps=[caps[k] for k in sorted(caps,key=int)]
    es=[]
    with torch.no_grad():
        for i in range(0,len(caps),500): es.append(F.normalize(m.encode_text(tok(caps[i:i+500]).to(dev)),dim=-1).cpu())
    out.append(torch.cat(es)); print(lang,len(caps),out[-1].shape,flush=True)
E=torch.stack(out); np.save(R+"data/ml_text_emb.npy",E.numpy())
print("cross-lang cosine en-hi",(E[0]*E[1]).sum(-1).mean().item(),"en-bn",(E[0]*E[2]).sum(-1).mean().item(),"hi-bn",(E[1]*E[2]).sum(-1).mean().item())
