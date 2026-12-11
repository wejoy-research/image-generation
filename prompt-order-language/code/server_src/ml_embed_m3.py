"""Embeddings for the translate-then-generate baseline (M3): index 0 = original English, 1 = hi->en back-translation, 2 = bn->en back-translation.
Same multilingual CLIP text tower as ml_embed.py, so M1 (English-trained) can be fed the back-translated English captions."""
import json, numpy as np, torch, torch.nn.functional as F, open_clip
R = "$ROOT/"; dev = "cuda"
m, _, _ = open_clip.create_model_and_transforms("xlm-roberta-base-ViT-B-32", pretrained="laion5b_s13b_b90k", cache_dir=R + "hf_cache"); m = m.to(dev).eval()
tok = open_clip.get_tokenizer("xlm-roberta-base-ViT-B-32")
out = []
for lang, f in [("en", "captions.json"), ("hi2en", "captions_hi2en.json"), ("bn2en", "captions_bn2en.json")]:
    caps = json.load(open(R + "data/" + f)); es = []
    with torch.no_grad():
        for i in range(0, len(caps), 500): es.append(F.normalize(m.encode_text(tok(caps[i:i + 500]).to(dev)), dim=-1).cpu())
    out.append(torch.cat(es)); print(lang, len(caps), flush=True)
E = torch.stack(out); np.save(R + "data/ml_text_emb_m3.npy", E.numpy())
print("cos(en, hi2en)", (E[0] * E[1]).sum(-1).mean().item(), "cos(en, bn2en)", (E[0] * E[2]).sum(-1).mean().item())
