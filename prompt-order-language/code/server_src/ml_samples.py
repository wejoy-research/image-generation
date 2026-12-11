"""Coupled sampling for qualitative comparison: for every test prompt the Gumbel noise is shared across (model, language), so differences between
rows are caused by the conditioning only. Saves generated images + attribute-probe predictions for all 1000 test prompts.
Usage: python ml_samples.py [temperature]"""
import json, sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "$ROOT/src"); R = "$ROOT/"; dev = "cuda"
from vqvae import VQVAE, load
from ar import AR, K, N
import clip_sal as C
T = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
X, sp = load(); te = torch.tensor(sp["test"]); E = torch.from_numpy(np.load(R + "data/ml_text_emb.npy")).float()
vq = VQVAE().to(dev); vq.load_state_dict(torch.load(R + "ckpt/vqvae.pt")); vq.eval()
Y = torch.load(R + "data/attr_labels.pt"); names = json.load(open(R + "data/attr_names.json")); probe = torch.nn.Linear(512, Y.shape[1]).to(dev); probe.load_state_dict(torch.load(R + "ckpt/attr_probe.pt"))
perm = torch.arange(N).repeat(250, 1).to(dev)
conds = []; imgs_all = []; pred_all = []
for mname, ck in [("M1", "ml_en_s42"), ("M2", "ml_mixed_s42")]:
    m = AR().to(dev); m.load_state_dict(torch.load(R + f"ckpt/ar_{ck}.pt")); m.eval()
    for li, lang in enumerate(["en", "hi", "bn"]):
        imgs = []; preds = []
        for i in range(0, len(te), 250):
            idx = te[i:i + 250]; B = len(idx)
            gen = torch.Generator().manual_seed(1000 + i)
            G = -torch.log(-torch.log(torch.rand(B, N, K, generator=gen).clamp(1e-10, 1 - 1e-10))).to(dev)   # shared Gumbel noise
            t = E[li][idx].to(dev); toks = torch.zeros(B, N, dtype=torch.long, device=dev)
            with torch.no_grad():
                for s in range(N): toks[:, s] = (m(toks, perm[:B], t)[:, s] / T + G[:, s]).argmax(-1)
                im = vq.decode_idx(toks); u8 = ((im.clamp(-1, 1) + 1) * 127.5).round().byte().cpu(); imgs.append(u8)
                x = F.interpolate(u8.to(dev).float() / 255, size=224, mode="bicubic", align_corners=False).clamp(0, 1); x = (x - C.mean) / C.std
                e = F.normalize(C.model.encode_image(x), dim=-1); preds.append((probe(e * 10) > 0).cpu())
        imgs_all.append(torch.cat(imgs).numpy()); pred_all.append(torch.cat(preds).numpy()); conds.append(f"{mname}-{lang}"); print(mname, lang, flush=True)
np.savez_compressed(R + f"logs/ml_samples_T{T}.npz", imgs=np.stack(imgs_all), pred=np.stack(pred_all), conds=np.array(conds), attr_names=np.array(names), test_idx=te.numpy())
print("SAMPLES_DONE")
