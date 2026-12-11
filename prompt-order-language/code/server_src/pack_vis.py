"""Small pack of images / orders / reconstructions / token statistics for local figure generation (no torch needed locally)."""
import json, sys, numpy as np, torch
sys.path.insert(0, "$ROOT/src"); R = "$ROOT/"
from ar import make_orders
from vqvae import VQVAE, load
X = np.load(R + "data/images64.npy"); sp = json.load(open(R + "data/split.json")); st = json.load(open(R + "logs/order_stats.json"))
P = torch.from_numpy(np.load(R + "data/pred_sal.npy")).float(); pick = st["pick_idx"]
pk = {}
for o in ["raster", "random", "centre", "pfirst", "plast", "pshuf"]:
    perm = make_orders(o, P); step = np.zeros((len(pick), 64))
    for r, i in enumerate(pick): step[r, perm[i].numpy()] = np.arange(64)
    pk[f"order_{o}"] = step
# a second set of prompt pairs: orders of two different prompts under prompt-first (to illustrate variability)
perm_pf = make_orders("pfirst", P)
vq = VQVAE(); vq.load_state_dict(torch.load(R + "ckpt/vqvae.pt", map_location="cpu")); vq.eval()
Xt, _ = load(); ridx = sp["test"][:16] + sp["train"][:16]
with torch.no_grad():
    x = Xt[ridx].float() / 127.5 - 1; rec = vq(x)[0]; rec = ((rec.clamp(-1, 1) + 1) * 127.5).round().byte().numpy()
tk = np.load(R + "data/tokens.npy").astype(np.int64); cnt = np.bincount(tk.reshape(-1), minlength=512)
mse = []
with torch.no_grad():
    for i in range(0, 1000, 250):
        idx = sp["test"][i:i + 250]; x = Xt[idx].float() / 127.5 - 1; mse.append(((vq(x)[0] - x) ** 2).mean().item())
np.savez_compressed(R + "logs/vis_pack.npz", pick=np.array(pick), pick_img=X[pick], pick_sal=P[pick].numpy(), rec_idx=np.array(ridx), rec_orig=X[ridx], rec_recon=rec.transpose(0, 2, 3, 1),
                    code_counts=cnt, test_mse=np.mean(mse), pf_rank_first4=perm_pf[:4].numpy(), **pk)
print("test mse", np.mean(mse), "codes used", int((cnt > 0).sum()), "perplexity", float(np.exp(-(cnt / cnt.sum() * np.log(cnt / cnt.sum() + 1e-12)).sum())))
