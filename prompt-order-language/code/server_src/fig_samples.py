"""Supplement Figure S10: samples of the six seed-42 order models for the same prompts and the same sampling noise.
Same content as the sample-grid part of figs_b.py, with the prompt written in full over up to three lines (the earlier version cut it at 34 characters).
Run on the GPU host:  CUDA_VISIBLE_DEVICES=0 python src/fig_samples.py   (writes figs/fig_samples.pdf; copy it to figures/)."""
import json, os, sys, textwrap, numpy as np, torch, torch.nn.functional as F, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = os.environ.get("ROOT", "$ROOT/"); sys.path.insert(0, R + "src"); O = R + "figs/"; os.makedirs(O, exist_ok=True); dev = "cuda"
from vqvae import VQVAE; from ar import AR, make_orders, K, N
plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
ORD = ["raster", "random", "centre", "pfirst", "plast", "pshuf"]
LAB = {"raster": "Raster", "random": "Random", "centre": "Centre-out", "pfirst": "Prompt-first", "plast": "Prompt-last", "pshuf": "Prompt-shuffled"}
X = np.load(R + "data/images64.npy"); caps = json.load(open(R + "data/captions.json")); sp = json.load(open(R + "data/split.json")); st = json.load(open(R + "logs/order_stats.json"))
idx = st["pick_idx"] + sp["test"][40:42]   # the first four prompts were chosen before looking at samples (they mention hat, blond, beard, smile); two further test prompts
T = torch.from_numpy(np.load(R + "data/text_emb.npy")).float(); P = torch.from_numpy(np.load(R + "data/pred_sal.npy")).float()
vq = VQVAE().to(dev); vq.load_state_dict(torch.load(R + "ckpt/vqvae.pt")); vq.eval(); idt = torch.tensor(idx)
cols = [o for o in ORD if os.path.exists(R + f"ckpt/ar_{o}_s42.pt")]; imgs = {}
for o in cols:
    m = AR(noposemb=False).to(dev); m.load_state_dict(torch.load(R + f"ckpt/ar_{o}_s42.pt")); m.eval(); perm = make_orders(o, P)[idt].to(dev); t = T[idt].to(dev); torch.manual_seed(0)
    with torch.no_grad():
        toks = torch.zeros(len(idx), N, dtype=torch.long, device=dev)
        for i in range(N): toks[:, i] = torch.multinomial(F.softmax(m(toks, perm, t)[:, i], -1), 1).squeeze(1)
        g = torch.zeros_like(toks); g.scatter_(1, perm, toks); im = vq.decode_idx(g)
    imgs[o] = ((im.clamp(-1, 1) + 1) / 2).cpu().permute(0, 2, 3, 1).numpy()
fig, ax = plt.subplots(len(idx), 1 + len(cols), figsize=(1.0 * (1 + len(cols)) + 0.5, 1.05 * len(idx) + 0.4))
for r, i in enumerate(idx):
    ax[r, 0].imshow(X[i]); ax[r, 0].axis("off")
    lab = "\n".join(textwrap.wrap(caps[i].replace("a photography of ", ""), 26)[:3])
    ax[r, 0].text(-0.05, 0.5, lab, transform=ax[r, 0].transAxes, ha="right", va="center", fontsize=5.2, linespacing=1.15)
    for c, o in enumerate(cols): ax[r, 1 + c].imshow(imgs[o][r]); ax[r, 1 + c].axis("off")
for c, tt in enumerate(["Real"] + [LAB[o] for o in cols]): ax[0, c].set_title(tt, fontsize=6.5)
plt.subplots_adjust(left=0.25, right=0.99, top=0.93, bottom=0.01, wspace=0.04, hspace=0.04); plt.savefig(O + "fig_samples.pdf"); plt.close()
print("wrote", O + "fig_samples.pdf", "rows:", len(idx), "columns:", cols)
