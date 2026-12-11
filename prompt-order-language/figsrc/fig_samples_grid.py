"""Supplement figure 'fig_samples': samples of the six seed-42 order models (T=1) for the same prompts and the same sampling noise, redrawn in the camera-ready style.
The samples were drawn on the GPU host by code/server_src/fig_samples.py (the four rule-selected prompts + test[40:42]; torch.manual_seed(0) for every model) into
figures/fig_samples_server.pdf. The tiles are taken losslessly from the images embedded in that file (77x77 px each, row-major: real image, raster, random, centre-out,
prompt-first, prompt-last, prompt-shuffled), checked against the real images of the vis pack, and stored in results/pack/order_samples_s42.npz."""
import sys, subprocess, tempfile, glob, textwrap; sys.path.insert(0, __file__.rsplit("/", 1)[0]); from common import *
from PIL import Image
from matplotlib.lines import Line2D
PK, SRC = f"{RES}/pack/order_samples_s42.npz", f"{FIG}/fig_samples_server.pdf"
caps = jload(f"{RES}/data/captions.json")
if not os.path.exists(PK):
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(["pdfimages", "-png", SRC, f"{td}/t"], check=True)
        fs = sorted(glob.glob(f"{td}/t-*.png")); assert len(fs) == 42, len(fs)
        tiles = np.stack([np.asarray(Image.open(f).convert("RGB")) for f in fs]).reshape(6, 7, 77, 77, 3)
    st = jload(f"{RES}/logs/order_stats.json"); sp = jload(f"{RES}/data/split.json"); idx = st["pick_idx"] + sp["test"][40:42]
    pk = np.load(f"{RES}/pack/vis_pack.npz")      # order check: the first column must be the real images of the four rule-selected prompts
    for r in range(4):
        a = np.asarray(Image.fromarray(tiles[r, 0]).resize((64, 64), Image.BILINEAR), float).ravel(); b = pk["pick_img"][r].astype(float).ravel()
        assert int(pk["pick"][r]) == idx[r] and np.corrcoef(a, b)[0, 1] > 0.95, (r, np.corrcoef(a, b)[0, 1])
    np.savez_compressed(PK, tiles=tiles, idx=np.array(idx), cols=np.array(["real"] + ORD))
D = np.load(PK); tiles, idx = D["tiles"], [int(i) for i in D["idx"]]; n = len(idx)
t_, g_, G_, hh = 0.60, 0.03, 0.12, 0.40; W = SUPPW; H = hh + n * t_ + (n - 1) * g_ + 0.01
x_ = [W - 0.01 - (7 * t_ + 5 * g_ + G_) + c * (t_ + g_) + (G_ - g_ if c >= 1 else 0) for c in range(7)]
fig = plt.figure(figsize=(W, H)); heads = ["Real image"] + [ORD_LAB[o].replace("Prompt-", "Prompt-\n") for o in ORD]
for r in range(n):
    y = H - hh - (r + 1) * t_ - r * g_
    for c in range(7):
        a = fig.add_axes([x_[c] / W, y / H, t_ / W, t_ / H]); a.imshow(tiles[r, c]); a.axis("off")
    fig.text((x_[0] - 0.07) / W, (y + t_ / 2) / H, "\n".join(textwrap.wrap(caps[idx[r]].replace("a photography of ", ""), 24)[:4]), fontsize=6.4, color=INK2, ha="right", va="center", linespacing=1.15)
yb_ = H - hh + 0.085
for c, t in enumerate(heads):
    xm = x_[c] + t_ / 2; fig.text(xm / W, yb_ / H, t, fontsize=6.4, fontweight="bold", color=INK, ha="center", va="bottom", linespacing=1.05)
    if c >= 1: fig.add_artist(Line2D([(xm - 0.17) / W, (xm + 0.17) / W], [(yb_ - 0.045) / H] * 2, color=ORD_COL[ORD[c - 1]], lw=2.0, solid_capstyle="butt"))
savefig(fig, "fig_samples", tight=False); print("fig_samples redrawn:", n, "prompts", idx)
