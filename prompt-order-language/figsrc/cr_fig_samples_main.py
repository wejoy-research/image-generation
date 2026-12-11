"""Figure 4 of the paper (camera-ready): coupled-noise samples (T=1) for the first six test prompts, rows M1 English, M1 Bengali, M2 Bengali.
Same data and layout as the submitted figure; the camera-ready adds the prompts (review W6), written to tables/cr_fig4_prompts.tex for the caption."""
import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0]); from common import *
d = np.load(f"{RES}/logs/ml_samples_T1.0.npz"); conds = [str(c) for c in d["conds"]]; te = d["test_idx"]
caps = jload(f"{RES}/data/captions.json"); sp = jload(f"{RES}/data/split.json"); assert list(te[:6]) == sp["test"][:6]
ROWS = [("M1-en", "M1", "English"), ("M1-bn", "M1", "Bengali"), ("M2-bn", "M2", "Bengali")]
# camera-ready restyle: drawn at the printed size (column width; height = that of the submitted figure as printed), thin white gaps, ink labels, no coloured frames
W, H = COLW, 1.45; g, hh = 0.025, 0.125; t = (H - hh - 2 * g - 0.005) / 3; x0 = W - 0.003 - 6 * t - 5 * g
fig = plt.figure(figsize=(W, H))
for r, (c, mod, lang) in enumerate(ROWS):
    imgs = d["imgs"][conds.index(c)]; y = H - hh - (r + 1) * t - r * g
    for j in range(6):
        ax = fig.add_axes([(x0 + j * (t + g)) / W, y / H, t / W, t / H]); ax.imshow(imgs[j].transpose(1, 2, 0)); ax.axis("off")
        if r == 0: fig.text((x0 + j * (t + g) + t / 2) / W, (H - hh + 0.035) / H, f"#{j + 1}", fontsize=6.4, color=INK2, ha="center", va="bottom")
    fig.text((x0 - 0.06) / W, (y + t / 2 + 0.055) / H, mod, ha="right", va="center", fontsize=6.7, fontweight="bold", color=INK)
    fig.text((x0 - 0.06) / W, (y + t / 2 - 0.06) / H, lang, ha="right", va="center", fontsize=6.5, color=INK2)
savefig(fig, "fig_samples_main", tight=False)
pr = [caps[i].replace("a photography of ", "", 1) for i in sp["test"][:6]]
open(f"{TAB}/cr_fig4_prompts.tex", "w").write("; ".join(f"\\#{k + 1} ``{p}''" for k, p in enumerate(pr)) + "%\n")
print(pr)
