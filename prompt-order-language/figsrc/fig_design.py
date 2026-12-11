"""Conceptual study-design diagram (NOT a measured result). Three manipulated choices around one fixed autoregressive model.
Camera-ready restyle: drawn at the supplement text width (SUPPW), pastel rounded blocks in dashed factor frames (CVPR diagram style), titles and notes in ink;
the frame colours follow the figures (input side / language = blue, output side / order = orange), the shared model is neutral (green means M2 elsewhere)."""
import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0]); from common import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

BLUE, BLUE_F = LANG_COL["en"], "#E4ECF7"; ORG, ORG_F = ORD_COL["pfirst"], "#FBE9DD"; GRY, GRY_F = "#6B6B6B", "#F2F2F2"; MOD, MOD_F = INK, "#FAFAFA"
fig, ax = plt.subplots(figsize=(SUPPW, 2.36)); ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off"); plt.subplots_adjust(0, 0, 1, 1)

def box(x, y, w, h, text, fc, ec, fs=6.3, lw=0.8, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.0", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.2, fontweight="bold" if bold else "normal")
def frame(x, y, w, h, color): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.5", fc="none", ec=color, lw=0.8, ls=(0, (4, 2))))
def arrow(p, q, color=INK2, lw=0.8): ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=6.5, color=color, lw=lw, shrinkA=0, shrinkB=0))
def title(x, y, t, **kw): ax.text(x, y, t, color=INK, fontsize=6.9, fontweight="bold", va="center", **kw)
def note(x, y, t, color=INK2, **kw): ax.text(x, y, t, fontsize=5.9, color=color, style="italic", **kw)

# ---- factor 1: input side (language)
frame(0.5, 21, 49.5, 17.5, BLUE); title(1.8, 36.3, "Factor 1 · input side: prompt language $\\ell$")
box(2, 25, 15, 8, "Prompt $c_\\ell$\nen · hi · bn", BLUE_F, BLUE); box(20.5, 25, 14.5, 8, "Text encoder $f$\n(frozen)", GRY_F, GRY); box(38, 25, 10.5, 8, "$e=f(c_\\ell)$", GRY_F, GRY)
arrow((17.2, 29), (20.4, 29)); arrow((35.2, 29), (37.9, 29))
note(25.2, 22.5, "M1 English-only · M2 mixed-language · M3 translate-back", ha="center")

# ---- factor 2: output side (order)
frame(0.5, 1.2, 49.5, 18, ORG); title(1.8, 17.1, "Factor 2 · output side: generation order $\\pi$")
box(2, 6.2, 15, 8, "Order policy\n$\\pi=g(c)$ or fixed", ORG_F, ORG); box(20.5, 6.2, 14.5, 8, "order $\\pi$ on the\n$8{\\times}8$ grid", ORG_F, ORG); arrow((17.2, 10.2), (20.4, 10.2))
def glyph(x0, y0, kind, s=0.42):
    if kind == "raster": g = np.arange(64).reshape(8, 8)
    elif kind == "random": g = np.random.RandomState(3).permutation(64).reshape(8, 8)
    else: g = np.hypot(*(np.mgrid[0:8, 0:8] - 3.5))
    gn = (g - g.min()) / (g.max() - g.min()); cm = plt.get_cmap("viridis_r")
    for i in range(8):
        for j in range(8): ax.add_patch(Rectangle((x0 + j * s, y0 + (7 - i) * s), s, s, fc=cm(gn[i, j]), ec="none"))
for x0, k in [(36.6, "raster"), (41.1, "random"), (45.6, "centre")]: glyph(x0, 8.4, k); ax.text(x0 + 1.68, 6.6, k, fontsize=5.4, ha="center", color=INK2)
ax.text(42.4, 13.0, "fixed orders", fontsize=5.9, ha="center", color=INK)
note(25.2, 2.9, "raster · random · centre-out · prompt-first/last · shuffled", ha="center")

# ---- shared model
box(54, 9.5, 17, 21, "", MOD_F, MOD, 6.4, lw=1.0)
ax.text(62.5, 24.6, "Position-aware\nautoregressive\ntransformer", ha="center", va="center", fontsize=6.4, fontweight="bold", color=INK, linespacing=1.2)
ax.text(62.5, 14.4, "$p_\\theta(z_{\\pi_i}\\mid z_{\\pi_{<i}},\\pi_i,e)$\n\n1.0M parameters", ha="center", va="center", fontsize=6.0, color=INK, linespacing=1.2)
note(62.5, 34.0, "same tokenizer, model,\nhyper-parameters", ha="center", va="center")
arrow((50.3, 29.5), (53.9, 25.5), color=BLUE, lw=1.0); arrow((50.3, 10.5), (53.9, 14.5), color=ORG, lw=1.0)

# ---- factor 3 + decoding + metrics
frame(72.9, 22.2, 15.7, 16.3, GRY); title(73.9, 36.3, "Factor 3 · decoding")
box(74, 24.2, 13.5, 9, "Sampling\nfixed $T$ vs.\nentropy-adaptive", GRY_F, GRY, 6.0); box(74, 8.8, 13.5, 8.5, "VQ-VAE decoder\n$\\rightarrow$ image", GRY_F, GRY, 6.0)
box(90.6, 8.8, 9, 25.6, "Metrics\n\nNLL\nentropy\nFID\nCLIP score\nattribute\nrecall", "#FFFFFF", GRY, 6.0)
arrow((71.2, 24), (73.9, 27.5)); arrow((80.75, 24.0), (80.75, 17.4)); arrow((87.6, 13.0), (90.5, 13.0)); arrow((87.6, 28.7), (90.5, 28.7))
note(80.8, 4.0, "conceptual design,\nnot a measured result", ha="center", va="center", color=INK3)
savefig(fig, "fig_design"); print("fig_design done")
