"""Teaser (Fig. 1). Three panels, each readable on its own:
(A) output side: generation order on the 8x8 patch grid for two prompts under raster / prompt-first / prompt-shuffled, with FID;
(B) input side: attribute recall by prompt language for the English-only model (M1), translate-back (M3) and mixed-language training (M2), with the no-text / wrong-caption level;
(C) cost of each flexibility relative to the default (raster order / English prompt) in FID and in recall points; a longer bar is always a bigger loss; dashed outline = the zero-shot cost before a repair.
All numbers come from results/summary.json. The prompt shown in panel B is the first test prompt that mentions 'smile' (rule fixed before looking at samples)."""
import sys, textwrap; sys.path.insert(0, __file__.rsplit("/", 1)[0]); from common import *
from indic import render, show
from matplotlib.patches import Rectangle
S = jload(f"{RES}/summary.json"); pk = np.load(f"{RES}/pack/vis_pack.npz")
caps = jload(f"{RES}/data/captions.json"); hi = jload(f"{RES}/data/captions_hi.json"); bn = jload(f"{RES}/data/captions_bn.json"); te = jload(f"{RES}/data/split.json")["test"]
mean = lambda v: float(np.mean(v)); j = next(k for k, i in enumerate(te) if re.search(r"\bsmil", caps[i].lower()))
W, H = 7.0, 3.20; fig = plt.figure(figsize=(W, H)); GRAY, DARK = INK2, INK
from matplotlib.patches import FancyBboxPatch
def AX(x, y, w, h): return fig.add_axes([x / W, y / H, w / W, h / H])            # inches from the bottom-left corner
def yt(t): return H - t                                                           # inches measured from the top edge
def T(x, y, s, **kw): return fig.text(x / W, y / H, s, **kw)
def frame(x0, x1):     # CVPR-style rounded panel frame
    fig.add_artist(FancyBboxPatch((x0 / W, 0.012 / H), (x1 - x0) / W, (H - 0.024) / H, boxstyle="round,pad=0,rounding_size=0.012", transform=fig.transFigure, fc="none", ec="#D4D4D4", lw=0.7))
def head(x, letter, text): T(x, yt(0.065), f"({letter}) {text}", fontsize=8.4, fontweight="bold", color=INK, va="top")
def sub(x, t, s): return T(x, yt(t), s, fontsize=6.5, color=INK2, va="top", linespacing=1.2)
FA, FB, FC = (0.006, 2.352), (2.384, 4.492), (4.524, 6.994); [frame(*f_) for f_ in (FA, FB, FC)]

# ============================ panel A: order
xa, hm, gp = 0.085, 0.585, 0.135
head(xa - 0.01, "a", "Output side: generation order")
sub(xa, 0.30, "Each square is one of the 64 image patches;\ncolour shows when it is generated:")
sx0, sw = xa + 0.32, 0.70
strip = AX(sx0, yt(0.655), sw, 0.05); strip.imshow(np.linspace(0, 1, 64)[None, :], aspect="auto", cmap="viridis_r"); strip.axis("off")
T(sx0 - 0.04, yt(0.63), "first", fontsize=6.4, color=INK2, ha="right", va="center"); T(sx0 + sw + 0.04, yt(0.63), "last", fontsize=6.4, color=INK2, ha="left", va="center")
cols = [("raster", "Raster", "same for\nevery prompt"), ("pfirst", "Prompt-first", "relevant\npatches first"), ("pshuf", "Prompt-shuffled", "another\nprompt's order")]
fid = {k: mean(S["order"][k]["fid"]) for k in ("raster", "pfirst", "pshuf")}; cap_l = [caps[int(pk["pick"][0])], caps[int(pk["pick"][1])]]
TOPS = [1.28, 2.025]
for c, (o, nm, ds) in enumerate(cols):
    xc = xa + c * (hm + gp); xm = xc + hm / 2
    T(xm, yt(0.755), nm, fontsize=7.0, ha="center", va="top", color=INK, fontweight="bold")
    fig.add_artist(plt.Line2D([(xm - 0.22) / W, (xm + 0.22) / W], [yt(0.9) / H] * 2, color=ORD_COL[o], lw=2.0, solid_capstyle="butt"))   # colour key of the order
    T(xm, yt(0.925), ds, fontsize=6.1, ha="center", va="top", color=INK2, linespacing=1.12)
    for r in range(2):
        a = AX(xc, yt(TOPS[r] + hm), hm, hm); a.imshow(pk[f"order_{o}"][r].reshape(8, 8), cmap="viridis_r", interpolation="nearest"); a.set_xticks([]); a.set_yticks([])
        for s_ in a.spines.values(): s_.set_visible(True); s_.set_edgecolor(ORD_COL[o]); s_.set_linewidth(1.1)
    T(xm, yt(2.655), f"FID {fid[o]:.1f}", fontsize=7.2, ha="center", va="top", color=INK, fontweight="bold")
for r in range(2): T(xa, yt(TOPS[r] - 0.13), ["①", "②"][r] + " " + cap_l[r].replace("a photography of ", ""), fontsize=6.4, va="top", color=INK2)
T(xa, yt(2.835), "FID = image quality, lower is better. Another prompt's\norder costs about as much: most of the cost appears\nwhenever the order varies.", fontsize=6.3, va="top", color=INK, linespacing=1.15)

# ============================ panel B: language
xb, bw = 2.48, 1.93; gw = bw / 3
head(xb - 0.03, "b", "Input side: prompt language")
sub(xb, 0.30, "One test prompt in three languages. Bars:\nattribute recall = share of the attributes\nnamed in the prompt that the image shows.")
a = AX(xb, yt(1.54), gw, 0.62); a.axis("off"); a.text(0.02, 0.98, "\n".join(textwrap.wrap(caps[te[j]].replace("a photography of ", ""), 14)), fontsize=6.6, va="top", ha="left", color=INK, transform=a.transAxes)
for c, (L_, txt) in enumerate([("hi", hi[te[j]]), ("bn", bn[te[j]])]):
    a = AX(xb + (c + 1) * gw, yt(1.54), gw, 0.62); show(a, render(txt, L_, px=44, width=300, max_lines=5, color=(26, 26, 26)), 310, 330)
for c, g in enumerate(LANGS): T(xb + c * gw + 0.02, yt(0.82), LANG_LAB[g], fontsize=7.2, ha="left", va="center", color=INK, fontweight="bold")
ax = AX(xb + 0.13, yt(2.50), bw - 0.12, 0.92); w = 0.25; MC = MODEL_COL; SLOT = {"M1": -1, "M3": 0, "M2": 1}; hd = {}
for gi, g in enumerate(LANGS):
    for m in ("M1", "M3", "M2"):
        x = gi + SLOT[m] * w * 1.08
        if not S["lang"].get(f"{m}/{g}"): ax.text(x, 0.012, "n/a", ha="center", va="bottom", fontsize=5.6, color=INK3); continue
        v = mean(S["lang"][f"{m}/{g}"]["attr_recall"]); b_ = ax.bar(x, v, w * 0.86, color=MC[m], zorder=2, lw=0); hd.setdefault(m, b_)
        ax.text(x, v + 0.014, f"{v:.2f}", ha="center", va="bottom", fontsize=5.6, color=INK2)
ch = mean(S["ref"]["shuffled_prompt"]["attr_recall"]); nt_ = mean(S["ref"]["null_text"]["attr_recall"]); ref_line = ax.axhline(ch, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=3)
ax.set_ylim(0.0, 0.84); ax.set_xlim(-0.52, 2.52); ax.set_xticks([]); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8]); ygrid(ax)
ax.text(0.0, 1.02, "attribute recall ↑", transform=ax.transAxes, fontsize=6.5, ha="left", va="bottom", color=INK2); ax.tick_params(axis="y", labelsize=6.3)
fig.legend([hd[k] for k in ("M1", "M3", "M2")] + [ref_line], ["M1 English-only model (zero-shot)", "M3 prompt translated back to English", "M2 model trained on all three languages", f"wrong caption ({ch:.2f}) or no text ({nt_:.2f})"],
           loc="upper left", bbox_to_anchor=((xb - 0.02) / W, yt(2.61) / H), fontsize=6.3, frameon=False, ncol=1, handlelength=1.3, handleheight=0.75, borderaxespad=0.0, labelspacing=0.22)

# ============================ panel C: cost relative to the default (a longer bar is always a bigger loss)
xc0 = 4.585
head(xc0 - 0.03, "c", "Cost relative to the default")
sub(xc0, 0.30, "Default: raster order, English prompt. Longer bar\n= bigger loss; dashed box = cost before a repair.")
L1 = S["lang"]["M1/en"]; O = S["order"]
groups = [(1.0, "Order (vs. raster)", [("Prompt-first", O["pfirst"], O["raster"], ORD_COL["pfirst"], "o", False), ("Prompt-shuffled", O["pshuf"], O["raster"], ORD_COL["pshuf"], "o", False)]),
          (1.64, "Language (vs. English prompt)", [("Hindi, zero-shot", S["lang"]["M1/hi"], L1, MC["M1"], "l", False), ("Bengali, zero-shot", S["lang"]["M1/bn"], L1, MC["M1"], "l", False),
                                                  ("Bengali + translate back", S["lang"]["M3/bn"], L1, MC["M3"], "l", True), ("Bengali + mixed training", S["lang"]["M2/bn"], L1, MC["M2"], "l", True)])]
f0, r0, sF, sR = 5.70, 6.42, 0.0148, 0.0108; hb, pitch = 0.13, 0.20     # x of the zero lines (inches), inches per unit, bar height and row pitch
zsF = mean(S["lang"]["M1/bn"]["fid"]) - mean(L1["fid"]); zsR = -100 * (mean(S["lang"]["M1/bn"]["attr_recall"]) - mean(L1["attr_recall"]))   # zero-shot Bengali cost: dashed box behind the repaired rows
for xh, ttl, sb in ((f0 + 0.23, "Quality lost", "(FID increase)"), (r0 + 0.185, "Alignment lost", "(recall points)")):
    T(xh, yt(0.645), ttl, fontsize=6.6, ha="center", va="top", color=INK, fontweight="bold"); T(xh, yt(0.78), sb, fontsize=6.1, ha="center", va="top", color=INK2)
LINE = lambda x0, x1, y0, y1, **kw: fig.add_artist(plt.Line2D([x0 / W, x1 / W], [y0 / H, y1 / H], **kw))
for gy, ttl, rws in groups:
    T(xc0, yt(gy), ttl, fontsize=6.7, ha="left", va="center", color=INK, fontweight="bold"); LINE(xc0, 6.93, yt(gy + 0.095), yt(gy + 0.095), color="#CFCFCF", lw=0.6)
    ys = [gy + 0.25 + k * pitch for k in range(len(rws))]
    for x0 in (f0, r0): LINE(x0, x0, yt(ys[0] - 0.10), yt(ys[-1] + 0.085), color=INK2, lw=0.6)
    for (lab, d, b, c, kind, rep), y in zip(rws, ys):
        kr = "attr_recall_mentioned" if kind == "o" else "attr_recall"; dF = mean(d["fid"]) - mean(b["fid"]); dR = -100 * (mean(d[kr]) - mean(b[kr]))
        T(f0 - 0.07, yt(y), lab, fontsize=6.6, ha="right", va="center", color=INK)
        for x0, s_, v, z in ((f0, sF, dF, zsF), (r0, sR, dR, zsR)):
            if rep: fig.add_artist(Rectangle((x0 / W, (yt(y) - hb / 2) / H), z * s_ / W, hb / H, fill=False, ec=INK3, lw=0.7, ls=(0, (2.5, 1.8)), transform=fig.transFigure))
            fig.add_artist(Rectangle((x0 / W, (yt(y) - hb / 2) / H), max(v, 0) * s_ / W, hb / H, fc=c, ec="none", transform=fig.transFigure))
            T(x0 + max(v, 0) * s_ + 0.03, yt(y), "0.0" if abs(v) < 0.05 else f"{v:.1f}", fontsize=6.4, ha="left", va="center", color=INK)
yb = yt(2.60)
for x0, s_, ticks in ((f0, sF, (0, 10, 20, 30)), (r0, sR, (0, 20))):
    LINE(x0, x0 + ticks[-1] * s_, yb, yb, color=AXC, lw=0.6)
    for tv in ticks: LINE(x0 + tv * s_, x0 + tv * s_, yb, yb - 0.03, color=AXC, lw=0.6); T(x0 + tv * s_, yb - 0.045, str(tv), fontsize=6.1, ha="center", va="top", color=INK2)
T(xc0, yt(2.835), "Order: costs mostly image quality. Language: costs\nmostly alignment, and that was repaired.", fontsize=6.3, va="top", color=INK, linespacing=1.15)
savefig(fig, "fig_teaser", tight=False); print("teaser done, illustrative test prompt index", te[j])
