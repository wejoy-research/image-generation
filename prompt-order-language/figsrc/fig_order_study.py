"""Figures for the ordering study (RQ1): order maps, training curves + variability, per-seed metrics incl. temperature sensitivity.
Camera-ready restyle: every figure is drawn at the width it is printed at (main column COLW, supplement text width SUPPW), panel titles '(a) ...',
all text in ink, colour only on the marks. Data and the derived numbers (order_variability.json) are unchanged."""
import sys, csv, textwrap; sys.path.insert(0, __file__.rsplit("/", 1)[0]); from common import *
from matplotlib.lines import Line2D

from matplotlib.legend_handler import HandlerTuple
from matplotlib.ticker import FuncFormatter
pk = np.load(f"{RES}/pack/vis_pack.npz"); caps = jload(f"{RES}/data/captions.json"); sp = jload(f"{RES}/data/split.json")
P = np.load(f"{RES}/data/pred_sal.npy"); te = np.array(sp["test"]); tr = np.array(sp["train"])
BAND = "#F2F2F2"                       # neutral group band
def noframe(a): a.set_xticks([]); a.set_yticks([]); [s_.set_visible(False) for s_ in a.spines.values()]
def strip_key(fig, x, y, w, W, H, left, right, fs=6.2):
    """colour key 'left [yellow ... purple] right', in inches from the bottom-left corner of the figure"""
    a = fig.add_axes([x / W, y / H, w / W, 0.05 / H]); a.imshow(np.linspace(0, 1, 64)[None, :], aspect="auto", cmap="viridis_r"); noframe(a)
    fig.text((x - 0.045) / W, (y + 0.025) / H, left, fontsize=fs, color=INK2, ha="right", va="center"); fig.text((x + w + 0.045) / W, (y + 0.025) / H, right, fontsize=fs, color=INK2, ha="left", va="center")
# ---------------- (1) order maps for four rule-selected prompts (first test caption containing hat / blond / beard / smile)   [supplement, text width]
pick = pk["pick"]; n = len(pick)
t_, g_, G_ = 0.575, 0.035, 0.12                       # tile, gap between tiles, extra gap after the relevance column (inches)
hh, fh = 0.40, 0.25; W1 = SUPPW; H1 = hh + n * t_ + (n - 1) * g_ + fh
fig = plt.figure(figsize=(W1, H1)); x_ = [W1 - 0.01 - (8 * t_ + 6 * g_ + G_) + c * (t_ + g_) + (G_ - g_ if c >= 2 else 0) for c in range(8)]
heads = ["Image", "Predicted\nrelevance"] + [ORD_LAB[o].replace("Prompt-", "Prompt-\n") for o in ORD]
for r in range(n):
    y = H1 - hh - (r + 1) * t_ - r * g_
    for c in range(8):
        a = fig.add_axes([x_[c] / W1, y / H1, t_ / W1, t_ / H1]); noframe(a)
        if c == 0: a.imshow(pk["pick_img"][r])
        elif c == 1: a.imshow(pk["pick_sal"][r].reshape(8, 8), cmap="viridis", interpolation="nearest")
        else: a.imshow(pk[f"order_{ORD[c - 2]}"][r].reshape(8, 8), cmap="viridis_r", interpolation="nearest")
    fig.text((x_[0] - 0.07) / W1, (y + t_ / 2) / H1, "\n".join(textwrap.wrap(caps[pick[r]].replace("a photography of ", ""), 19)), fontsize=6.4, color=INK2, ha="right", va="center", linespacing=1.15)
yb_ = H1 - hh + 0.085
for c, t in enumerate(heads):
    xm = x_[c] + t_ / 2; fig.text(xm / W1, yb_ / H1, t, fontsize=6.4, fontweight="bold", color=INK, ha="center", va="bottom", linespacing=1.05)
    if c >= 2: fig.add_artist(Line2D([(xm - 0.17) / W1, (xm + 0.17) / W1], [(yb_ - 0.045) / H1] * 2, color=ORD_COL[ORD[c - 2]], lw=2.0, solid_capstyle="butt"))
strip_key(fig, x_[1] + 0.13, 0.075, t_ - 0.26, W1, H1, "high", "low")
xo0, xo1 = x_[2], x_[7] + t_; strip_key(fig, (xo0 + xo1) / 2 - 0.55, 0.075, 1.10, W1, H1, "generated first", "last")
savefig(fig, "fig_orders", tight=False)
# ---------------- (2) training curves + variability
def curves(o):
    out = []
    for s in SEEDS:
        p = f"{RES}/logs/ar_{o}_s{s}.csv"
        if os.path.exists(p):
            v = [float(r["val_nll"]) for r in csv.DictReader(open(p))]
            if len(v) == 50: out.append(v)   # completed runs only
    return np.array(out)
def rank(A): return A.argsort(1).argsort(1).astype(float)
pt = P[te]; r = rank(pt); r -= r.mean(1, keepdims=True); r /= np.linalg.norm(r, axis=1, keepdims=True); C = r @ r.T; pw = C[np.triu_indices(len(te), 1)]
LABS = dict(ORD_LAB, pshuf2="Prompt-shuffled 2", prand="Per-image random", prand_dyn="Resampled random"); COLS = dict(ORD_COL, **CTRL_COL)
# ---------------- (2a) supplement: training curves + variability histogram
fig, ax = plt.subplots(1, 2, figsize=(SUPPW, 2.0), gridspec_kw={"width_ratios": [1.45, 1.0]})
for o in ORD:
    c = curves(o)
    if len(c): ep = np.arange(1, c.shape[1] + 1); ax[0].plot(ep, c.mean(0), color=ORD_COL[o], label=ORD_LAB[o], lw=1.2); ax[0].fill_between(ep, c.min(0), c.max(0), color=ORD_COL[o], alpha=0.16, lw=0)
for o in ["prand", "prand_dyn"]:
    c = curves(o)
    if len(c) and c.shape[1] > 40: ep = np.arange(1, c.shape[1] + 1); ax[0].plot(ep, c.mean(0), color=COLS[o], ls=(0, (3, 1.6)), label=LABS[o], lw=1.1)
ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Validation NLL (nats/token)"); ax[0].set_ylim(4.7, 6.15); ax[0].set_xlim(1, 50); ygrid(ax[0])
ax[0].legend(fontsize=6.3, loc="upper right", ncol=2, handlelength=1.6, columnspacing=0.9); sub(ax[0], "a", "Training curves (mean and range over seeds)")
ax[1].hist(pw, bins=40, color=ORD_COL["pfirst"], edgecolor="white", linewidth=0.35, zorder=2); ax[1].axvline(pw.mean(), color=INK, lw=0.8, ls=(0, (3, 2)), zorder=3)
ax[1].text(pw.mean() + 0.02, 0.97, f"mean {pw.mean():.2f}", transform=ax[1].get_xaxis_transform(), fontsize=6.3, color=INK2, ha="left", va="top")
ax[1].set_xlabel("Rank correlation of two prompts' orders"); ax[1].set_ylabel("Pairs of test prompts"); ygrid(ax[1])
ax[1].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:.0f}k" if v else "0")); sub(ax[1], "b", "Prompt-first orders, all test pairs")
plt.tight_layout(w_pad=1.2, pad=0.3); savefig(fig, "fig_order_curves")
# ---------------- (2b) main paper (single column): test NLL against the number of DISTINCT orders seen in training, one strip per policy, grouped by that number
def nll_of(name):
    return [order_eval(name, s_)["test_nll"] for s_ in SEEDS if order_eval(name, s_)]
def ctrl_of(o_):
    return [jload(f"{RES}/logs/eval_{o_}_s{s_}.json")["test_nll"] for s_ in SEEDS if os.path.exists(f"{RES}/logs/eval_{o_}_s{s_}.json")]
GROUPS = [("one\norder", [("raster", "Raster", ORD_COL["raster"]), ("centre", "Centre-out", ORD_COL["centre"]), ("mfirst", "Mean-rel.-first", CTRL_COL["mfirst"]), ("random", "Random", ORD_COL["random"])]),
          ("$K$ random\norders", [(f"kord{k}", f"$K{{=}}{k}$", CTRL_COL["kord"]) for k in (2, 4, 16, 256)]),
          ("one per\nprompt", [("pfirst", "Prompt-first", ORD_COL["pfirst"]), ("plast", "Prompt-last", ORD_COL["plast"])]),
          # camera-ready (review W6): the shuffled controls use the same 8,057 orders but pair them PER IMAGE, so they get their own group
          ("shuffled,\nper image", [("pshuf", "Prompt-shuffled", ORD_COL["pshuf"]), ("pshufl", "Prompt-shuf. (last)", CTRL_COL["pshufl"])]),
          ("random,\nper image", [("prand", "Per-image rand.", CTRL_COL["prand"]), ("prand_dyn", "Resampled rand.", CTRL_COL["prand_dyn"])])]
# camera-ready (review W1), only with CR_FIG2=1: the caption-level controls of the re-run (results_cr/logs): the same 8,057 orders as prompt-first, one per caption, never the caption's own;
# placed next to prompt-first, which differs from them only in the pairing
CRL = ROOT + "/results_cr/logs"
if os.environ.get("CR_FIG2") == "1" and all(os.path.exists(f"{CRL}/eval_{o_}_s{s_}.json") for o_ in ("pshufc", "pshuflc") for s_ in SEEDS):
    GROUPS.insert(3, ("shuffled,\nper caption", [("pshufc", "Prompt-shuffled", CTRL_COL["pshufc"]), ("pshuflc", "Prompt-shuf. (last)", CTRL_COL["pshuflc"])]))
fig, ax = plt.subplots(figsize=(COLW, 2.065)); xs, tl, gx = 0, [], []; rng = np.random.RandomState(0); has_dbl = [False]
base = np.mean(nll_of("raster"))
for gname, items in GROUPS:
    x0 = xs
    for o_, lab_, c_ in items:
        v = [jload(f"{CRL}/eval_{o_}_s{s_}.json")["test_nll"] for s_ in SEEDS] if o_ in ("pshufc", "pshuflc") else (ctrl_of(o_) if o_ in ("mfirst", "pshufl") else nll_of(o_))
        if v:
            ax.scatter(xs - 0.12 + rng.uniform(-0.08, 0.08, len(v)), v, s=10, color=c_, zorder=3, edgecolors="white", linewidths=0.35); ax.hlines(np.mean(v), xs - 0.32, xs + 0.08, color=c_, lw=1.5, zorder=4)
        vd = nll_of(f"{o_}_dbl")      # same order with an own-cell embedding on every input token (hollow markers)
        if vd:
            ax.scatter(xs + 0.22 + rng.uniform(-0.06, 0.06, len(vd)), vd, s=10, facecolors="white", edgecolors=c_, linewidths=0.75, zorder=3); ax.hlines(np.mean(vd), xs + 0.08, xs + 0.36, color=c_, lw=1.0, ls=(0, (2, 1)), zorder=4); has_dbl[0] = True
        tl.append((xs, lab_)); xs += 1
    gx.append((x0 - 0.5, xs - 0.5, gname)); xs += 0.5
ax.axhline(base, color=INK3, lw=0.6, ls=(0, (1, 1.5)), zorder=1)
if has_dbl[0]:
    ax.legend([Line2D([], [], ls="none", marker="o", ms=3.4, color=INK2, markeredgecolor="white", markeredgewidth=0.35), Line2D([], [], ls="none", marker="o", ms=3.4, markerfacecolor="white", markeredgecolor=INK2, markeredgewidth=0.75)],
              ["main design", "with own-cell embedding"], fontsize=6.1, loc="lower right", bbox_to_anchor=(1.0, 0.07), handletextpad=0.15, borderaxespad=0.15, labelspacing=0.2)
for x0, x1, gname in gx:
    ax.axvspan(x0, x1, color=BAND, lw=0, zorder=0); ax.text((x0 + x1) / 2, 1.012, gname, transform=ax.get_xaxis_transform(), fontsize=6.0, ha="center", va="bottom", color=INK, linespacing=0.95)
ax.set_xticks([t[0] for t in tl]); ax.set_xticklabels([t[1] for t in tl], rotation=45, ha="right", rotation_mode="anchor", fontsize=6.2); ax.tick_params(axis="y", labelsize=6.5); ax.tick_params(axis="x", length=0, pad=2.5)
ax.set_ylabel("Test NLL (nats/token) ↓", fontsize=7); ax.set_xlim(-0.7, xs - 0.8); ax.spines["bottom"].set_visible(False); ax.grid(axis="y", color="white", lw=0.6, zorder=0.5)
plt.tight_layout(pad=0.25); savefig(fig, "fig_order_analysis")
# ---------------- (2c) supplement: teacher-forced NLL per generation step (test images; CPU analysis of the checkpoints)
pp = f"{RES}/logs/order_pos_nll.npz"
if os.path.exists(pp):
    A_ = np.load(pp)
    def pos(name): v = [A_[f"{name}_s{s_}"] for s_ in SEEDS if f"{name}_s{s_}" in A_]; return np.array(v) if v else None
    SER = [("raster", "Raster", ORD_COL["raster"]), ("random", "Random (one fixed order)", ORD_COL["random"]), ("pfirst", "Prompt-first", ORD_COL["pfirst"]), ("pshuf", "Prompt-shuffled", ORD_COL["pshuf"]),
           ("prand", "Per-image random", CTRL_COL["prand"]), ("pfirst_dbl", "Prompt-first + own cell", ORD_COL["pfirst"])]
    fig, ax = plt.subplots(1, 2, figsize=(SUPPW, 2.25), gridspec_kw={"width_ratios": [1.3, 1]}); st = np.arange(1, 65); hd = {}
    for nm, lab, col in SER:
        v = pos(nm)
        if v is not None: hd[nm] = ax[0].plot(st, v.mean(0), color=col, ls=(0, (3, 1.6)) if nm.endswith("_dbl") else "-", lw=1.1, label=lab)[0]
    ax[0].set_xlabel("Generation step $i$"); ax[0].set_ylabel("Teacher-forced NLL of token $i$"); ax[0].set_xlim(1, 64); ygrid(ax[0]); sub(ax[0], "a", "NLL per generation step")
    base = pos("random"); q = np.arange(4); hb = {}
    if base is not None:
        for nm, off in [("pfirst", -0.27), ("pshuf", -0.09), ("prand", 0.09), ("pfirst_dbl", 0.27)]:
            v = pos(nm)
            if v is None: continue
            col = dict((s_[0], s_[2]) for s_ in SER)[nm]; d = (v.mean(0) - base.mean(0)).reshape(4, 16).mean(1)
            hb[nm] = ax[1].bar(q + off, d, 0.17, color="white" if nm.endswith("_dbl") else col, edgecolor=col, linewidth=0.8 if nm.endswith("_dbl") else 0, zorder=2)
        ax[1].axhline(0, color=INK2, lw=0.6, zorder=3); ax[1].set_xticks(q); ax[1].set_xticklabels(["steps 1–16", "17–32", "33–48", "49–64"]); ax[1].tick_params(axis="x", length=0)
        ax[1].set_ylabel("Excess NLL vs. fixed random order"); ygrid(ax[1]); sub(ax[1], "b", "Excess NLL by quarter of the sequence")
    hs, ls_ = [], []
    for nm, lab, col in SER:
        if nm in hd: hs.append((hd[nm], hb[nm]) if nm in hb else hd[nm]); ls_.append(lab)
    fig.legend(hs, ls_, loc="upper center", ncol=6, fontsize=6.3, bbox_to_anchor=(0.5, 1.0), handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)}, handlelength=2.2, columnspacing=1.0)
    plt.tight_layout(w_pad=1.2, pad=0.3, rect=(0, 0, 1, 0.9)); savefig(fig, "fig_order_pos")
# ---------------- (2d) supplement: FID and recall against the sampling temperature for raster / prompt-first / prompt-shuffled (seed-42 checkpoints)
TT = [(0.5, "_T05"), (0.6, "_T06"), (0.7, "_T07"), (0.8, "_T08"), (1.0, "")]
if all(order_eval(o, 42, tg) for o in ("raster", "pfirst", "pshuf") for _, tg in TT):
    fig, ax = plt.subplots(1, 2, figsize=(SUPPW, 1.9))
    for o in ("raster", "pfirst", "pshuf"):
        for k_, (mk_, lab_) in enumerate((("fid", "FID ↓"), ("attr_recall_mentioned", "Attribute recall ↑"))):
            ax[k_].plot([t for t, _ in TT], [order_eval(o, 42, tg)[mk_] for _, tg in TT], marker="o", ms=3.6, lw=1.2, color=ORD_COL[o], label=ORD_LAB[o]); ax[k_].set_xlabel("Sampling temperature $T$"); ax[k_].set_ylabel(lab_)
    for k_, t_ in enumerate(("Image quality", "Alignment")): ygrid(ax[k_]); ax[k_].set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0]); sub(ax[k_], "ab"[k_], t_)
    ax[0].legend(fontsize=6.3); plt.tight_layout(w_pad=1.2, pad=0.3); savefig(fig, "fig_order_T")
elif not os.path.exists(f"{FIG}/fig_order_T.pdf"):      # stub so that the supplement compiles while the temperature controls are still running
    fig, a_ = plt.subplots(figsize=(3.0, 0.8)); a_.axis("off"); a_.text(0.5, 0.5, "[pending: temperature controls still running]", ha="center", va="center", fontsize=7, color="red"); savefig(fig, "fig_order_T")
# ---------------- (2e) supplement: validation-NLL gap between prompt-first and raster over training, 50-epoch and 200-epoch runs   (printed at 0.55 of the text width)
def val_curve(o, sd_, tag=""):
    pth = f"{RES}/logs/ar_{o}{tag}_s{sd_}.csv"
    return np.array([float(r["val_nll"]) for r in csv.DictReader(open(pth))]) if os.path.exists(pth) else None
def gap_curve(tag, seeds):
    g = []
    for sd_ in seeds:
        a_, b_ = val_curve("pfirst", sd_, tag), val_curve("raster", sd_, tag)
        if a_ is not None and b_ is not None and len(a_) == len(b_) and len(a_) >= 50: g.append(a_ - b_)
    return np.array(g) if g else None
g50, g200 = gap_curve("", SEEDS), gap_curve("_e200", (42, 43))
if g50 is not None and g200 is not None and g200.shape[1] >= 200:
    fig, ax = plt.subplots(figsize=(0.55 * SUPPW, 1.85))
    for g_, lab_, col_ in ((g50, "50-epoch runs (3 seeds)", INK3), (g200, "200-epoch runs (2 seeds)", ORD_COL["pfirst"])):
        ep = np.arange(1, g_.shape[1] + 1); ax.plot(ep, g_.mean(0), color=col_, label=lab_, lw=1.2); ax.fill_between(ep, g_.min(0), g_.max(0), color=col_, alpha=0.18, lw=0)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Val. NLL, prompt-first $-$ raster"); lo_ = min(g50.min(), g200.min()); ax.set_ylim(min(0.0, np.floor(lo_ * 10) / 10), np.ceil(max(g50.max(), g200.max()) * 10) / 10 + 0.05); ax.set_xlim(1, 200); ygrid(ax); ax.legend(fontsize=6.3, loc="upper right")
    plt.tight_layout(pad=0.3); savefig(fig, "fig_gap_budget")
elif not os.path.exists(f"{FIG}/fig_gap_budget.pdf"):
    fig, a_ = plt.subplots(figsize=(3.0, 0.8)); a_.axis("off"); a_.text(0.5, 0.5, "[pending: 200-epoch runs]", ha="center", va="center", fontsize=7, color="red"); savefig(fig, "fig_gap_budget")
fig, a_ = plt.subplots(figsize=(1.8, 1.8)); a_.imshow(P[tr].mean(0).reshape(8, 8), cmap="viridis", interpolation="nearest"); a_.set_title("Mean predicted relevance (train)", fontsize=6.5, loc="center"); noframe(a_); savefig(fig, "fig_supp_meanmap")
json.dump({"mean_pairwise_spearman": float(pw.mean()), "p5": float(np.percentile(pw, 5)), "p95": float(np.percentile(pw, 95))}, open(f"{RES}/order_variability.json", "w"))
# ---------------- (3) per-seed metrics, T=1 (dots) vs T=0.7 seed 42 (hollow diamonds)  [supplement]
mets = [("test_nll", "Test NLL ↓"), ("fid", "FID ↓"), ("clip_score", "CLIP score ↑"), ("attr_recall_mentioned", "Attribute recall ↑")]
fig, ax = plt.subplots(1, 4, figsize=(SUPPW, 2.15))
for k, (mk, ml) in enumerate(mets):
    for j, o in enumerate(ORD):
        v = [order_eval(o, s)[mk] for s in SEEDS if order_eval(o, s)]; ax[k].scatter([j] * len(v), v, color=ORD_COL[o], s=14, zorder=3, edgecolors="white", linewidths=0.4); ax[k].hlines(np.mean(v), j - 0.3, j + 0.3, color=ORD_COL[o], lw=1.5, zorder=4)
        r7 = order_eval(o, 42, "_T07")
        if r7 and mk != "test_nll": ax[k].scatter([j + 0.0], [r7[mk]], marker="D", facecolors="white", edgecolors=ORD_COL[o], s=15, zorder=3, linewidths=0.9)
    ax[k].set_xticks(range(6)); ax[k].set_xticklabels([ORD_LAB[o] for o in ORD], rotation=45, ha="right", rotation_mode="anchor", fontsize=6.3); ax[k].tick_params(axis="x", length=0)
    ax[k].set_xlim(-0.6, 5.6); ygrid(ax[k]); sub(ax[k], "abcd"[k], ml)
fig.legend([Line2D([], [], ls="none", marker="o", ms=3.6, color=INK2, markeredgecolor="white", markeredgewidth=0.4), Line2D([], [], ls="none", marker="D", ms=3.4, markerfacecolor="white", markeredgecolor=INK2, markeredgewidth=0.9)],
           ["$T{=}1$, three seeds (bar: mean)", "$T{=}0.7$, seed 42"], loc="upper center", ncol=2, fontsize=6.3, bbox_to_anchor=(0.5, 1.0))
plt.tight_layout(w_pad=0.8, pad=0.3, rect=(0, 0, 1, 0.92)); savefig(fig, "fig_order_metrics"); print("order figures done")
