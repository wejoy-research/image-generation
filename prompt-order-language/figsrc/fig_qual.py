"""Qualitative supplement figures from the coupled-noise samples (shared Gumbel noise per prompt across all conditions).
(1) unselected: the first 8 test prompts, all six (model, language) conditions, T=1 and T=0.7.
(2) failure cases: first 6 test prompts where an attribute stated in the English caption is detected in M1-English but NOT in M1-Bengali
    (outcome-conditioned selection, declared as such); shows the Bengali prompt, its round-trip translation, and whether M2 recovers it.
Camera-ready restyle: sample grids at the supplement text width (SUPPW), thin white gaps, row labels in ink (model bracket + language), no coloured frames."""
import sys, textwrap; sys.path.insert(0, __file__.rsplit("/", 1)[0]); from common import *
from indic import render, show
from matplotlib.lines import Line2D
caps = jload(f"{RES}/data/captions.json"); bn = jload(f"{RES}/data/captions_bn.json"); hi = jload(f"{RES}/data/captions_hi.json"); sp = jload(f"{RES}/data/split.json"); te = sp["test"]
bn2 = jload(f"{RES}/data/captions_bn2en.json") if os.path.exists(f"{RES}/data/captions_bn2en.json") else None
def short(i): return caps[i].replace("a photography of ", "")
def tile(fig, x, y, w, h, W, H, img):
    a = fig.add_axes([x / W, y / H, w / W, h / H]); a.imshow(img); a.set_xticks([]); a.set_yticks([]); [s_.set_visible(False) for s_ in a.spines.values()]; return a
MODEL_LONG = {"M1": "M1 (English-only)", "M2": "M2 (three languages)"}
GOOD, BAD = "#1E7A4E", "#C2410C"          # status (keyword kept / lost); always with a check / cross and a label; pair passes the CVD check (dataviz validator)
for T, tag in [("1.0", "T1"), ("0.7", "T07")]:
    p = f"{RES}/logs/ml_samples_T{T}.npz"
    if not os.path.exists(p) or "imgs" not in np.load(p).files: continue   # the release bundle ships the files without the sample images
    sm = np.load(p); conds = list(sm["conds"]); n = 8
    W, x0, g, G, hh = SUPPW, 0.66, 0.03, 0.09, 0.19; t = (W - x0 - 0.005 - (n - 1) * g) / n; H = hh + 6 * t + 5 * g + (G - g) + 0.01
    fig = plt.figure(figsize=(W, H)); yrow = {}
    for r, cn in enumerate(conds):
        y = H - hh - (r + 1) * t - r * g - (G - g if r >= 3 else 0); yrow[cn] = y
        for j in range(n): tile(fig, x0 + j * (t + g), y, t, t, W, H, sm["imgs"][r][j].transpose(1, 2, 0))
        fig.text((x0 - 0.05) / W, (y + t / 2) / H, LANG_LAB[cn.split("-")[1]], fontsize=6.5, color=INK, ha="right", va="center")
    for j in range(n): fig.text((x0 + j * (t + g) + t / 2) / W, (H - hh + 0.05) / H, f"Prompt {j + 1}", fontsize=6.4, color=INK2, ha="center", va="bottom")
    for mod in ("M1", "M2"):
        ys = [yrow[c] for c in conds if c.startswith(mod)]; y_lo, y_hi = min(ys) + 0.02, max(ys) + t - 0.02
        fig.add_artist(Line2D([0.16 / W] * 2, [y_lo / H, y_hi / H], color="#BDBDBD", lw=0.8))
        fig.text(0.075 / W, (y_lo + y_hi) / 2 / H, MODEL_LONG[mod], fontsize=6.6, fontweight="bold", color=INK, ha="center", va="center", rotation=90)
    savefig(fig, f"fig_supp_qual_{tag}", tight=False)
# ---- failure cases (T=1)
p = f"{RES}/logs/ml_samples_T1.0.npz"
if os.path.exists(p) and bn2 is not None and "imgs" in np.load(p).files:
    sm = np.load(p); conds = list(sm["conds"]); names = list(sm["attr_names"]); fl = attr_flags(caps); ci = {c: k for k, c in enumerate(conds)}
    cases = []
    for k, i in enumerate(te):
        for a in RELI:
            if fl[a][i] and sm["pred"][ci["M1-en"]][k][names.index(a)] and not sm["pred"][ci["M1-bn"]][k][names.index(a)]:
                kept = bool(re.search(ATTR_RE[a], bn2[i].lower())); rec = bool(sm["pred"][ci["M2-bn"]][k][names.index(a)]); cases.append((k, i, a, kept, rec)); break
        if len(cases) == 6: break
    n = len(cases); W, x0, g, gi = SUPPW, 0.62, 0.07, 0.03; t = (W - x0 - 0.005 - (n - 1) * g) / n
    hh, hb, hr = 0.50, 0.66, 0.66                       # caption header, Bengali prompt, round trip (inches)
    H = hh + 3 * t + 2 * gi + 0.05 + hb + hr; fig = plt.figure(figsize=(W, H))
    ROWS = [("M1-en", "M1", "English"), ("M1-bn", "M1", "Bengali"), ("M2-bn", "M2", "Bengali")]
    for c, (k, i, a, kept, rec) in enumerate(cases):
        xc = x0 + c * (t + g)
        fig.text(xc / W, (H - 0.02) / H, "\n".join(textwrap.wrap(short(i), 21)), fontsize=6.2, color=INK, va="top", ha="left", linespacing=1.12)
        fig.text(xc / W, (H - hh + 0.045) / H, "attribute: " + {"male": "man", "female": "woman"}.get(a, a), fontsize=6.2, fontweight="bold", color=INK, va="bottom", ha="left")
        for r, (cn, mod, lang) in enumerate(ROWS):
            y = H - hh - (r + 1) * t - r * gi; x = tile(fig, xc, y, t, t, W, H, sm["imgs"][ci[cn]][k].transpose(1, 2, 0))
            if r == 2: x.text(0.035, 0.04, ("✓ recovered" if rec else "✗ not recovered"), transform=x.transAxes, fontsize=5.9, color="white", va="bottom", ha="left", bbox=dict(fc=GOOD if rec else BAD, alpha=0.9, pad=1.1, lw=0))
            if c == 0:
                fig.text((x0 - 0.06) / W, (y + t / 2 + 0.05) / H, mod, fontsize=6.6, fontweight="bold", color=INK, ha="right", va="center")
                fig.text((x0 - 0.06) / W, (y + t / 2 - 0.06) / H, lang, fontsize=6.4, color=INK2, ha="right", va="center")
        yb = H - hh - 3 * t - 2 * gi - 0.05 - hb
        b = fig.add_axes([xc / W, yb / H, t / W, hb / H]); show(b, render(bn[i], "bn", px=44, width=330, max_lines=5, color=(26, 26, 26)), 340, 330); b.set_anchor("NW")
        q = fig.add_axes([xc / W, 0.005 / H, t / W, (hr - 0.01) / H]); q.axis("off")
        q.text(0, 1, "\n".join(textwrap.wrap("round trip: " + bn2[i], 22)[:5]), fontsize=5.9, va="top", color=INK2, linespacing=1.12, transform=q.transAxes)
        q.text(0, 0.0, "✓ keyword kept" if kept else "✗ keyword lost", fontsize=6.0, va="bottom", color=GOOD if kept else BAD, fontweight="bold", transform=q.transAxes)
    fig.text(0.005 / W, (yb + hb - 0.05) / H, "Bengali\nprompt", fontsize=6.3, color=INK2, ha="left", va="top", linespacing=1.1)
    savefig(fig, "fig_supp_failures", tight=False); print("failure cases:", [(c[1], c[2], c[3], c[4]) for c in cases])
