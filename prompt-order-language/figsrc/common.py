"""Shared style, palette and loaders for all figure / table scripts. Run scripts from anywhere: paths are relative to the paper folder."""
import json, glob, os, re, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, FIG, TAB = ROOT + "/results", ROOT + "/figures", ROOT + "/tables"
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
# ---- figure style (camera-ready). Every figure is drawn at the width it is printed at, so the font sizes below are the printed sizes:
#      main paper (acmart sigconf) column 241 pt = 3.34 in, text width 506 pt = 7.0 in; supplement (acmart manuscript) text width 430 pt = 5.95 in.
COLW, TEXTW, SUPPW = 3.34, 7.0, 5.95
INK, INK2, INK3, AXC, GRIDC = "#1A1A1A", "#4D4D4D", "#7A7A7A", "#A6A6A6", "#E6E6E6"   # text, secondary text, notes, axes/ticks, gridlines
def _otf_to_ttf(src, dst):
    """CFF-flavoured OpenType -> TrueType outlines (fontTools cu2qu, max error 1 font unit), so that the PDF backend embeds a standard CID TrueType subset."""
    from fontTools.ttLib import TTFont, newTable
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    f = TTFont(src); order = f.getGlyphOrder(); gs = f.getGlyphSet(); q = {}
    for g in order: pen = TTGlyphPen(gs); gs[g].draw(Cu2QuPen(pen, 1.0, reverse_direction=True)); q[g] = pen.glyph()
    f["loca"] = newTable("loca"); f["glyf"] = glyf = newTable("glyf"); glyf.glyphOrder = order; glyf.glyphs = q; del f["CFF "]
    if "VORG" in f: del f["VORG"]
    glyf.compile(f); f["maxp"] = m = newTable("maxp"); m.tableVersion = 0x00010000
    for k in ("maxTwilightPoints", "maxStorage", "maxFunctionDefs", "maxInstructionDefs", "maxStackElements", "maxSizeOfInstructions"): setattr(m, k, 0)
    m.maxZones = 1; m.maxComponentElements = max([len(getattr(g, "components", None) or []) for g in glyf.glyphs.values()] + [0]); m.compile(f)
    post = f["post"]; post.formatType = 2.0; post.extraNames = []; post.mapping = {}; post.glyphOrder = order
    try: post.compile(f)
    except OverflowError: post.formatType = 3
    f.sfntVersion = "\000\001\000\000"; f.save(dst)
def _biolinum():
    """Linux Biolinum (the sans of the ACM template) from the TeX installation, converted once to TrueType outlines (cached in the temp folder)
    and embedded as CID TrueType subsets, never as Type 3. Without TeX Live or fontTools the figures fall back to DejaVu Sans."""
    import subprocess, tempfile, logging
    from matplotlib import font_manager as fm
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    cache = os.path.join(tempfile.gettempdir(), "vilama_biolinum_ttf"); os.makedirs(cache, exist_ok=True); ok = False
    for f in ("LinBiolinum_R", "LinBiolinum_RB", "LinBiolinum_RI"):
        dst = f"{cache}/{f}.ttf"
        try:
            if not os.path.exists(dst):
                src = subprocess.run(["kpsewhich", f + ".otf"], capture_output=True, text=True, timeout=20).stdout.strip()
                if not src: continue
                _otf_to_ttf(src, dst + ".part"); os.replace(dst + ".part", dst)
            fm.fontManager.addfont(dst); ok = True
        except Exception as e: print("Biolinum unavailable, using DejaVu Sans:", repr(e)[:120])
    return ok
_BIO = _biolinum()
plt.rcParams.update({"font.family": (["Linux Biolinum O"] if _BIO else []) + ["DejaVu Sans"],   # DejaVu Sans only as per-glyph fallback (e.g. check marks)
                     "font.size": 7.5, "text.color": INK, "axes.titlesize": 7.5, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlepad": 3.5, "axes.titlelocation": "left",
                     "axes.labelsize": 7.5, "axes.labelcolor": INK, "axes.labelpad": 2.5, "axes.edgecolor": AXC, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "xtick.color": AXC, "ytick.color": AXC, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.pad": 2, "ytick.major.pad": 2,
                     "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "grid.color": GRIDC, "grid.linewidth": 0.5, "grid.linestyle": "-",
                     "legend.fontsize": 7, "legend.frameon": False, "legend.handlelength": 1.5, "legend.handletextpad": 0.4, "legend.labelspacing": 0.3,
                     "legend.columnspacing": 1.0, "legend.borderaxespad": 0.3, "legend.borderpad": 0.3,
                     "lines.linewidth": 1.4, "lines.markersize": 4, "lines.markeredgewidth": 0.6, "lines.markeredgecolor": "white",
                     "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round", "hatch.color": "white", "hatch.linewidth": 0.6,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "figure.dpi": 150, "savefig.dpi": 300})
if _BIO: plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Linux Biolinum O", "mathtext.it": "Linux Biolinum O:italic", "mathtext.bf": "Linux Biolinum O:bold", "mathtext.sf": "Linux Biolinum O"})
def sub(ax, letter, text="", **kw):
    """CVPR-style panel title: bold '(a) text', left-aligned over the axes."""
    return ax.set_title(f"({letter}) {text}".strip(), **kw)
def ygrid(ax, which="y"): ax.grid(axis=which, zorder=0); ax.set_axisbelow(True)
# ---- semantic palette, checked with the dataviz validator (CVD and normal-vision separation of every pair that appears together).
#      Output side (orders): Okabe-Ito hues, raster = neutral reference. Input side: languages in three validated blues; models M1 = neutral (zero-shot reference), M3 mauve, M2 green.
ORD = ["raster", "random", "centre", "pfirst", "plast", "pshuf"]
ORD_LAB = {"raster": "Raster", "random": "Random", "centre": "Centre-out", "pfirst": "Prompt-first", "plast": "Prompt-last", "pshuf": "Prompt-shuffled"}
ORD_COL = {"raster": "#4D4D4D", "random": "#0072B2", "centre": "#009E73", "pfirst": "#D55E00", "plast": "#CC79A7", "pshuf": "#E69F00"}
CTRL_COL = {"mfirst": "#8C8C8C", "pshufl": "#E8C07A", "pshuf2": "#F0C060", "pshufc": "#996B00", "pshuflc": "#C9A55A", "kord": "#7B3294", "prand": "#7B3294", "prand_dyn": "#C2A5CF"}
LANGS = ["en", "hi", "bn"]; LANG_LAB = {"en": "English", "hi": "Hindi", "bn": "Bengali"}
LANG_COL = {"en": "#1F4E96", "hi": "#3A86D4", "bn": "#74B9EE"}
MODEL_COL = {"M1": "#A3A3A3", "M3": "#A4559A", "M2": "#1B7F5C"}
ADAPT_COL = "#6A4CE2"      # entropy-adaptive decoding schedules (fixed temperatures: INK2)
MODEL_LAB = {"M1": "M1 English-only (zero-shot)", "M3": "M3 translate-then-generate", "M2": "M2 mixed-language training"}
RELI = ["smile", "glasses", "hat", "beard", "blond", "male", "female"]
ATTR_RE = {"smile": r"\bsmil", "glasses": r"glasses", "hat": r"\bhat\b|\bcap\b", "beard": r"beard|mustache", "blond": r"blond", "male": r"\bman\b", "female": r"\bwoman\b"}
SEEDS = [42, 43, 44]

def jload(p): return json.load(open(p))
def order_eval(o, seed, tag=""):
    p = f"{RES}/logs/eval_{o}_s{seed}{tag}.json"; return jload(p) if os.path.exists(p) else None
def ml_eval(name, tag):
    p = f"{RES}/logs/mleval_{name}_{tag}.json"; return jload(p) if os.path.exists(p) else None
def ms(v, d=2):
    """mean and sample std (ddof=1; ddof=0 if a single value)"""
    v = np.asarray(v, float); return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0
def fmt(v, d=2, bold=False):
    m, s = ms(v); t = f"{m:.{d}f}" + (f"$\\pm${s:.{d}f}" if len(v) > 1 else ""); return "\\textbf{" + t + "}" if bold else t
def savefig(fig, name, tight=True):
    """tight=False keeps the exact figure size (hand-laid-out figures drawn at their printed size)."""
    kw = dict(bbox_inches="tight", pad_inches=0.015) if tight else {}
    fig.savefig(f"{FIG}/{name}.pdf", metadata={"CreationDate": None}, **kw); fig.savefig(f"{FIG}/{name}.png", dpi=220, **kw); plt.close(fig)
def attr_flags(caps):
    return {a: np.array([bool(re.search(p, c.lower())) for c in caps]) for a, p in ATTR_RE.items()}

def sg(v, d=2):
    """signed number for LaTeX tables: typographic minus, no signed zero"""
    t = f"{v:+.{d}f}"
    return f"{0:.{d}f}" if float(t) == 0 else t.replace("-", "$-$")
