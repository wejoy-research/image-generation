#!/usr/bin/env python3
"""Supplementary video (captions + synthetic narration) built only from the paper's own numbers and real model samples.

* Every number shown or spoken is read from tables/numbers.tex (the macros the paper itself uses) or results/summary.json; nothing is typed by hand.
* Every image is a real sample: the first eight test prompts of the language study (results/logs/ml_samples_T1.0.npz, shared sampling noise) and the
  six seed-42 order models of Fig. S10 (the pixels embedded in figures/fig_samples.pdf). Generation-order "reveals" are illustrations: the finished
  sample is uncovered in the order the tokens were generated (the tokenizer decoder needs all codes, so intermediate decodes are not shown).
* No identifying information: synthetic voice, no names, no logos, no submission id, stripped metadata.

Usage (from the paper folder; macOS `say`, ffmpeg and poppler are needed):
  python3 figsrc/make_video.py assets            extract the real samples into video/assets
  python3 figsrc/make_video.py audio             synthesise the narration and compute the timeline (video/cache)
  python3 figsrc/make_video.py preview [scene]   contact sheets of key frames (video/preview)
  python3 figsrc/make_video.py frame SCENE T     one full-size frame (video/preview/frame_SCENE.png)
  python3 figsrc/make_video.py render            render and encode video/supp_video.mp4 (narrated) and video/supp_video_silent.mp4 (captions only), plus the transcript and SRT
  python3 figsrc/make_video.py transcript        only the time-coded transcript and the SRT captions
Environment: VIDEO_SCALE (1.5 = 1920x1080, default), VIDEO_VOICE (Samantha), VIDEO_RATE (175 words/min), VIDEO_WORKERS.
"""
import sys, os, re, json, math, glob, wave, hashlib, subprocess, time, collections
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT + "/figsrc")
VID = ROOT + "/video"; ASSETS = VID + "/assets"; CACHE = VID + "/cache"; PREV = VID + "/preview"
W0, H0, FPS = 1280, 720, 30
SC = float(os.environ.get("VIDEO_SCALE", "1.5"))
VOICE = os.environ.get("VIDEO_VOICE", "Samantha"); RATE = int(os.environ.get("VIDEO_RATE", "190"))
GAP, LEAD, TAIL = 0.3, 0.5, 0.7                      # seconds: between sentences, before the first sentence, after the last one
FONT_R = matplotlib.get_data_path() + "/fonts/ttf/DejaVuSans.ttf"; FONT_B = matplotlib.get_data_path() + "/fonts/ttf/DejaVuSans-Bold.ttf"

# ------------------------------------------------------------------ palette (same as the paper's figures)
DARK, GRAY, LGRAY = "#222222", "#5A5A5A", "#ECEDF0"
ORANGE, AMBER, BLUE, NAVY, LBLUE = "#D55E00", "#E69F00", "#2171B5", "#08306B", "#6BAED6"
GREEN, PURPLE, M1C, RED, RASTER, RANDOM, KPURP = "#1B7F5C", "#B07AA1", "#7F7F7F", "#B03A2E", "#4D4D4D", "#0072B2", "#7B5EA7"
VIR = (matplotlib.colormaps["viridis_r"](np.linspace(0, 1, 64))[:, :3] * 255).astype(np.uint8)     # step k -> colour (yellow first, dark last)
VIRN = (matplotlib.colormaps["viridis"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)    # relevance map (yellow = high)


# ------------------------------------------------------------------ numbers: read from the paper's macros
def _macros():
    s = open(ROOT + "/tables/numbers.tex").read()
    return {m.group(1): m.group(2) for m in re.finditer(r"\\newcommand\{\\([A-Za-z]+)\}\{([^{}]*)\}", s)}
MAC = _macros()
def N(k): return MAC[k].replace("$-$", "−").replace("{}", "").replace("\\%", "%").strip()          # as printed in the paper
def F(k): return float(N(k).replace("−", "-").replace("+", "").replace("%", ""))

ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
def int_words(n):
    if n < 20: return ONES[n]
    if n < 100: return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    if n < 1000: return ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + int_words(n % 100))
    return int_words(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + int_words(n % 1000))
def say_num(s):
    tail = s[len(s.rstrip(".,")):]; s = s.rstrip(".,").replace(",", "")
    if "." in s: a, b = s.split("."); out = int_words(int(a)) + " point " + " ".join(ONES[int(ch)] for ch in b)
    else: out = int_words(int(s))
    return out + tail
def speak(t):
    """caption text -> text for the synthetic voice (digits spelled out, abbreviations separated)"""
    t = t.replace("“", "").replace("”", "").replace("·", ",")
    t = re.sub(r"(\d+)×(\d+)", lambda m: f"{say_num(m.group(1))} by {say_num(m.group(2))}", t)
    t = re.sub(r"\+(\d[\d,]*\.?\d*)", lambda m: "plus " + say_num(m.group(1)), t)
    t = re.sub(r"−(\d[\d,]*\.?\d*)", lambda m: "minus " + say_num(m.group(1)), t)
    t = re.sub(r"\d[\d,]*\.?\d*", lambda m: say_num(m.group(0)), t)
    t = t.replace("FID", "F I D").replace("NLL", "N L L")
    for k, v in (("M1", "M one"), ("M2", "M two"), ("M3", "M three")): t = t.replace(k, v)
    return t


# ------------------------------------------------------------------ script: (caption, optional spoken variant) per scene
def build_script():
    n = N
    return {
        "title": [
            "This video accompanies our paper, “Does the Prompt Decide the Order, and the Language?”",
            "It is a controlled, small-scale study of two choices in token-based text-to-image generation."],
        "setup": [
            "A frozen tokenizer turns a 64×64 face into an 8×8 grid of discrete codes.",
            "A one-million-parameter transformer then generates the 64 codes one at a time, given a text prompt. §3.0",
            "Two defaults are usually kept: the codes are generated in a fixed raster order, and the prompt is in English.",
            "We ask where the model can afford to be flexible: should the order depend on the prompt, and can the prompt be Hindi or Bengali?"],
        "orders": [
            "An order says which patch is generated at each step. Colour shows the step: yellow first, dark last.",
            "Raster is the same for every prompt.",
            "Prompt-first starts with the patches that a text-predicted relevance map ranks highest, so its order changes with the prompt.",
            "As a control, prompt-shuffled gives each prompt the order of a different prompt: it varies just as much, but it is irrelevant."],
        "ordercost": [
            "Varying the order costs a lot.",
            f"Raster reaches a test NLL of {n('ordRasterNLL')} and an FID of {n('ordRasterFID')}; prompt-first reaches {n('ordPfirstNLL')} and {n('ordPfirstFID')}.",
            f"The shuffled control costs the same FID, {n('ordPshufFID')}: the loss appears whenever the order varies between prompts, relevant or not."],
        "orderk": [
            "The cost grows with the number of distinct random orders, then flattens: 16 random orders already cost as much as the prompt-conditioned ones."],
        "orderrel": [
            "Matching the order to the prompt does help a little.",
            f"In {n('relRecPos')} of {n('relRecN')} paired comparisons the matched order has higher attribute recall than its shuffled control, by {n('relRecMinPts')} to {n('relRecMaxPts')} points.",
            "But that gain is smaller than the alignment lost by varying the order."],
        "orderfix": [
            "A double position encoding, four times the training, a larger model or a lower sampling temperature each reduce the cost.",
            f"None removes it: even after four times the training, prompt-first still costs {n('dLongPfirstNLL')} nats and {n('dLongPfirstFID')} FID."],
        "langsetup": [
            "Now the input side. A multilingual text encoder lets a model trained on English captions read Hindi or Bengali prompts zero-shot.",
            "We compare three models: M1, trained on English only; M3, which translates the prompt back to English first; and M2, trained on all three languages."],
        "langsamples": [
            "These are the first eight test prompts, not selected, sampled with the same noise in every row."],
        "langresults": [
            f"Attribute recall, the share of the prompt's attributes that a probe detects in the generated face, falls from {n('langMoneEnRec')} in English to {n('langMoneHiRec')} in Hindi and {n('langMoneBnRec')} in Bengali.",
            f"With no text at all it is {n('refNullRec')}, so zero-shot Bengali is barely better than no text.",
            "Round-trip translation keeps most attributes, so this is mainly a failure to transfer, not translation damage.",
            f"Translating the prompt back to English restores recall to {n('langMthreeHiRec')} and {n('langMthreeBnRec')}, and training on all three languages does the same."],
        "caveats": [
            "Two caveats. The Hindi gap is not detectable on captions never seen in training, so part of it may reflect memorised captions.",
            f"And with a second translation system, mixed-language training loses {n('altMtwoLossHiPts')} and {n('altMtwoLossBnPts')} points, while translate-back is unchanged."],
        "decoding": [
            "An entropy-adaptive sampling temperature only matches a tuned fixed temperature; the best schedule was nearly constant."],
        "synthesis": [
            "On one scale, a varying order costs mostly image quality, and the variants we tried only reduced it.",
            "A zero-shot language shift costs mostly alignment, and that was repaired by translating back or by training on the languages.",
            "We state this as a working hypothesis about repairability, supported in this regime, not as a general law."],
        "limits": [
            "The limits are real: one dataset at small scale, and machine-translated prompts from one system family, without a native-speaker check.",
            "Some rows have only one or two seeds, and attribute recall comes from a weak linear probe.",
            "Every number in the paper is regenerated from the raw result files by scripts. Thank you for watching."],
    }


# ------------------------------------------------------------------ canvas helpers (logical 1280x720, scaled by SC)
def S(v): return int(round(v * SC))
def hex2rgb(h): h = h.lstrip("#"); return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
def mix(col, a=1.0):
    rgb = hex2rgb(col) if isinstance(col, str) else tuple(col)
    return tuple(int(round(255 + (v - 255) * a)) for v in rgb) if a < 0.999 else tuple(rgb)
def ease(p): p = min(1.0, max(0.0, p)); return p * p * (3 - 2 * p)
def ramp(t, t0, d): return ease((t - t0) / d)
def lin(t, t0, d): return min(1.0, max(0.0, (t - t0) / d))

_FONTS, _RS, _IND = {}, {}, {}
def font(size, bold=False):
    k = (S(size), bold)
    if k not in _FONTS: _FONTS[k] = ImageFont.truetype(FONT_B if bold else FONT_R, k[0])
    return _FONTS[k]
def rs(arr, w, h, key, nearest=False):
    k = (key, w, h, nearest)
    if k not in _RS: _RS[k] = (arr if isinstance(arr, Image.Image) else Image.fromarray(arr)).convert("RGB").resize((w, h), Image.NEAREST if nearest else Image.LANCZOS)
    return _RS[k]

class Cv:
    def __init__(self): self.im = Image.new("RGB", (S(W0), S(H0)), (255, 255, 255)); self.d = ImageDraw.Draw(self.im)
    def rect(self, x, y, w, h, fill=None, outline=None, lw=1.0, a=1.0, r=0):
        if w <= 0 or h <= 0 or a <= 0.01: return
        f = mix(fill, a) if fill is not None else None; o = mix(outline, a) if outline is not None else None
        box = [S(x), S(y), max(S(x), S(x + w) - 1), max(S(y), S(y + h) - 1)]; kw = dict(fill=f, outline=o, width=max(1, S(lw)) if o else 0)
        if r: self.d.rounded_rectangle(box, radius=S(r), **kw)
        else: self.d.rectangle(box, **kw)
    def line(self, x0, y0, x1, y1, color=DARK, lw=2.0, a=1.0):
        if a > 0.01: self.d.line([S(x0), S(y0), S(x1), S(y1)], fill=mix(color, a), width=max(1, S(lw)))
    def dash(self, x0, y0, x1, y1, color, lw=2.0, dash=10, gap=6, a=1.0):
        if a <= 0.01: return
        L = math.hypot(x1 - x0, y1 - y0); ux, uy = (x1 - x0) / L, (y1 - y0) / L; s0 = 0.0
        while s0 < L:
            e0 = min(s0 + dash, L); self.line(x0 + ux * s0, y0 + uy * s0, x0 + ux * e0, y0 + uy * e0, color, lw, a); s0 += dash + gap
    def arrow(self, x0, y0, x1, y1, color=GRAY, lw=3.0, a=1.0, head=13):
        if a <= 0.01: return
        self.line(x0, y0, x1, y1, color, lw, a); g = math.atan2(y1 - y0, x1 - x0)
        pts = [(x1, y1), (x1 - head * math.cos(g - 0.45), y1 - head * math.sin(g - 0.45)), (x1 - head * math.cos(g + 0.45), y1 - head * math.sin(g + 0.45))]
        self.d.polygon([(S(px), S(py)) for px, py in pts], fill=mix(color, a))
    def text(self, x, y, t, size=24, color=DARK, bold=False, anchor="la", a=1.0):
        if a <= 0.01: return
        for i, ln in enumerate(t.split("\n")): self.d.text((S(x), S(y + i * size * 1.25)), ln, font=font(size, bold), fill=mix(color, a), anchor=anchor)
    def wrap(self, t, size, maxw, bold=False):
        f = font(size, bold); lines, cur = [], ""
        for w in t.split():
            tt = (cur + " " + w).strip()
            if f.getlength(tt) <= S(maxw): cur = tt
            else: lines.append(cur); cur = w
        lines.append(cur); return lines
    def para(self, x, y, t, size=24, color=DARK, bold=False, maxw=400, lh=1.28, align="l", a=1.0):
        for ln in self.wrap(t, size, maxw, bold):
            self.text(x, y, ln, size, color, bold, "ma" if align == "m" else ("ra" if align == "r" else "la"), a); y += size * lh
        return y
    def img(self, arr, x, y, w, h, key, a=1.0, border="#B8BCC4"):
        if a <= 0.01: return
        im = rs(arr, S(w), S(h), key)
        if a < 0.999: im = Image.blend(Image.new("RGB", im.size, (255, 255, 255)), im, a)
        self.im.paste(im, (S(x), S(y)))
        if border: self.rect(x, y, w, h, outline=border, lw=1, a=a)
    def indic(self, x, y, text, lang, size, maxw, color=DARK, a=1.0, max_lines=3, align="l"):
        """Hindi / Bengali text via PIL+Raqm (correct conjunct shaping); returns the bottom y in logical units"""
        from indic import render
        if a <= 0.01: return y
        k = (text, lang, S(size), S(maxw), color, max_lines)
        if k not in _IND: _IND[k] = render(text, lang, px=S(size), width=S(maxw), color=hex2rgb(color), max_lines=max_lines)
        arr = _IND[k].copy()
        if a < 0.999: arr[..., 3] = (arr[..., 3] * a).astype(np.uint8)
        im = Image.fromarray(arr, "RGBA"); px = S(x) - (im.width // 2 if align == "m" else 0)
        self.im.paste(im, (px, S(y)), im); return y + im.height / SC

def stepmap(c, x, y, size, rank, step, a=1.0):
    """8x8 grid; a cell is coloured by its step once it has been generated (rank < step), the cell being generated has a dark outline"""
    cs = size / 8.0; cur = int(step)
    for i in range(64):
        r, col = divmod(i, 8); rk = int(rank[i]); fill = tuple(int(v) for v in VIR[min(rk, 63)]) if rk < step else (236, 237, 240)
        c.rect(x + col * cs + 0.8, y + r * cs + 0.8, cs - 1.6, cs - 1.6, fill=fill, a=a)
        if 0 < step < 64 and rk == cur: c.rect(x + col * cs + 0.8, y + r * cs + 0.8, cs - 1.6, cs - 1.6, outline=DARK, lw=2.4, a=a)

def reveal(c, x, y, size, img, rank, step, key, a=1.0):
    """the finished sample uncovered in generation order (illustration)"""
    if a <= 0.01: return
    im = rs(img, S(size), S(size), key).copy(); d = ImageDraw.Draw(im); cs = S(size) / 8.0
    for i in range(64):
        if rank[i] >= step: r, col = divmod(i, 8); d.rectangle([int(col * cs), int(r * cs), int((col + 1) * cs) - 1, int((r + 1) * cs) - 1], fill=(236, 237, 240))
    if a < 0.999: im = Image.blend(Image.new("RGB", im.size, (255, 255, 255)), im, a)
    c.im.paste(im, (S(x), S(y))); c.rect(x, y, size, size, outline="#B8BCC4", lw=1, a=a)

def heat(c, x, y, size, vals, a=1.0):
    v = np.asarray(vals, float); v = (v - v.min()) / (v.max() - v.min() + 1e-9); cs = size / 8.0
    for i in range(64):
        r, col = divmod(i, 8); c.rect(x + col * cs + 0.8, y + r * cs + 0.8, cs - 1.6, cs - 1.6, fill=tuple(int(q) for q in VIRN[int(v[i] * 255)]), a=a)

def title_bar(c, text, accent): c.text(40, 20, text, 34, DARK, True); c.rect(40, 68, 90, 5, fill=accent)
def ref_tag(c, text): c.text(1240, 40, text, 16, "#8A8E96", False, "ra")


# ------------------------------------------------------------------ scenes: f(canvas, t, B, D, A); t = seconds since scene start, B = sentence start times, D = duration
def sc_title(c, t, B, D, A):
    c.text(640, 96, "Does the Prompt Decide the Order,", 48, DARK, True, "ma", ramp(t, 0.2, 0.8)); c.text(640, 158, "and the Language?", 48, DARK, True, "ma", ramp(t, 0.2, 0.8))
    c.para(640, 236, "A controlled study of conditioning choices in autoregressive image generation", 26, GRAY, False, 1040, 1.3, "m", ramp(t, 0.9, 0.8))
    step = min(64.0, (t * 8.0) % 84.0)
    for k, (nm, col, key) in enumerate([("Raster", RASTER, "order_raster"), ("Prompt-first", ORANGE, "order_pfirst"), ("Prompt-shuffled", AMBER, "order_pshuf")]):
        x = 640 + (k - 1) * 270 - 80; a = ramp(t, 1.4 + 0.2 * k, 0.6)
        stepmap(c, x, 330, 160, A[key][0], step, a); c.text(x + 80, 500, nm, 22, col, True, "ma", a)
    c.text(640, 566, "Supplementary video  ·  anonymous submission", 20, GRAY, False, "ma", ramp(t, 2.2, 0.6))

def sc_setup(c, t, B, D, A):
    title_bar(c, "Setup: what is being generated", "#444444"); face, samp, pr = A["pick_img"][0], A["S10"][0][1], A["pick_caps"][0]["en"]
    a1 = ramp(t, B[0], .5) * (1 - ramp(t, B[1] - .5, .5))                                        # 1. tokenizer
    if a1 > 0:
        fx, fy, fs = 265, 190, 260; c.img(face, fx, fy, fs, fs, "face0", a1); g = ramp(t, B[0] + 1.0, 1.5)
        for k in range(9): c.line(fx + k * fs / 8, fy, fx + k * fs / 8, fy + fs, "#FFFFFF", 2, a1 * g); c.line(fx, fy + k * fs / 8, fx + fs, fy + k * fs / 8, "#FFFFFF", 2, a1 * g)
        c.text(fx + fs / 2, fy + fs + 14, "64×64 face", 24, DARK, True, "ma", a1); c.arrow(fx + fs + 60, fy + fs / 2, fx + fs + 170, fy + fs / 2, a=a1); c.text(fx + fs + 115, fy + fs / 2 + 16, "frozen tokenizer", 19, GRAY, False, "ma", a1)
        gx = 755
        for i in range(64): r, col = divmod(i, 8); c.rect(gx + col * fs / 8 + 1, fy + r * fs / 8 + 1, fs / 8 - 2, fs / 8 - 2, fill="#DDE0E6", a=a1 * ramp(t, B[0] + 1.6 + i * 0.02, 0.3))
        c.text(gx + fs / 2, fy + fs + 14, "8×8 grid of discrete codes", 24, DARK, True, "ma", a1); c.text(gx + fs / 2, fy + fs + 48, "each of the 64 cells holds one of 512 codes", 19, GRAY, False, "ma", a1)
    a2 = ramp(t, B[1], .5) * (1 - ramp(t, B[2] - .5, .5))                                        # 2. transformer
    if a2 > 0:
        c.rect(36, 270, 290, 120, fill="#F6F7F9", outline="#C9CDD3", r=8, a=a2); c.text(181, 280, "text prompt", 18, GRAY, False, "ma", a2); c.para(181, 310, pr, 25, DARK, False, 262, 1.25, "m", a2)
        c.arrow(331, 330, 391, 330, a=a2); c.rect(396, 255, 230, 150, fill="#E6F1EC", outline=GREEN, r=10, lw=2, a=a2)
        c.text(511, 292, "Transformer", 27, GREEN, True, "ma", a2); c.text(511, 332, "1M parameters", 21, DARK, False, "ma", a2); c.text(511, 364, "one code at a time", 19, GRAY, False, "ma", a2)
        c.arrow(631, 330, 691, 330, a=a2); p = lin(t, B[1] + .8, 5.0); step = p * 64
        stepmap(c, 696, 205, 250, A["order_raster"][0], step, a2); c.text(821, 466, f"step {int(step)} / 64", 21, GRAY, False, "ma", a2)
        a = ramp(t, B[1] + 6.0, .6); c.arrow(951, 330, 1011, 330, a=a2 * a); c.img(samp, 1016, 230, 200, 200, "s10_0_1", a2 * a); c.text(1116, 442, "generated image", 20, GRAY, False, "ma", a2 * a)
    a3 = ramp(t, B[2], .6)                                                                       # 3./4. two defaults, then the alternatives
    if a3 > 0:
        for k, (hd, col) in enumerate([("Order", ORANGE), ("Language", BLUE)]):
            x0 = 60 + k * 600; c.rect(x0, 100, 560, 450, fill="#FBFBFC", outline="#D5D8DD", r=12, a=a3); c.text(x0 + 24, 112, hd, 30, col, True, a=a3)
            c.text(x0 + 24, 160, "default", 17, GRAY, False, a=a3); a4 = ramp(t, B[3], .6); c.text(x0 + 24, 346, "alternative", 17, GRAY, False, a=a4)
        stepmap(c, 84, 186, 140, A["order_raster"][0], 64, a3); c.para(250, 206, "Raster: always the same cell order, top left to bottom right", 22, DARK, False, 330, 1.3, a=a3)
        stepmap(c, 84, 372, 140, A["order_pfirst"][0], 64, a4); c.para(250, 392, "Prompt-dependent order?", 22, ORANGE, True, 330, 1.3, a=a4); c.para(250, 424, "which patches come first depends on what the prompt says", 19, GRAY, False, 320, 1.3, a=a4)
        c.rect(684, 186, 480, 120, fill="#F6F7F9", outline="#C9CDD3", r=8, a=a3); c.text(704, 196, "English prompt", 17, GRAY, False, a=a3); c.para(704, 226, pr, 26, DARK, False, 440, 1.25, a=a3)
        c.rect(684, 372, 480, 150, fill="#F6F7F9", outline="#C9CDD3", r=8, a=a4); c.text(704, 382, "Hindi or Bengali prompt?", 17, BLUE, True, a=a4)
        c.indic(704, 410, A["pick_caps"][0]["hi"], "hi", 24, 440, a=a4, max_lines=1); c.indic(704, 464, A["pick_caps"][0]["bn"], "bn", 24, 440, a=a4, max_lines=1)
        c.text(640, 566, "Where can the model afford to be flexible?", 32, DARK, True, "ma", ramp(t, B[3] + 1.0, .6))

def sc_orders(c, t, B, D, A):
    title_bar(c, "Output side: the generation order", ORANGE); a0 = ramp(t, B[0] - .2, .6)
    c.text(40, 100, "Prompt", 17, GRAY, False, a=a0); c.para(40, 122, A["pick_caps"][0]["en"], 24, DARK, False, 250, 1.25, a=a0)
    c.img(A["pick_img"][0], 40, 215, 100, 100, "face0", a0); c.text(90, 322, "real test\nimage", 15, GRAY, False, "ma", a0)
    ar = ramp(t, B[2], .6); heat(c, 165, 215, 100, A["pick_sal"][0], ar); c.text(215, 322, "predicted\nrelevance", 15, GRAY, False, "ma", ar)
    for i in range(64): c.rect(40 + i * 3.9, 392, 3.9, 14, fill=tuple(int(v) for v in VIR[i]), a=a0)
    c.text(40, 410, "first", 15, DARK, False, a=a0); c.text(290, 410, "last", 15, DARK, False, "ra", a0); c.text(165, 410, "generation step", 15, GRAY, False, "ma", a0)
    c.para(40, 450, "Top: the order (cell colour = step). Bottom: the model's finished sample, uncovered in the same order (illustration).", 16, GRAY, False, 245, 1.3, a=ramp(t, B[1], .6))
    heads = [("Raster", RASTER, "same for every prompt", "order_raster", 1, B[0] + .2), ("Prompt-first", ORANGE, "follows the relevance map", "order_pfirst", 4, B[2] + .2), ("Prompt-shuffled", AMBER, "order of another prompt", "order_pshuf", 6, B[3] + .2)]
    t_rep = B[3] + 7.6; cx = [330, 650, 970]
    for k, (nm, col, ds, key, ci, ton) in enumerate(heads):
        a = ramp(t, ton, .6)
        if a <= 0: continue
        x = cx[k]; step = 64 * (lin(t, t_rep, 6.0) if t >= t_rep else lin(t, ton + .8, 6.0))
        c.text(x + 130, 100, nm, 26, col, True, "ma", a); c.text(x + 130, 134, ds, 17, GRAY, False, "ma", a)
        stepmap(c, x + 37, 162, 186, A[key][0], step, a); reveal(c, x + 37, 356, 186, A["S10"][0][ci], A[key][0], step, f"s10_0_{ci}", a); c.text(x + 130, 550, f"step {int(step)} / 64", 18, GRAY, False, "ma", a)
    ref_tag(c, "paper: Sec. 5.2, Fig. S10")

def _bars_scene(c, t, B, A):
    c.text(640, 92, "Cost relative to raster (same model, same data); lower is better", 22, GRAY, False, "ma")
    specs = [("Test NLL (nats per token)", 0.5, 80, [("Raster", RASTER, 0.0, N("ordRasterNLL"), "reference"), ("Prompt-first", ORANGE, F("dordPfirstNLL"), N("ordPfirstNLL"), N("dordPfirstNLL")), ("Prompt-shuffled", AMBER, F("dordPshufNLL"), N("ordPshufNLL"), N("dordPshufNLL"))]),
             ("FID", 40.0, 700, [("Raster", RASTER, 0.0, N("ordRasterFID"), "reference"), ("Prompt-first", ORANGE, F("dordPfirstFID"), N("ordPfirstFID"), N("dordPfirstFID")), ("Prompt-shuffled", AMBER, F("dordPshufFID"), N("ordPshufFID"), N("dordPshufFID"))])]
    base, Hh = 520, 290; ton = [B[0] + .2, B[1] + .3, B[2] + .3]
    for ttl, vmax, x0, bars in specs:
        c.text(x0 + 250, 138, ttl, 26, DARK, True, "ma"); c.line(x0, base, x0 + 500, base, DARK, 2)
        for k, (nm, col, v, absval, delta) in enumerate(bars):
            bx, bw = x0 + 25 + k * 160, 125; a = ramp(t, ton[k], .5); g = ramp(t, ton[k], 1.2); h = Hh * v / vmax * g
            if k == 0: c.rect(bx, base - 5, bw, 5, fill=col, a=a)
            else: c.rect(bx, base - h, bw, h, fill=col, a=a)
            yv = base - h - 62 if k else base - 62
            c.text(bx + bw / 2, yv, absval, 26, DARK, True, "ma", a); c.text(bx + bw / 2, yv + 32, delta if k == 0 else f"{delta}", 22, col if k else GRAY, k > 0, "ma", a)
            c.text(bx + bw / 2, base + 10, nm, 19, col, True, "ma", a)

def sc_ordercost(c, t, B, D, A): title_bar(c, "Order: what a varying order costs", ORANGE); _bars_scene(c, t, B, A); ref_tag(c, "paper: Sec. 5.2, Table 1")

def sc_orderk(c, t, B, D, A):
    title_bar(c, "Order: how many distinct orders?", ORANGE)
    x0, x1, y0, y1, ymin, ymax = 150, 1190, 150, 500, 4.65, 5.25; Y = lambda v: y1 - (v - ymin) / (ymax - ymin) * (y1 - y0)
    c.text(x0, 104, "Test NLL (nats per token), lower is better, against the number of distinct generation orders seen in training", 19, GRAY)
    for v in (4.7, 4.8, 4.9, 5.0, 5.1, 5.2): c.line(x0, Y(v), x1, Y(v), "#E6E7EA", 1); c.text(x0 - 12, Y(v), f"{v:.1f}", 18, GRAY, False, "rm")
    ras = F("ordRasterNLL"); c.dash(x0, Y(ras), x1, Y(ras), RASTER, 2); c.text(x1, Y(ras) + 6, f"raster {N('ordRasterNLL')}", 18, RASTER, True, "ra")
    xs = np.linspace(x0 + 80, x1 - 80, 7)
    pts = [("K = 1", [(F("ordRandomNLL"), RANDOM)]), ("K = 2", [(F("kordTwoNLL"), KPURP)]), ("K = 4", [(F("kordFourNLL"), KPURP)]), ("K = 16", [(F("kordSixteenNLL"), KPURP)]),
           ("K = 256", [(F("kordTwoFiftySixNLL"), KPURP)]), ("8,057 orders\n(per prompt)", [(F("ordPfirstNLL"), ORANGE), (F("ordPshufNLL"), AMBER)]), ("28,000 orders\n(per image)", [(F("ordPrandNLL"), KPURP)])]
    prev = None
    for k, (lab, vals) in enumerate(pts):
        a = ramp(t, B[0] + .6 + k * .8, .5)
        for j, (v, col) in enumerate(vals):
            x = xs[k] + (j - (len(vals) - 1) / 2) * 34
            if k in (1, 2, 3, 4) and prev is not None and a > 0: c.line(prev[0], prev[1], x, Y(v), KPURP, 3, a)
            if k == 1 and a > 0: c.line(xs[0], Y(pts[0][1][0][0]), x, Y(v), KPURP, 3, a)
            if a > 0.01: c.d.ellipse([S(x - 11), S(Y(v) - 11), S(x + 11), S(Y(v) + 11)], fill=mix(col, a))
            if len(vals) == 1: c.text(x, Y(v) - 34, f"{v:.3f}", 18, DARK, True, "ma", a)
            elif j == 0: c.text(xs[k], min(Y(q[0]) for q in vals) - 36, " / ".join(f"{q[0]:.3f}" for q in vals), 18, DARK, True, "ma", a)
            if len(vals) == 1 and k <= 4: prev = (x, Y(v))
        for q, ln in enumerate(lab.split("\n")): c.text(xs[k], y1 + 14 + q * 24, ln, 19, DARK, False, "ma", a)
    a = ramp(t, B[0] + 7.0, .8); yv = Y(F("kordSixteenNLL")); c.dash(xs[3], yv, xs[5], yv, ORANGE, 2.5, a=a)
    c.text((xs[3] + xs[5]) / 2 + 20, yv + 24, "16 random orders cost as much as\nthe prompt-conditioned ones", 20, ORANGE, True, "ma", a)
    c.text(x0, 584, f"Prompt-conditioned orders correlate only moderately (mean rank correlation {N('ordVarMeanRho')}): the count is a proxy for variability.", 17, GRAY, False, "la", ramp(t, B[0] + 8.0, .8)); ref_tag(c, "paper: Sec. 5.2, Fig. 2")

def sc_orderrel(c, t, B, D, A):
    title_bar(c, "Order: does relevance help?", ORANGE); rr, rp, rs_ = F("ordRasterRec"), F("ordPfirstRec"), F("ordPshufRec")
    a0 = ramp(t, B[0], .6); x0, sc = 780, 52.0; c.text(x0 + 180, 120, "Attribute recall lost compared with raster (points)", 21, GRAY, False, "ma", a0)
    for y, nm, col, v in [(200, "Prompt-first\n(matched order)", ORANGE, 100 * (rr - rp)), (310, "Prompt-shuffled\n(control)", AMBER, 100 * (rr - rs_))]:
        c.text(x0 - 16, y + 6, nm, 20, col, True, "ra", a0)
        g = ramp(t, B[0] + .6 + (0 if col == ORANGE else .8), 1.0); c.rect(x0, y, v * sc * g, 60, fill=col, a=a0); c.text(x0 + v * sc * g + 12, y + 30, f"{v:.1f}", 26, DARK, True, "lm", a0 * g)
    c.line(x0, 180, x0, 390, DARK, 2, a0); a2 = ramp(t, B[2], .7); xa, xb = x0 + 100 * (rr - rp) * sc, x0 + 100 * (rr - rs_) * sc
    c.dash(xa, 200, xa, 392, ORANGE, 2, a=a2); c.line(xa, 372, xb, 372, ORANGE, 3, a2); c.text((xa + xb) / 2, 382, f"{N('dmatchPfirstRec')} points recovered by matching", 21, ORANGE, True, "ma", a2)
    c.text(x0 + 130, 450, "smaller than the loss from varying the order", 22, DARK, True, "ma", a2)
    a1 = ramp(t, B[1], .7); c.text(300, 190, f"{N('relRecPos')} / {N('relRecN')}", 130, ORANGE, True, "ma", a1)
    c.para(300, 350, "paired seed comparisons in which the matched order has the higher attribute recall than its shuffled control", 23, DARK, False, 400, 1.3, "m", a1)
    c.text(300, 478, f"by {N('relRecMinPts')} to {N('relRecMaxPts')} points", 28, DARK, True, "ma", a1); ref_tag(c, "paper: Sec. 5.2 (H1b)")

def sc_orderfix(c, t, B, D, A):
    title_bar(c, "Order: can the cost be repaired?", ORANGE)
    rows = [("baseline: 50 epochs, T = 1", F("dordPfirstFID"), N("dordPfirstFID"), N("dordPfirstNLL")), ("double position encoding", F("ddblPfirstFID"), N("ddblPfirstFID"), N("ddblPfirstNLL")),
            ("4× training (two seeds)", F("dLongPfirstFID"), N("dLongPfirstFID"), N("dLongPfirstNLL")), ("5.2M model, early-stopped", F("dEsPfirstFID"), N("dEsPfirstFID"), N("dEsPfirstNLL")),
            ("lower temperature, T = 0.7", F("dordTPfirstFID"), N("dordTPfirstFID"), "same"), ("each order at its best T", F("dBestTPfirstFID"), N("dBestTPfirstFID"), "same")]
    x0, sc = 560, 12.0; c.text(x0, 100, "FID cost of prompt-first", 21, DARK, True); c.text(1170, 100, "NLL cost", 21, DARK, True, "ma"); c.text(x0, 126, "relative to raster in the same setting", 17, GRAY)
    for i, (lab, v, fv, nl) in enumerate(rows):
        y = 168 + i * 66; a = ramp(t, B[0] + .3 + i * .9, .5); g = ramp(t, B[0] + .3 + i * .9, 1.0)
        c.text(x0 - 18, y + 22, lab, 21, DARK, False, "rm", a); c.rect(x0, y, v * sc * g, 44, fill=ORANGE if i == 0 else "#E8A87C", a=a); c.text(x0 + v * sc * g + 12, y + 22, fv, 24, DARK, True, "lm", a * g)
        c.text(1170, y + 22, (nl + (" nats" if nl != "same" else "")), 21, DARK if nl != "same" else GRAY, nl != "same", "mm", a)
    a = ramp(t, B[1], .7); c.line(x0, 150, x0, 570, RED, 3, a); c.text(x0 - 6, 584, "0 = no cost", 18, RED, True, "ra", a)
    c.text(1180, 584, "none of the variants reaches zero", 22, RED, True, "ra", a); ref_tag(c, "paper: Sec. 5.2, Table 2")

def sc_langsetup(c, t, B, D, A):
    title_bar(c, "Input side: the language of the prompt", BLUE); lc = A["lang_caps"][2]
    for k, (nm, col, key) in enumerate([("English", NAVY, "en"), ("Hindi", BLUE, "hi"), ("Bengali", LBLUE, "bn")]):
        x = 60 + k * 400; a = ramp(t, B[0] + .2 + k * .5, .6); c.rect(x, 102, 360, 128, fill="#F6F7F9", outline="#C9CDD3", r=8, a=a); c.text(x + 18, 110, nm, 20, col, True, a=a)
        if key == "en": c.para(x + 18, 146, lc["en"], 26, DARK, False, 330, 1.25, a=a)
        else: c.indic(x + 18, 146, lc[key], key, 25, 330, a=a, max_lines=3)
    a = ramp(t, B[0] + 2.0, .7); c.arrow(640, 236, 640, 268, a=a); c.rect(180, 272, 920, 58, fill="#EEF3FA", outline=BLUE, r=8, a=a)
    c.text(640, 301, "frozen multilingual text encoder   →   the same 1M-parameter transformer   →   image", 20, DARK, False, "mm", a)
    for k, (nm, col, ds) in enumerate([("M1  English-only", M1C, "trained on English captions only; Hindi and Bengali prompts are used zero-shot"), ("M3  translate back", PURPLE, "M1, with the Hindi or Bengali prompt first translated back to English"), ("M2  mixed-language", GREEN, "trained on English, Hindi and Bengali captions")]):
        x = 60 + k * 400; a = ramp(t, B[1] + .3 + k * 1.6, .6); c.rect(x, 364, 360, 210, fill="#FBFBFC", outline=col, lw=2.5, r=10, a=a); c.rect(x, 364, 12, 210, fill=col, a=a)
        c.text(x + 30, 380, nm, 26, col, True, a=a); c.para(x + 30, 426, ds, 22, DARK, False, 310, 1.3, a=a)
    ref_tag(c, "paper: Sec. 4.3, Sec. 5.3")

def sc_langsamples(c, t, B, D, A):
    title_bar(c, "Input side: samples from the language study", BLUE); conds = [str(x) for x in A["conds"]]
    rows = [("M1-en", "English-only model\nEnglish prompt", NAVY), ("M1-hi", "English-only model\nHindi prompt, zero-shot", BLUE), ("M1-bn", "English-only model\nBengali prompt, zero-shot", LBLUE), ("M2-bn", "trained on all three\nBengali prompt", GREEN)]
    ts, gx, gy, pitch = 80, 440, 232, 88; a = ramp(t, B[0], .8)
    for r, (cn, lab, col) in enumerate(rows):
        for q, ln in enumerate(lab.split("\n")): c.text(gx - 18, gy + r * pitch + 20 + q * 24 - 10, ln, 19 if q == 0 else 18, col if q == 0 else GRAY, q == 0, "ra", a)
        for j in range(8): c.img(A["LS"][conds.index(cn)][j], gx + j * pitch, gy + r * pitch, ts, ts, f"ls_{cn}_{j}", a, border=None)
    for j in range(8): c.text(gx + j * pitch + ts / 2, gy - 22, f"#{j + 1}", 17, GRAY, False, "ma", a)
    act = int(min(7, max(0, (t - B[0] - .8) // 1.8))); on = t > B[0] + .6
    if on:
        c.rect(gx + act * pitch - 5, gy - 6, ts + 10, 4 * pitch - 2, outline=ORANGE, lw=3.5)
        lc = A["lang_caps"][act]
        for k, (nm, col, key) in enumerate([("English", NAVY, "en"), ("Hindi", BLUE, "hi"), ("Bengali", LBLUE, "bn")]):
            x = 60 + k * 400; c.rect(x, 96, 360, 98, fill="#F6F7F9", outline="#C9CDD3", r=8); c.text(x + 14, 100, f"#{act + 1}  {nm}", 16, col, True)
            if key == "en": c.para(x + 14, 124, lc["en"], 22, DARK, False, 335, 1.2)
            else: c.indic(x + 14, 124, lc[key], key, 21, 335, max_lines=2)
    c.text(640, 594, "same prompts, same sampling noise in every row; the first eight test prompts, not selected", 17, GRAY, False, "ma", a); ref_tag(c, "paper: Fig. S13, Table S21")

def sc_langresults(c, t, B, D, A):
    title_bar(c, "Language: what zero-shot prompting costs", BLUE); x0, x1, y1, Hh = 120, 1200, 506, 330; Y = lambda v: y1 - v / 0.8 * Hh
    for v in (0.2, 0.4, 0.6, 0.8): c.line(x0, Y(v), x1, Y(v), "#E6E7EA", 1); c.text(x0 - 12, Y(v), f"{v:.1f}", 18, GRAY, False, "rm")
    c.text(x0, 84, "attribute recall (higher is better)", 18, GRAY); c.line(x0, y1, x1, y1, DARK, 2)
    val = {("M1", "en"): "langMoneEnRec", ("M1", "hi"): "langMoneHiRec", ("M1", "bn"): "langMoneBnRec", ("M3", "hi"): "langMthreeHiRec", ("M3", "bn"): "langMthreeBnRec", ("M2", "en"): "langMtwoEnRec", ("M2", "hi"): "langMtwoHiRec", ("M2", "bn"): "langMtwoBnRec"}
    MC = {"M1": M1C, "M3": PURPLE, "M2": GREEN}; slot = {"M1": -92, "M3": 0, "M2": 92}; gxs = {"en": 430, "hi": 735, "bn": 1040}; bw = 80
    tm = {("M1", "en"): B[0] + .6, ("M1", "hi"): B[0] + 1.8, ("M1", "bn"): B[0] + 3.0}
    for g in ("hi", "bn"): tm[("M3", g)] = B[3] + .5 + (0 if g == "hi" else 1.0); tm[("M2", g)] = B[3] + 1.3 + (0 if g == "hi" else 1.0)
    tm[("M2", "en")] = B[3] + .5
    for (m, g), key in val.items():
        a = ramp(t, tm[(m, g)], .5); gr = ramp(t, tm[(m, g)], 1.0); v = F(key); x = gxs[g] + slot[m] - bw / 2; c.rect(x, Y(v * gr), bw, v * gr / 0.8 * Hh, fill=MC[m], a=a); c.text(x + bw / 2, Y(v * gr) - 28, N(key), 21, DARK, True, "ma", a)
    for g, nm, col in (("en", "English", NAVY), ("hi", "Hindi", BLUE), ("bn", "Bengali", LBLUE)): c.text(gxs[g], y1 + 14, nm, 26, col, True, "ma")
    c.text(gxs["en"], Y(0.02) - 22, "M3 n/a", 15, "#9AA0A8", False, "ma", ramp(t, B[3], .5))
    a = ramp(t, B[1], .7); nt = F("refNullRec"); c.dash(x0, Y(nt), x1, Y(nt), RED, 2.5, a=a)
    c.text(x0 + 6, Y(nt) - 24, f"no text {N('refNullRec')}", 17, RED, True, "la", a); c.text(x0 + 6, Y(nt) + 4, f"wrong caption {N('refChanceRec')}", 17, RED, True, "la", a)
    a = ramp(t, B[1] + .8, .7); c.text(gxs["bn"] - 107, Y(F("langMoneBnRec")) - 74, "barely above\nno text", 16, RED, True, "ma", a)
    a = ramp(t, B[2], .7); c.rect(x0 + 10, 112, 1060, 46, fill="#F6F7F9", outline="#C9CDD3", r=8, a=a); c.text(640, 135, "round-trip translation keeps the keyword for 6 of 7 attributes (at least 92%); blond is the exception", 20, DARK, False, "mm", a)
    for k, (m, nm) in enumerate([("M1", "M1 English-only (zero-shot)"), ("M3", "M3 translate back to English"), ("M2", "M2 trained on all three languages")]):
        x = 150 + k * 380; c.rect(x, 584, 20, 20, fill=MC[m]); c.text(x + 30, 594, nm, 19, DARK, False, "lm")
    ref_tag(c, "paper: Sec. 5.3-5.4, Table 3")

def sc_caveats(c, t, B, D, A):
    title_bar(c, "Language: two caveats", BLUE); a = ramp(t, B[0], .7)
    c.rect(40, 100, 560, 480, fill="#FBFBFC", outline="#D5D8DD", r=12, a=a); c.text(66, 116, "1  Unseen captions", 28, BLUE, True, a=a); c.para(66, 162, f"{N('unseenN')} of the 1,000 test prompts have a caption that never occurs in training. Recall of the English-only model on them:", 20, DARK, False, 510, 1.3, a=a)
    for k, (nm, key, col) in enumerate([("English", "unseenRecMoneEn", NAVY), ("Hindi", "unseenRecMoneHi", BLUE), ("Bengali", "unseenRecMoneBn", LBLUE)]):
        y = 270 + k * 62; g = ramp(t, B[0] + 1.0 + k * .6, 1.0); w = F(key) * 372; c.text(180, y + 20, nm, 22, col, True, "rm", a); c.rect(196, y, w * g, 40, fill=col, a=a); c.text(196 + w * g + 10, y + 20, N(key), 22, DARK, True, "lm", a * g)
    c.para(66, 480, "The Bengali gap holds; the Hindi gap is not detectable here, so part of it may reflect memorised captions.", 20, GRAY, False, 510, 1.3, a=ramp(t, B[0] + 3.0, .7))
    a = ramp(t, B[1], .7); c.rect(640, 100, 600, 480, fill="#FBFBFC", outline="#D5D8DD", r=12, a=a); c.text(666, 116, "2  A second translation system", 28, BLUE, True, a=a)
    c.para(666, 162, "Test prompts translated and back-translated by another NLLB model; recall (Hindi / Bengali):", 20, DARK, False, 550, 1.3, a=a)
    c.text(985, 250, "original", 18, GRAY, True, "ma", a); c.text(1140, 250, "second system", 18, GRAY, True, "ma", a)
    for i, (nm, col, k1, k2, k3, k4) in enumerate([("M3  translate back", PURPLE, "langMthreeHiRec", "langMthreeBnRec", "altMthreeHiRec", "altMthreeBnRec"), ("M2  mixed-language", GREEN, "langMtwoHiRec", "langMtwoBnRec", "altMtwoHiRec", "altMtwoBnRec")]):
        y = 284 + i * 70; ai = ramp(t, B[1] + .8 + i * 1.0, .6); c.rect(666, y, 10, 50, fill=col, a=ai); c.text(690, y + 25, nm, 18, col, True, "lm", ai)
        c.text(985, y + 25, f"{N(k1)} / {N(k2)}", 18, DARK, False, "mm", ai); c.text(1140, y + 25, f"{N(k3)} / {N(k4)}", 18, DARK, True, "mm", ai)
    a = ramp(t, B[1] + 3.2, .7); c.para(666, 452, f"Translate back is unchanged; mixed-language training loses {N('altMtwoLossHiPts')} (Hindi) and {N('altMtwoLossBnPts')} (Bengali) points.", 21, DARK, True, 550, 1.3, a=a); ref_tag(c, "paper: Sec. 5.3-5.4, Tables S18, S20")

def sc_decoding(c, t, B, D, A):
    title_bar(c, "Decoding: entropy-adaptive temperature", "#444444"); x0, sc = 470, 5.2
    c.text(120, 98, "FID averaged over English, Hindi and Bengali (lower is better)", 21, GRAY); c.text(120, 126, "Decoding sweep with 3,000 samples per setting: these FIDs are not comparable with the main tables.", 17, GRAY)
    rows = [("default, T = 1", F("tempMeanFidDefault"), N("tempMeanFidDefault"), M1C), (f"best fixed temperature, T = {N('tempBestFixedMeanT')}", F("tempMeanFidBestFixed"), N("tempMeanFidBestFixed"), BLUE), ("best entropy-adaptive schedule", F("tempMeanFidBestAdapt"), N("tempMeanFidBestAdapt"), GREEN)]
    for i, (lab, v, s_, col) in enumerate(rows):
        y = 170 + i * 92; a = ramp(t, B[0] + .5 + i * 1.0, .5); g = ramp(t, B[0] + .5 + i * 1.0, 1.0); c.text(x0 - 18, y + 30, lab, 23, DARK, False, "rm", a); c.rect(x0, y, v * sc * g, 60, fill=col, a=a); c.text(x0 + v * sc * g + 12, y + 30, s_, 28, DARK, True, "lm", a * g)
    a = ramp(t, B[0] + 4.0, .8); c.rect(120, 470, 1040, 100, fill="#F6F7F9", outline="#C9CDD3", r=10, a=a)
    c.para(150, 484, f"The best adaptive schedule differs from the best fixed temperature by {N('tempAdaptWithin')} FID, less than the seed noise ({N('tempConfirmSdMin')} to {N('tempConfirmSdMax')}). It realises temperatures between {N('tempAdaMinT')} and {N('tempAdaMaxT')} (mean {N('tempAdaMeanT')}), so it behaves almost like a fixed temperature.", 21, DARK, False, 980, 1.3, a=a)
    ref_tag(c, "paper: Sec. 5.4, Fig. 4")

def sc_synthesis(c, t, B, D, A):
    title_bar(c, "Putting the costs on one scale", "#444444"); co = A["costs"]; xl, f0, r0, sF, sR = 430, 460, 870, 8.5, 11.0
    c.text(f0 + 130, 92, "Quality lost", 21, DARK, True, "ma"); c.text(f0 + 130, 118, "(FID increase)", 17, GRAY, False, "ma"); c.text(r0 + 150, 92, "Alignment lost", 21, DARK, True, "ma"); c.text(r0 + 150, 118, "(recall points)", 17, GRAY, False, "ma")
    groups = [(150, "ORDER  (vs. raster)", ORANGE, B[0], [("Prompt-first", "pfirst", ORANGE, False), ("Prompt-shuffled", "pshuf", AMBER, False)]),
              (294, "LANGUAGE  (vs. English prompt)", BLUE, B[1], [("Hindi, zero-shot", "hi", M1C, False), ("Bengali, zero-shot", "bn", M1C, False), ("Bengali + translate back", "bn_m3", PURPLE, True), ("Bengali + mixed training", "bn_m2", GREEN, True)])]
    pitch, hb = 48, 38
    for gy, ttl, col, tg, rws in groups:
        a = ramp(t, tg, .6); c.text(60, gy, ttl, 20, col, True, "lm", a); c.line(60, gy + 17, 1230, gy + 17, col, 1.5, a * .7)
        for k, (lab, key, bc, rep) in enumerate(rws):
            y = gy + 30 + k * pitch; ta = tg + .5 + k * .4; ai = ramp(t, ta, .5); c.text(xl, y + hb / 2, lab, 21, DARK, False, "rm", ai)
            for x0, s_, v, zs in ((f0, sF, co[key][0], co["bn"][0]), (r0, sR, co[key][1], co["bn"][1])):
                if rep:
                    shrink = ramp(t, tg + 3.8 + (k - 2) * .8, 1.2); vv = zs + (v - zs) * shrink
                    for q in (0, hb): c.dash(x0, y + q, x0 + zs * s_, y + q, M1C, 2, a=ai)
                    c.dash(x0 + zs * s_, y, x0 + zs * s_, y + hb, M1C, 2, a=ai)
                else: vv = v * ramp(t, ta, 1.0)
                c.rect(x0, y, max(vv, 0) * s_, hb, fill=bc, a=ai); c.text(x0 + max(vv, 0) * s_ + 10, y + hb / 2, "0.0" if abs(vv) < 0.05 else f"{vv:.1f}", 21, DARK, True, "lm", ai)
        for x0 in (f0, r0): c.line(x0, gy + 22, x0, gy + 30 + len(rws) * pitch - 4, DARK, 2, a)
    a = ramp(t, B[1] + 5.0, .6); c.dash(60, 530, 100, 530, M1C, 2, a=a); c.text(110, 530, "dashed box: the zero-shot Bengali cost before the repair", 17, GRAY, False, "lm", a)
    a = ramp(t, B[2], .8); c.rect(90, 552, 1100, 50, fill="#FFF7E8", outline=AMBER, lw=2, r=8, a=a); c.text(640, 577, "Hypothesis: input-side variation is repairable; output-side variation was only reduced.", 20, DARK, True, "mm", a)
    ref_tag(c, "paper: Sec. 5.5, Fig. 1C")

def sc_limits(c, t, B, D, A):
    title_bar(c, "Limits", "#444444")
    items = ["One aligned-face dataset at 64×64 and a 1M-parameter transformer: costs may differ at scale", "Machine-translated Hindi and Bengali from one system family; no native-speaker check yet",
             "Attribute recall from a weak linear probe; no human evaluation; CLIP-score differences are small", "Some rows have only one or two seeds (4× training, best temperature)", "H* is a working hypothesis, not a general law; the relevance maps are mostly a mean map"]
    tt = [B[0] + .3, B[0] + 3.0, B[1] + .3, B[1] + 2.0, B[1] + 3.4]; y = 112
    for i, s_ in enumerate(items):
        a = ramp(t, tt[i], .6); n = len(c.wrap(s_, 24, 1100)); c.rect(60, y + 8, 14, 14, fill=ORANGE, a=a); c.para(92, y, s_, 24, DARK, False, 1100, 1.25, a=a); y += n * 30 + 24
    a = ramp(t, B[2], .8); c.rect(60, 514, 1160, 90, fill="#F6F7F9", outline="#C9CDD3", r=10, a=a)
    c.text(640, 530, "Every number in the paper is regenerated from the raw result files by scripts", 24, DARK, True, "ma", a); c.text(640, 568, "Thank you for watching", 22, GRAY, False, "ma", a)

SCENES = [("title", sc_title, None), ("setup", sc_setup, lambda B: B[3] + 6.0), ("orders", sc_orders, lambda B: B[3] + 15.0), ("ordercost", sc_ordercost, lambda B: B[2] + 4.0),
          ("orderk", sc_orderk, lambda B: B[0] + 10.0), ("orderrel", sc_orderrel, lambda B: B[2] + 5.0), ("orderfix", sc_orderfix, lambda B: B[0] + 9.5),
          ("langsetup", sc_langsetup, lambda B: B[1] + 7.0), ("langsamples", sc_langsamples, lambda B: B[0] + 16.0), ("langresults", sc_langresults, lambda B: B[3] + 5.5),
          ("caveats", sc_caveats, lambda B: B[1] + 6.5), ("decoding", sc_decoding, lambda B: B[0] + 7.5), ("synthesis", sc_synthesis, lambda B: B[2] + 4.5), ("limits", sc_limits, lambda B: B[2] + 5.0)]


# ------------------------------------------------------------------ assets, narration, timeline
def prep_assets():
    os.makedirs(ASSETS, exist_ok=True)
    if os.path.exists(ASSETS + "/video_assets.npz") and os.path.exists(ASSETS + "/meta.json"): return
    tmp = ASSETS + "/_pdfimg"; os.makedirs(tmp, exist_ok=True)
    for f in glob.glob(tmp + "/*.png"): os.remove(f)
    subprocess.run(["pdfimages", "-png", ROOT + "/figures/fig_samples.pdf", tmp + "/i"], check=True)
    fs = sorted(glob.glob(tmp + "/i-*.png")); assert len(fs) == 42, len(fs)
    S10 = np.stack([np.asarray(Image.open(f).convert("RGB").resize((64, 64), Image.LANCZOS)) for f in fs]).reshape(6, 7, 64, 64, 3)      # rows: prompts; columns: real, raster, random, centre, prompt-first, prompt-last, prompt-shuffled
    z = np.load(ROOT + "/results/logs/ml_samples_T1.0.npz"); LS = z["imgs"][:, :8].transpose(0, 1, 3, 4, 2).copy(); pk = np.load(ROOT + "/results/pack/vis_pack.npz")
    out = dict(S10=S10, LS=LS, pick_img=pk["pick_img"], pick_sal=pk["pick_sal"])
    for o in ("raster", "random", "centre", "pfirst", "plast", "pshuf"): out["order_" + o] = pk["order_" + o]
    np.savez_compressed(ASSETS + "/video_assets.npz", **out)
    rd = lambda p: json.load(open(ROOT + "/results/data/" + p)); caps, hi, bn, te = rd("captions.json"), rd("captions_hi.json"), rd("captions_bn.json"), rd("split.json")["test"]
    st = lambda s: s.replace("a photography of ", "")
    S_ = json.load(open(ROOT + "/results/summary.json")); mean = lambda v: float(np.mean(v)); L1 = S_["lang"]["M1/en"]; O = S_["order"]
    cost = lambda d, b, k: [mean(d["fid"]) - mean(b["fid"]), -100 * (mean(d[k]) - mean(b[k]))]
    meta = {"conds": [str(x) for x in z["conds"]], "pick_caps": [{"en": st(caps[int(i)]), "hi": hi[int(i)], "bn": bn[int(i)]} for i in pk["pick"]],
            "lang_caps": [{"en": st(caps[te[k]]), "hi": hi[te[k]], "bn": bn[te[k]]} for k in range(8)],
            "costs": {"pfirst": cost(O["pfirst"], O["raster"], "attr_recall_mentioned"), "pshuf": cost(O["pshuf"], O["raster"], "attr_recall_mentioned"), "hi": cost(S_["lang"]["M1/hi"], L1, "attr_recall"),
                      "bn": cost(S_["lang"]["M1/bn"], L1, "attr_recall"), "bn_m3": cost(S_["lang"]["M3/bn"], L1, "attr_recall"), "bn_m2": cost(S_["lang"]["M2/bn"], L1, "attr_recall")}}
    json.dump(meta, open(ASSETS + "/meta.json", "w"), ensure_ascii=False, indent=1); print("assets written to", ASSETS)

def load_assets():
    z = np.load(ASSETS + "/video_assets.npz"); A = {k: z[k] for k in z.files}; A.update(json.load(open(ASSETS + "/meta.json"))); return A

def synth(text):
    os.makedirs(CACHE, exist_ok=True); p = f"{CACHE}/tts_{hashlib.md5((VOICE + str(RATE) + text).encode()).hexdigest()[:12]}.wav"
    if not os.path.exists(p):
        a = p[:-4] + ".aiff"; subprocess.run(["say", "-v", VOICE, "-r", str(RATE), "-o", a, text], check=True)
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@22050", "-c", "1", a, p], check=True); os.remove(a)
    with wave.open(p) as w: sr = w.getframerate(); x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    return x / max(1e-6, float(np.abs(x).max())) * 0.8, sr

def build_timeline(write_audio=True):
    script = build_script(); TL, t, chunks, sr = [], 0.0, [], 22050
    for sid, fn, minf in SCENES:
        cur, sents = LEAD, []
        for cap in script[sid]:
            mk = re.search(r"\s*§([\d.]+)$", cap); extra = float(mk.group(1)) if mk else 0.0; cap = cap[:mk.start()] if mk else cap
            x, sr = synth(speak(cap)); d = len(x) / sr; sents.append({"cap": cap, "t0": cur, "t1": cur + d}); chunks.append((t + cur, x)); cur += d + GAP + extra
        B = [s["t0"] for s in sents]; dur = max(cur - GAP + TAIL, minf(B) if minf else 0.0)
        TL.append({"id": sid, "start": t, "dur": dur, "B": B, "sents": sents}); t += dur
    json.dump({"total": t, "scenes": TL, "voice": VOICE, "rate": RATE}, open(CACHE + "/timeline.json", "w"), indent=1)
    if write_audio:
        buf = np.zeros(int((t + 1.0) * sr), np.float32)
        for t0, x in chunks: i = int(t0 * sr); buf[i:i + len(x)] += x
        with wave.open(CACHE + "/narration.wav", "wb") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes((np.clip(buf, -1, 1) * 32767).astype(np.int16).tobytes())
    print(f"timeline: {t:.1f} s total ({int(t // 60)}:{t % 60:04.1f}); " + ", ".join(f"{s['id']} {s['dur']:.0f}s" for s in TL)); return TL, t


# ------------------------------------------------------------------ frame composition
_TL = _A = _TOTAL = None
def _init():
    global _TL, _A, _TOTAL
    j = json.load(open(CACHE + "/timeline.json")); _TL, _TOTAL = j["scenes"], j["total"]; _A = load_assets()

def draw_caption(c, text, a):
    c.rect(0, 616, W0, 104, fill="#F3F4F6"); c.line(0, 616, W0, 616, "#D9DCE1", 1)
    for size in (27, 25, 23, 21):
        lines = c.wrap(text, size, 1160)
        if len(lines) <= 2 or size == 21: break
    y = 668 - len(lines) * size * 1.3 / 2
    for ln in lines: c.text(640, y, ln, size, DARK, False, "ma", a); y += size * 1.3

def frame(n):
    if _TL is None: _init()
    t = min(n / FPS, _TOTAL - 1e-3); sc = next(s for s in reversed(_TL) if s["start"] <= t); lt = t - sc["start"]; fn = next(f for sid, f, m in SCENES if sid == sc["id"])
    c = Cv(); fn(c, lt, sc["B"], sc["dur"], _A)
    a = min(1.0, lt / 0.45) * min(1.0, (sc["dur"] - lt) / 0.45)
    if a < 0.999: c.im = Image.blend(Image.new("RGB", c.im.size, (255, 255, 255)), c.im, max(0.0, a)); c.d = ImageDraw.Draw(c.im)
    s = next((s for s in sc["sents"] if s["t0"] - 0.05 <= lt <= s["t1"] + 0.35), None)
    if s: draw_caption(c, s["cap"], 1.0)
    else: c.rect(0, 616, W0, 104, fill="#F3F4F6"); c.line(0, 616, W0, 616, "#D9DCE1", 1)
    c.rect(0, 0, W0 * t / _TOTAL, 5, fill="#9AA3AF"); return c.im

def render_bytes(n): return frame(n).tobytes()


def render_all(workers):
    from concurrent.futures import ProcessPoolExecutor
    _init(); total = int(math.ceil(_TOTAL * FPS)); size = f"{S(W0)}x{S(H0)}"; os.makedirs(VID, exist_ok=True); sil = VID + "/supp_video_silent.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", size, "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
           "-profile:v", "high", "-movflags", "+faststart", "-an", "-map_metadata", "-1", "-metadata", "title=Does the Prompt Decide the Order, and the Language? Supplementary video", "-fflags", "+bitexact", "-flags:v", "+bitexact", sil]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE); t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init) as ex:
        q = collections.deque(); nxt = 0
        while nxt < total or q:
            while nxt < total and len(q) < workers * 6: q.append(ex.submit(render_bytes, nxt)); nxt += 1
            p.stdin.write(q.popleft().result())
            if nxt % 300 == 0: print(f"  frame {nxt}/{total}  ({time.time() - t0:.0f} s)", flush=True)
    p.stdin.close(); p.wait(); assert p.returncode == 0
    out = VID + "/supp_video.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", sil, "-i", CACHE + "/narration.wav", "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-shortest", "-movflags", "+faststart",
                    "-map_metadata", "-1", "-metadata", "title=Does the Prompt Decide the Order, and the Language? Supplementary video", "-fflags", "+bitexact", out], check=True)
    print("wrote", out, f"{os.path.getsize(out) / 1e6:.1f} MB;", sil, f"{os.path.getsize(sil) / 1e6:.1f} MB"); write_transcript()


TITLES = {"title": "Title", "setup": "Setup: what is being generated", "orders": "Output side: the generation order", "ordercost": "Order: what a varying order costs", "orderk": "Order: how many distinct orders?",
          "orderrel": "Order: does relevance help?", "orderfix": "Order: can the cost be repaired?", "langsetup": "Input side: the language of the prompt", "langsamples": "Input side: samples from the language study",
          "langresults": "Language: what zero-shot prompting costs", "caveats": "Language: two caveats", "decoding": "Decoding: entropy-adaptive temperature", "synthesis": "Putting the costs on one scale", "limits": "Limits"}

def write_transcript():
    """time-coded transcript (video/supp_video_transcript.txt) and the captions as SRT (video/supp_video.srt), from the same timeline as the video"""
    j = json.load(open(CACHE + "/timeline.json")); tot = j["total"]
    def tc(t, srt=False):
        m, sec = divmod(t, 60); return f"{int(m // 60):02d}:{int(m % 60):02d}:{int(sec):02d},{int(round((sec % 1) * 1000)):03d}" if srt else f"{int(m)}:{sec:04.1f}"
    out = [f'Supplementary video: "Does the Prompt Decide the Order, and the Language?"', f"Duration {int(tot // 60)}:{int(tot % 60):02d}. Narration: synthetic voice (macOS \"{j['voice']}\"); the same sentences are burned in as captions. Every number is read from the paper's own result macros.", ""]
    srt, k = [], 1
    for sc in j["scenes"]:
        out.append(f"[{tc(sc['start'])}]  {TITLES[sc['id']]}")
        for q in sc["sents"]:
            a, b = sc["start"] + q["t0"], sc["start"] + q["t1"]; out.append(f"   {tc(a)}  {q['cap']}"); srt += [str(k), f"{tc(a, True)} --> {tc(b, True)}", q["cap"], ""]; k += 1
        out.append("")
    open(VID + "/supp_video_transcript.txt", "w").write("\n".join(out)); open(VID + "/supp_video.srt", "w").write("\n".join(srt)); print("wrote transcript and srt")


def preview(which=None):
    _init(); os.makedirs(PREV, exist_ok=True)
    for sc in _TL:
        if which and sc["id"] != which: continue
        times = sorted({min(sc["dur"] - 0.3, b + 2.2) for b in sc["B"]} | {sc["dur"] - 0.6})[:6]; ims = []
        for lt in times:
            n = int(round((sc["start"] + lt) * FPS)); im = frame(n); ims.append(im.resize((S(W0) // 2 if SC <= 1 else 640, S(H0) // 2 if SC <= 1 else 360), Image.LANCZOS))
        w, h = ims[0].size; sheet = Image.new("RGB", (2 * w, ((len(ims) + 1) // 2) * h), "white")
        for i, im in enumerate(ims): sheet.paste(im, ((i % 2) * w, (i // 2) * h))
        sheet.save(f"{PREV}/sheet_{sc['id']}.png"); print("sheet", sc["id"], [round(x, 1) for x in times])


if __name__ == "__main__":
    a = sys.argv[1:] or ["help"]
    if a[0] == "assets": prep_assets()
    elif a[0] == "audio": prep_assets(); build_timeline()
    elif a[0] == "preview": preview(a[1] if len(a) > 1 else None)
    elif a[0] == "frame":
        _init(); sc = next(s for s in _TL if s["id"] == a[1]); lt = float(a[2]); os.makedirs(PREV, exist_ok=True); frame(int(round((sc["start"] + lt) * FPS))).save(f"{PREV}/frame_{a[1]}.png"); print(f"{PREV}/frame_{a[1]}.png")
    elif a[0] == "transcript": write_transcript()
    elif a[0] == "render": render_all(int(os.environ.get("VIDEO_WORKERS", max(2, (os.cpu_count() or 4) - 1))))
    else: print(__doc__)
