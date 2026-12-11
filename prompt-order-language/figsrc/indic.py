"""Render Hindi / Bengali text to RGBA arrays with PIL+Raqm (correct conjunct shaping; matplotlib cannot shape Indic scripts)."""
import textwrap, numpy as np
from PIL import Image, ImageDraw, ImageFont
FONT = {"hi": "/System/Library/Fonts/Kohinoor.ttc", "bn": "/System/Library/Fonts/KohinoorBangla.ttc"}
def render(text, lang, px=64, width=900, color=(30, 30, 30), max_lines=3):
    f = ImageFont.truetype(FONT[lang], px, index=0, layout_engine=ImageFont.Layout.RAQM)
    words, lines, cur = text.split(), [], ""
    probe = ImageDraw.Draw(Image.new("L", (10, 10)))
    for w in words:
        t = (cur + " " + w).strip()
        if probe.textlength(t, font=f) <= width: cur = t
        else: lines.append(cur); cur = w
    lines.append(cur); lines = lines[:max_lines]
    lh = int(px * 1.45); im = Image.new("RGBA", (width + 8, lh * len(lines) + 8), (255, 255, 255, 0)); d = ImageDraw.Draw(im)
    for i, l in enumerate(lines): d.text((4, 4 + i * lh), l, font=f, fill=color + (255,))
    return np.asarray(im)

def show(ax, arr, W, Hmax):
    """Draw a rendered text array at a fixed scale (pixels -> data units) so that all captions share the same glyph size."""
    ax.imshow(arr, extent=(0, arr.shape[1], arr.shape[0], 0), interpolation="bilinear"); ax.set_xlim(0, W); ax.set_ylim(Hmax, 0); ax.axis("off")
