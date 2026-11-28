"""Cyanotype + hand-colour experiments. Usage: python cyano_round.py input/drawing.png [round_name]"""
import sys, os, time
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import printfx as fx

src = sys.argv[1] if len(sys.argv) > 1 else "input/test_drawing.png"
rnd = sys.argv[2] if len(sys.argv) > 2 else "round2"
name = os.path.splitext(os.path.basename(src))[0]
outdir = f"out/{name}/{rnd}"
os.makedirs(outdir, exist_ok=True)

img = fx.load(src)
H, W = img.shape[:2]
lines = fx.line_mask(img)
fills = fx.colour_fill_mask(img)
labels, centres = fx.separate(img, 5)


def recolour(mapping):
    """mapping: {drawing colour hex: paint hex}. Each drawing colour cluster gets the chosen paint."""
    out = img.copy()
    for src_hex, paint_hex in mapping.items():
        i = int(np.argmin(((centres - fx.hex2rgb(src_hex)) ** 2).sum(1)))
        out[labels == i] = fx.hex2rgb(paint_hex)
    # soften the hard cluster edges so the paint mask edge stays smooth
    import cv2
    return cv2.GaussianBlur(out, (0, 0), 3)


ROSE_SAFFRON = recolour({"#c4e446": "#f4a73a", "#ee5c4e": "#e44f8c", "#3a8c6e": "#38b6a6"})
EMBER = recolour({"#c4e446": "#ffd23f", "#ee5c4e": "#ff6b2d", "#3a8c6e": "#9be15d"})

variants = {}


def run(key, label, **kw):
    t = time.time()
    rng = np.random.default_rng(sum(map(ord, key)))
    out = fx.cyanotype_painted(lines, fills, img, rng, **kw)
    fx.save(out, f"{outdir}/{key}.png")
    variants[key] = (label, out)
    print(f"  {key}: {time.time() - t:.1f}s")


run("G", "Classic blue · watercolour, drawing's colours", tone="classic", paint="watercolour")
run("H", "Night blue · gouache + glow", tone="night", paint="gouache", glow_amt=0.7)
run("I", "Tea-toned · watercolour", tone="tea", paint="watercolour", glow_amt=0.15)
run("J", "Classic · full bleed · rose/saffron/turquoise", tone="classic", margin=0, recolour=ROSE_SAFFRON)
# K: no colour at all
rngk = np.random.default_rng(11)
k_out = fx.cyanotype(lines, rngk, tone="teal")[0]
fx.save(k_out, f"{outdir}/K.png"); variants["K"] = ("Teal · lines only, no paint", k_out)
run("L", "Night · gouache · ember palette, strong glow", tone="night", paint="gouache", recolour=EMBER, glow_amt=1.0)


# ---------------------------------------------------------------- sheets
try:
    FONT = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 44)
except OSError:
    FONT = ImageFont.load_default()


def to_im(a):
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))


def sheet(path, crop):
    thumb_w, crop_s, pad, lab_h, cols = 1100, 700, 40, 70, 2
    th = int(H * thumb_w / W)
    cw, ch = thumb_w + crop_s + pad + 10, max(th, crop_s) + lab_h + pad
    keys = list(variants)
    rows = (len(keys) + cols - 1) // cols
    s = Image.new("RGB", (cols * cw + pad, rows * ch + pad), (30, 30, 32))
    d = ImageDraw.Draw(s)
    for i, k in enumerate(keys):
        label, a = variants[k]
        im = to_im(a)
        x, y = pad + (i % cols) * cw, pad + (i // cols) * ch
        d.text((x, y), f"{k}  {label}", fill=(235, 235, 235), font=FONT)
        s.paste(im.resize((thumb_w, th), Image.LANCZOS), (x, y + lab_h))
        s.paste(im.crop(crop).resize((crop_s, crop_s), Image.LANCZOS), (x + thumb_w + 10, y + lab_h))
    s.save(path, quality=88)
    print("sheet:", path)


cs = int(min(W, H) * 0.3)
cx, cy = int(W * 0.45), int(H * 0.72)
sheet(f"{outdir}/contact_sheet.jpg", (cx - cs // 2, cy - cs // 2, cx + cs // 2, cy + cs // 2))
# true 100% pixels detail
z = Image.new("RGB", (1240, 1240), (30, 30, 32))
for i, k in enumerate(["G", "H", "I", "J"]):
    z.paste(to_im(variants[k][1]).crop((1300, 1850, 1900, 2450)), (20 + (i % 2) * 610, 20 + (i // 2) * 610))
z.save(f"{outdir}/zoom_100pct.jpg", quality=90)
