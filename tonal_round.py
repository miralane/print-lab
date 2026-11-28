"""Six cyanotype looks for tonal artwork. Usage: python tonal_round.py input/file [round]"""
import sys, os, re, time
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import printfx as fx

src = sys.argv[1]
rnd = sys.argv[2] if len(sys.argv) > 2 else "round1"
name = re.sub(r"[^A-Za-z0-9_-]+", "_", os.path.splitext(os.path.basename(src))[0]).strip("_")
outdir = f"out/{name}/{rnd}"
os.makedirs(outdir, exist_ok=True)
img = fx.load(src)
H, W = img.shape[:2]
print(f"{src} -> {W}x{H}")

MODE = sys.argv[3] if len(sys.argv) > 3 else "negative"
COLOUR_LOOKS = [
    ("A", "Ember orange", dict(mode=MODE, tone="ember")),
    ("B", "Hot magenta", dict(mode=MODE, tone="magenta")),
    ("C", "Radium yellow-green", dict(mode=MODE, tone="radium")),
    ("D", "Black + your colours, gouache, glow", dict(mode=MODE, tone="black", paint="gouache", glow_amt=0.7)),
    ("E", "Blue drifting into ember", dict(mode=MODE, tone="classic", tone2="ember", blend_angle=15)),
    ("F", "Magenta drifting into sun yellow", dict(mode=MODE, tone="magenta", tone2="sun", blend_angle=70)),
    ("G", "Turquoise", dict(mode=MODE, tone="turquoise")),
    ("H", "Violet drifting into magenta", dict(mode=MODE, tone="violet", tone2="magenta", blend_angle=40)),
]
LOOKS = [
    ("A", "Classic · negative (dark marks turn white)", dict(mode="negative", tone="classic")),
    ("B", "Classic · positive (darks go blue)", dict(mode="positive", tone="classic")),
    ("C", "Night · negative + your colours, gouache, glow", dict(mode="negative", tone="night", paint="gouache", glow_amt=0.7)),
    ("D", "Classic · positive + your colours, watercolour", dict(mode="positive", tone="classic", paint="watercolour")),
    ("E", "Tea-toned · positive · full bleed", dict(mode="positive", tone="tea", margin=0)),
    ("F", "Night · negative + radium-green wash, glow", dict(mode="negative", tone="night", wash="#d6f04a")),
]
if rnd.startswith("colour"):
    LOOKS = COLOUR_LOOKS
variants = {}
for key, label, kw in LOOKS:
    t = time.time()
    out = fx.tonal_print(img, np.random.default_rng(ord(key) * 7 + len(name)), **kw)
    fx.save(out, f"{outdir}/{key}.png")
    variants[key] = (label, out)
    print(f"  {key}: {time.time() - t:.1f}s")

try:
    FONT = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 40)
except OSError:
    FONT = ImageFont.load_default()
to_im = lambda a: Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))

thumb_w, pad, lab_h, cols = 1500, 40, 64, 2
th = int(H * thumb_w / W)
cw, ch = thumb_w + pad, th + lab_h + pad
s = Image.new("RGB", (cols * cw + pad, ((len(variants) + 1) // 2) * ch + pad), (30, 30, 32))
d = ImageDraw.Draw(s)
for i, k in enumerate(variants):
    label, a = variants[k]
    x, y = pad + (i % cols) * cw, pad + (i // cols) * ch
    d.text((x, y), f"{k}  {label}", fill=(235, 235, 235), font=FONT)
    s.paste(to_im(a).resize((thumb_w, th), Image.LANCZOS), (x, y + lab_h))
s.save(f"{outdir}/contact_sheet.jpg", quality=88)

# 100% detail at the most detailed spot of the source
import cv2
g = cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.CV_32F) ** 2
g = cv2.blur(g, (601, 601))
g[:400], g[-400:], g[:, :400], g[:, -400:] = 0, 0, 0, 0
cy, cx = np.unravel_index(g.argmax(), g.shape)
z = Image.new("RGB", (3 * 610 + 10, 2 * 610 + 10), (30, 30, 32))
for i, k in enumerate(list(variants)[:6]):
    z.paste(to_im(variants[k][1]).crop((cx - 300, cy - 300, cx + 300, cy + 300)), (10 + (i % 3) * 610, 10 + (i // 3) * 610))
z.save(f"{outdir}/zoom_100pct.jpg", quality=90)
print("done:", outdir)
