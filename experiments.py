"""Run a batch of look experiments on one drawing. Usage: python experiments.py input/drawing.png"""
import sys, os, time
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
import printfx as fx

src = sys.argv[1] if len(sys.argv) > 1 else "input/test_drawing.png"
name = os.path.splitext(os.path.basename(src))[0]
outdir = f"out/{name}"
os.makedirs(outdir, exist_ok=True)

img = fx.load(src)
H, W = img.shape[:2]
lines = fx.line_mask(img)
fills = fx.colour_fill_mask(img)
fill_rgb = img.copy()
print(f"{src}: {W}x{H}")

labels, centres = fx.separate(img, 5)
masks = fx.masks_from_labels(labels, 5)
print("clusters (light→dark):", ["#%02x%02x%02x" % tuple((c * 255).astype(int)) for c in centres])


def by_hue(target_hex):
    """mask of the cluster closest to a colour (for assigning inks)."""
    t = fx.hex2rgb(target_hex)
    i = int(np.argmin(((centres - t) ** 2).sum(1)))
    return masks[i]


variants = {}


def run(key, label, fn):
    t = time.time()
    rng = np.random.default_rng(abs(hash(key)) % 2**32)
    out = fn(rng)
    fx.save(out, f"{outdir}/{key}.png")
    variants[key] = (label, out)
    print(f"  {key}: {time.time() - t:.1f}s")


# A. classic black lino on cream
run("A_lino_black", "Lino · black ink on cream",
    lambda r: fx.lino_print([(lines, "#1c1a19", {})], fx.paper((H, W), "#efe7d6", r), r))

# B. three-plate colour lino with misregistration
run("B_lino_colour", "Lino · 4 plates, misregistered",
    lambda r: fx.lino_print([
        (by_hue("#c4e446"), "#e2b52f", dict(speckle=0.7)),   # ochre
        (by_hue("#ee5c4e"), "#d6452f", dict(speckle=0.7)),   # vermilion
        (by_hue("#3a8c6e"), "#2f6f6a", dict(speckle=0.7)),   # teal
        (lines, "#1d2236", dict(speckle=0.4)),               # indigo-black key
    ], fx.paper((H, W), "#f1ead9", r), r, register_px=5))

# C. rough, well-worn block: heavy chatter + speckle, indigo on white
run("C_lino_rough", "Lino · chatter marks, thin inking",
    lambda r: fx.lino_print([(lines, "#22305e", dict(chatter=1.0, speckle=1.0, wobble=4, uneven=1.6))],
                            fx.paper((H, W), "#f6f3ec", r), r))

# D. cyanotype only (lines stay white)
run("D_cyano", "Cyanotype · lines left white",
    lambda r: fx.cyanotype(lines, r)[0])


# E. cyanotype + hand colour (Radioactive-style approach)
def radioactive(r, deep="#0d2a57", mid="#1f5a96", glow=0.5, prot_fill=0.0):
    base, emul = fx.cyanotype(np.maximum(lines, fills * prot_fill), r, deep=deep, mid=mid)
    return fx.hand_colour(base, fill_rgb, fills, r, opacity=0.92, looseness=1.0, glow=glow)


run("E_cyano_handcolour", "Cyanotype + loose hand colour", lambda r: radioactive(r))

# F. darker, night-blue ground, colour glows more; fill areas also masked (paler under paint)
run("F_cyano_glow", "Night cyanotype + glowing colour",
    lambda r: radioactive(r, deep="#07152f", mid="#143c6e", glow=1.0, prot_fill=0.6))


# ---------------------------------------------------------------- contact sheet
def contact_sheet(variants, crop_box, path):
    thumb_w, crop_s, pad, lab_h = 1100, 700, 40, 70
    keys = list(variants)
    cols = 2
    cell_w = thumb_w + crop_s + pad
    th = int(H * thumb_w / W)
    cell_h = max(th, crop_s) + lab_h + pad
    rows = (len(keys) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell_w + pad, rows * cell_h + pad), (30, 30, 32))
    d = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 44)
    except OSError:
        font = ImageFont.load_default()
    x0, y0, x1, y1 = crop_box
    for i, k in enumerate(keys):
        label, arr = variants[k]
        im = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))
        cx, cy = pad + (i % cols) * cell_w, pad + (i // cols) * cell_h
        d.text((cx, cy), f"{k[0]}  {label}", fill=(235, 235, 235), font=font)
        sheet.paste(im.resize((thumb_w, th), Image.LANCZOS), (cx, cy + lab_h))
        crop = im.crop((x0, y0, x1, y1)).resize((crop_s, crop_s), Image.LANCZOS)
        sheet.paste(crop, (cx + thumb_w + 10, cy + lab_h))
    sheet.save(path, quality=88)
    print("contact sheet:", path)


# crop: 1:1-ish detail of flask base / bubbles (scaled by image size)
cs = int(min(W, H) * 0.3)
cxc, cyc = int(W * 0.45), int(H * 0.72)
contact_sheet(variants, (cxc - cs // 2, cyc - cs // 2, cxc + cs // 2, cyc + cs // 2), f"{outdir}/contact_sheet.jpg")
