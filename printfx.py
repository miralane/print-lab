"""printfx — imitate hand-printed looks (linocut relief, cyanotype + hand colour) at 4K.

All maths in float32 0..1. Arrays are RGB (H, W, 3).
"""
import math
import numpy as np
import cv2
try:
    from PIL import Image
except ImportError:  # the in-browser engine draws through a canvas instead
    Image = None

LONG_EDGE = 3840  # 4K long edge; saved at 300 dpi = 12.8 in print
REF_SHAPE = None  # (h, w) of the full-size render when drawing a reduced preview
S = 1.0           # preview scale (preview long edge / full long edge)


# ---------------------------------------------------------------- helpers
def fbm(shape, scale, rng, octaves=4, persistence=0.5, stretch=(1.0, 1.0)):
    """Fractal noise, zero mean, unit std. scale = feature size in px.
    stretch=(sy, sx) elongates features (e.g. (1, 6) = horizontal streaks)."""
    h, w = shape
    out = np.zeros((h, w), np.float32)
    amp, s = 1.0, float(scale)
    # grid sizes come from the full-size (4K) shape, so a small preview draws the same pattern
    hr, wr = REF_SHAPE if REF_SHAPE else (h, w)
    for _ in range(octaves):
        gh = max(2, int(hr / (s * stretch[0])) + 2)
        gw = max(2, int(wr / (s * stretch[1])) + 2)
        g = rng.standard_normal((gh, gw)).astype(np.float32)
        out += cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC) * amp
        amp *= persistence
        s /= 2.0
        if s < 0.75:
            break
    out -= out.mean()
    return out / (out.std() + 1e-6)


def gblur(img, sigma):
    """Gaussian blur whose radius is given in full-size (4K) pixels."""
    return cv2.GaussianBlur(img, (0, 0), max(0.3, float(sigma) * S))


def sstep(x, t, w):
    """Smooth threshold centred on t with half-width w."""
    y = np.clip((x - (t - w)) / (2 * w + 1e-6), 0, 1)
    return y * y * (3 - 2 * y)


def warp(img, amp, scale, rng, octaves=3):
    h, w = img.shape[:2]
    dx = fbm((h, w), scale, rng, octaves)
    dx *= amp * S
    dx += np.arange(w, dtype=np.float32)[None, :]
    dy = fbm((h, w), scale, rng, octaves)
    dy *= amp * S
    dy += np.arange(h, dtype=np.float32)[:, None]
    return cv2.remap(img, dx, dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def hex2rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32) / 255.0


def load(path, long_edge=LONG_EDGE):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    k = long_edge / max(w, h)
    im = im.resize((round(w * k), round(h * k)), Image.LANCZOS)
    return np.asarray(im).astype(np.float32) / 255.0


def save(rgb, path, quality=None):
    im = Image.fromarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8), "RGB")
    if path.lower().endswith((".jpg", ".jpeg")):
        im.save(path, quality=quality or 92, dpi=(300, 300))
    else:
        im.save(path, dpi=(300, 300))
    return im


# ---------------------------------------------------------------- separation
def separate(img, n, rng_seed=0):
    """K-means colour separation. Returns (labels HxW, centres nx3) sorted light→dark."""
    h, w = img.shape[:2]
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    sample = lab.reshape(-1, 3)[np.random.default_rng(rng_seed).choice(h * w, 200000, replace=False)]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.2)
    cv2.setRNGSeed(rng_seed)
    _, _, centres = cv2.kmeans(sample, n, None, crit, 5, cv2.KMEANS_PP_CENTERS)
    centres = centres[np.argsort(-centres[:, 0])]  # light first
    d = ((lab[:, :, None, :] - centres[None, None]) ** 2).sum(-1)
    labels = d.argmin(-1)
    rgb_c = cv2.cvtColor(centres[None].astype(np.float32), cv2.COLOR_LAB2RGB)[0]
    return labels, rgb_c


def masks_from_labels(labels, n, soften=1.0):
    return [gblur((labels == i).astype(np.float32), soften) for i in range(n)]


def line_mask(img):
    """Dark, low-saturation strokes (pen/ink lines)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    v, s = hsv[..., 2], hsv[..., 1]
    return np.clip((0.6 - v) / 0.35, 0, 1) * np.clip((0.55 - s) / 0.3, 0, 1)


def colour_fill_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    return np.clip((hsv[..., 1] - 0.18) / 0.15, 0, 1) * np.clip((hsv[..., 2] - 0.25) / 0.2, 0, 1)


# ---------------------------------------------------------------- paper
def paper(shape, colour, rng, grain=1.0, fibres=600):
    h, w = shape
    base = hex2rgb(colour)
    v = fbm((h, w), 500, rng, 3) * 0.012 + fbm((h, w), 2.0, rng, 2) * 0.018 * grain
    fib = np.zeros((h, w), np.float32)
    for _ in range(fibres):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        a = rng.uniform(0, np.pi)
        L = rng.uniform(15, 70) * S
        pts = []
        for t in np.linspace(0, 1, 6):
            a += rng.normal(0, 0.25)
            pts.append((x + np.cos(a) * L * t, y + np.sin(a) * L * t))
        cv2.polylines(fib, [np.int32(pts)], False, rng.choice([-1.0, 0.6]), 1, cv2.LINE_AA)
    v += gblur(fib, 0.6) * 0.03 * grain
    v += fbm((h, w), 7, rng, 2) * 0.014 * max(grain - 1.0, 0.0)  # cold-press bumps on rough paper
    return np.clip(base[None, None] * (1 + v[..., None]), 0, 1)


# ---------------------------------------------------------------- linocut
LINO_DEFAULTS = dict(
    wobble=2.5,      # px of carved-edge wander
    rough=1.0,       # small jaggedness of cut edges
    chatter=0.0,     # 0..1 leftover gouge ridges in cleared areas
    speckle=0.5,     # 0..1 paper showing through ink (thin inking / tooth)
    uneven=1.0,      # brayer streak strength
    squash=1.0,      # ink pooling at edges + slight bleed
    opacity=0.96,
)


def _chatter_layer(solid, rng, amount):
    h, w = solid.shape
    clear = (solid < 0.3).astype(np.uint8)
    dist = cv2.distanceTransform(clear, cv2.DIST_L2, 5)
    flow = fbm((h, w), 700, rng, 2) * np.pi * 0.6 + rng.uniform(0, np.pi)
    canvas = np.zeros((h, w), np.float32)
    n_groups = int(amount * (h * w) / 60000)
    ys, xs = np.nonzero(dist > 45)
    if len(ys) == 0:
        return canvas
    idx = rng.choice(len(ys), min(n_groups, len(ys)), replace=False)
    for i in idx:
        y0, x0 = ys[i], xs[i]
        a = flow[y0, x0] + rng.normal(0, 0.15)
        L = rng.uniform(60, 260)
        width = rng.uniform(2, 6)
        gap = width * rng.uniform(2.2, 3.5)
        nx, ny = -np.sin(a), np.cos(a)
        bend = rng.normal(0, 0.12)
        for k in range(rng.integers(1, 5)):
            off = (k - 1.5) * gap
            pts = []
            for t in np.linspace(-0.5, 0.5, 10):
                aa = a + bend * t * 2
                pts.append((x0 + np.cos(aa) * L * t + nx * off, y0 + np.sin(aa) * L * t + ny * off))
            cv2.polylines(canvas, [np.int32(pts)], False, float(rng.uniform(0.5, 1.0)),
                          max(1, int(width)), cv2.LINE_AA)
    # broken, only far from ink
    canvas *= sstep(fbm((h, w), 7, rng, 3), -0.3, 0.6)
    canvas *= sstep(dist, 35, 15)
    return np.clip(canvas, 0, 1)


def lino_layer(mask, rng, **kw):
    p = {**LINO_DEFAULTS, **kw}
    h, w = mask.shape
    m = gblur(mask.astype(np.float32), 1.4)
    if p["wobble"] > 0:
        m = warp(m, p["wobble"], 90, rng)
    m = m + fbm((h, w), 3, rng, 2) * 0.07 * p["rough"]
    solid = sstep(m, 0.5, 0.05)

    cov = solid
    if p["chatter"] > 0:
        cov = np.maximum(cov, _chatter_layer(solid, rng, p["chatter"]) * 0.8)

    # ink density: brayer streaks + edge pooling
    brayer = fbm((h, w), 160, rng, 3, stretch=(1, 7))
    dens = 0.92 + 0.08 * brayer * p["uneven"]
    if p["squash"] > 0:
        er = cv2.erode(solid, np.ones((7, 7), np.uint8))
        dens = dens + (solid - er) * 0.08 * p["squash"]
    # paper tooth: specks where ink didn't transfer, more where brayer was thin
    tooth = fbm((h, w), 1.6, rng, 3)
    thin = np.clip(-brayer, 0, None)
    void = sstep(tooth + thin * 0.9 * p["speckle"], 2.6 - 1.4 * p["speckle"], 0.25)
    out = cov * np.clip(dens, 0, 1) * (1 - void * 0.9)
    if p["squash"] > 0:
        out = np.maximum(out, gblur(solid, 2.2) * 0.10 * p["squash"])
    return np.clip(out, 0, 1) * p["opacity"]


def misregister(layer, rng, px=4.0, deg=0.08):
    h, w = layer.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.normal(0, deg), 1.0)
    M[:, 2] += rng.normal(0, px, 2)
    return cv2.warpAffine(layer, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def lino_print(layers, paper_rgb, rng, register_px=0.0):
    """layers: list of (mask, ink_hex, params dict). Printed in order (light inks first)."""
    out = paper_rgb.copy()
    for mask, ink, params in layers:
        cov = lino_layer(mask, rng, **params)
        if register_px:
            cov = misregister(cov, rng, register_px)
        out = out * (1 - cov[..., None] * (1 - hex2rgb(ink)[None, None]))
    return out


# ---------------------------------------------------------------- cyanotype
# Tone presets: deep = fully exposed, thin = thin coating / under-exposed, paper colour
CYANO_TONES = {
    "classic": dict(deep="#122f5e", thin="#2f6fa8", paper="#f4f1e8"),
    "night":   dict(deep="#08142c", thin="#173f70", paper="#f1eee5"),
    "tea":     dict(deep="#2a2740", thin="#5a5a78", paper="#eadcc0"),   # tea/tannin toned
    "bleached":dict(deep="#3a6c9e", thin="#7fa6c6", paper="#f6f4ee"),
    "teal":    dict(deep="#0c3a4a", thin="#2a7a88", paper="#f2efe6"),
    # colour grounds (same print texture, different pigment)
    "ember":     dict(deep="#b3230c", thin="#f26a22", paper="#f5f0e4"),
    "magenta":   dict(deep="#8c0d4b", thin="#e2418a", paper="#f5f0e6"),
    "radium":    dict(deep="#5f7d08", thin="#c9e03a", paper="#f5f2e4"),
    "turquoise": dict(deep="#075a61", thin="#33b4ad", paper="#f3f1e8"),
    "sun":       dict(deep="#c77400", thin="#f7c53a", paper="#f6f1e2"),
    "violet":    dict(deep="#2b1460", thin="#6f4dbb", paper="#f2efe8"),
    "black":     dict(deep="#0c0c10", thin="#34343e", paper="#f2efe6"),
}

def tone_of(t):
    """A ground colour: a built-in name, a ready dict, or any '#rrggbb' (its deep shade is worked out)."""
    if isinstance(t, dict):
        return dict(t)
    if t in CYANO_TONES:
        return dict(CYANO_TONES[t])
    import colorsys
    r, g, b = (float(v) for v in hex2rgb(t))
    h, sat, v = colorsys.rgb_to_hsv(r, g, b)
    dr, dg, db = colorsys.hsv_to_rgb(h, min(1.0, sat * 1.12 + 0.03), v * 0.56)
    return dict(deep="#%02x%02x%02x" % (round(dr * 255), round(dg * 255), round(db * 255)), thin=t, paper="#f4f1e8")


def is_tone(t):
    return isinstance(t, str) and (t in CYANO_TONES or (len(t) == 7 and t[0] == "#" and all(c in "0123456789abcdefABCDEF" for c in t[1:])))


CYANO_DEFAULTS = dict(
    tone="classic",
    margin=0.0,      # unbrushed paper border (fraction); 0 = full bleed (default)
    streak=0.15,     # visible brush direction in the coating (1.0 = strong streaks)
    brush=0.4,       # ragged brushed edges (1.0 = deep, wild edge)
    mottle=0.35,     # uneven exposure / coating (0 = flat colour, 1 = heavy clouds)
    grain=1.0,       # blue sitting in paper fibres
    bleed=1.0,       # soft blue creep into white marks
    specks=1.0,      # washed-out spots
    tone2=None,      # second ground colour; the page drifts from tone to tone2
    blend_angle=20,  # direction of the drift in degrees (0 = left→right, 90 = top→bottom)
    paper=None,      # paper colour hex; None = the colour's own default paper
    paper_rough=0.9, # 0 = smooth hot-press, 1 = normal, 2.5 = rough cold-press
    falloff=0.0,     # uneven exposure: how much lighter one side prints (0..1)
    falloff_angle=0, # side that prints lighter: 0 right, 90 bottom, 180 left, 270 top
    water=0.0,       # rinse marks: tide lines + drips (0..1)
)


def emulsion_mask(shape, rng, margin=0.05, brush=1.0):
    h, w = shape
    if margin <= 0:
        return np.float32(1.0), None  # full bleed: coating covers the whole sheet
    x = (np.arange(w, dtype=np.float32) / w)[None, :]
    y = (np.arange(h, dtype=np.float32) / h)[:, None]
    edge = np.minimum(np.minimum(x, 1 - x), np.minimum(y, 1 - y)) - np.float32(margin)
    edge = edge + (fbm((h, w), 60, rng, 4, stretch=(1, 5)) * 0.012
                   + fbm((h, w), 90, rng, 4, stretch=(1, 14)) * 0.006) * brush
    emul = sstep(edge, 0.0, 0.002 + 0.002 * brush)
    emul *= sstep(edge * 40 + fbm((h, w), 4, rng, 3) * 0.6 * brush, 0.2, 0.4)  # dry-brush breakup
    return emul, edge


def cyanotype(protect, rng, **kw):
    """protect: 0..1, 1 where light was blocked (stays paper-white). Returns (rgb, paper_rgb, emulsion).
    Every stage has its own random stream, so switching one effect never reshuffles the others.
    Layers are released as soon as they are used: a 4K sheet has to fit in a browser tab's memory."""
    p = {**CYANO_DEFAULTS, **kw}
    tone = tone_of(p["tone"])
    if p["paper"]:
        tone["paper"] = p["paper"]
    h, w = protect.shape
    base = int(rng.integers(0, 2 ** 31))
    R = lambda k: np.random.default_rng((base, k))
    xs = (np.arange(w, dtype=np.float32) / w - 0.5)[None, :]
    ys = (np.arange(h, dtype=np.float32) / h - 0.5)[:, None]
    emul, _ = emulsion_mask((h, w), R(1), p["margin"], p["brush"])

    # exposure through the mask: crisp core + soft creep of colour into the whites
    r = R(2)
    prot = warp(protect.astype(np.float32), 0.45, 14, r, 2)  # tiny raggedness of contact edge
    core = gblur(prot, 1.0)
    dens = gblur(prot, 4 + 3 * p["bleed"])
    del prot
    dens *= 0.18 * p["bleed"]
    dens *= 1 - core
    dens += core
    np.subtract(1, dens, out=dens)
    np.clip(dens, 0, 1, out=dens)
    dens *= emul

    # coating texture: fibres, brush direction, blotches, cold-press skip
    r = R(3)
    fib = fbm((h, w), 1.4, r, 3) * 0.6 + fbm((h, w), 5, r, 2, stretch=(1, 3)) * 0.4
    streak = warp(fbm((h, w), 110, r, 4, stretch=(1, 9)), 22, 500, r, 2)
    streak *= p["streak"]
    blot = fbm((h, w), 180, r, 5, persistence=0.6)
    tex = fbm((h, w), 7, r, 2)
    rough = p["paper_rough"]
    blot *= 0.20 * p["mottle"]
    t = blot
    t += 0.45
    t += 0.30 * streak
    t += (0.08 * p["grain"]) * fib
    np.clip(fib, 0, None, out=fib)
    k = fib
    k *= -0.06 * p["grain"]
    k += 1
    np.clip(streak, 0, None, out=streak)
    k -= 0.06 * streak
    del streak
    np.clip(tex, 0, None, out=tex)
    k -= (0.10 * max(rough - 1.0, 0.0)) * tex
    del tex
    np.clip(k, 0, 1, out=k)
    dens *= k
    del k, fib, blot

    # uneven exposure: one side prints lighter
    if p["falloff"] > 0:
        fa = math.radians(p["falloff_angle"])
        ramp = fbm((h, w), 600, R(4), 3)
        ramp *= 0.08
        ramp += xs * math.cos(fa)
        ramp += ys * math.sin(fa)
        ramp = sstep(ramp, 0.05, 0.45)
        ramp *= -0.75 * p["falloff"]
        ramp += 1
        dens *= ramp
        del ramp

    # rinse marks: tide lines where water pooled, lighter washed bands, drips
    wm, line = p["water"], None
    if wm > 0:
        r = R(5)
        wn = fbm((h, w), 700, r, 3)
        line = np.zeros((h, w), np.float32)
        for c in (-0.7, 0.35, 1.1):
            np.maximum(line, np.exp(-((wn - c) / 0.02) ** 2), out=line)
        line *= sstep(fbm((h, w), 120, r, 2), -0.6, 0.5)
        wash = sstep(wn, 0.35, 0.10) * (1 - sstep(wn, 1.1, 0.10))
        del wn
        drip = np.zeros((h, w), np.float32)
        for _ in range(7):
            x0, y0, L = r.uniform(0.05, 0.95) * w, r.uniform(0.0, 0.6) * h, r.uniform(0.15, 0.5) * h
            wd, dx = r.uniform(6, 22), r.normal(0, 0.01) * w
            pts = [(x0 + dx * tt + math.sin(tt * 9 + x0) * 3 * S, y0 + L * tt) for tt in np.linspace(0, 1, 12)]
            cv2.polylines(drip, [np.int32(pts)], False, float(r.uniform(0.5, 1.0)), max(1, int(wd * S)), cv2.LINE_AA)
        drip = warp(gblur(drip, 5), 6, 80, r, 2)
        wash *= 0.13
        wash += 0.35 * drip
        del drip
        wash *= -wm
        wash += 1
        dens *= wash
        del wash
        t -= (wm * 0.5) * line
    np.clip(t, 0, 1, out=t)

    # colour of the coating
    deep, thin = hex2rgb(tone["deep"]), hex2rgb(tone["thin"])
    t3 = t[..., None]
    blue = (thin - deep) * t3
    blue += deep
    if p["tone2"]:
        t2 = tone_of(p["tone2"])
        d2, th2 = hex2rgb(t2["deep"]), hex2rgb(t2["thin"])
        a = math.radians(p["blend_angle"])
        g = fbm((h, w), 500, R(6), 4)
        g *= 0.12
        g += xs * math.cos(a)
        g += ys * math.sin(a)
        g = sstep(g, 0.0, 0.22)[..., None]
        blue2 = (th2 - d2) * t3
        blue2 += d2
        blue2 -= blue
        blue2 *= g
        blue += blue2
        del blue2, g
    del t, t3

    papc = hex2rgb(tone["paper"])
    pap = paper((h, w), tone["paper"], R(7), grain=max(rough, 0.05), fibres=500)
    blue *= pap  # paper texture also shows in the colour
    blue /= papc
    blue *= dens[..., None]
    np.subtract(1, dens, out=dens)
    out = pap * dens[..., None]
    out += blue
    del blue, dens

    # whites aren't perfectly white: faint residual stain, and tide lines leave a tint
    stain = core
    stain *= 0.05
    if line is not None:
        stain += (wm * 0.12) * line
    stain = stain * emul
    del core, line
    for c in range(3):
        out[..., c] *= 1 - stain * float(1 - thin[c])
    del stain
    if p["specks"] > 0:
        sp = sstep(fbm((h, w), 3.0, R(8), 3, stretch=(1, 2)), 3.1, 0.25) * emul
        sp *= p["specks"]
        np.clip(sp, 0, 1, out=sp)
        sp *= 0.6
        for c in range(3):
            out[..., c] += (pap[..., c] - out[..., c]) * sp
        del sp
    np.clip(out, 0, 1, out=out)
    return out, pap, emul


def colour_field(img, fills, radius=25):
    """Paint colour per pixel taken only from coloured areas (pen lines inside fills don't darken paint)."""
    wgt = gblur(fills.astype(np.float32), radius) + 1e-4
    col = gblur((img * fills[..., None]).astype(np.float32), radius) / wgt[..., None]
    return np.clip(col, 0, 1)


def paint_mask(mask, rng, looseness=1.0):
    """Hand-painted region: wanders past the lines, wobbly edge."""
    h, w = mask.shape
    m = warp(gblur(mask.astype(np.float32), 2), 9 * looseness, 160, rng)
    m = warp(m, 2.5 * looseness, 20, rng)
    return sstep(m + fbm((h, w), 30, rng, 3) * 0.07 * looseness, 0.45, 0.07)


def watercolour(base, colour, m, rng, strength=0.9, granulation=1.0, rim=1.0):
    """Transparent wash: multiplies, pigment granulates and gathers at drying edge."""
    h, w = m.shape
    colour = np.broadcast_to(colour, base.shape) if np.ndim(colour) == 1 else colour
    wash = fbm((h, w), 120, rng, 4)
    gran = fbm((h, w), 2.0, rng, 3) * 0.6 + fbm((h, w), 9, rng, 2) * 0.4
    a = m * (0.78 + 0.1 * wash + 0.1 * gran * granulation)
    edge = np.clip(m - gblur(m, 7), 0, 1)
    a = np.clip(a + edge * 1.3 * rim, 0, 1.15) * strength
    tint = 1 - a[..., None] * (1 - colour)
    return np.clip(base * tint, 0, 1)


def gouache(base, colour, m, rng, opacity=0.92, chalk=0.6):
    h, w = m.shape
    colour = np.broadcast_to(colour, base.shape) if np.ndim(colour) == 1 else colour
    tex = 1 - chalk * 0.3 * sstep(fbm((h, w), 1.8, rng, 3) + fbm((h, w), 12, rng, 2, stretch=(1, 3)) * 0.4, 1.2, 0.5)
    a = (m * tex * opacity)[..., None]
    return np.clip(base * (1 - a) + colour * a, 0, 1)


def glow(base, colour, m, amount=0.5, radius=45):
    if amount <= 0:
        return base
    colour = np.broadcast_to(colour, base.shape) if np.ndim(colour) == 1 else colour
    g = gblur((colour * m[..., None]).astype(np.float32), radius) * amount * 0.6
    return np.clip(1 - (1 - base) * (1 - g), 0, 1)


def cyanotype_painted(lines, fills, fill_rgb, rng, paint="watercolour", reserve=0.8, glow_amt=0.3,
                      looseness=0.8, recolour=None, lines_through=0.65, **cyano):
    """Cyanotype of the line work; colour areas reserved pale (masked during exposure),
    then hand-coloured. reserve=how much the fill area was shielded from light (0..1).
    recolour: optional palette — list of hex colours mapped onto the drawing's own colours."""
    # close holes left by pen lines drawn inside colour areas
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
    fills = np.maximum(fills, cv2.morphologyEx(fills.astype(np.float32), cv2.MORPH_CLOSE, k) * np.clip(lines * 2, 0, 1))
    m = paint_mask(fills, rng, looseness)
    col = colour_field(fill_rgb if recolour is None else recolour, fills)
    protect = np.maximum(lines, m * reserve)
    base, pap, emul = cyanotype(protect, rng, **cyano)
    if paint == "watercolour":
        out = watercolour(base, col, m, rng)
    else:
        out = gouache(base, col, m, rng)
    out = glow(out, col, m, glow_amt)
    if lines_through > 0:  # white line work shows through the paint (resist)
        ln = gblur(warp(lines.astype(np.float32), 0.45, 14, rng, 2), 1.0) * m
        out = out + (pap - out) * (ln * lines_through)[..., None]
    return np.clip(out, 0, 1)


# ---------------------------------------------------------------- tonal artwork (washes, pencil, photos)
def analyse(img):
    """Returns tone (0 dark..1 light, stretched) and chroma mask (0..1)."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    L = lab[..., 0] / np.float32(100.0)
    C = np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2)
    del lab
    lo, hi, p80 = (float(v) for v in np.percentile(L, (1, 97, 80)))
    light = L > p80
    # chroma relative to the picture's "paper" (most common light colour)
    base_c = float(np.median(C[light])) if light.any() else 0.0
    del light
    L -= lo
    L /= max(hi - lo, 0.05)
    np.clip(L, 0, 1, out=L)
    C -= base_c + 6
    C /= 18.0
    np.clip(C, 0, 1, out=C)
    return L, C


def bright_colours(img):
    """The artwork's own colours, lifted to bright pigment strength, for hand colouring."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.6 + 0.1, 0, 1)
    hsv[..., 2] = np.clip(0.55 + 0.45 * hsv[..., 2], 0, 1)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def soft_paint_mask(mask, rng, looseness=0.8):
    h, w = mask.shape
    m = warp(gblur(mask.astype(np.float32), 3), 8 * looseness, 160, rng)
    m = warp(m, 2.0 * looseness, 20, rng)
    return np.clip(m * (1 + fbm((h, w), 30, rng, 3) * 0.08), 0, 1)


BANDS = ("darks", "mids", "lights", "colour", "all")


def band_mask(band, tone, cmask):
    """Which part of the artwork a layer prints on. tone: 0 dark .. 1 light."""
    if band == "darks":
        return 1 - sstep(tone, 0.35, 0.15)
    if band == "mids":
        return sstep(tone, 0.30, 0.12) * (1 - sstep(tone, 0.70, 0.12))
    if band == "lights":
        return sstep(tone, 0.65, 0.15)
    if band == "colour":
        return cmask
    return np.ones_like(tone)


def overlay_layer(out, cover, tone_name, rng, strength=0.8, misreg=0.25, mottle=0.35, grain=1.0):
    """One more print pass in see-through colour: its own texture, slightly out of line with the pass below."""
    h, w = cover.shape
    tone = tone_of(tone_name)
    fib = fbm((h, w), 1.4, rng, 3)
    blot = fbm((h, w), 180, rng, 5, persistence=0.6)
    patch = fbm((h, w), 45, rng, 3)
    ang, dist, rot = rng.uniform(0, 2 * np.pi), rng.uniform(0.6, 1.0), rng.normal(0, 0.12)
    d = gblur(cover.astype(np.float32), 1.2)
    d = d * np.clip(1 - 0.07 * grain * np.clip(fib, 0, None) - 0.12 * mottle * np.clip(patch, 0, None), 0, 1)
    if misreg > 0:
        px = misreg * 28 * S * dist  # up to ~28 px at 4K
        M = cv2.getRotationMatrix2D((w / 2, h / 2), rot * misreg, 1.0)
        M[:, 2] += (np.cos(ang) * px, np.sin(ang) * px)
        d = cv2.warpAffine(d, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    t = np.clip(0.45 + 0.20 * blot * mottle + 0.08 * fib * grain, 0, 1)[..., None]
    col = hex2rgb(tone["deep"])[None, None] * (1 - t) + hex2rgb(tone["thin"])[None, None] * t
    return out * (1 - (d * strength)[..., None] * (1 - col))


def tonal_print(img, rng, mode="negative", paint=None, paint_colour=None, reserve=0.75, glow_amt=0.3,
                contrast=1.25, wash=None, wash_glow=0.8, looseness=0.8,
                layers=(), layer_strength=0.8, misreg=0.25, **cyano):
    """mode 'negative': dark marks stay white. 'positive': lights stay white, darks take the colour.
    paint: None | 'watercolour' | 'gouache' — hand colour over the artwork's coloured areas,
           in the artwork's own colours or in one paint_colour (hex).
    wash: hex colour laid over the large white areas (e.g. a radium green).
    layers: extra print passes as (colour name, which part of the artwork it prints on)."""
    seed = int(rng.integers(0, 2 ** 31))
    R = lambda k: np.random.default_rng((seed, k))
    img = np.ascontiguousarray(img, np.float32)
    tone, cmask = analyse(img)
    prot = (1 - tone) if mode == "negative" else tone.copy()
    # contrast curve around mid grey (sun prints are punchy, shadows block up)
    prot -= 0.5
    prot *= contrast
    prot += 0.5
    np.clip(prot, 0, 1, out=prot)
    prot **= (0.85 if mode == "negative" else 1.15)
    m = None
    if paint:
        m = soft_paint_mask(cmask, R(1), looseness)
        np.maximum(prot, m * reserve, out=prot)
    out, pap, emul = cyanotype(prot, R(2), **cyano)
    del pap
    big = sstep(gblur(prot, 14), 0.62, 0.14) * emul if wash else None
    del prot
    for i, layer in enumerate(layers):
        lt, band = layer[0], layer[1]
        l_strength = layer[2] if len(layer) > 2 else layer_strength  # each layer may carry its own
        l_misreg = layer[3] if len(layer) > 3 else misreg
        cover = band_mask(band, tone, cmask) * emul
        out = overlay_layer(out, cover, lt, R(10 + i), strength=l_strength, misreg=l_misreg,
                            mottle=cyano.get("mottle", 0.35), grain=cyano.get("grain", 1.0))
        del cover
    del tone
    if paint:
        col = hex2rgb(paint_colour) if paint_colour else colour_field(bright_colours(img), cmask, radius=8)
        del cmask
        if paint == "watercolour":
            out = watercolour(out, col, m, R(3), strength=0.85)
        else:
            out = gouache(out, col, m, R(3), opacity=0.85)
        m = m * emul
        out = glow(out, col, m, glow_amt)
        del col, m
    if wash:
        r = R(4)
        wmask = soft_paint_mask(big, r, looseness)
        del big
        c = hex2rgb(wash)
        out = watercolour(out, c, wmask, r, strength=0.8)
        out = glow(out, c, wmask, wash_glow * (glow_amt / 0.5 if glow_amt else 0), radius=60)
    return np.clip(out, 0, 1)
