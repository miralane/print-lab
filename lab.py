"""Print Lab settings and rendering, shared by the local app (app.py) and the in-browser engine (worker.js)."""
import re

import numpy as np

import printfx as fx

LABELS = {
    "classic": "Prussian blue", "night": "Night blue", "bleached": "Pale blue", "teal": "Teal",
    "turquoise": "Turquoise", "violet": "Violet", "magenta": "Hot magenta", "ember": "Ember orange",
    "sun": "Sun yellow", "radium": "Radium green", "tea": "Tea-toned", "black": "Black",
}
HEX = re.compile(r"^#[0-9a-fA-F]{6}$")
PAPERS = {"": None, "white": "#fafaf6", "cream": "#f1e7d0", "grey": "#d8d8d4", "buff": "#dcc9a3", "blush": "#f3ddd6"}
SIDES = {"right": 0, "bottom": 90, "left": 180, "top": 270}


def tones():
    return [dict(id=t, label=LABELS[t], deep=fx.CYANO_TONES[t]["deep"], thin=fx.CYANO_TONES[t]["thin"])
            for t in LABELS if t in fx.CYANO_TONES]


def num(q, key, default):
    try:
        return min(max(float(q.get(key, default)), 0.0), 100.0) / 100.0
    except (TypeError, ValueError):
        return default / 100.0


def colour(q, key):
    v = str(q.get(key, ""))
    return v if HEX.match(v) else None


def settings(q):
    """Turn the page's controls (0-100 sliders, names) into engine settings."""
    tone = q.get("tone", "classic")
    tone2 = q.get("tone2") or None
    if not fx.is_tone(tone) or (tone2 and not fx.is_tone(tone2)):
        raise ValueError("unknown colour")
    if tone2 == tone:
        tone2 = None
    paint = q.get("paint") if q.get("paint") in ("watercolour", "gouache") else None
    try:
        angle = float(q.get("angle", 20)) % 360
    except (TypeError, ValueError):
        angle = 20.0
    on = lambda k: str(q.get(k, "0")) in ("1", "true", "True")
    # each layer: (colour, what it prints on, strength 0..1, how far out of line 0..1)
    layers = [(q[k], q.get(k + "on", "darks"), num(q, k + "str", 80), num(q, k + "mis", 25)) for k in ("l2", "l3")
              if fx.is_tone(q.get(k)) and q.get(k + "on", "darks") in fx.BANDS]
    return dict(
        mode="positive" if q.get("mode") == "positive" else "negative",
        tone=tone, tone2=tone2, blend_angle=angle,
        mottle=num(q, "mottle", 35), grain=num(q, "grain", 40) * 2.5, bleed=num(q, "bleed", 33) * 3.0,
        contrast=0.7 + num(q, "contrast", 42) * 1.3, streak=num(q, "streak", 15), specks=num(q, "specks", 33) * 3.0,
        falloff=num(q, "falloff", 0), falloff_angle=SIDES.get(q.get("side"), 0), water=num(q, "water", 0),
        paper=PAPERS.get(q.get("paper", ""), None), paper_rough=num(q, "rough", 35) * 2.5,
        margin=0.018 if on("border") else 0.0, brush=0.4,
        paint=paint, paint_colour=colour(q, "paintcol") if str(q.get("paintown")) == "0" else None,
        looseness=num(q, "loose", 40) * 2.0, glow_amt=num(q, "glow", 40) * 1.25,
        wash=colour(q, "washcol") if on("wash") else None,
        layers=layers,
    )


def full_shape(w0, h0):
    k = fx.LONG_EDGE / max(w0, h0)
    return round(h0 * k), round(w0 * k)


def print_image(img, name, kw, ref_shape):
    """img: float RGB at the size to draw. ref_shape: (h, w) of the 4K version, so every size shares one pattern."""
    fx.REF_SHAPE = ref_shape
    fx.S = max(img.shape[:2]) / max(ref_shape)
    try:
        return fx.tonal_print(img, np.random.default_rng(sum(map(ord, name))), **kw)
    finally:
        fx.REF_SHAPE, fx.S = None, 1.0


# ---------------------------------------------------------------- in-browser engine
_src = {}


def set_image(name, rgba, w, h):
    buf = rgba.to_py() if hasattr(rgba, "to_py") else rgba
    _src.clear()  # one artwork in memory at a time
    _src[name] = np.frombuffer(buf, np.uint8).reshape(int(h), int(w), 4)[..., :3].copy()


def render_rgba(name, q, edge):
    import cv2, gc
    q = q.to_py() if hasattr(q, "to_py") else q
    src = _src[name]
    h0, w0 = src.shape[:2]
    k = edge / max(w0, h0)
    size = (max(1, round(w0 * k)), max(1, round(h0 * k)))
    gc.collect()  # drop anything left from the last print before starting a big one
    try:
        small = cv2.resize(src, size, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LANCZOS4)
        img = small.astype(np.float32)
        del small
        img /= 255.0
        out = print_image(img, name, settings(q), full_shape(w0, h0))
        del img
        h, w = out.shape[:2]
        out *= 255
        out += 0.5
        rgba = np.full((h, w, 4), 255, np.uint8)
        rgba[..., :3] = out
        del out
        return rgba.tobytes(), w, h
    finally:
        gc.collect()
