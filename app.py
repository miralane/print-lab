"""Local control panel for the print effect.  Run: .venv/bin/python app.py  → http://127.0.0.1:8765"""
import io, json, os, re, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)
import printfx as fx

PORT = int(os.environ.get("PORT", 8765))
PREVIEW_EDGE = 1600
IMG_EXT = (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff")
LABELS = {
    "classic": "Prussian blue", "night": "Night blue", "bleached": "Pale blue", "teal": "Teal",
    "turquoise": "Turquoise", "violet": "Violet", "magenta": "Hot magenta", "ember": "Ember orange",
    "sun": "Sun yellow", "radium": "Radium green", "tea": "Tea-toned", "black": "Black",
}
LOCK = threading.Lock()
_cache = {}


def images():
    return sorted(f for f in os.listdir("input") if f.lower().endswith(IMG_EXT))


def load(name, edge):
    key = (name, edge, os.path.getmtime(os.path.join("input", name)))
    if key not in _cache:
        if len(_cache) > 6:
            _cache.clear()
        _cache[key] = fx.load(os.path.join("input", name), edge)
    return _cache[key]


HEX = re.compile(r"^#[0-9a-fA-F]{6}$")
PAPERS = {"": None, "white": "#fafaf6", "cream": "#f1e7d0", "grey": "#d8d8d4", "buff": "#dcc9a3", "blush": "#f3ddd6"}
SIDES = {"right": 0, "bottom": 90, "left": 180, "top": 270}


def num(q, key, default):
    try:
        return min(max(float(q.get(key, default)), 0.0), 100.0) / 100.0
    except ValueError:
        return default / 100.0


def colour(q, key):
    v = q.get(key, "")
    return v if HEX.match(v) else None


def settings(q):
    """Turn the page's 0-100 sliders into engine settings."""
    name = q.get("img", "")
    if name not in images():
        raise ValueError("unknown image")
    tone = q.get("tone", "classic")
    tone2 = q.get("tone2") or None
    if tone not in fx.CYANO_TONES or (tone2 and tone2 not in fx.CYANO_TONES):
        raise ValueError("unknown colour")
    if tone2 == tone:
        tone2 = None
    paint = q.get("paint") if q.get("paint") in ("watercolour", "gouache") else None
    try:
        angle = float(q.get("angle", 20)) % 360
    except ValueError:
        angle = 20.0
    border = q.get("border") == "1"
    layers = [(q[k], q.get(k + "on", "darks")) for k in ("l2", "l3")
              if q.get(k) in fx.CYANO_TONES and q.get(k + "on", "darks") in fx.BANDS]
    kw = dict(
        mode="positive" if q.get("mode") == "positive" else "negative",
        tone=tone, tone2=tone2, blend_angle=angle,
        mottle=num(q, "mottle", 35), grain=num(q, "grain", 40) * 2.5, bleed=num(q, "bleed", 33) * 3.0,
        contrast=0.7 + num(q, "contrast", 42) * 1.3, streak=num(q, "streak", 15), specks=num(q, "specks", 33) * 3.0,
        falloff=num(q, "falloff", 0), falloff_angle=SIDES.get(q.get("side"), 0), water=num(q, "water", 0),
        paper=PAPERS.get(q.get("paper", ""), None), paper_rough=num(q, "rough", 35) * 2.5,
        margin=0.018 if border else 0.0, brush=0.4,
        paint=paint, paint_colour=colour(q, "paintcol") if q.get("paintown") == "0" else None,
        looseness=num(q, "loose", 40) * 2.0, glow_amt=num(q, "glow", 40) * 1.25,
        wash=colour(q, "washcol") if q.get("wash") == "1" else None,
        layers=layers, layer_strength=num(q, "lstr", 80), misreg=num(q, "misreg", 25),
    )
    return name, kw


def render(q, edge):
    name, kw = settings(q)
    with Image.open(os.path.join("input", name)) as im:
        w0, h0 = im.size
    k = fx.LONG_EDGE / max(w0, h0)
    with LOCK:
        fx.REF_SHAPE = (round(h0 * k), round(w0 * k))
        fx.S = edge / fx.LONG_EDGE
        try:
            img = load(name, edge)
            rng = np.random.default_rng(sum(map(ord, name)))
            out = fx.tonal_print(img, rng, **kw)
        finally:
            fx.REF_SHAPE, fx.S = None, 1.0
    return out, name, kw


class H(BaseHTTPRequestHandler):
    def log_message(self, fmt, *a):
        sys.stderr.write("%s %s\n" % (time.strftime("%H:%M:%S"), fmt % a))

    def send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/":
                with open("index.html", "rb") as f:
                    return self.send(200, f.read(), "text/html; charset=utf-8")
            if u.path == "/api/options":
                tones = [dict(id=t, label=LABELS.get(t, t), deep=fx.CYANO_TONES[t]["deep"], thin=fx.CYANO_TONES[t]["thin"])
                         for t in LABELS if t in fx.CYANO_TONES]
                return self.send(200, json.dumps(dict(images=images(), tones=tones, papers=[k for k in PAPERS if k])).encode(), "application/json")
            if u.path == "/api/render":
                t = time.time()
                out, _, _ = render(q, PREVIEW_EDGE)
                buf = io.BytesIO()
                Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)).save(buf, "JPEG", quality=88)
                sys.stderr.write("preview %.2fs\n" % (time.time() - t))
                return self.send(200, buf.getvalue(), "image/jpeg")
            if u.path == "/api/export":
                out, name, kw = render(q, fx.LONG_EDGE)
                os.makedirs("out/exports", exist_ok=True)
                base = re.sub(r"[^A-Za-z0-9_-]+", "_", os.path.splitext(name)[0]).strip("_")
                fn = "%s_%s%s%s_%s" % (base, kw["tone"], "-" + kw["tone2"] if kw["tone2"] else "",
                                         "".join("+" + l[0] for l in kw["layers"]), time.strftime("%Y%m%d-%H%M%S"))
                path = os.path.join("out", "exports", fn + ".png")
                fx.save(out, path)
                with open(os.path.join("out", "exports", fn + ".json"), "w") as f:  # settings, to remake this print
                    json.dump(dict(image=name, page=q, engine=kw), f, indent=2)
                h, w = out.shape[:2]
                return self.send(200, json.dumps(dict(path="linoprint/" + path, width=w, height=h)).encode(), "application/json")
            self.send(404, b"not found", "text/plain")
        except Exception as e:  # report to the page rather than dying silently
            sys.stderr.write("error: %r\n" % (e,))
            self.send(400, json.dumps(dict(error=str(e))).encode(), "application/json")


if __name__ == "__main__":
    print("print lab on http://127.0.0.1:%d" % PORT, flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
