"""Local Print Lab.  Run: .venv/bin/python app.py  → http://127.0.0.1:8765
(The same page also runs with no server at all, using the in-browser engine in worker.js.)"""
import io, json, os, re, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)
import printfx as fx
import lab

PORT = int(os.environ.get("PORT", 8765))
PREVIEW_EDGE = 1600
IMG_EXT = (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff")
DOWNLOADS = os.path.join(os.path.expanduser("~"), "Downloads")
STATIC = {"/": ("index.html", "text/html; charset=utf-8"), "/index.html": ("index.html", "text/html; charset=utf-8"),
          "/worker.js": ("worker.js", "text/javascript"), "/printfx.py": ("printfx.py", "text/plain"),
          "/lab.py": ("lab.py", "text/plain"), "/input/sample_botanical.png": ("input/sample_botanical.png", "image/png")}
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


def render(q, edge):
    name = q.get("img", "")
    if name not in images():
        raise ValueError("unknown image")
    kw = lab.settings(q)
    with Image.open(os.path.join("input", name)) as im:
        w0, h0 = im.size
    with LOCK:
        out = lab.print_image(load(name, edge), name, kw, lab.full_shape(w0, h0))
    return out, name, kw


def free_name(folder, stem, ext):
    path, n = os.path.join(folder, stem + ext), 2
    while os.path.exists(path):
        path, n = os.path.join(folder, "%s-%d%s" % (stem, n, ext)), n + 1
    return path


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
            if u.path in STATIC:
                fn, ctype = STATIC[u.path]
                with open(fn, "rb") as f:
                    return self.send(200, f.read(), ctype)
            if u.path == "/api/options":
                return self.send(200, json.dumps(dict(images=images(), tones=lab.tones())).encode(), "application/json")
            if u.path == "/api/original":
                if q.get("img", "") not in images():
                    raise ValueError("unknown image")
                with Image.open(os.path.join("input", q["img"])) as im:
                    im = im.convert("RGBA")
                    im.thumbnail((fx.LONG_EDGE, fx.LONG_EDGE))
                    flat = Image.new("RGB", im.size, "white")
                    flat.paste(im, mask=im.split()[3])
                buf = io.BytesIO()
                flat.save(buf, "JPEG", quality=92)
                return self.send(200, buf.getvalue(), "image/jpeg")
            if u.path == "/api/render":
                t = time.time()
                full = q.get("full") == "1"  # zoomed in: the real 4K pixels
                out, _, _ = render(q, fx.LONG_EDGE if full else PREVIEW_EDGE)
                buf = io.BytesIO()
                Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)).save(buf, "JPEG", quality=93 if full else 88)
                sys.stderr.write("preview %.2fs\n" % (time.time() - t))
                return self.send(200, buf.getvalue(), "image/jpeg")
            if u.path == "/api/export":
                out, name, kw = render(q, fx.LONG_EDGE)
                base = re.sub(r"[^A-Za-z0-9_-]+", "_", os.path.splitext(name)[0]).strip("_")
                stem = "%s_%s%s%s_%s" % (base, kw["tone"], "-" + kw["tone2"] if kw["tone2"] else "",
                                         "".join("+" + l[0] for l in kw["layers"]), time.strftime("%Y%m%d-%H%M%S"))
                stem = stem.replace("#", "")  # custom colours are named by their hex code
                os.makedirs("out/exports", exist_ok=True)  # settings, to remake this print later
                with open(os.path.join("out", "exports", stem + ".json"), "w") as f:
                    json.dump(dict(image=name, page=q, engine=kw), f, indent=2)
                h, w = out.shape[:2]
                if q.get("save") == "downloads":  # no save dialog in this browser: write straight to Downloads
                    os.makedirs(DOWNLOADS, exist_ok=True)
                    path = free_name(DOWNLOADS, stem, ".png")
                    fx.save(out, path)
                    return self.send(200, json.dumps(dict(file=os.path.basename(path), width=w, height=h)).encode(), "application/json")
                buf = io.BytesIO()  # otherwise hand the PNG to the page, which asks where to save it
                Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)).save(buf, "PNG", dpi=(300, 300))
                return self.send(200, buf.getvalue(), "image/png")
            self.send(404, b"not found", "text/plain")
        except Exception as e:  # report to the page rather than dying silently
            sys.stderr.write("error: %r\n" % (e,))
            self.send(400, json.dumps(dict(error=str(e))).encode(), "application/json")


if __name__ == "__main__":
    print("print lab on http://127.0.0.1:%d" % PORT, flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
