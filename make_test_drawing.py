"""Procedural test drawing: pen line still-life with a few colour fills (stand-in for a real drawing)."""
import numpy as np
import cv2
from PIL import Image

W, H = 3840, 2880
rng = np.random.default_rng(7)
img = np.full((H, W, 3), 250, np.uint8)
INK = (25, 25, 28)


def wobble(pts, amp=4, n=12):
    pts = np.asarray(pts, np.float32)
    out = []
    for a, b in zip(pts[:-1], pts[1:]):
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(a + (b - a) * t)
    out.append(pts[-1])
    out = np.array(out)
    noise = np.cumsum(rng.normal(0, amp * 0.35, out.shape), 0)
    k = np.ones(7) / 7
    noise = np.stack([np.convolve(noise[:, i], k, "same") for i in range(2)], 1)
    return out + np.clip(noise, -amp * 3, amp * 3)


def pen(pts, w=9, closed=False, colour=INK, amp=4):
    p = wobble(list(pts) + ([pts[0]] if closed else []), amp)
    for i in range(len(p) - 1):
        th = max(2, int(w * (0.75 + 0.5 * rng.random())))
        cv2.line(img, tuple(np.int32(p[i])), tuple(np.int32(p[i + 1])), colour, th, cv2.LINE_AA)


def fill(pts, colour):
    cv2.fillPoly(img, [np.int32(wobble(list(pts) + [pts[0]], 3))], colour, cv2.LINE_AA)


def circle_pts(cx, cy, r, n=40):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return [(cx + r * np.cos(t), cy + r * np.sin(t)) for t in a]


# sun / glowing orb
fill(circle_pts(800, 700, 330), (238, 92, 78))
pen(circle_pts(800, 700, 330), 10, closed=True)
for a in np.linspace(0, 2 * np.pi, 18, endpoint=False):
    pen([(800 + 400 * np.cos(a), 700 + 400 * np.sin(a)), (800 + 520 * np.cos(a), 700 + 520 * np.sin(a))], 8)

# flask liquid then outline
fill([(1390, 1700), (2310, 1700), (2470, 2260), (1230, 2260)], (196, 228, 70))
flask = [(1720, 820), (1720, 1380), (1230, 2260), (2470, 2260), (1980, 1380), (1980, 820)]
pen(flask, 13)
pen([(1660, 820), (2040, 820)], 13)
pen([(1390, 1700), (2310, 1700)], 8)
for _ in range(26):  # bubbles
    cx, cy = rng.uniform(1450, 2250), rng.uniform(1780, 2200)
    pen(circle_pts(cx, cy, rng.uniform(14, 40), 16), 6, closed=True, amp=1.5)
for i in range(9):
    cy = 760 - i * 70
    cx = 1850 + np.sin(i * 1.3) * 60
    pen(circle_pts(cx, cy, 18 + i * 4, 16), 6, closed=True, amp=1.5)

# rays from the flask
for a in np.linspace(-2.6, -0.5, 9):
    r0, r1 = 900, 1250
    pen([(1850 + r0 * np.cos(a), 1700 + r0 * np.sin(a) * 0.8), (1850 + r1 * np.cos(a), 1700 + r1 * np.sin(a) * 0.8)], 7)

# sprig with leaves
stem = [(3000, 2260), (3020, 1900), (2980, 1500), (3060, 1100), (3120, 800)]
pen(stem, 10)
for i, (x, y) in enumerate(stem[1:]):
    s = 1 if i % 2 else -1
    leaf = [(x, y), (x + s * 140, y - 90), (x + s * 300, y - 60), (x + s * 160, y + 30)]
    fill(leaf, (58, 140, 110))
    pen(leaf, 7, closed=True)
    pen([(x, y), (x + s * 280, y - 55)], 4)

# table and hatched shadow
pen([(250, 2270), (3600, 2270)], 12)
for x in range(1200, 2900, 34):
    pen([(x, 2310), (x - 120, 2560)], 5, amp=2)

Image.fromarray(img).save("input/test_drawing.png")
print("saved input/test_drawing.png")
