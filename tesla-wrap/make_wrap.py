"""Black Model 3 (2017-2023) wrap: clean cartoon paint splats, nose to tail, + white edge accents.
usage: make_wrap.py TEMPLATE.png OUT.png   (template: github.com/teslamotors/custom-wraps, model3/)
"""
import sys
import cv2
import numpy as np
from scipy import ndimage as ndi

K, N = 4, 1024                       # supersampling, output size
rng = np.random.default_rng(11)
t = cv2.imread(sys.argv[1], cv2.IMREAD_UNCHANGED).astype(float)
lum = t[..., :3].mean(-1) * t[..., 3] / 255 + 255 - t[..., 3]
lab, n = ndi.label(lum > 128)
panels = [lab == i for i in range(1, n + 1) if 150 < (lab == i).sum() < 200000]

def tail(im, x, y0, y1, r0, r1):
    """Smooth tapering tail ending in a round bulb (y runs nose -> tail)."""
    for s in np.linspace(0, 1, 60):
        r = r0 * (1 - s) ** 1.5 + r1 * (.62 + .38 * s ** 6)
        cv2.circle(im, (int(x), int(y0 + s * (y1 - y0))), max(1, int(r)), 255, -1)

def splat(r):
    """Bold blob at the nose end, 3 rounded fingers trailing back, matching drops."""
    r *= K
    w, h = int(r * 4), int(r * 11)
    im = np.zeros((h, w), np.uint8)
    cx, cy = w / 2, r * 1.9
    cv2.ellipse(im, (int(cx), int(cy)), (int(r), int(r * .95)), 0, 0, 360, 255, -1)
    for a in np.linspace(200, 340, 4) + rng.uniform(-10, 10, 4):     # scalloped front
        q = r * rng.uniform(.95, 1.2)
        cv2.circle(im, (int(cx + q * np.cos(np.radians(a))), int(cy + q * np.sin(np.radians(a)))),
                   int(r * rng.uniform(.26, .4)), 255, -1)
    lengths = rng.permutation([rng.uniform(5.2, 6.4), rng.uniform(3.4, 4.4), rng.uniform(2.2, 3)])
    ends = []
    for dx, L in zip((-.72, 0, .72), lengths):
        tail(im, cx + dx * r, cy, cy + L * r, r * .42, r * .25)
        ends.append((cx + dx * r, cy + L * r))
    g = cv2.GaussianBlur(im, (0, 0), r * .13)                         # round off inner corners
    im = np.where(g > 120, 255, 0).astype(np.uint8)
    for x, y in ends:
        if rng.random() < .75:
            d = r * rng.uniform(.18, .27)
            cv2.ellipse(im, (int(x), int(y + r * rng.uniform(.95, 1.2))), (int(d), int(d * 1.7)), 0, 0, 360, 255, -1)
    return im

def drop(r):
    """Single teardrop: round nose, pointed tail."""
    r *= K
    im = np.zeros((int(r * 6), int(r * 3)), np.uint8)
    for s in np.linspace(0, 1, 50):
        cv2.circle(im, (int(r * 1.5), int(r * 1.4 + s * r * 3.6)), max(1, int(r * (1 - s) ** 1.2)), 255, -1)
    return im

big_n = N * K
ink = np.zeros((big_n, big_n), np.uint8)
busy = np.zeros_like(ink)

def place(make, sizes, safe):
    """Fit whole shapes inside a panel, largest first, never touching each other or the edge line."""
    ys, xs = np.nonzero(safe[::K, ::K])
    if not len(ys):
        return
    for r in sizes:
        im = make(r)
        m = max(3, int(r * K * .7))
        halo = cv2.dilate(im, np.ones((2 * m + 1, 2 * m + 1), np.uint8))
        h, w = im.shape
        for _ in range(250):
            i = rng.integers(len(ys))
            y, x = ys[i] * K - int(r * K), xs[i] * K - w // 2
            if y < 0 or x < 0 or y + h > big_n or x + w > big_n:
                continue
            box = np.s_[y:y + h, x:x + w]
            if (im[safe[box] == 0]).any() or (im[busy[box] > 0]).any():
                continue
            ink[box] |= im
            busy[box] |= halo
            break

cover, stripes = np.zeros((N, N)), np.zeros((N, N), np.float32)
dn = lambda im: cv2.resize(im.astype(np.float32), (N, N), interpolation=cv2.INTER_AREA)
for p in panels:
    big = cv2.resize(p.astype(np.float32), None, fx=K, fy=K, interpolation=cv2.INTER_CUBIC)
    d = cv2.distanceTransform((cv2.GaussianBlur(big, (0, 0), 9) > .5).astype(np.uint8), cv2.DIST_L2, 5) / K
    narrow = d.max() < 14
    a, b = (2.0, 4.2) if narrow else (3.5, 7.0)      # pinstripe inset from the panel edge
    stripes = np.maximum(stripes, dn((d > a) & (d < b)))
    cover = np.maximum(cover, cv2.dilate(p.astype(np.uint8), np.ones((5, 5))))  # bleed past the seam
    if not narrow or p.sum() > 25000:
        safe = ((d > b + 3) * 255).astype(np.uint8)
        k = p.sum() / 30000
        place(splat, [12] * round(1.6 * k) + [9] * round(1.8 * k) + [6.5] * round(1.6 * k), safe)
        place(drop, [3.4] * round(5 * k), safe)

black, white = np.array([12, 11, 11.]), np.array([248, 248, 248.])
rgb = black + np.maximum(dn(ink > 0), stripes)[..., None] * (white - black)
cv2.imwrite(sys.argv[2], np.dstack([rgb, cover * 255]).round().astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 9])
