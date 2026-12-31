"""Black Model 3 (2017-2023) wrap: white nose-to-tail paint splatter + white edge accents.
usage: make_wrap.py TEMPLATE.png OUT.png   (template: github.com/teslamotors/custom-wraps, model3/)
"""
import sys
import cv2
import numpy as np
from scipy import ndimage as ndi

K, N = 4, 1024                       # supersampling, output size
rng = np.random.default_rng(23)
t = cv2.imread(sys.argv[1], cv2.IMREAD_UNCHANGED).astype(float)
lum = t[..., :3].mean(-1) * t[..., 3] / 255 + 255 - t[..., 3]
lab, n = ndi.label(lum > 128)
panels = [lab == i for i in range(1, n + 1) if 150 < (lab == i).sum() < 200000]

ink = np.zeros((N * K, N * K), np.uint8)
def dot(x, y, rx, ry=None):
    ry = ry or rx
    cv2.ellipse(ink, (int(x * K), int(y * K)), (max(1, int(rx * K)), max(1, int(ry * K))), 0, 0, 360, 255, -1)

def streak(x, y, length, w):
    """Thrown paint: ragged blob at the nose end, tapering tail, droplets breaking off."""
    for _ in range(9):
        dot(x + rng.normal(0, w * .55), y + rng.normal(0, w * .9), w * rng.uniform(.35, .8), w * rng.uniform(.6, 1.5))
    for _ in range(rng.integers(2, 5)):             # fingers
        fx, L = x + rng.normal(0, w * .8), length * rng.uniform(.35, 1)
        fw, p = w * rng.uniform(.18, .45), rng.uniform(0, 6)
        for s in np.linspace(0, 1, int(L * 2) + 2):
            r = fw * (1 - s) ** .7 * (1 + .25 * np.sin(s * 14 + p)) + .25
            dot(fx + np.sin(s * 5 + p) * w * .12, y + s * L, r)
        yy = y + L
        for _ in range(rng.integers(2, 6)):         # droplets
            yy += rng.uniform(3, 14)
            r = fw * rng.uniform(.25, .75) + .3
            dot(fx + rng.normal(0, .8), yy, r, r * rng.uniform(1.5, 4))
    for _ in range(14):                             # mist
        r = rng.exponential(.55) + .25
        dot(x + rng.normal(0, w * 2.4), y + rng.normal(0, w * 2) + rng.exponential(length * .3), r, r * rng.uniform(1, 3))

def field(x0, x1, y0, y1, count, wmax, fade=.55):
    for i in range(count):
        x = x0 + (x1 - x0) * (i + rng.uniform(.1, .9)) / count
        f = rng.beta(1, 1.5)
        k = 1 - fade * f
        streak(x, y0 + (y1 - y0) * f, rng.uniform(45, 130) * k, rng.uniform(.35, 1) * wmax * k)

# y runs nose -> tail, so every streak is horizontal on the car's sides.
field(290, 735, 45, 125, 20, 7)      # front bumper: heaviest
field(392, 632, 185, 330, 20, 6.5, .35)   # hood
for side in (0, 1):
    m = (lambda x: 1024 - x) if side else (lambda x: x)
    field(*sorted((m(90), m(262))), 135, 330, 11, 6)    # fender
    for y0, y1, c in ((345, 480, 9), (480, 640, 8), (640, 790, 7)):
        field(*sorted((m(82), m(208))), y0, y1, c, 5.5, .4)
    field(*sorted((m(20), m(62))), 390, 720, 6, 3, .3)  # rocker
    field(*sorted((m(105), m(230))), 800, 930, 7, 4.5)  # rear quarter
field(375, 650, 690, 850, 10, 4.5)   # trunk
field(290, 735, 890, 970, 11, 4)     # rear bumper

soft = cv2.GaussianBlur(ink, (0, 0), 3.2)            # merge neighbouring drops like wet paint
ink = np.maximum(np.where(soft > 118, 255, 0), 0).astype(np.uint8)

cover = np.zeros((N, N))
paint = cv2.resize(ink, (N, N), interpolation=cv2.INTER_AREA) / 255.
for p in panels:
    big = cv2.resize(p.astype(np.float32), None, fx=K, fy=K, interpolation=cv2.INTER_CUBIC)
    d = cv2.distanceTransform((cv2.GaussianBlur(big, (0, 0), 9) > .5).astype(np.uint8), cv2.DIST_L2, 5) / K
    narrow = d.max() < 14
    a, b = (2.0, 4.2) if narrow else (3.5, 7.0)      # pinstripe inset from the panel edge
    stripe = ((d > a) & (d < b)).astype(np.float32)
    gap = (d > 0) & (d < b + (1 if narrow else 2.5)) # black keyline keeps the stripe crisp
    dn = lambda im: cv2.resize(im.astype(np.float32), (N, N), interpolation=cv2.INTER_AREA)
    paint = np.maximum(paint * (1 - dn(gap)), dn(stripe))
    cover = np.maximum(cover, cv2.dilate(p.astype(np.uint8), np.ones((5, 5))))  # bleed past the seam

black, white = np.array([12, 11, 11.]), np.array([245, 246, 246.])
rgb = black + paint[..., None] * (white - black)
cv2.imwrite(sys.argv[2], np.dstack([rgb, cover * 255]).round().astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 9])
