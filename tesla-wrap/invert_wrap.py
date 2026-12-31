"""White-on-black version of a black-on-white wrap, with smooth, even panel edge lines.
usage: invert_wrap.py WRAP.png TEMPLATE.png OUT.png
"""
import sys
import cv2
import numpy as np
from scipy import ndimage as ndi

K, N = 4, 1024
EDGE, RAIL_EDGE = 6.0, 2.8                              # white line widths in px
src = cv2.imread(sys.argv[1], cv2.IMREAD_UNCHANGED).astype(float)
t = cv2.imread(sys.argv[2], cv2.IMREAD_UNCHANGED).astype(float)

light = src[..., :3].mean(-1) * src[..., 3] / 255
lab, n = ndi.label(t[..., :3].mean(-1) * t[..., 3] / 255 + 255 - t[..., 3] > 128)
panels = [lab == i for i in range(1, n + 1) if 150 < (lab == i).sum() < 200000]
light /= np.median(light[np.any(panels, axis=0)])       # 1 = body colour, 0 = ink
art = np.clip((.85 - light) / .35, 0, 1)

def smooth_mask(p):
    """Panel shape at K x size with its outline smoothed; real corners are kept."""
    big = cv2.resize(p.astype(np.float32), None, fx=K, fy=K, interpolation=cv2.INTER_LINEAR)
    c = max(cv2.findContours((big > .5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
    c = c[:, 0].astype(float)
    f = lambda s: ndi.gaussian_filter1d(c, s * K, axis=0, mode="wrap")
    fine, broad = f(1.5), f(12)
    corner = np.clip((np.hypot(*(broad - fine).T) / K - .8) / .8, 0, 1)
    corner = ndi.gaussian_filter1d(ndi.maximum_filter1d(corner, 8 * K, mode="wrap"), 4 * K, mode="wrap")[:, None]
    m = np.zeros((N * K, N * K), np.uint8)
    cv2.fillPoly(m, [np.round((broad * (1 - corner) + fine * corner) * 16).astype(np.int32)], 1, shift=4)
    return m

ink, cover = np.zeros((N, N)), np.zeros((N, N), np.uint8)
down = lambda im: cv2.resize(im.astype(np.float32), (N, N), interpolation=cv2.INTER_AREA)
for p in panels:
    bleed = cv2.dilate(p.astype(np.uint8), np.ones((5, 5))) > 0
    cover |= bleed
    ys, xs = np.nonzero(p)
    rail = np.ptp(ys) > 450 and p.sum() < 12000         # long thin frames over the side windows
    d = cv2.distanceTransform(smooth_mask(p), cv2.DIST_L2, 5) / K
    line = down(d < (RAIL_EDGE if rail else EDGE))
    if rail:
        ink[bleed] = line[bleed]
        continue
    depth = down(d)
    # accent strokes: artwork well inside the panel, plus the part joining it to the edge line
    deep = art * (depth > 10)
    joined = cv2.dilate((deep > .4).astype(np.uint8) * ((depth < 13).astype(np.uint8)), np.ones((11, 1), np.uint8)) > 0
    inner = np.where((depth > 10) | joined, art, 0)
    if ys.max() < 170:                                  # front bumper: black out mouth + fog patches
        marks, k = ndi.label(inner > .05)
        thick = ndi.distance_transform_edt(inner > .5)
        for i, sl in enumerate(ndi.find_objects(marks), 1):
            m = marks[sl] == i
            if thick[sl][m].max() > 5 and sl[0].stop < 125:
                inner[sl][m] = 0
    body, k = ndi.label((inner < .95) & p)              # fill stray flecks inside solid strokes
    area = ndi.sum_labels(np.ones_like(ink), body, np.arange(k + 1))
    inner[(body > 0) & (area[body] < 60)] = 1
    ink[bleed] = np.maximum(line, inner)[bleed]

ink[cover == 0] = 1
out = 11 + ink * 238
cv2.imwrite(sys.argv[3], np.dstack([out, out, out, cover * 255.]).round().astype(np.uint8),
            [cv2.IMWRITE_PNG_COMPRESSION, 9])
