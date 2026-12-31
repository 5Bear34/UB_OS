"""Invert a black-on-white wrap to white-on-black, keeping the line work exactly in place.
usage: invert_wrap.py WRAP.png TEMPLATE.png OUT.png
"""
import sys
import cv2
import numpy as np
from scipy import ndimage as ndi

src = cv2.imread(sys.argv[1], cv2.IMREAD_UNCHANGED).astype(float)
t = cv2.imread(sys.argv[2], cv2.IMREAD_UNCHANGED).astype(float)
lab, n = ndi.label(t[..., :3].mean(-1) * t[..., 3] / 255 + 255 - t[..., 3] > 128)
cover = np.zeros(lab.shape, np.uint8)
rails = np.zeros(lab.shape, bool)                       # the two frames above the side windows
for i in range(1, n + 1):
    if 150 < (lab == i).sum() < 200000:
        p = cv2.dilate((lab == i).astype(np.uint8), np.ones((5, 5)))
        cover |= p
        h, w = np.ptp(np.nonzero(p), axis=1)
        if h > 450 and p.sum() < 12000:                 # long and thin
            rails |= p > 0

light = src[..., :3].mean(-1) * src[..., 3] / 255
light /= np.median(light[cover > 0])                    # 1 = body colour, 0 = ink
ink = np.clip((.85 - light) / .35, 0, 1)                # crisp lines, no smudges on the body
body, n = ndi.label((ink < .95) & (cover > 0))          # drop light flecks stranded inside solid ink
area = ndi.sum_labels(np.ones_like(ink), body, np.arange(n + 1))
ink[(body > 0) & (area[body] < 260)] = 1
# rails: black with a thin white edge
depth = cv2.distanceTransform(rails.astype(np.uint8), cv2.DIST_L2, 5)
ink[rails] = np.clip(5.2 - depth, 0, 1)[rails]          # 2 px bleed + about 2.5 px visible
# front bumper: turn the solid mouth and fog light patches black, keep the line work
marks, n = ndi.label(ink > .05)
thick = ndi.distance_transform_edt(ink > .5)
for i, sl in enumerate(ndi.find_objects(marks), 1):
    m = marks[sl] == i
    y, x = sl
    if y.start > 45 and y.stop < 125 and x.start > 320 and x.stop < 705 and thick[sl][m].max() > 5:
        print("blackened patch: x", x.start, x.stop, "y", y.start, y.stop)
        ink[sl][m] = 0
out = 11 + ink * 238
cv2.imwrite(sys.argv[3], np.dstack([out, out, out, cover * 255.]).round().astype(np.uint8),
            [cv2.IMWRITE_PNG_COMPRESSION, 9])
