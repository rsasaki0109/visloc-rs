"""Gravel-mine UAV set: ground control points and their image marks.

usage: gravel_gcp_prepare.py SUPP_DIR OUT_DIR [SCALE] [NUM_CONTROL ...]

Writes, next to the images of gravel_prepare.py (same SCALE, same OFFSET):

- gcp_marks.txt: `IMAGE GCP_ID U V`, one line per image observation of a
  GCP. The dataset's marks (negative point ids in TiePoints.txt) are raw,
  distorted full-resolution pixels; they are mapped through the dataset's
  Brown model into the undistorted 1/SCALE pinhole images, in COLMAP's pixel
  convention (the image's top-left corner is (0, 0)).
- gcps.txt: `GCP_ID X Y Z` for all 109 surveyed points (NAD83 / MTM zone 7,
  ellipsoidal heights, minus OFFSET).
- gcps_c<N>.txt for each NUM_CONTROL: the same points with a kind column,
  N of them `control` and the rest `check`. The control points are the
  points seen in at least 3 images, chosen by farthest-point sampling in
  plan (starting from the point farthest from the centroid), so they
  spread over the block the way a survey crew places them.
"""
import os
import sys

import numpy as np

supp, out = sys.argv[1:3]
scale = int(sys.argv[3]) if len(sys.argv) > 3 else 4
num_controls = [int(a) for a in sys.argv[4:]] or [3, 5, 8, 12]
OFFSET = np.array([193000.0, 5025000.0, 0.0])

iop = {}
for line in open(f"{supp}/RefinedIOPs.txt"):
    k, v = line.strip().split("=")
    for kk, vv in zip(k.split(","), v.split(",")):
        iop[kk] = float(vv)
s, w, h = iop["s"], int(iop["w"]), int(iop["h"])
W, H = w // scale, h // scale


def alpha(xb, yb):
    r2 = xb * xb + yb * yb
    rad = iop["k1"] * r2 + iop["k2"] * r2**2 + iop["k3"] * r2**3
    ax = xb * rad + iop["p1"] * (r2 + 2 * xb * xb) + 2 * iop["p2"] * xb * yb + iop["b1"] * xb + iop["b2"] * yb
    ay = yb * rad + iop["p2"] * (r2 + 2 * yb * yb) + 2 * iop["p1"] * xb * yb
    return ax, ay


def to_undistorted(u, v):
    """Raw pixel (dataset convention, gravel_model_check.py) -> output pixel."""
    xb = s * (u + 0.5) - s * w / 2 - iop["xp"]
    yb = -s * (v + 0.5) + s * h / 2 - iop["yp"]
    ax, ay = alpha(xb, yb)
    xi, yi = xb + ax, yb + ay
    # gravel_prepare.py samples output coordinate U at xi = (U - W/2) s scale.
    return xi / (s * scale) + W / 2, -yi / (s * scale) + H / 2


gcps = {}
for line in open(f"{supp}/GCPs.txt"):
    t = line.split()
    if t:
        gcps[int(t[0])] = np.array(list(map(float, t[1:4]))) - OFFSET

marks = []
for line in open(f"{supp}/TiePoints.txt"):
    t = line.split()
    if not t or int(t[1]) >= 0:
        continue
    image, point, u, v = int(t[0]), int(t[1]), float(t[2]), float(t[3])
    if point not in gcps:
        continue
    U, V = to_undistorted(u, v)
    if 0 <= U < W and 0 <= V < H:
        marks.append((f"img_{image:03d}.jpg", point, U, V))

os.makedirs(out, exist_ok=True)
with open(f"{out}/gcp_marks.txt", "w") as f:
    f.write("# IMAGE GCP_ID U V (undistorted 1/%d pinhole images, COLMAP pixel convention)\n" % scale)
    for name, point, U, V in marks:
        f.write(f"{name} gcp{-point} {U:.3f} {V:.3f}\n")


def write_gcps(path, kinds=None):
    with open(path, "w") as f:
        f.write("# GCP_ID X Y Z [KIND] (NAD83/MTM7 ellipsoidal, minus (193000, 5025000, 0))\n")
        for point in sorted(gcps, reverse=True):
            c = gcps[point]
            kind = f" {kinds[point]}" if kinds else ""
            f.write(f"gcp{-point} {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}{kind}\n")


write_gcps(f"{out}/gcps.txt")
seen = {}
for _, point, _, _ in marks:
    seen[point] = seen.get(point, 0) + 1
eligible = sorted(p for p, n in seen.items() if n >= 3)
xy = np.array([gcps[p][:2] for p in eligible])
for n in num_controls:
    first = int(np.argmax(np.linalg.norm(xy - xy.mean(0), axis=1)))
    chosen = [first]
    dist = np.linalg.norm(xy - xy[first], axis=1)
    while len(chosen) < n:
        nxt = int(np.argmax(dist))
        chosen.append(nxt)
        dist = np.minimum(dist, np.linalg.norm(xy - xy[nxt], axis=1))
    control = {eligible[i] for i in chosen}
    write_gcps(f"{out}/gcps_c{n}.txt", {p: ("control" if p in control else "check") for p in gcps})
    print(f"gcps_c{n}.txt: control " + " ".join(f"gcp{-p}" for p in sorted(control, reverse=True)))
print(f"{len(gcps)} GCPs, {len(marks)} marks in {len(seen)} points ({len(eligible)} seen in >= 3 images)")
