"""Gravel-mine set: accuracy of a DSM / orthomosaic from the `ortho` example.

usage: gravel_dsm_eval.py ORTHO_DIR MODEL_DIR GCPS MARKS LASER_XYZ [OFFSET_X OFFSET_Y OFFSET_Z]

- DSM vs the terrestrial laser scan (LaserScan.xyz, the set's dense
  reference over one stockpile): the scan is gridded on the DSM's grid
  (median height per cell) and compared cell by cell where both have data.
- DSM at the check points: its height at each check point's surveyed XY
  minus the surveyed Z.
- Orthomosaic planimetry at the check points: each mark of a check point
  is cast as a ray from its camera onto the DSM (what the orthomosaic does
  to that pixel); the mean landing point minus the surveyed XY.

MODEL_DIR is the pinhole model the orthomosaic was made from, GCPS the
`gcps_c<N>.txt` with its control / check column (gravel_gcp_prepare.py).
OFFSET is what `ortho --offset` added (default 193000 5025000 0, the
gravel scripts' offset); the model, GCPs and marks are in the offset frame.
"""
import math
import sys

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
ortho_dir, model_dir, gcps_path, marks_path, laser_path = sys.argv[1:6]
offset = np.array([float(v) for v in sys.argv[6:9]]) if len(sys.argv) > 8 else np.array([193000.0, 5025000.0, 0.0])

dsm_img = Image.open(f"{ortho_dir}/dsm.tif")
dsm = np.array(dsm_img, dtype=np.float64)
scale = dsm_img.tag_v2[33550]
tie = dsm_img.tag_v2[33922]
res = scale[0]
min_x, max_y = tie[3] - offset[0], tie[4] - offset[1]
dsm = dsm - offset[2]
H, W = dsm.shape


def dsm_at(x, y):
    """Bilinear between cell centres (NaN if any neighbour is missing)."""
    fx = (x - min_x) / res - 0.5
    fy = (max_y - y) / res - 0.5
    c0, r0 = int(math.floor(fx)), int(math.floor(fy))
    if c0 < 0 or r0 < 0 or c0 + 1 >= W or r0 + 1 >= H:
        return float("nan")
    tx, ty = fx - c0, fy - r0
    q = dsm[r0:r0 + 2, c0:c0 + 2]
    return (q[0, 0] * (1 - tx) * (1 - ty) + q[0, 1] * tx * (1 - ty)
            + q[1, 0] * (1 - tx) * ty + q[1, 1] * tx * ty)


def stats(e):
    e = np.asarray(e)
    med = np.median(e)
    return (f"n {len(e)}  mean {e.mean():+.4f}  median {med:+.4f}  "
            f"NMAD {1.4826 * np.median(np.abs(e - med)):.4f}  RMSE {np.sqrt((e ** 2).mean()):.4f}  "
            f"|e| p90 {np.percentile(np.abs(e), 90):.4f}")


# --- DSM vs laser scan -------------------------------------------------------
pts = np.loadtxt(laser_path, usecols=(0, 1, 2)) - offset
col = np.floor((pts[:, 0] - min_x) / res).astype(np.int64)
row = np.floor((max_y - pts[:, 1]) / res).astype(np.int64)
inside = (col >= 0) & (row >= 0) & (col < W) & (row < H)
cell = row[inside] * W + col[inside]
z = pts[inside, 2]
order = np.lexsort((z, cell))
cell, z = cell[order], z[order]
starts = np.flatnonzero(np.r_[True, cell[1:] != cell[:-1]])
counts = np.diff(np.r_[starts, len(cell)])
med = z[starts + counts // 2]
cells = cell[starts]
keep = counts >= 3
cells, med = cells[keep], med[keep]
d = dsm.ravel()[cells]
has = np.isfinite(d)
print(f"laser scan: {len(pts)} points, {len(cells)} DSM cells with >= 3 scan points; "
      f"DSM has data in {has.mean() * 100:.1f}% of them")
print(f"  DSM - scan [m]: {stats(d[has] - med[has])}")

# --- model, GCPs, marks ------------------------------------------------------
cams = {}
for line in open(f"{model_dir}/cameras.txt"):
    t = line.split()
    if line.startswith("#") or not t:
        continue
    if t[1] != "PINHOLE":
        sys.exit(f"camera {t[0]} is {t[1]}, need PINHOLE")
    cams[t[0]] = list(map(float, t[4:8]))
images = {}
lines = [l for l in open(f"{model_dir}/images.txt") if not l.startswith("#")]
for header in lines[0::2]:
    t = header.split()
    if len(t) < 10:
        continue
    qw, qx, qy, qz = map(float, t[1:5])
    R = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                  [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                  [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])
    tvec = np.array(list(map(float, t[5:8])))
    images[" ".join(t[9:])] = (R, tvec, cams[t[8]])
gcps = {}
for line in open(gcps_path):
    t = line.split()
    if line.startswith("#") or not t:
        continue
    gcps[t[0]] = (np.array(list(map(float, t[1:4]))), t[4] if len(t) > 4 else "control")


def cast(R, tvec, K, u, v):
    """First crossing of the pixel's ray with the DSM surface."""
    fx, fy, cx, cy = K
    C = -R.T @ tvec
    dvec = R.T @ np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
    dvec /= np.linalg.norm(dvec)
    step = res * 0.5
    prev = None
    for k in range(1, 40000):
        p = C + dvec * (k * step)
        h = dsm_at(p[0], p[1])
        if math.isnan(h):
            if prev is not None:
                return None
            continue
        above = p[2] - h
        if prev is not None and prev > 0 >= above:
            # Linear interpolation of the crossing between the last two steps.
            s = (k - 1 + prev / (prev - above)) * step
            return C + dvec * s
        prev = above
    return None


marks = {}
for line in open(marks_path):
    t = line.split()
    if line.startswith("#") or not t:
        continue
    marks.setdefault(t[1], []).append((t[0], float(t[2]), float(t[3])))

dz, dxy, dx, dy = [], [], [], []
for gid, (survey, kind) in gcps.items():
    if kind != "check":
        continue
    h = dsm_at(survey[0], survey[1])
    if not math.isnan(h):
        dz.append(h - survey[2])
    hits = [cast(*images[name], u, v) for name, u, v in marks.get(gid, []) if name in images]
    hits = [p for p in hits if p is not None]
    if hits:
        m = np.mean(hits, axis=0)
        dx.append(m[0] - survey[0])
        dy.append(m[1] - survey[1])
        dxy.append(math.hypot(dx[-1], dy[-1]))
print(f"check points: DSM height - survey [m]: {stats(dz)}")
dx, dy = np.array(dx), np.array(dy)
print(f"check points: orthomosaic position - survey [m]: n {len(dx)}  RMSE X {np.sqrt((dx ** 2).mean()):.4f}  "
      f"Y {np.sqrt((dy ** 2).mean()):.4f}  XY {np.sqrt((dx ** 2 + dy ** 2).mean()):.4f}  "
      f"max {np.max(dxy):.4f}")
