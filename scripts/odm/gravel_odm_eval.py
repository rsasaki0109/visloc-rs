#!/usr/bin/env python3
"""Gravel-mine block: score an OpenDroneMap run like the visloc-rs outputs.

usage: gravel_odm_eval.py ODM_PROJECT PREP_DIR LASER_XYZ

ODM_PROJECT is a finished ODM project prepared by gravel_odm_prepare.py and
run with --dsm --dtm. ODM converts the EPSG:32187 GCPs to WGS 84 / UTM
zone 19N. pyproj's EPSG:32187 -> UTM 19N transform (NAD83 -> WGS 84 as the
null transform) reproduces ODM's gcp_list_utm.txt exactly, so the
reference data (laser scan, check points) is moved into ODM's frame with
it. Heights stay ellipsoidal on both sides.

- DSM and DTM vs the terrestrial laser scan: the scan is gridded on each
  raster's grid (median per cell, >= 3 points) and compared where both have
  data, as in gps_prior/gravel_dsm_eval.py and ground/gravel_ground_eval.py.
- Check points (the 101 non-control points of gcps_c8.txt):
  - triangulated from their marks with ODM's cameras (OpenSfM's
    reconstruction.json: ODM keeps it in UTM minus the offset of
    odm_georeferencing/coords.txt, whatever reference_lla says; Brown lens
    model, normalised coordinates (u - w/2) / max(w, h) for COLMAP pixel u),
    as visloc-rs's `georeference` scores its check points;
  - the DSM's height at each check point minus the surveyed Z.
Needs numpy, Pillow and pyproj.
"""
import json
import math
import sys

import numpy as np
import pyproj
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
project, prep, laser_path = sys.argv[1:4]
OFFSET = np.array([193000.0, 5025000.0, 0.0])
UTM = "+proj=utm +zone=19 +datum=WGS84 +units=m +no_defs +type=crs"
to_utm = pyproj.Transformer.from_crs("EPSG:32187", UTM, always_xy=True)
to_geod = pyproj.Transformer.from_crs("EPSG:32187", "EPSG:4326", always_xy=True)


def stats(e):
    e = np.asarray(e)
    med = np.median(e)
    return (f"n {len(e)}  mean {e.mean():+.4f}  median {med:+.4f}  "
            f"NMAD {1.4826 * np.median(np.abs(e - med)):.4f}  RMSE {np.sqrt((e ** 2).mean()):.4f}")


def load(path):
    img = Image.open(path)
    a = np.array(img, dtype=np.float64)
    nodata = img.tag_v2.get(42113)
    if nodata is not None:
        a[a == float(nodata)] = np.nan
    a[a < -1e4] = np.nan
    return a, img.tag_v2[33922][3], img.tag_v2[33922][4], img.tag_v2[33550][0]


def sample(r, x, y):
    a, x0, y1, res = r
    c, rr = int((x - x0) / res), int((y1 - y) / res)
    if 0 <= c < a.shape[1] and 0 <= rr < a.shape[0]:
        return a[rr, c]
    return float("nan")


# --- rasters vs laser scan ---------------------------------------------------
pts = np.loadtxt(laser_path, usecols=(0, 1, 2))
ux, uy = to_utm.transform(pts[:, 0], pts[:, 1])
for name in ("dsm", "dtm"):
    a, x0, y1, res = load(f"{project}/odm_dem/{name}.tif")
    H, W = a.shape
    col = np.floor((ux - x0) / res).astype(np.int64)
    row = np.floor((y1 - uy) / res).astype(np.int64)
    inside = (col >= 0) & (row >= 0) & (col < W) & (row < H)
    cell = row[inside] * W + col[inside]
    z = pts[inside, 2]
    order = np.lexsort((z, cell))
    cell, z = cell[order], z[order]
    starts = np.flatnonzero(np.r_[True, cell[1:] != cell[:-1]])
    counts = np.diff(np.r_[starts, len(cell)])
    med = z[starts + counts // 2]
    keep = counts >= 3
    cells, med = cell[starts][keep], med[keep]
    d = a.ravel()[cells]
    has = np.isfinite(d)
    print(f"{name.upper()} ({res:.3f} m) vs laser scan: {len(cells)} cells, data in {has.mean() * 100:.1f}%")
    print(f"  {name.upper()} - scan [m]: {stats(d[has] - med[has])}")
    if name == "dtm":
        print(f"  DTM more than 0.5 m below the scan: {((d[has] - med[has]) < -0.5).mean() * 100:.2f}% of cells")

# --- check points ------------------------------------------------------------
recon = json.load(open(f"{project}/opensfm/reconstruction.json"))[0]
cam = next(iter(recon["cameras"].values()))
w, h = cam["width"], cam["height"]
size = max(w, h)
coords = open(f"{project}/odm_georeferencing/coords.txt").read().split("\n")[1].split()
utm_offset = np.array([float(coords[0]), float(coords[1]), 0.0])


def to_model(x, y, z):
    X, Y = to_utm.transform(x, y)
    return np.array([X, Y, z]) - utm_offset


def rotvec(v):
    v = np.asarray(v, dtype=float)
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def undistort(xd, yd):
    k1, k2, k3, p1, p2 = cam["k1"], cam["k2"], cam["k3"], cam["p1"], cam["p2"]
    x, y = xd, yd
    for _ in range(20):
        r2 = x * x + y * y
        rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
        dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        x, y = (xd - dx) / rad, (yd - dy) / rad
    return x, y


shots = {}
for name, s in recon["shots"].items():
    R = rotvec(s["rotation"])
    t = np.array(s["translation"])
    shots[name] = (R, -R.T @ t)

survey = {}
for line in open(f"{prep}/gcps_c8.txt"):
    t = line.split()
    if line.startswith("#") or not t:
        continue
    survey[t[0]] = (np.array(list(map(float, t[1:4]))) + OFFSET, t[4] if len(t) > 4 else "control")
marks = {}
for line in open(f"{prep}/gcp_marks.txt"):
    t = line.split()
    if line.startswith("#") or len(t) < 4:
        continue
    marks.setdefault(t[1], []).append((t[0], float(t[2]), float(t[3])))

dsm = load(f"{project}/odm_dem/dsm.tif")
errs, dsm_errs = [], []
for gid, (xyz, kind) in survey.items():
    if kind == "control":
        continue
    X, Y = to_utm.transform(xyz[0], xyz[1])
    dz = sample(dsm, X, Y) - xyz[2]
    if np.isfinite(dz):
        dsm_errs.append(dz)
    A, b = [], []
    for img, u, v in marks.get(gid, []):
        if img not in shots:
            continue
        R, C = shots[img]
        x, y = undistort(((u - w / 2) / size - cam["c_x"]) / cam["focal_x"],
                         ((v - h / 2) / size - cam["c_y"]) / cam["focal_y"])
        d = R.T @ np.array([x, y, 1.0])
        d /= np.linalg.norm(d)
        P = np.eye(3) - np.outer(d, d)
        A.append(P)
        b.append(P @ C)
    if len(A) < 2:
        continue
    p = np.linalg.solve(sum(A), sum(b))
    errs.append(p - to_model(*xyz))
errs = np.array(errs)
print(f"check points triangulated with ODM's cameras: {len(errs)}")
print(f"  RMSE XY {np.sqrt((errs[:, :2] ** 2).sum(1).mean()):.4f}  Z {np.sqrt((errs[:, 2] ** 2).mean()):.4f}  "
      f"3D {np.sqrt((errs ** 2).sum(1).mean()):.4f}  mean ({errs[:, 0].mean():+.4f}, {errs[:, 1].mean():+.4f}, {errs[:, 2].mean():+.4f})")
print(f"check points, DSM - surveyed Z [m]: {stats(dsm_errs)}")
