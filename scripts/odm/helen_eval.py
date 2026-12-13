"""Helenenschacht: check-point accuracy of RTK-only georeferenced cameras.

usage: helen_eval.py PREP_DIR colmap MODEL_DIR
       helen_eval.py PREP_DIR odm ODM_PROJECT_DIR

Each surveyed point is triangulated from its marks (PREP_DIR/gcp_marks.txt,
COLMAP pixels at the prepared size) with the model's cameras: the
least-squares intersection of the undistorted rays. It is converted to
WGS 84 / UTM 33N with ellipsoidal height and compared with the survey
(PREP_DIR/gcps.txt). No point is used as control.

- colmap: a COLMAP text model in the local ENU frame that
  `unordered_sfm_demo --gps-priors-format wgs84` writes (`enu_origin.txt`).
  PINHOLE, SIMPLE_RADIAL, RADIAL and OPENCV cameras.
- odm: an ODM project: `opensfm/reconstruction.topocentric.json` (the
  frame of `opensfm/reference_lla.json`), Brown camera. ODM's images are the
  same prepared images, so the marks apply unchanged.

The EXIF altitudes and the survey's elevations may not share a height
datum, so the vertical error is also given as its mean (datum bias) and
standard deviation.

Needs numpy and pyproj.
"""
import json
import math
import sys

import numpy as np
import pyproj

prep, kind, model = sys.argv[1:4]
geod_to_utm = pyproj.Transformer.from_crs("EPSG:4979", "EPSG:32633", always_xy=True)
ecef_to_geod = pyproj.Transformer.from_crs("EPSG:4978", "EPSG:4979", always_xy=True)
geod_to_ecef = pyproj.Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)


def enu_to_utm(p, lat0, lon0, alt0):
    """Local ENU (origin lat0, lon0, alt0) to UTM 33N E, N and ellipsoidal h."""
    la, lo = math.radians(lat0), math.radians(lon0)
    R = np.array([[-math.sin(lo), math.cos(lo), 0],
                  [-math.sin(la) * math.cos(lo), -math.sin(la) * math.sin(lo), math.cos(la)],
                  [math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)]])
    o = np.array(geod_to_ecef.transform(lon0, lat0, alt0))
    x, y, z = o + R.T @ p
    lon, lat, h = ecef_to_geod.transform(x, y, z)
    e, n, _ = geod_to_utm.transform(lon, lat, h)
    return np.array([e, n, h])


def qrot(qw, qx, qy, qz):
    return np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                     [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                     [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])


def rotvec(v):
    v = np.asarray(v, dtype=float)
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def undistort(xd, yd, k1, k2, k3, p1, p2):
    x, y = xd, yd
    for _ in range(30):
        r2 = x * x + y * y
        rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
        dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        x, y = (xd - dx) / rad, (yd - dy) / rad
    return x, y


shots = {}  # image -> (R world-to-camera, centre, pixel -> normalized ray function)
if kind == "colmap":
    lat0, lon0, alt0 = map(float, [l for l in open(f"{model}/enu_origin.txt") if not l.startswith("#")][0].split())
    cams = {}
    for line in open(f"{model}/cameras.txt"):
        t = line.split()
        if line.startswith("#") or not t:
            continue
        m, p = t[1], list(map(float, t[4:]))
        if m == "PINHOLE":
            fx, fy, cx, cy, d = p[0], p[1], p[2], p[3], (0, 0, 0, 0, 0)
        elif m == "SIMPLE_RADIAL":
            fx = fy = p[0]; cx, cy = p[1], p[2]; d = (p[3], 0, 0, 0, 0)
        elif m == "RADIAL":
            fx = fy = p[0]; cx, cy = p[1], p[2]; d = (p[3], p[4], 0, 0, 0)
        elif m == "OPENCV":
            fx, fy, cx, cy = p[:4]; d = (p[4], p[5], 0, p[6], p[7])
        else:
            sys.exit(f"camera model {m} not handled")
        cams[t[0]] = (fx, fy, cx, cy, d)
    lines = [l for l in open(f"{model}/images.txt") if not l.startswith("#")]
    for header in lines[0::2]:
        t = header.split()
        if len(t) < 10:
            continue
        R = qrot(*map(float, t[1:5]))
        tv = np.array(list(map(float, t[5:8])))
        fx, fy, cx, cy, d = cams[t[8]]
        ray = (lambda u, v, fx=fx, fy=fy, cx=cx, cy=cy, d=d:
               undistort((u - cx) / fx, (v - cy) / fy, *d))
        shots[" ".join(t[9:])] = (R, -R.T @ tv, ray)
    to_utm = lambda p: enu_to_utm(p, lat0, lon0, alt0)
elif kind == "odm":
    # reconstruction.json is in UTM minus an offset after ODM's georeferencing;
    # the topocentric copy is in the frame of reference_lla.json.
    recon = json.load(open(f"{model}/opensfm/reconstruction.topocentric.json"))[0]
    ref = json.load(open(f"{model}/opensfm/reference_lla.json"))
    cam = next(iter(recon["cameras"].values()))
    w, h = cam["width"], cam["height"]
    size = max(w, h)
    d = (cam.get("k1", 0), cam.get("k2", 0), cam.get("k3", 0), cam.get("p1", 0), cam.get("p2", 0))
    # OpenSfM normalizes by the larger side around the image centre, with
    # pixel centres at integer + 0.5 in COLMAP's convention.
    ray = (lambda u, v: undistort(((u - w / 2) / size - cam.get("c_x", 0)) / cam["focal_x"],
                                  ((v - h / 2) / size - cam.get("c_y", 0)) / cam.get("focal_y", cam["focal_x"]),
                                  *d))
    for name, s in recon["shots"].items():
        R = rotvec(s["rotation"])
        shots[name] = (R, -R.T @ np.array(s["translation"]), ray)
    to_utm = lambda p: enu_to_utm(p, ref["latitude"], ref["longitude"], ref["altitude"])
else:
    sys.exit("kind: colmap or odm")

survey = {}
for line in open(f"{prep}/gcps.txt"):
    t = line.split()
    if line.startswith("#") or not t:
        continue
    survey[t[0]] = np.array(list(map(float, t[1:4])))
marks = {}
for line in open(f"{prep}/gcp_marks.txt"):
    t = line.split()
    if line.startswith("#") or len(t) < 4:
        continue
    marks.setdefault(t[1], []).append((t[0], float(t[2]), float(t[3])))

errs = []
print(f"{len(shots)} cameras")
for gid, xyz in sorted(survey.items()):
    A, b, used = [], [], 0
    for img, u, v in marks.get(gid, []):
        if img not in shots:
            continue
        R, C, ray = shots[img]
        x, y = ray(u, v)
        dvec = R.T @ np.array([x, y, 1.0])
        dvec /= np.linalg.norm(dvec)
        P = np.eye(3) - np.outer(dvec, dvec)
        A.append(P)
        b.append(P @ C)
        used += 1
    if used < 2:
        print(f"{gid}: {used} marked image(s) in the model, skipped")
        continue
    p = to_utm(np.linalg.solve(sum(A), sum(b)))
    e = p - xyz
    errs.append(e)
    print(f"{gid}: {used} marks  dE {e[0]:+.4f}  dN {e[1]:+.4f}  dZ {e[2]:+.4f} m")
errs = np.array(errs)
xy = np.sqrt((errs[:, :2] ** 2).sum(1).mean())
z = np.sqrt((errs[:, 2] ** 2).mean())
print(f"check points: n {len(errs)}  RMSE XY {xy:.4f}  Z {z:.4f}  3D {math.hypot(xy, z):.4f} m")
print(f"  mean dE {errs[:, 0].mean():+.4f}  dN {errs[:, 1].mean():+.4f}  dZ {errs[:, 2].mean():+.4f}; "
      f"std dZ {errs[:, 2].std():.4f}; XY RMSE about the mean "
      f"{np.sqrt(((errs[:, :2] - errs[:, :2].mean(0)) ** 2).sum(1).mean()):.4f} m")
