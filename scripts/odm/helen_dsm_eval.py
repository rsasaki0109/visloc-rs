"""Helenenschacht: DSM and DTM heights at the five surveyed points.

usage: helen_dsm_eval.py PREP_DIR colmap OUT_DIR MODEL_DIR
       helen_dsm_eval.py PREP_DIR odm ODM_PROJECT_DIR

- colmap: a `run_survey.sh` output directory (OUT_DIR/ortho/dsm.tif and
  OUT_DIR/ground/dtm.tif) in the local ENU frame of MODEL_DIR's
  `enu_origin.txt` (no --epsg, no offset). The surveyed points are moved
  into that frame.
- odm: ODM_PROJECT_DIR/odm_dem/dsm.tif and dtm.tif, in UTM 33N.

Each raster is sampled at the surveyed E, N (bilinear between cell
centres, and the nearest cell) and compared with the surveyed height. As
in helen_eval.py, the EXIF altitudes and the survey may not share a height
datum, so the mean (datum bias) and the standard deviation are given too.
No point is used as control. Needs numpy, Pillow and pyproj.
"""
import math
import sys

import numpy as np
import pyproj
from PIL import Image

prep, kind, path = sys.argv[1:4]
utm_to_geod = pyproj.Transformer.from_crs("EPSG:32633", "EPSG:4326", always_xy=True)
geod_to_ecef = pyproj.Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)


def load(file):
    img = Image.open(file)
    a = np.array(img, dtype=np.float64)
    nodata = img.tag_v2.get(42113)
    if nodata is not None:
        a[a == float(nodata)] = np.nan
    a[a < -1e4] = np.nan
    return a, img.tag_v2[33922][3], img.tag_v2[33922][4], img.tag_v2[33550][0]


def sample(r, x, y):
    """(bilinear between cell centres, nearest cell); NaN outside or no data."""
    a, x0, y1, res = r
    H, W = a.shape
    c, rr = int((x - x0) // res), int((y1 - y) // res)
    nearest = a[rr, c] if 0 <= c < W and 0 <= rr < H else float("nan")
    fx, fy = (x - x0) / res - 0.5, (y1 - y) / res - 0.5
    c0, r0 = int(math.floor(fx)), int(math.floor(fy))
    if c0 < 0 or r0 < 0 or c0 + 1 >= W or r0 + 1 >= H:
        return float("nan"), nearest
    tx, ty = fx - c0, fy - r0
    q = a[r0:r0 + 2, c0:c0 + 2]
    bil = (q[0, 0] * (1 - tx) * (1 - ty) + q[0, 1] * tx * (1 - ty)
           + q[1, 0] * (1 - tx) * ty + q[1, 1] * tx * ty)
    return bil, nearest


survey = {}
for line in open(f"{prep}/gcps.txt"):
    t = line.split()
    if line.startswith("#") or not t:
        continue
    survey[t[0]] = np.array(list(map(float, t[1:4])))

if kind == "colmap":
    model = sys.argv[4]
    lat0, lon0, alt0 = map(float, [l for l in open(f"{model}/enu_origin.txt")
                                   if not l.startswith("#")][0].split())
    la, lo = math.radians(lat0), math.radians(lon0)
    R = np.array([[-math.sin(lo), math.cos(lo), 0],
                  [-math.sin(la) * math.cos(lo), -math.sin(la) * math.sin(lo), math.cos(la)],
                  [math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)]])
    o = np.array(geod_to_ecef.transform(lon0, lat0, alt0))

    def frame(p):
        lon, lat = utm_to_geod.transform(p[0], p[1])
        return R @ (np.array(geod_to_ecef.transform(lon, lat, p[2])) - o)

    rasters = {"DSM": f"{path}/ortho/dsm.tif", "DTM": f"{path}/ground/dtm.tif"}
elif kind == "odm":
    frame = lambda p: p
    rasters = {"DSM": f"{path}/odm_dem/dsm.tif", "DTM": f"{path}/odm_dem/dtm.tif"}
else:
    sys.exit("kind: colmap or odm")

for name, file in rasters.items():
    r = load(file)
    rows = []
    for gid, xyz in sorted(survey.items()):
        p = frame(xyz)
        bil, near = sample(r, p[0], p[1])
        rows.append((gid, bil - p[2], near - p[2]))
        print(f"{name} {gid}: bilinear {bil - p[2]:+.4f}  nearest {near - p[2]:+.4f} m")
    for k, label in ((1, "bilinear"), (2, "nearest")):
        e = np.array([row[k] for row in rows])
        e = e[np.isfinite(e)]
        print(f"{name} - survey, {label}: n {len(e)}  RMSE {np.sqrt((e ** 2).mean()):.4f}  "
              f"mean {e.mean():+.4f}  std {e.std():.4f} m")
