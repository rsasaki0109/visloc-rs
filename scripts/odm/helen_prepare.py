"""Helenenschacht (OpenDroneMap odm_data): inputs for visloc-rs and ODM.

usage: helen_prepare.py REPO_DIR OUT_DIR [SCALE]

REPO_DIR is a checkout of OpenDroneMap/odm_data_helenenschacht (176
Autel Evo II Pro RTK images, five GNSS-surveyed points with seven marks
each). OUT_DIR receives:

- images/: the images downsampled by SCALE (default 4: 1368 x 912), JPEG
  quality 95 with their EXIF (so ODM reads the same RTK positions);
- gps_priors.txt: `NAME LAT LON ALT` from the EXIF, for
  `unordered_sfm_demo --gps-priors-format wgs84`;
- gcps.txt: the five points in WGS 84 / UTM 33N (EPSG:32633) with their
  surveyed elevation, all `check` (RTK-only georeferencing: none is used
  as control);
- gcp_marks.txt: `IMAGE GCP U V` in COLMAP pixel convention at the
  downsampled size. ODM's `gcp_list.txt` puts the upper-left pixel's
  centre at (0, 0), COLMAP at (0.5, 0.5).

Needs Pillow and pyproj.
"""
import os
import sys

import pyproj
from PIL import Image

repo, out = sys.argv[1], sys.argv[2]
scale = int(sys.argv[3]) if len(sys.argv) > 3 else 4
os.makedirs(f"{out}/images", exist_ok=True)


def dms(v, ref):
    d = float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
    return -d if ref in ("S", "W") else d


priors = []
names = sorted(n for n in os.listdir(f"{repo}/images") if n.lower().endswith(".jpg"))
for name in names:
    im = Image.open(f"{repo}/images/{name}")
    exif = im.getexif()
    gps = exif.get_ifd(0x8825)
    lat = dms(gps[2], gps[1])
    lon = dms(gps[4], gps[3])
    alt = float(gps[6]) * (-1 if gps.get(5, b"\x00") in (b"\x01", 1) else 1)
    priors.append(f"{name} {lat:.9f} {lon:.9f} {alt:.4f}")
    dst = f"{out}/images/{name}"
    if not os.path.exists(dst):
        small = im.resize((im.width // scale, im.height // scale), Image.LANCZOS)
        small.save(dst, quality=95, exif=im.info.get("exif", b""))
with open(f"{out}/gps_priors.txt", "w") as f:
    f.write("# NAME LAT LON ALT (EXIF, WGS 84)\n" + "\n".join(priors) + "\n")

to_utm = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:32633", always_xy=True)
lines = open(f"{repo}/GCP/gcp_list.txt").read().splitlines()
assert lines[0].strip() == "EPSG:4326", lines[0]
points, marks = {}, []
for line in lines[1:]:
    t = line.split()
    if len(t) < 7:
        continue
    lon, lat, z, u, v, img, gid = float(t[0]), float(t[1]), float(t[2]), float(t[3]), float(t[4]), t[5], t[6]
    e, n = to_utm.transform(lon, lat)
    points[gid] = (e, n, z)
    marks.append(f"{img} gcp{gid} {(u + 0.5) / scale:.3f} {(v + 0.5) / scale:.3f}")
with open(f"{out}/gcps.txt", "w") as f:
    f.write("# ID E N Z (EPSG:32633, surveyed elevation) kind\n")
    for gid, (e, n, z) in sorted(points.items()):
        f.write(f"gcp{gid} {e:.3f} {n:.3f} {z:.3f} check\n")
with open(f"{out}/gcp_marks.txt", "w") as f:
    f.write("# IMAGE GCP U V (COLMAP pixels)\n" + "\n".join(marks) + "\n")
print(f"{len(names)} images, {len(points)} points, {len(marks)} marks")
