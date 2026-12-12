#!/usr/bin/env python3
"""Prepare an OpenDroneMap project for the gravel-mine block.

usage: gravel_odm_prepare.py PREP_DIR PROJECT_DIR

PREP_DIR is the output of scripts/gps_prior/gravel_gcp_prepare.py (images/
at 1/4 scale, undistorted, gcps_c8.txt, gcp_marks.txt) plus
gps_priors_wgs84_msl.txt (the onboard GNSS as WGS 84 latitude/longitude and
EGM96 altitude, see docs/crs.md). Writes PROJECT_DIR/images/ (the same
JPEGs with EXIF focal length and GPS; the greyscale images are saved as
3-channel JPEGs, quality 95, because OpenMVS 2.2 in ODM crashes on
single-channel images) and
PROJECT_DIR/gcp_list.txt with the 8 control points of gcps_c8.txt in
EPSG:32187 (NAD83 / MTM zone 7, ellipsoidal heights). ODM's image
coordinates are OpenSfM's: pixel centres at integers, i.e. COLMAP's minus
0.5. Needs piexif and Pillow.
"""
import os
import sys
from fractions import Fraction

import piexif
from PIL import Image

prep, project = sys.argv[1:3]
OFFSET = (193000.0, 5025000.0)
FX = 1216.5643  # pixels, at 1218 x 812
os.makedirs(f"{project}/images", exist_ok=True)


def rational(v, den=10000):
    f = Fraction(v).limit_denominator(den)
    return (f.numerator, f.denominator)


def dms(v):
    v = abs(v)
    d = int(v)
    m = int((v - d) * 60)
    s = (v - d - m / 60) * 3600
    return ((d, 1), (m, 1), rational(s, 100000))


fixes = {}
for line in open(f"{prep}/gps_priors_wgs84_msl.txt"):
    t = line.split()
    if line.startswith("#") or len(t) < 4:
        continue
    fixes[t[0]] = tuple(map(float, t[1:4]))

names = sorted(os.listdir(f"{prep}/images"))
for name in names:
    img = Image.open(f"{prep}/images/{name}")
    w, h = img.size
    # A 36 mm-wide full-frame sensor at this width: focal in mm and 35 mm.
    focal_mm = FX / w * 36.0
    lat, lon, alt = fixes[name]
    exif = {
        "0th": {piexif.ImageIFD.Make: b"AlliedVision", piexif.ImageIFD.Model: b"GE4900C-quarter"},
        "Exif": {
            piexif.ExifIFD.FocalLength: rational(focal_mm),
            piexif.ExifIFD.FocalLengthIn35mmFilm: round(focal_mm),
            piexif.ExifIFD.PixelXDimension: w,
            piexif.ExifIFD.PixelYDimension: h,
            piexif.ExifIFD.FocalPlaneXResolution: rational(w / 36.0),
            piexif.ExifIFD.FocalPlaneYResolution: rational(h / 24.0),
            piexif.ExifIFD.FocalPlaneResolutionUnit: 4,  # mm
        },
        "GPS": {
            piexif.GPSIFD.GPSLatitudeRef: b"N" if lat >= 0 else b"S",
            piexif.GPSIFD.GPSLatitude: dms(lat),
            piexif.GPSIFD.GPSLongitudeRef: b"E" if lon >= 0 else b"W",
            piexif.GPSIFD.GPSLongitude: dms(lon),
            piexif.GPSIFD.GPSAltitudeRef: 0 if alt >= 0 else 1,
            piexif.GPSIFD.GPSAltitude: rational(abs(alt), 1000),
        },
    }
    img.convert("RGB").save(f"{project}/images/{name}", quality=95, exif=piexif.dump(exif))

control = {}
for line in open(f"{prep}/gcps_c8.txt"):
    t = line.split()
    if line.startswith("#") or not t:
        continue
    kind = t[4] if len(t) > 4 else "control"
    if kind == "control":
        control[t[0]] = (float(t[1]) + OFFSET[0], float(t[2]) + OFFSET[1], float(t[3]))
rows = ["EPSG:32187"]
for line in open(f"{prep}/gcp_marks.txt"):
    t = line.split()
    if line.startswith("#") or len(t) < 4 or t[1] not in control:
        continue
    x, y, z = control[t[1]]
    u, v = float(t[2]) - 0.5, float(t[3]) - 0.5
    rows.append(f"{x:.4f} {y:.4f} {z:.4f} {u:.3f} {v:.3f} {t[0]} {t[1]}")
open(f"{project}/gcp_list.txt", "w").write("\n".join(rows) + "\n")
print(f"{len(names)} images, {len(control)} control points, {len(rows) - 1} marks -> {project}")
