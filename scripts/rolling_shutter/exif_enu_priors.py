"""EXIF GPS -> `NAME X Y Z` in the model's ENU frame (enu_origin.txt)."""
import sys, math, os
from PIL import Image
images, origin, out = sys.argv[1:4]
lat0, lon0, h0 = [float(v) for v in [l for l in open(origin) if not l.startswith('#')][0].split()]
a = 6378137.0; f = 1 / 298.257223563; e2 = f * (2 - f)
def ecef(lat, lon, h):
    la, lo = math.radians(lat), math.radians(lon)
    n = a / math.sqrt(1 - e2 * math.sin(la) ** 2)
    return ((n + h) * math.cos(la) * math.cos(lo), (n + h) * math.cos(la) * math.sin(lo), (n * (1 - e2) + h) * math.sin(la))
x0 = ecef(lat0, lon0, h0); la, lo = math.radians(lat0), math.radians(lon0)
def enu(p):
    d = [p[i] - x0[i] for i in range(3)]
    e = -math.sin(lo) * d[0] + math.cos(lo) * d[1]
    n = -math.sin(la) * math.cos(lo) * d[0] - math.sin(la) * math.sin(lo) * d[1] + math.cos(la) * d[2]
    u = math.cos(la) * math.cos(lo) * d[0] + math.cos(la) * math.sin(lo) * d[1] + math.sin(la) * d[2]
    return e, n, u
def dms(v, ref):
    d = float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
    return -d if ref in ('S', 'W') else d
with open(out, 'w') as fo:
    for name in sorted(os.listdir(images)):
        g = Image.open(os.path.join(images, name)).getexif().get_ifd(0x8825)
        if not g: continue
        lat, lon = dms(g[2], g[1]), dms(g[4], g[3])
        alt = float(g.get(6, 0.0)) * (-1 if g.get(5) == 1 else 1)
        fo.write("%s %.4f %.4f %.4f\n" % ((name,) + enu(ecef(lat, lon, alt))))
