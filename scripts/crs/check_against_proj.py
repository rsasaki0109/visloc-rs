#!/usr/bin/env python3
"""Compare the `crs` example with PROJ (pyproj) on random points.

usage: check_against_proj.py CRS_BINARY [GEOID_GRID ...]

For each supported family of projected CRSs, random points within 3.5 deg
of the central meridian go through `crs --from <geographic> --to <projected>`
and back, and are compared with pyproj (same geodetic datum on both sides,
so PROJ applies no datum shift). Each geoid grid (a PROJ GeoTIFF such as
us_nga_egm96_15.tif) is compared with PROJ's `vgridshift` at random points
inside it. Needs pyproj (and PROJ able to open the grid files).
"""
import math
import random
import subprocess
import sys
import tempfile

from pyproj import CRS, Transformer

random.seed(7)
binary = sys.argv[1]
grids = sys.argv[2:]


def run(args, text):
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(text)
        name = f.name
    out = subprocess.run([binary, *args, "--input", name], check=True, capture_output=True, text=True)
    return [list(map(float, l.split())) for l in out.stdout.splitlines() if l.strip()]


FAMILIES = [
    ("WGS 84 / UTM north", [32601, 32617, 32631, 32654, 32660]),
    ("WGS 84 / UTM south", [32701, 32719, 32756]),
    ("ETRS89 / UTM", [25828, 25832, 25838]),
    ("NAD83 / UTM", [26901, 26910, 26918, 26923]),
    ("JGD2011 / UTM", [6688, 6690, 6692]),
    ("JGD2000 / UTM", [3097, 3101]),
    ("JGD2011 plane rectangular I-XIX", list(range(6669, 6688))),
    ("JGD2000 plane rectangular I-XIX", list(range(2443, 2462))),
    ("NAD83 / MTM 1-10", list(range(32181, 32191))),
]

worst_all = 0.0
print("| CRS family | codes | points | max forward error (m) | max round-trip error (m) |")
print("|---|---|---|---|---|")
for name, codes in FAMILIES:
    n_pts, worst_f, worst_rt = 0, 0.0, 0.0
    for code in codes:
        crs = CRS(code)
        geo = crs.geodetic_crs.to_epsg()
        p = {k.name: k.value for k in crs.coordinate_operation.params}
        lat0 = p.get("Latitude of natural origin", 0.0)
        lon0 = p["Longitude of natural origin"]
        south = p.get("False northing", 0.0) >= 1e7
        pts = []
        for _ in range(200):
            if lat0 != 0.0:
                lat = lat0 + random.uniform(-4, 4)
            elif south:
                lat = random.uniform(-80, 0)
            else:
                lat = random.uniform(0, 84)
            pts.append((lat, lon0 + random.uniform(-3.5, 3.5), random.uniform(-50, 3000)))
        text = "".join(f"{a:.12f} {b:.12f} {h:.4f}\n" for a, b, h in pts)
        ours = run(["--from", f"EPSG:{geo}", "--to", f"EPSG:{code}"], text)
        t = Transformer.from_crs(geo, code, always_xy=True)
        for (lat, lon, _), (e, n, _) in zip(pts, ours):
            pe, pn = t.transform(lon, lat)
            worst_f = max(worst_f, math.hypot(e - pe, n - pn))
        back = run(["--from", f"EPSG:{code}", "--to", f"EPSG:{geo}"],
                   "".join(f"{e:.6f} {n:.6f} {h:.4f}\n" for e, n, h in ours))
        tb = Transformer.from_crs(code, geo, always_xy=True)
        for (e, n, _), (lat, lon, _) in zip(ours, back):
            plon, plat = tb.transform(e, n)
            # Metres on the ground.
            d = math.hypot((lat - plat) * 111_320.0, (lon - plon) * 111_320.0 * math.cos(math.radians(lat)))
            worst_rt = max(worst_rt, d)
        n_pts += len(pts)
    worst_all = max(worst_all, worst_f, worst_rt)
    print(f"| {name} | {len(codes)} | {n_pts} | {worst_f:.2e} | {worst_rt:.2e} |")

for grid in grids:
    t = Transformer.from_pipeline(f"+proj=vgridshift +grids={grid} +multiplier=1")
    from tifffile import TiffFile  # only to find the grid's extent
    with TiffFile(grid) as tif:
        page = tif.pages[0]
        sx, sy = page.tags["ModelPixelScaleTag"].value[:2]
        x0, y0 = page.tags["ModelTiepointTag"].value[3:5]
        w, h = page.imagewidth, page.imagelength
    pts = [(random.uniform(y0 - sy * (h - 1), y0), random.uniform(x0, x0 + sx * (w - 1))) for _ in range(20000)]
    # Points where PROJ has no data are skipped (the tool would stop there).
    diffs, missing = [], 0
    for lat, lon in pts:
        _, _, n = t.transform(lon, lat, 0.0)
        if not math.isfinite(n) or abs(n) > 1e3:
            missing += 1
            continue
        diffs.append((lat, lon, n))
    ours = run(["--from", "EPSG:4326", "--to", "EPSG:4326", "--from-heights", "orthometric",
                "--to-heights", "ellipsoidal", "--geoid", grid],
               "".join(f"{a:.10f} {b:.10f} 0\n" for a, b, _ in diffs))
    worst = max(abs(o[2] - n) for o, (_, _, n) in zip(ours, diffs))
    print(f"geoid {grid.split('/')[-1]}: {len(diffs)} points, max |N_ours - N_proj| = {worst:.2e} m "
          f"({missing} points without PROJ data skipped)")
    worst_all = max(worst_all, worst)
print(f"worst: {worst_all:.2e} m")
