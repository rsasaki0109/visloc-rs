"""Gravel-mine set: the `ground` example's DTM against the laser scan.

usage: gravel_ground_eval.py GROUND_DIR DSM_TIF GCPS LASER_XYZ [PNG]

- DTM vs the terrestrial laser scan (one stockpile with faces near the
  angle of repose): the scan is gridded on the DTM's grid (median height
  per cell, >= 3 scan points) and compared where the DTM has data. The
  stockpile is terrain: a DTM that drops below the scan has cut it.
- "Kept": the share of scan cells where the DTM stays within 0.10 m of the
  DSM (the photogrammetric surface was classified ground there).
- DTM at every surveyed GCP (all are on bare ground): DTM height minus Z.
- Removed: the area where the DSM stands more than 0.5 m above the DTM
  (machinery, vegetation, or cut terrain), as a share of the DSM's area.
- PNG (optional): DSM - DTM over the site, 0 (black) to 3 m (white).

GCPS is `gcps_c<N>.txt` (offset frame, minus 193000 5025000 0); the
GeoTIFFs and the scan are in full EPSG:32187 coordinates.
"""
import sys

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
ground_dir, dsm_path, gcps_path, laser_path = sys.argv[1:5]
png = sys.argv[5] if len(sys.argv) > 5 else None
offset = np.array([193000.0, 5025000.0, 0.0])


def load(path):
    img = Image.open(path)
    a = np.array(img, dtype=np.float64)
    scale = img.tag_v2[33550]
    tie = img.tag_v2[33922]
    return a, tie[3], tie[4], scale[0]


dtm, min_x, max_y, res = load(f"{ground_dir}/dtm.tif")
dsm, dmin_x, dmax_y, dres = load(dsm_path)
H, W = dtm.shape

# The DSM sampled at the DTM's cell centres (nearest cell).
cx = min_x + (np.arange(W) + 0.5) * res
cy = max_y - (np.arange(H) + 0.5) * res
dc = np.floor((cx - dmin_x) / dres).astype(np.int64)
dr = np.floor((dmax_y - cy) / dres).astype(np.int64)
okc = (dc >= 0) & (dc < dsm.shape[1])
okr = (dr >= 0) & (dr < dsm.shape[0])
dsm_on = np.full((H, W), np.nan)
dsm_on[np.ix_(okr, okc)] = dsm[np.ix_(dr[okr], dc[okc])]
diff = dsm_on - dtm


def stats(e):
    e = np.asarray(e)
    med = np.median(e)
    return (f"n {len(e)}  mean {e.mean():+.4f}  median {med:+.4f}  "
            f"NMAD {1.4826 * np.median(np.abs(e - med)):.4f}  RMSE {np.sqrt((e ** 2).mean()):.4f}  "
            f"|e| p90 {np.percentile(np.abs(e), 90):.4f}")


# --- DTM vs laser scan -------------------------------------------------------
pts = np.loadtxt(laser_path, usecols=(0, 1, 2))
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
d = dtm.ravel()[cells]
has = np.isfinite(d)
e = d[has] - med[has]
kept = np.abs(diff.ravel()[cells]) <= 0.10
print(f"laser scan: {len(cells)} cells; DTM has data in {has.mean() * 100:.1f}%; "
      f"kept as ground {kept[has].mean() * 100:.1f}%")
print(f"  DTM - scan [m]: {stats(e)}")
print(f"  DTM more than 0.5 m below the scan: {(e < -0.5).mean() * 100:.2f}% of cells")

# --- DTM at the GCPs ---------------------------------------------------------
errs = []
for line in open(gcps_path):
    t = line.split()
    if line.startswith("#") or not t:
        continue
    x, y, zz = (float(v) for v in t[1:4])
    x, y = x + offset[0], y + offset[1]
    c, r = int((x - min_x) / res), int((max_y - y) / res)
    if 0 <= c < W and 0 <= r < H and np.isfinite(dtm[r, c]):
        errs.append(dtm[r, c] - zz)
print(f"GCPs: DTM - surveyed Z [m]: {stats(errs)}")

# --- what was removed --------------------------------------------------------
both = np.isfinite(diff)
area = both.sum() * res * res
removed = (diff > 0.5) & both
print(f"removed (DSM - DTM > 0.5 m): {removed.sum() * res * res:.0f} m^2 of {area:.0f} m^2 "
      f"({removed.sum() / both.sum() * 100:.2f}%); > 2 m: "
      f"{((diff > 2.0) & both).sum() / both.sum() * 100:.2f}%")

if png:
    v = np.clip(np.nan_to_num(diff, nan=0.0) / 3.0, 0, 1)
    img = (v * 255).astype(np.uint8)
    rows = np.flatnonzero(both.any(axis=1))
    cols = np.flatnonzero(both.any(axis=0))
    img = img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    rgb = np.stack([img, img, img], axis=-1)
    rgb[~both[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]] = (40, 40, 90)
    Image.fromarray(rgb).save(png)
