#!/usr/bin/env python3
"""Seam statistics of a textured OBJ, computed the same way for any texturer.

usage: obj_seams.py MESH.obj

Charts are faces connected through shared texture coordinates; faces whose
texture triangle is degenerate (a single texel: untextured) are dropped.
At every mesh edge between two charts, the luma of both sides' atlas texels
at the edge midpoint (nearest texel). Reported: per chart pair the mean
signed difference, its absolute value averaged with edge-count weights
("seam step": exposure steps survive, texture noise averages out), and the
per-edge mean absolute difference (pixel-level agreement at the seam).
Needs numpy and Pillow.
"""
import sys, os, numpy as np
from PIL import Image
obj = sys.argv[1]; d = os.path.dirname(obj)
V = 0; T = []; F = []; FT = []; FM = []; mats = {}; mtl = None; cur = -1
for line in open(obj):
    if line.startswith('vt '): T.append(line.split()[1:3])
    elif line.startswith('v '): V += 1
    elif line.startswith('mtllib'): mtl = line.split(None, 1)[1].strip()
    elif line.startswith('usemtl'):
        name = line.split()[1]; cur = mats.setdefault(name, len(mats))
    elif line.startswith('f '):
        a = [p.split('/') for p in line.split()[1:]]
        if len(a) != 3 or len(a[0]) < 2 or not a[0][1]: continue
        F.append([int(x[0]) - 1 for x in a]); FT.append([int(x[1]) - 1 for x in a]); FM.append(cur)
T = np.array(T, float); F = np.array(F); FT = np.array(FT); FM = np.array(FM)
# Faces with a degenerate texture triangle (a single texel: untextured).
q = T[FT]; uva = np.abs((q[:,1,0]-q[:,0,0])*(q[:,2,1]-q[:,0,1]) - (q[:,2,0]-q[:,0,0])*(q[:,1,1]-q[:,0,1]))
keep = uva > 0
print(f"untextured faces dropped: {(~keep).sum()}")
F, FT, FM = F[keep], FT[keep], FM[keep]
# Material -> image.
maps = {}; name = None
for line in open(os.path.join(d, mtl)):
    w = line.split()
    if not w: continue
    if w[0] == 'newmtl': name = w[1]
    elif w[0] == 'map_Kd' and name in mats: maps[mats[name]] = os.path.join(d, w[1])
imgs = {m: np.asarray(Image.open(p).convert('RGB'), float) @ [0.299, 0.587, 0.114] for m, p in maps.items()}
# Charts: union-find over faces sharing a texture coordinate.
nf = len(F); parent = np.arange(nf)
def find(x):
    r = x
    while parent[r] != r: r = parent[r]
    while parent[x] != r: parent[x], x = r, parent[x]
    return r
owner = {}
for f in range(nf):
    for t in FT[f]:
        g = owner.setdefault((FM[f], t), f)
        if g != f:
            a, b = find(f), find(g)
            if a != b: parent[a] = b
chart = np.array([find(f) for f in range(nf)])
# Mesh edges between two faces.
e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
et = np.concatenate([FT[:, [0, 1]], FT[:, [1, 2]], FT[:, [2, 0]]])
ef = np.tile(np.arange(nf), 3)
key = np.sort(e, 1); swap = e[:, 0] > e[:, 1]
et_sorted = np.where(swap[:, None], et[:, ::-1], et)
o = np.lexsort((key[:, 1], key[:, 0])); key, et_sorted, ef = key[o], et_sorted[o], ef[o]
same = np.all(key[1:] == key[:-1], 1)
i = np.nonzero(same)[0]
# Keep edges with exactly two faces.
cnt_ok = np.ones(len(i), bool)
if len(i) > 1:
    trip = np.r_[False, i[1:] == i[:-1] + 1] | np.r_[i[1:] == i[:-1] + 1, False]
    cnt_ok = ~trip
i = i[cnt_ok]
fa, fb = ef[i], ef[i + 1]
diffc = chart[fa] != chart[fb]
fa, fb, ia = fa[diffc], fb[diffc], i[diffc]
def tex(face, ts):
    uv = T[ts].mean(1)
    out = np.zeros(len(face))
    for m, img in imgs.items():
        s = FM[face] == m
        h, w = img.shape
        x = np.clip((uv[s, 0] * w).astype(int), 0, w - 1); y = np.clip(((1 - uv[s, 1]) * h).astype(int), 0, h - 1)
        out[s] = img[y, x]
    return out
la = tex(fa, et_sorted[ia]); lb = tex(fb, et_sorted[ia + 1])
dd = la - lb
ca, cb = chart[fa], chart[fb]
flip = ca > cb
pa = np.where(flip, cb, ca); pb = np.where(flip, ca, cb); dd = np.where(flip, -dd, dd)
pairs = {}
for a, b, x in zip(pa, pb, dd):
    s = pairs.setdefault((a, b), [0.0, 0]); s[0] += x; s[1] += 1
num = sum(abs(s[0]) for s in pairs.values()); den = sum(s[1] for s in pairs.values())
print(f"faces {nf}, charts {len(np.unique(chart))}, seam edges {len(dd)}, chart pairs {len(pairs)}")
print(f"seam step (chart-pair mean, edge weighted) {num / max(den,1):.2f} grey levels; per-edge mean abs {np.abs(dd).mean():.2f}")
