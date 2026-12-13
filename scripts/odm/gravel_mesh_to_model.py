#!/usr/bin/env python3
"""Gravel-mine block: move an ODM mesh into the visloc-rs model frame.

usage: gravel_mesh_to_model.py ODM_MESH.ply COORDS.txt OUT.ply

ODM keeps its mesh in WGS 84 / UTM 19N minus the offset in
odm_georeferencing/coords.txt; the visloc-rs gravel models are EPSG:32187
minus (193000, 5025000, 0). pyproj's EPSG:32187 <-> UTM 19N transform is the
one gravel_odm_eval.py checks against ODM's gcp_list_utm.txt. Heights stay
ellipsoidal. Binary little-endian triangle PLY in and out. Needs numpy and
pyproj.
"""
import sys, numpy as np, pyproj
src, coords, out = sys.argv[1:4]
c = open(coords).read().split("\n")[1].split(); off = np.array([float(c[0]), float(c[1])])
data = open(src, 'rb').read(); end = data.index(b'end_header\n') + 11
hdr = data[:end].decode().split('\n')
nv = int(next(l for l in hdr if l.startswith('element vertex')).split()[2])
nf = int(next(l for l in hdr if l.startswith('element face')).split()[2])
props = []
for l in hdr:
    if l.startswith('element face'): break
    if l.startswith('property'): props.append(l.split())
tmap = {'float32': 'f4', 'float64': 'f8', 'uint8': 'u1', 'uint32': 'u4', 'int32': 'i4', 'float': 'f4', 'double': 'f8', 'uchar': 'u1', 'int': 'i4', 'uint': 'u4', 'short': 'i2', 'ushort': 'u2'}
vdt = np.dtype([(p[2], '<' + tmap[p[1]]) for p in props])
assert 'binary_little_endian' in data[:end].decode()
v = np.frombuffer(data, vdt, nv, end)
fl = [l for l in hdr if l.startswith('property list')][0].split()
fdt = np.dtype([('n', '<' + tmap[fl[2]]), ('i', '<' + tmap[fl[3]], 3)])
f = np.frombuffer(data, fdt, nf, end + nv * vdt.itemsize)
assert (f['n'] == 3).all()
T = pyproj.Transformer.from_crs("+proj=utm +zone=19 +datum=WGS84 +units=m +no_defs +type=crs", "EPSG:32187", always_xy=True)
X, Y = T.transform(v['x'] + off[0], v['y'] + off[1])
xyz = np.stack([X - 193000.0, Y - 5025000.0, v['z']], 1).astype('<f4')
with open(out, 'wb') as o:
    o.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {nv}\nproperty float x\nproperty float y\nproperty float z\nelement face {nf}\nproperty list uchar int vertex_indices\nend_header\n".encode())
    o.write(xyz.tobytes())
    fo = np.zeros(nf, np.dtype([('n', 'u1'), ('i', '<i4', 3)])); fo['n'] = 3; fo['i'] = f['i']
    o.write(fo.tobytes())
print(nv, nf, xyz.min(0), xyz.max(0))
