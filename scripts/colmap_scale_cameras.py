"""Scale a binary COLMAP model's cameras to a downsampled image directory.

Mip-NeRF 360 ships `images_2` / `images_4` next to a `sparse/0` whose
cameras are at the full resolution; the trainers want the two equal. This
writes `<out>/sparse/0` with every PINHOLE / SIMPLE_PINHOLE camera scaled
per axis to the size of the images in `--images` (all must share one size)
and `images.bin` / `points3D.bin` copied, and links `<out>/images` to
`--images`.

usage: python3 scripts/colmap_scale_cameras.py --model <scene>/sparse/0 \
           --images <scene>/images_4 --out <dir>
"""
import argparse
import os
import shutil
import struct

from PIL import Image

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--model', required=True)
ap.add_argument('--images', required=True)
ap.add_argument('--out', required=True)
args = ap.parse_args()

names = sorted(n for n in os.listdir(args.images) if not n.startswith('.'))
sizes = {Image.open(os.path.join(args.images, n)).size for n in names}
if len(sizes) != 1:
    raise SystemExit(f'images of several sizes: {sorted(sizes)}')
(w, h), = sizes

NUM_PARAMS = {0: 3, 1: 4}  # SIMPLE_PINHOLE, PINHOLE
with open(os.path.join(args.model, 'cameras.bin'), 'rb') as f:
    data = f.read()
(n,) = struct.unpack_from('<Q', data, 0)
pos, out = 8, [struct.pack('<Q', n)]
for _ in range(n):
    cid, model, cw, ch = struct.unpack_from('<iiQQ', data, pos)
    pos += 24
    if model not in NUM_PARAMS:
        raise SystemExit(f'camera {cid}: model {model} is not a pinhole')
    k = NUM_PARAMS[model]
    p = list(struct.unpack_from(f'<{k}d', data, pos))
    pos += 8 * k
    sx, sy = w / cw, h / ch
    if model == 0:  # f, cx, cy
        if abs(sx - sy) > 1e-3:
            model, p = 1, [p[0] * sx, p[0] * sy, p[1] * sx, p[2] * sy]
        else:
            p = [p[0] * sx, p[1] * sx, p[2] * sy]
    else:  # fx, fy, cx, cy
        p = [p[0] * sx, p[1] * sy, p[2] * sx, p[3] * sy]
    out.append(struct.pack('<iiQQ', cid, model, w, h) + struct.pack(f'<{len(p)}d', *p))
    print(f'camera {cid}: {cw}x{ch} -> {w}x{h}')

sparse = os.path.join(args.out, 'sparse', '0')
os.makedirs(sparse, exist_ok=True)
with open(os.path.join(sparse, 'cameras.bin'), 'wb') as f:
    f.write(b''.join(out))
for name in ('images.bin', 'points3D.bin'):
    shutil.copyfile(os.path.join(args.model, name), os.path.join(sparse, name))
link = os.path.join(args.out, 'images')
if os.path.lexists(link):
    os.remove(link)
os.symlink(os.path.abspath(args.images), link)
