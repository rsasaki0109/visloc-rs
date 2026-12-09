"""Score saved renders against their ground truth: PSNR, SSIM and LPIPS.

The 3DGS paper's metrics script scores 8-bit images: PSNR over [0, 1],
SSIM with an 11x11 gaussian window (sigma 1.5) and LPIPS with VGG (the
`lpips` package, BSD-2-Clause). This does the same on the PNGs that
`gsplat_train_cuda --save-eval` or `gsplat_eval --save-dir` write, each
matched by file stem to an image in `--gt`.

LPIPS's network expects inputs in [-1, 1] (`lpips`) and so is scored here.
The 3DGS authors' `metrics.py` passes its [0, 1] images to the same
network unscaled, which gives lower values; `lpips_01` reproduces that
for comparing with their tables.

usage: python3 scripts/score_renders.py --renders <dir> --gt <scene>/images [--json out.json]
needs: torch, lpips, pillow, numpy
"""
import argparse
import json
import os

import lpips
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--renders', required=True)
ap.add_argument('--gt', required=True)
ap.add_argument('--json')
args = ap.parse_args()

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
vgg = lpips.LPIPS(net='vgg', verbose=False).to(dev)
gt_by_stem = {os.path.splitext(n)[0]: n for n in os.listdir(args.gt)}


def load(path):
    a = np.asarray(Image.open(path).convert('RGB'), dtype=np.float32) / 255.0
    return torch.from_numpy(a).permute(2, 0, 1)[None].to(dev)


def gaussian_window(size=11, sigma=1.5):
    x = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = (g / g.sum())
    return (g[:, None] * g[None, :]).expand(3, 1, size, size).contiguous().to(dev)


WIN = gaussian_window()


def ssim(a, b):
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_a = F.conv2d(a, WIN, padding=5, groups=3)
    mu_b = F.conv2d(b, WIN, padding=5, groups=3)
    s_a = F.conv2d(a * a, WIN, padding=5, groups=3) - mu_a ** 2
    s_b = F.conv2d(b * b, WIN, padding=5, groups=3) - mu_b ** 2
    s_ab = F.conv2d(a * b, WIN, padding=5, groups=3) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (s_a + s_b + c2))
    return m.mean().item()


rows = []
with torch.no_grad():
    for name in sorted(os.listdir(args.renders)):
        stem = os.path.splitext(name)[0]
        if not name.endswith('.png') or stem not in gt_by_stem:
            continue
        r = load(os.path.join(args.renders, name))
        g = load(os.path.join(args.gt, gt_by_stem[stem]))
        if r.shape != g.shape:
            raise SystemExit(f'{name}: render {tuple(r.shape)} vs ground truth {tuple(g.shape)}')
        psnr = (-10 * torch.log10(F.mse_loss(r, g))).item()
        lp = vgg(r * 2 - 1, g * 2 - 1).item()
        lp01 = vgg(r, g).item()
        rows.append({'view': stem, 'psnr': psnr, 'ssim': ssim(r, g), 'lpips': lp, 'lpips_01': lp01})
if not rows:
    raise SystemExit('no render matched a ground-truth image')
mean = {k: sum(r[k] for r in rows) / len(rows) for k in ('psnr', 'ssim', 'lpips', 'lpips_01')}
print(f"{len(rows)} views  psnr {mean['psnr']:.3f}  ssim {mean['ssim']:.4f}  lpips {mean['lpips']:.4f}  lpips_01 {mean['lpips_01']:.4f}")
if args.json:
    with open(args.json, 'w') as f:
        json.dump({'mean': mean, 'views': rows}, f, indent=1)
