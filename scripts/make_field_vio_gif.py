#!/usr/bin/env python3
"""Animated GIF of a VIO run: camera image with tracked points, and the
trajectory growing top-down against the ground truth.

Inputs are what the field docs produce: a converted EuRoC-format sequence
(mav0/cam0, gt_base.tum, extrinsics.json, as written by the
*_to_euroc.py converters) and a run directory of `basalt_euroc_vio_demo`
with `--dump-tracks tracks.csv` (trajectory.tum next to it).

  python3 scripts/make_field_vio_gif.py --sequence /data/fomo/winter_blue \\
      --run-dir target/fomo_winter --title "FoMo forest, January snow" \\
      --start-s 120 --duration-s 60 --out docs/assets/field_fomo_winter.gif

Left: the cam0 image of each shown frame (grey), with the points tracked in
that frame; colour shows how many frames a track has lived (orange new,
teal old). Right: the ground truth (grey, whole run) and the estimate (blue,
up to the current frame), aligned by a rigid fit over the whole run, with
the current position. Asset-generation tool, not part of CI.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fomo_eval import load_tum, quat_to_matrix, umeyama  # noqa: E402

BG = (22, 24, 28)
PANEL = (32, 35, 41)
GRID = (52, 56, 64)
GT = (140, 146, 156)
EST = (70, 150, 240)
SLAM = (235, 90, 200)
CUR = (255, 255, 255)
TEXT = (230, 233, 237)
SUB = (160, 167, 176)
NEW = np.array([245, 140, 60])
OLD = np.array([40, 200, 180])


def font(size):
    for name in ("DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sequence", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--title", default="")
    p.add_argument("--subtitle", default="")
    p.add_argument("--start-s", type=float, default=0.0)
    p.add_argument("--duration-s", type=float, default=40.0)
    p.add_argument("--fps", type=float, default=8.0, help="GIF frames per second")
    p.add_argument("--speed", type=float, default=4.0, help="playback speed vs real time")
    p.add_argument("--height", type=int, default=240)
    p.add_argument("--colors", type=int, default=64, help="GIF palette size (smaller files)")
    p.add_argument("--estimate", type=Path,
                   help="trajectory to draw in blue (default: RUN_DIR/trajectory.tum)")
    p.add_argument("--slam-estimate", type=Path,
                   help="second trajectory to draw in magenta, e.g. trajectory_online.tum of "
                        "basalt_euroc_online_slam_demo (VIO + mapper + loop closure)")
    args = p.parse_args()

    seq, run = args.sequence, args.run_dir
    extr = json.loads((seq / "extrinsics.json").read_text())
    imu_base = np.linalg.inv(np.array(extr["T_base_imu"]))
    gt = load_tum(seq / "gt_base.tum")
    est = load_tum(args.estimate or run / "trajectory.tum")

    def align(est):
        est = est[(est[:, 0] >= gt[0, 0]) & (est[:, 0] <= gt[-1, 0])]
        pos = np.array([quat_to_matrix(r[4:8]) @ imu_base[:3, 3] + r[1:4] for r in est])
        g = np.stack([np.interp(est[:, 0], gt[:, 0], gt[:, i]) for i in (1, 2, 3)], 1)
        _, rot, trans = umeyama(pos, g, False)
        aligned = (rot @ pos.T).T + trans
        return est, aligned, float(np.sqrt(np.mean(np.sum((aligned - g) ** 2, 1))))

    est, aligned, ate = align(est)
    slam = align(load_tum(args.slam_estimate)) if args.slam_estimate else None

    # tracks: frame timestamp -> [(track_id, x, y)], and each track's first frame
    per_frame = collections.defaultdict(list)
    first_seen = {}
    frame_index = {}
    with open(run / "tracks.csv") as fh:
        next(fh)
        for line in fh:
            fid, ts, cam, tid, x, y = line.rstrip().split(",")
            if cam != "0":
                continue
            ts = int(ts)
            frame_index.setdefault(ts, len(frame_index))
            tid = int(tid)
            first_seen.setdefault(tid, frame_index[ts])
            per_frame[ts].append((tid, float(x), float(y)))
    stamps = np.array(sorted(per_frame))
    t0 = gt[0, 0]
    want = np.arange(args.start_s, args.start_s + args.duration_s, args.speed / args.fps) + t0
    picks = sorted({int(stamps[np.argmin(np.abs(stamps * 1e-9 - w))]) for w in want})

    img_dir = seq / "mav0/cam0/data"
    sample = Image.open(img_dir / f"{picks[0]}.png")
    iw = int(sample.width * args.height / sample.height)
    H = args.height
    head = 46
    W = iw + H + 12 * 3
    frames = []
    # top-down extent from the ground truth (whole run)
    gx, gy = gt[:, 1], gt[:, 2]
    span = max(np.ptp(gx), np.ptp(gy)) * 1.1 + 1e-6
    cx, cy = (gx.max() + gx.min()) / 2, (gy.max() + gy.min()) / 2
    pad = 10
    def to_px(x, y, ox):
        s = (H - 2 * pad) / span
        return (ox + pad + (x - (cx - span / 2)) * s, head + 12 + H - pad - (y - (cy - span / 2)) * s)
    ox = iw + 24
    gt_pts = [to_px(x, y, ox) for x, y in zip(gx, gy)]
    f_title, f_sub = font(17), font(12)
    # One fixed palette for every frame: a grey ramp for the images plus the
    # overlay colours, so thin lines and points keep their colour (a per-frame
    # adaptive palette merges a few blue pixels into grey).
    swatches = [BG, PANEL, GRID, GT, EST, SLAM, CUR, TEXT, SUB] + [
        tuple(int(v) for v in NEW * (1 - a) + OLD * a) for a in np.linspace(0, 1, 8)]
    greys = max(8, args.colors - len(swatches))
    entries = [(int(v), int(v), int(v)) for v in np.linspace(0, 255, greys)] + swatches
    palette = Image.new("P", (1, 1))
    palette.putpalette([c for rgb in entries for c in rgb] + [0] * (768 - 3 * len(entries)))
    for ts in picks:
        canvas = Image.new("RGB", (W, H + head + 34), BG)
        d = ImageDraw.Draw(canvas)
        d.text((12, 8), args.title, fill=TEXT, font=f_title)
        default_sub = (f"visloc-rs · ATE over the run: VIO {ate:.2f} m, with loop closure {slam[2]:.2f} m"
                       if slam else f"visloc-rs Basalt VIO · ATE {ate:.2f} m over the run")
        d.text((12, 29), args.subtitle or default_sub, fill=SUB, font=f_sub)
        im = Image.open(img_dir / f"{ts}.png").convert("L").resize((iw, H)).convert("RGB")
        canvas.paste(im, (12, head + 12))
        sx = iw / sample.width
        now = frame_index[ts]
        for tid, x, y in per_frame[ts]:
            age = min(1.0, (now - first_seen[tid]) / 30.0)
            col = tuple(int(v) for v in NEW * (1 - age) + OLD * age)
            px, py = 12 + x * sx, head + 12 + y * sx
            d.ellipse((px - 2, py - 2, px + 2, py + 2), outline=col, width=2)
        d.rectangle((ox, head + 12, ox + H, head + 12 + H), fill=PANEL)
        d.line(gt_pts, fill=GT, width=2)
        for t_est, t_al, colour in [(est, aligned, EST)] + ([(slam[0], slam[1], SLAM)] if slam else []):
            upto = t_est[:, 0] <= ts * 1e-9
            if upto.sum() > 1:
                pts = [to_px(x, y, ox) for x, y in t_al[upto][::2, :2]]
                d.line(pts, fill=colour, width=2)
                cxp, cyp = pts[-1]
                d.ellipse((cxp - 4, cyp - 4, cxp + 4, cyp + 4), fill=CUR)
        tsec = ts * 1e-9 - t0
        d.text((ox + 6, head + 16), f"t = {tsec:5.0f} s   x{args.speed:g}", fill=SUB, font=f_sub)
        legend = ("grey: truth  blue: VIO  magenta: + loops" if slam
                  else "grey: ground truth   blue: estimate")
        d.text((ox + 6, head + 12 + H - 18), legend, fill=SUB, font=f_sub)
        d.text((12, head + 12 + H + 4), f"{len(per_frame[ts])} tracked points (orange new, teal long-lived)",
               fill=SUB, font=f_sub)
        frames.append(canvas.quantize(palette=palette, dither=Image.Dither.NONE))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=int(1000 / args.fps),
                   loop=0, optimize=True)
    print(json.dumps({"out": str(args.out), "frames": len(frames), "bytes": args.out.stat().st_size,
                      "ate_m": round(ate, 3)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
