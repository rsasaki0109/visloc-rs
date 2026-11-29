#!/usr/bin/env python3
"""GIF: localization with people walking just ahead (RNE outdoor street).

Left: the robot's camera. Right: top view of the ground truth, an earlier
map pose that follows a runaway VIO, and the current one. Map poses are put
in the ground-truth frame through the map's SLAM run (fixed alignment).

    python3 scripts/make_crowd_localization_gif.py --query WORK/truck/people \\
        --map-slam WORK/truck/map_slam/trajectory_online.tum --map-gt WORK/truck/map/gt_s.tum \\
        --before e2e/people_best/map_pose.tum --after e2e/people_nf/map_pose.tum --out crowd.gif
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402


BEFORE = "before (VIO + wheels fused)"
AFTER = "now (speed cap, needs full fix)"


def tum(path):
    a = np.loadtxt(path, comments="#")
    return a[:, 0], a[:, 1:4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", type=Path, required=True)
    ap.add_argument("--map-slam", type=Path, required=True)
    ap.add_argument("--map-gt", type=Path, required=True)
    ap.add_argument("--before", type=Path, required=True)
    ap.add_argument("--after", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--start-s", type=float, default=24.0)
    ap.add_argument("--every", type=int, default=8)
    ap.add_argument("--fps", type=float, default=8.0)
    args = ap.parse_args()

    mg = np.loadtxt(args.map_gt)
    st, sp = tum(args.map_slam)
    i = np.clip(np.searchsorted(mg[:, 0], st), 0, len(mg) - 1)
    q = mg[i, 1:4]
    mp, mq = sp.mean(0), q.mean(0)
    u, _, vt = np.linalg.svd((q - mq).T @ (sp - mp))
    d = np.eye(3)
    d[2, 2] = np.sign(np.linalg.det(u @ vt))
    rot = u @ d @ vt

    def to_gt(p):
        return (rot @ (p - mp).T).T + mq

    gt = np.loadtxt(args.query / "gt_s.tum")
    bt, bp = tum(args.before)
    at, ap_ = tum(args.after)
    bp, ap_ = to_gt(bp), to_gt(ap_)
    frames = sorted((args.query / "mav0/cam0/data").glob("*.png"), key=lambda f: int(f.stem))
    xs, zs = gt[:, 1], gt[:, 3]
    pad = 2.0
    lim = (xs.min() - pad, xs.max() + pad, zs.min() - pad, zs.max() + 4 * pad)

    images = []
    for frame in frames[:: args.every]:
        t = int(frame.stem) * 1e-9
        if t < args.start_s:
            continue
        fig = plt.figure(figsize=(9.6, 3.6), dpi=72)
        ax_img = fig.add_axes([0.0, 0.0, 0.5, 0.9])
        ax_img.imshow(Image.open(frame), cmap="gray", vmin=0, vmax=255)
        ax_img.axis("off")
        ax_img.set_title(f"robot camera, t = {t:4.1f} s", fontsize=10)
        ax = fig.add_axes([0.56, 0.1, 0.42, 0.78])
        g = gt[gt[:, 0] <= t]
        ax.plot(g[:, 1], g[:, 3], color="0.3", lw=2, label="ground truth")
        cur = g[-1, 1:4]
        for times, poses, color, name in ((bt, bp, "#d62728", BEFORE), (at, ap_, "#1f77b4", AFTER)):
            m = times <= t
            if m.any():
                shown = poses[m].copy()
                outside = (shown[:, 0] < lim[0]) | (shown[:, 0] > lim[1]) | \
                    (shown[:, 2] < lim[2]) | (shown[:, 2] > lim[3])
                inside = shown.copy()
                inside[outside] = np.nan
                ax.plot(inside[:, 0], inside[:, 2], color=color, lw=2.5)
                shown[:, 0] = np.clip(shown[:, 0], lim[0], lim[1])
                shown[:, 2] = np.clip(shown[:, 2], lim[2], lim[3])
                err = np.linalg.norm(poses[m][-1] - cur)
                text = f"{100 * err:.0f} cm" if err < 1 else f"{err:,.0f} m off (VIO ran away)"
                ax.plot([], [], color=color, lw=3, label=f"{name}: {text}")
                last = poses[m][-1]
                if not (lim[0] <= last[0] <= lim[1] and lim[2] <= last[2] <= lim[3]):
                    ax.annotate("", xy=(shown[-1, 0], shown[-1, 2]), xytext=(cur[0], cur[2]),
                                arrowprops={"arrowstyle": "->", "color": color, "lw": 2})
            else:
                ax.plot([], [], color=color, lw=3, label=f"{name}: no map pose yet")
        ax.plot(cur[0], cur[2], "o", color="0.1", ms=5)
        ax.set_xlim(lim[0], lim[1])
        ax.set_ylim(lim[2], lim[3])
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7)
        ax.set_title("top view (m)", fontsize=10)
        legend = ax.legend(fontsize=8, loc="upper left", framealpha=0.95)
        for text, color in zip(legend.get_texts(), ("0.2", "#d62728", "#1f77b4")):
            text.set_color(color)
        fig.canvas.draw()
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
        plt.close(fig)
    # One palette for every frame, from a frame that has all the colours.
    palette = images[-1].quantize(colors=96, method=Image.Quantize.MEDIANCUT)
    images = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    images[0].save(args.out, save_all=True, append_images=images[1:],
                   duration=int(1000 / args.fps), loop=0, optimize=True)
    print(f"{len(images)} frames -> {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
