#!/usr/bin/env python3
"""GIF: localization with people walking just ahead (RNE outdoor street).

Three panels: the robot's camera; a top view around the robot with the map's
landmarks, the walkers, the ground truth and two map poses (an earlier
setting that follows a runaway VIO, and the current one); and both map
poses' error over time on a log scale. Map poses and landmarks are put in
the ground-truth frame through the map's SLAM run (fixed alignment).

    python3 scripts/make_crowd_localization_gif.py --query WORK/truck/people \\
        --map WORK/truck/map_map --map-slam WORK/truck/map_slam/trajectory_online.tum \\
        --map-gt WORK/truck/map/gt_s.tum --before e2e/people_best/map_pose.tum \\
        --after e2e/people_cf/map_pose.tum --color-dir WORK/truck/people_rgb/preview_rgb/cam0 \
        --out crowd.gif
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

BEFORE = "before (VIO + wheels fused)"
AFTER = "now (profile dynamic_indoor)"
RED, BLUE, GREY, ORANGE = "#d62728", "#1f77b4", "0.72", "#ff7f0e"


def tum(path):
    a = np.loadtxt(path, comments="#")
    return a[:, 0], a[:, 1:4]


def landmarks(map_dir):
    points = []
    for line in (map_dir / "sparse" / "points3D.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            fields = line.split()
            points.append([float(v) for v in fields[1:4]])
    return np.array(points)


def walkers(path):
    by_time = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            by_time.setdefault(int(row["timestamp_ns"]), []).append((float(row["x"]), float(row["z"])))
    stamps = np.array(sorted(by_time))
    return stamps, by_time


def errors(times, poses, gt):
    idx = np.clip(np.searchsorted(gt[:, 0], times), 0, len(gt) - 1)
    return np.linalg.norm(poses - gt[idx, 1:4], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", type=Path, required=True)
    ap.add_argument("--map", type=Path, required=True, help="saved map directory (sparse/)")
    ap.add_argument("--map-slam", type=Path, required=True)
    ap.add_argument("--map-gt", type=Path, required=True)
    ap.add_argument("--before", type=Path, required=True)
    ap.add_argument("--after", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--start-s", type=float, default=24.0)
    ap.add_argument("--every", type=int, default=8)
    ap.add_argument("--fps", type=float, default=8.0)
    ap.add_argument("--window-m", type=float, default=8.0)
    ap.add_argument("--before-label", default=None, help="legend name of --before")
    ap.add_argument("--before-short", default=None, help="short name of --before on the error panel")
    ap.add_argument("--before-is-vio", action="store_true",
                    help="--before is a VIO trajectory in its own frame: fit it to the ground truth with "
                         "one rigid transform over the whole run (its best case), shown from --start-s")
    ap.add_argument("--fixes", type=Path,
                    help="per_frame.csv of basalt_euroc_localize_demo: map-fix inliers per attempt, "
                         "drawn under the error panel (vision still at work)")
    ap.add_argument("--boxes", type=Path,
                    help="people's camera-0 boxes (scripts/rne/rne_walker_boxes.py): their share of the "
                         "image, drawn with --fixes")
    ap.add_argument("--people-est", type=Path,
                    help="estimated people's feet in the ground-truth frame (CSV timestamp_ns,track,x,z, "
                         "scripts/evaluate_people_tracking.py --out-feet), drawn as crosses per track")
    ap.add_argument("--color-dir", type=Path,
                    help="colour previews of cam0 (<stamp>.png, RNE's preview_rgb/cam0) shown instead")
    args = ap.parse_args()
    global BEFORE
    if args.before_label:
        BEFORE = args.before_label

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
    if args.before_is_vio:
        if bt[0] > 1e6:
            bt = bt * 1e-9
        m = bt >= args.start_s
        gi = np.clip(np.searchsorted(gt[:, 0], bt[m]), 0, len(gt) - 1)
        src, dst = bp[m], gt[gi, 1:4]
        ms, md = src.mean(0), dst.mean(0)
        uu, _, vv = np.linalg.svd((dst - md).T @ (src - ms))
        dd = np.eye(3)
        dd[2, 2] = np.sign(np.linalg.det(uu @ vv))
        rr = uu @ dd @ vv
        keep = bt >= args.start_s
        bt, bp = bt[keep], (rr @ (bp[keep] - ms).T).T + md
    else:
        bp = to_gt(bp)
    ap_ = to_gt(ap_)
    be, ae = errors(bt, bp, gt), errors(at, ap_, gt)
    lm = to_gt(landmarks(args.map))
    lm = lm[(lm[:, 1] > 0.1) & (lm[:, 1] < 4.0)]  # above the ground, below the canopy
    wt, wpos = walkers(args.query / "people.csv")
    frames = sorted((args.query / "mav0/cam0/data").glob("*.png"), key=lambda f: int(f.stem))
    t_end = int(frames[-1].stem) * 1e-9
    half = args.window_m / 2
    est = None
    if args.people_est:
        est = {}
        for r in csv.DictReader(args.people_est.open()):
            est.setdefault(int(r["timestamp_ns"]), []).append((int(r["track"]), float(r["x"]), float(r["z"])))
        est_t = np.array(sorted(est))
    fixes = None
    if args.fixes:
        rows = list(csv.DictReader(args.fixes.open()))
        fixes = (np.array([int(r["timestamp_ns"]) * 1e-9 for r in rows]),
                 np.array([int(r["inliers"]) for r in rows]),
                 np.array([r["correction"] for r in rows]))
    cover = None
    if args.boxes:
        first = Image.open(frames[0])
        area = first.width * first.height
        masks = {}
        for r in csv.DictReader(args.boxes.open()):
            t_ns = int(r["timestamp_ns"])
            m = masks.setdefault(t_ns, np.zeros((first.height, first.width), bool))
            x0, y0 = max(0, int(float(r["x_min"]))), max(0, int(float(r["y_min"])))
            x1, y1 = int(float(r["x_max"])) + 1, int(float(r["y_max"])) + 1
            m[y0:y1, x0:x1] = True
        stamps = np.array(sorted(masks))
        cover = (stamps * 1e-9, np.array([100.0 * masks[k].sum() / area for k in stamps]))

    images = []
    for frame in frames[:: args.every]:
        t = int(frame.stem) * 1e-9
        if t < args.start_s:
            continue
        tall = fixes is not None
        fig = plt.figure(figsize=(12.0, 4.6 if tall else 3.6), dpi=72)
        ax_img = fig.add_axes([0.0, 0.02, 0.36, 0.86] if not tall else [0.0, 0.1, 0.36, 0.8])
        color = args.color_dir / frame.name if args.color_dir else None
        if color is not None and color.exists():
            ax_img.imshow(Image.open(color).convert("RGB"))
        else:
            ax_img.imshow(Image.open(frame), cmap="gray", vmin=0, vmax=255)
        ax_img.axis("off")
        ax_img.set_title(f"robot camera   t = {t:4.1f} s", fontsize=10)

        # Top view around the robot.
        ax = fig.add_axes([0.38, 0.1, 0.27, 0.78] if not tall else [0.38, 0.09, 0.27, 0.81])
        g = gt[gt[:, 0] <= t]
        cur = g[-1, 1:4]
        ax.scatter(lm[:, 0], lm[:, 2], s=1, color="0.75", zorder=0)
        ax.plot(g[:, 1], g[:, 3], color=GREY, lw=6, solid_capstyle="round", zorder=2)
        k = np.searchsorted(wt, int(t * 1e9))
        for x, z in wpos[wt[min(k, len(wt) - 1)]]:
            ax.add_patch(plt.Circle((x, z), 0.25, color=ORANGE, alpha=0.85, zorder=3))
        if est is not None:
            # Each track's latest foot within the last 0.5 s.
            now_ns = int(t * 1e9)
            lo = np.searchsorted(est_t, now_ns - 500_000_000)
            hi = np.searchsorted(est_t, now_ns, side="right")
            latest = {}
            for stamp in est_t[lo:hi]:
                for track, x, z in est[stamp]:
                    latest[track] = (x, z)
            for track, (x, z) in latest.items():
                ax.plot(x, z, "x", color=plt.cm.tab20(track % 20), ms=8, mew=2.2, zorder=4)
                ax.text(x + 0.12, z + 0.12, str(track), fontsize=6, color="k", zorder=4)
        for times, poses, color in ((bt, bp, RED), (at, ap_, BLUE)):
            m = times <= t
            if m.any():
                ax.plot(poses[m, 0], poses[m, 2], color=color, lw=1.8, zorder=4)
                last = poses[m][-1]
                if abs(last[0] - cur[0]) > half or abs(last[2] - cur[2]) > half:
                    direction = (last - cur)[[0, 2]]
                    edge = cur[[0, 2]] + direction / np.abs(direction).max() * half * 0.92
                    ax.annotate("", xy=edge, xytext=cur[[0, 2]],
                                arrowprops={"arrowstyle": "-|>", "color": color, "lw": 2}, zorder=5)
                else:
                    ax.plot(last[0], last[2], "o", color=color, ms=7, zorder=5)
        if len(g) > 20:
            heading = g[-1, [1, 3]] - g[-20, [1, 3]]
            if np.linalg.norm(heading) > 1e-3:
                heading = heading / np.linalg.norm(heading) * 0.6
                ax.annotate("", xy=cur[[0, 2]] + heading, xytext=cur[[0, 2]],
                            arrowprops={"arrowstyle": "-|>", "color": "k", "lw": 1.5}, zorder=6)
        ax.plot(cur[0], cur[2], "ko", ms=5, zorder=6)
        ax.set_xlim(cur[0] - half, cur[0] + half)
        ax.set_ylim(cur[2] - half, cur[2] + half)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7)
        ax.set_title(f"top view, {args.window_m:.0f} m around the robot", fontsize=10)
        handles = [
            plt.Line2D([], [], color=GREY, lw=6, label="ground truth"),
            plt.Line2D([], [], color=RED, lw=2, label=BEFORE),
            plt.Line2D([], [], color=BLUE, lw=2, label=AFTER),
            plt.Line2D([], [], color=ORANGE, marker="o", lw=0, label="people (truth)"),
        ] + ([plt.Line2D([], [], color="k", marker="x", lw=0, label="people tracked online (visloc_people_node)")]
             if est is not None else []) + [
            plt.Line2D([], [], color="0.7", marker=".", lw=0, label="map landmarks"),
        ]
        ax.legend(handles=handles, fontsize=6.5, loc="upper left", framealpha=0.9)

        # Error over time.
        ax_e = fig.add_axes([0.71, 0.50, 0.27, 0.40] if tall else [0.71, 0.14, 0.27, 0.74])
        short = args.before_short or ("VIO alone" if args.before_is_vio else "before")
        for times, err, color, name in ((bt, be, RED, short), (at, ae, BLUE, "now")):
            m = times <= t
            ax_e.plot(times[m], np.maximum(err[m], 1e-3), color=color, lw=1.8)
            if m.any():
                e = err[m][-1]
                text = (f"{100 * e:.1f} cm" if e < 0.1 else f"{100 * e:.0f} cm") if e < 1 else (f"{e:.1f} m" if e < 100 else f"{e / 1000:.1f} km")
                ax_e.text(0.98, 0.93 if color == RED else 0.83, f"{name}: {text}", color=color,
                          transform=ax_e.transAxes, ha="right", fontsize=9, weight="bold")
            else:
                ax_e.text(0.98, 0.93 if color == RED else 0.83, f"{name}: no map pose yet",
                          color=color, transform=ax_e.transAxes, ha="right", fontsize=9)
        ax_e.set_yscale("log")
        ax_e.set_ylim(5e-3, 1e4)
        ax_e.set_xlim(args.start_s, t_end)
        ax_e.axvline(t, color="0.5", lw=0.8)
        ax_e.axhspan(5e-3, 0.05, color=BLUE, alpha=0.06)
        ax_e.set_yticks([0.01, 0.1, 1, 10, 100, 1000, 10000])
        ax_e.set_yticklabels(["1 cm", "10 cm", "1 m", "10 m", "100 m", "1 km", "10 km"], fontsize=7)
        ax_e.tick_params(axis="x", labelsize=7)
        if not tall:
            ax_e.set_xlabel("time (s)", fontsize=8)
        ax_e.set_title("map pose error vs ground truth", fontsize=10)
        if tall:
            ax_f = fig.add_axes([0.71, 0.09, 0.27, 0.30])
            ft, fi, fc = fixes
            m = ft <= t
            used = m & np.isin(fc, ["accepted", "initialized", "reset"])
            other = m & ~used & (fi > 0)
            ax_f.scatter(ft[other], fi[other], s=3, color="0.6", label="fix not used")
            ax_f.scatter(ft[used], fi[used], s=3, color=RED, label="fix used")
            ax_f.set_xlim(args.start_s, t_end)
            ax_f.set_ylim(0, max(120, fi.max() * 1.05))
            ax_f.axvline(t, color="0.5", lw=0.8)
            ax_f.set_ylabel("map inliers", fontsize=7)
            ax_f.tick_params(labelsize=7)
            ax_f.set_xlabel("time (s)", fontsize=8)
            recent = used & (ft > t - 2.0)
            ax_f.set_title(f"map matching, camera only: {recent.sum() / 2.0:.1f} fixes/s used",
                           fontsize=9)
            if cover is not None:
                ax_c = ax_f.twinx()
                cm = cover[0] <= t
                ax_c.fill_between(cover[0][cm], cover[1][cm], color=ORANGE, alpha=0.25, lw=0)
                ax_c.set_ylim(0, 100)
                ax_c.set_ylabel("people's boxes, % of image", fontsize=7, color=ORANGE)
                ax_c.tick_params(labelsize=7, colors=ORANGE)
            ax_f.legend(fontsize=6, loc="upper left", markerscale=2, framealpha=0.8)
        fig.canvas.draw()
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
        plt.close(fig)
    # One palette for every frame, from a few frames spread over the run.
    sample = Image.new("RGB", (images[0].width, images[0].height * 4))
    for k, index in enumerate(np.linspace(0, len(images) - 1, 4).astype(int)):
        sample.paste(images[index], (0, k * images[0].height))
    palette = sample.quantize(colors=160, method=Image.Quantize.MEDIANCUT)
    images = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    images[0].save(args.out, save_all=True, append_images=images[1:],
                   duration=int(1000 / args.fps), loop=0, optimize=True)
    print(f"{len(images)} frames -> {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
