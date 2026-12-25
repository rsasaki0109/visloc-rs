#!/usr/bin/env python3
"""MP4 or GIF: 64 people fill the camera, and the wheels carry the map pose.

Two offline runs of basalt_euroc_localize_demo on one RNE query (example 113,
drjohnson_crowd64): camera and wheels fused, and the same with
--fusion-drop-vio-after-gap-s. Left: the robot's camera. Middle: a top
view with the people. Right and below: both map poses' error, now and over
time (the time past the gate since the last used map fix shaded), and the
share of the image the people cover (their silhouettes, mav0/cam0_mask).

    python3 scripts/make_fix_gap_gate_video.py --query WORK/in64 \\
        --map-slam WORK/map_slam/trajectory_online.tum --map-gt WORK/map/gt_s.tum \\
        --without WORK/runs/g0 --with WORK/runs/g2 --out crowd64_gate.mp4

Map poses go to the ground-truth frame through the map's own SLAM run, so
nothing is fitted to the poses shown. Needs ffmpeg on the PATH.
"""
import argparse
import csv
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

RED, BLUE, ORANGE, BG = "#ff5a5f", "#4aa8ff", "#ffa94d", "#111"
USED = ("accepted", "initialized", "reset")


def rigid_fit(a, b):
    ma, mb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((b - mb).T @ (a - ma))
    d = np.eye(3)
    d[2, 2] = np.sign(np.linalg.det(u @ vt))
    r = u @ d @ vt
    return r, mb - r @ ma


def at(gt, times):
    """Ground-truth positions interpolated at `times`."""
    return np.stack([np.interp(times, gt[:, 0], gt[:, k]) for k in (1, 2, 3)], 1)


def coverage(path):
    mask = np.asarray(Image.open(path).convert("L"))
    return int(path.stem) * 1e-9, 100.0 * (mask > 0).mean()


def load(a):
    gt = np.loadtxt(a.query / "gt_s.tum")
    map_gt = np.loadtxt(a.map_gt)
    slam = np.loadtxt(a.map_slam, comments="#")
    r, s = rigid_fit(slam[:, 1:4], at(map_gt, slam[:, 0]))
    runs = []
    for folder, color, name in ((a.without, RED, a.without_label), (a.with_, BLUE, a.with_label)):
        rows = np.loadtxt(folder / "trajectory_map.tum", comments="#")
        pose = (r @ rows[:, 1:4].T).T + s
        err = 100.0 * np.linalg.norm(pose - at(gt, rows[:, 0]), axis=1)
        runs.append((name, color, rows[:, 0], pose, err))
    with (a.with_ / "per_frame.csv").open() as stream:
        fixes = np.array([int(x["timestamp_ns"]) * 1e-9 for x in csv.DictReader(stream)
                          if x["correction"] in USED])
    people = {}
    with (a.query / "people.csv").open() as stream:
        for x in csv.DictReader(stream):
            people.setdefault(int(x["timestamp_ns"]), []).append((float(x["x"]), float(x["z"])))
    return gt, runs, fixes, people


def draw(job):
    a, k, now, camera, gt, runs, gaps, people, cover, top = job
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=BG)
    fig.suptitle(a.title, color="w", fontsize=15, y=0.978)
    ax = fig.add_axes([0.01, 0.325, 0.455, 0.585])
    ax.imshow(Image.open(camera).convert("RGB"))
    ax.axis("off")
    ax.set_title(f"robot camera   t = {now:4.1f} s", color="#ccc", fontsize=10, pad=3)

    ax = fig.add_axes([0.485, 0.355, 0.275, 0.555], facecolor=BG)
    m = gt[:, 0] <= now
    ax.plot(gt[m, 1], gt[m, 3], color="#aaa", lw=7, alpha=0.45, solid_capstyle="round")
    for x, z in people:
        ax.add_patch(plt.Circle((x, z), 0.2, color=ORANGE, alpha=0.8, lw=0))
    for _, color, t, p, _ in runs:
        m = t <= now
        if m.any():
            ax.plot(p[m, 0], p[m, 2], color=color, lw=2)
            ax.plot(p[m][-1, 0], p[m][-1, 2], "o", color=color, ms=8, mec="w", mew=0.8, zorder=5)
    ax.set_xlim(top[0], top[1])
    ax.set_ylim(top[2], top[3])
    ax.set_aspect("equal")
    ax.set_title(f"from above: {len(people)} people, ground truth in grey", color="#ccc", fontsize=10, pad=3)

    ax_n = fig.add_axes([0.775, 0.355, 0.215, 0.555], facecolor=BG)
    ax_n.axis("off")
    ax_n.set_title("map pose error now (worst so far)", color="#ccc", fontsize=10, pad=3)
    for y, (name, color, t, _, err) in zip((0.76, 0.40), runs):
        m = t <= now
        text = f"{err[m][-1]:.{0 if err[m][-1] >= 10 else 1}f} cm" if m.any() else "-"
        worst = f"worst {err[m].max():.0f} cm" if m.any() else ""
        ax_n.text(0.02, y + 0.13, name, color=color, fontsize=11, transform=ax_n.transAxes)
        ax_n.text(0.02, y - 0.06, text, color=color, fontsize=32, weight="bold", transform=ax_n.transAxes)
        ax_n.text(0.98, y - 0.06, worst, color=color, fontsize=12, ha="right", transform=ax_n.transAxes)
    blind = any(lo <= now <= hi for lo, hi in gaps)
    share = cover[1][np.searchsorted(cover[0], now).clip(0, len(cover[0]) - 1)]
    ax_n.text(0.02, 0.10, f"people cover {share:.0f}% of the image", color=ORANGE, fontsize=12,
              transform=ax_n.transAxes)
    ax_n.text(0.02, 0.01, "no map fix: the camera is blind" if blind else "map fixes coming in",
              color="w" if blind else "#888", fontsize=12, weight="bold" if blind else "normal",
              transform=ax_n.transAxes)

    ax_e = fig.add_axes([0.05, 0.07, 0.895, 0.2], facecolor=BG)
    for lo, hi in gaps:
        if now >= lo:
            ax_e.axvspan(lo, min(hi, now), color="w", alpha=0.13, lw=0)
    ax_c = ax_e.twinx()
    ax_c.set_facecolor(BG)
    m = cover[0] <= now
    ax_c.fill_between(cover[0][m], cover[1][m], color=ORANGE, alpha=0.2, lw=0)
    ax_c.set_ylim(0, 100)
    ax_c.set_ylabel("image covered by people (%)", color=ORANGE, fontsize=9)
    peak = max(err.max() for *_, err in runs)
    for _, color, t, _, err in runs:
        m = t <= now
        ax_e.plot(t[m], err[m], color=color, lw=2.2)
    ax_e.set_zorder(ax_c.get_zorder() + 1)
    ax_e.patch.set_visible(False)
    ax_c.patch.set_visible(True)
    ax_e.set_xlim(a.start_s, cover[0][-1])
    ax_e.set_ylim(0, peak * 1.1)
    ax_e.set_ylabel("map pose error (cm)", color="#bbb", fontsize=9)
    ax_e.set_xlabel("time (s)", color="#bbb", fontsize=9)
    ax_e.set_title(f"error over time (light band: over {a.gap_s:.0f} s since the last map fix)",
                   color="#ccc", fontsize=10, pad=4)
    for axis in (ax, ax_e, ax_c):
        for spine in axis.spines.values():
            spine.set_color("#555")
        axis.tick_params(colors="#888", labelsize=8)
    fig.savefig(k, facecolor=BG)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--query", type=Path, required=True)
    ap.add_argument("--map-slam", type=Path, required=True)
    ap.add_argument("--map-gt", type=Path, required=True)
    ap.add_argument("--without", type=Path, required=True, help="run directory without the gate")
    ap.add_argument("--with", dest="with_", type=Path, required=True, help="run directory with it")
    ap.add_argument("--without-label", default="camera + wheels fused")
    ap.add_argument("--with-label", default="+ VIO left out while blind")
    ap.add_argument("--gap-s", type=float, default=2.0)
    ap.add_argument("--title", default="64 people in one room (RNE simulation): when they fill the view, the wheels carry the pose")
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--start-s", type=float, default=6.7)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only-s", type=float, help="write this one moment as a PNG to --out")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    gt, runs, fixes, people = load(a)
    with ProcessPoolExecutor(a.jobs) as pool:
        cover = np.array(sorted(pool.map(coverage, (a.query / "mav0/cam0_mask").glob("*.png"), chunksize=16))).T
        edges = np.append(fixes, cover[0][-1])
        gaps = [(x + a.gap_s, y) for x, y in zip(edges[:-1], edges[1:]) if y - x > a.gap_s]
        print("used-fix gaps past the gate (s):", [(round(float(x), 1), round(float(y), 1)) for x, y in gaps])
        for name, _, _, _, err in runs:
            print(f"{name}: {len(err)} poses, RMSE {np.sqrt((err ** 2).mean()):.1f} max {err.max():.1f} cm")
        stamps = {n: np.array(sorted(int(f.stem) for f in (a.query / n).glob("*.png")))
                  for n in ("preview_rgb/cam0",)}
        people_t = np.array(sorted(people))
        everyone = np.vstack([np.array(v) for v in people.values()])
        lo, hi = everyone.min(0) - 0.3, everyone.max(0) + 0.3
        top = (lo[0], hi[0], lo[1], hi[1])

        def latest(folder, now):
            s = stamps[folder]
            return a.query / folder / f"{s[max(np.searchsorted(s, now * 1e9 + 1e6) - 1, 0)]}.png"

        with tempfile.TemporaryDirectory() as tmp:
            times = [a.only_s] if a.only_s is not None else np.arange(a.start_s, cover[0][-1], a.speed / a.fps)
            jobs = []
            for k, now in enumerate(times):
                crowd = people[people_t[max(np.searchsorted(people_t, now * 1e9 + 1e6) - 1, 0)]]
                out = str(a.out) if a.only_s is not None else f"{tmp}/{k:05d}.png"
                jobs.append((a, out, now, latest("preview_rgb/cam0", now),
                             gt, runs, gaps, crowd, cover, top))
            list(pool.map(draw, jobs, chunksize=4))
            if a.only_s is None:
                source = ["ffmpeg", "-loglevel", "error", "-y", "-framerate", f"{a.fps}", "-i", f"{tmp}/%05d.png"]
                tail = (["-vf", "format=yuv420p", "-c:v", "libx264", "-crf", "20", "-movflags", "+faststart"]
                        if a.out.suffix == ".mp4" else
                        ["-vf", "fps=6,scale=800:-1:flags=lanczos,split[x][y];[x]palettegen=max_colors=96[p];"
                                "[y][p]paletteuse=dither=bayer:bayer_scale=4"])
                subprocess.run([*source, *tail, str(a.out)], check=True)
    print(f"{len(times)} frames -> {a.out}")


if __name__ == "__main__":
    main()
