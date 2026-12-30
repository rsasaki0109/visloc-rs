#!/usr/bin/env python3
"""MP4 or GIF: two runs of a robot localizing in a crowd, from its first frame.

Two offline runs of basalt_euroc_localize_demo on one RNE query (example 113,
drjohnson_crowd64) from its first frame, by default camera, IMU and wheels
fused, and the same with --vio-wheel-velocity; name others with --title,
--without-label and --with-label. Left: the robot's camera. Middle: a top view
with the people. Right: both map poses' error now. Below, on a log scale: the
map poses' error (solid) and the VIO's (dotted, aligned at the first frame).
The share of the image the people cover is from their silhouettes
(mav0/cam0_mask). With --overview, the same episode filmed from a point in the
room (RNE_OVERVIEW) goes beside the robot's camera, and the rest below them.

    python3 scripts/make_crowd_start_video.py --query WORK/in64 \\
        --map-slam WORK/map_slam/trajectory_online.tum --map-gt WORK/map/gt_s.tum \\
        --without WORK/runs/fused --with WORK/runs/wheel_velocity --out crowd64.mp4

Map poses go to the ground-truth frame through the map's own SLAM run, so
nothing is fitted to the poses shown. Needs ffmpeg on the PATH.
"""
import argparse
import csv
import subprocess
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

RED, BLUE, ORANGE, BG = "#ff5a5f", "#4aa8ff", "#ffa94d", "#111"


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


def rotation(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def distance(cm):
    if cm >= 1e5:
        return f"{cm / 1e5:.1f} km"
    return f"{cm / 100:.0f} m" if cm >= 1000 else f"{cm:.{0 if cm >= 10 else 1}f} cm"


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
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # a run without a map pose: an empty file
            rows = np.loadtxt(folder / "trajectory_map.tum", comments="#", ndmin=2).reshape(-1, 8)
        pose = (r @ rows[:, 1:4].T).T + s
        err = 100.0 * np.linalg.norm(pose - at(gt, rows[:, 0]), axis=1)
        vio = np.loadtxt(folder / "trajectory_vio.tum", comments="#")
        first = gt[np.searchsorted(gt[:, 0], vio[0, 0] - 1e-3)]
        turn = rotation(first[4:8]) @ rotation(vio[0, 4:8]).T
        moved = (turn @ (vio[:, 1:4] - vio[0, 1:4]).T).T + first[1:4]
        drift = 100.0 * np.linalg.norm(moved - at(gt, vio[:, 0]), axis=1)
        runs.append((name, color, rows[:, 0], pose, err, vio[:, 0], drift))
    people = {}
    with (a.query / "people.csv").open() as stream:
        for x in csv.DictReader(stream):
            people.setdefault(int(x["timestamp_ns"]), []).append((float(x["x"]), float(x["z"])))
    return gt, runs, people


def draw(job):
    a, k, now, camera, overview, gt, runs, people, cover, top = job
    if overview:
        size, camera_at = (12.8, 9.0), [0.505, 0.415, 0.485, 0.52]
        map_at, numbers_at, error_at = [0.03, 0.035, 0.2, 0.33], [0.25, 0.02, 0.215, 0.345], [0.52, 0.07, 0.43, 0.275]
    else:
        size, camera_at = (12.8, 7.2), [0.01, 0.325, 0.455, 0.585]
        map_at, numbers_at, error_at = [0.485, 0.355, 0.275, 0.555], [0.775, 0.355, 0.215, 0.555], [0.05, 0.07, 0.895, 0.2]
    fig = plt.figure(figsize=size, dpi=100, facecolor=BG)
    fig.suptitle(a.title, color="w", fontsize=15, y=0.988 if overview else 0.978)
    if overview:
        ax = fig.add_axes([0.01, 0.415, 0.485, 0.52])
        ax.imshow(Image.open(overview).convert("RGB"))
        ax.axis("off")
        ax.set_title("the room at that moment (the robot is not drawn)", color="#ccc", fontsize=10, pad=3)
    ax = fig.add_axes(camera_at)
    ax.imshow(Image.open(camera).convert("RGB"))
    ax.axis("off")
    ax.set_title(f"robot camera   t = {now:4.1f} s", color="#ccc", fontsize=10, pad=3)

    ax = fig.add_axes(map_at, facecolor=BG)
    m = gt[:, 0] <= now
    ax.plot(gt[m, 1], gt[m, 3], color="#aaa", lw=7, alpha=0.45, solid_capstyle="round")
    for x, z in people:
        ax.add_patch(plt.Circle((x, z), 0.2, color=ORANGE, alpha=0.8, lw=0))
    for _, color, t, p, *_ in runs:
        m = t <= now
        if m.any():
            ax.plot(p[m, 0], p[m, 2], color=color, lw=2)
            ax.plot(p[m][-1, 0], p[m][-1, 2], "o", color=color, ms=8, mec="w", mew=0.8, zorder=5)
    ax.set_xlim(top[0], top[1])
    ax.set_ylim(top[2], top[3])
    ax.set_aspect("equal")
    ax.set_title(f"{len(people)} people, true path grey" if overview
                 else f"from above: {len(people)} people, ground truth in grey", color="#ccc", fontsize=10, pad=3)

    ax_n = fig.add_axes(numbers_at, facecolor=BG)
    ax_n.axis("off")
    ax_n.set_title("map pose error now (worst so far)", color="#ccc", fontsize=10, pad=3)
    for y, (name, color, t, _, err, vio_t, drift) in zip((0.76, 0.36), runs):
        m = t <= now
        text = distance(err[m][-1]) if m.any() else "no pose yet"
        note = f"worst {distance(err[m].max())}" if m.any() else ""
        v = drift[max(np.searchsorted(vio_t, now + 1e-3) - 1, 0)]
        ax_n.text(0.02, y + 0.14, name, color=color, fontsize=11, transform=ax_n.transAxes)
        ax_n.text(0.02, y, text, color=color, fontsize=28, weight="bold", transform=ax_n.transAxes)
        ax_n.text(0.02, y - 0.09, f"its VIO: {distance(v)} off", color=color, fontsize=11,
                  transform=ax_n.transAxes)
        ax_n.text(0.98, y, note, color=color, fontsize=11, ha="right", transform=ax_n.transAxes)
    share = cover[1][np.searchsorted(cover[0], now).clip(0, len(cover[0]) - 1)]
    ax_n.text(0.02, 0.04, f"people cover {share:.0f}% of the image", color=ORANGE, fontsize=12,
              transform=ax_n.transAxes)

    ax_e = fig.add_axes(error_at, facecolor=BG)
    ax_c = ax_e.twinx()
    ax_c.set_facecolor(BG)
    m = cover[0] <= now
    ax_c.fill_between(cover[0][m], cover[1][m], color=ORANGE, alpha=0.2, lw=0)
    ax_c.set_ylim(0, 100)
    ax_c.set_ylabel("image covered by people (%)", color=ORANGE, fontsize=9)
    for _, color, t, _, err, vio_t, drift in runs:
        m = t <= now
        ax_e.plot(t[m], err[m], color=color, lw=2.4)
        m = vio_t <= now
        ax_e.plot(vio_t[m], np.maximum(drift[m], 0.1), color=color, lw=1.4, ls=":")
    ax_e.set_zorder(ax_c.get_zorder() + 1)
    ax_e.patch.set_visible(False)
    ax_c.patch.set_visible(True)
    ax_e.set_xlim(a.start_s, cover[0][-1])
    ax_e.set_yscale("log")
    ax_e.set_ylim(0.3, 1e6)
    ax_e.set_yticks([1, 100, 1e5], ["1 cm", "1 m", "1 km"])
    ax_e.minorticks_off()
    ax_e.set_ylabel("error", color="#bbb", fontsize=9)
    ax_e.set_xlabel("time (s)", color="#bbb", fontsize=9)
    ax_e.set_title("error, log scale: map pose (solid), its VIO (dotted)" if overview
                   else "error over time, log scale: map pose (solid), the VIO behind it (dotted)",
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
    ap.add_argument("--overview", type=Path, help="the episode's RNE_OVERVIEW recording")
    ap.add_argument("--map-slam", type=Path, required=True)
    ap.add_argument("--map-gt", type=Path, required=True)
    ap.add_argument("--without", type=Path, required=True, help="run directory without wheel speed in the VIO")
    ap.add_argument("--with", dest="with_", type=Path, required=True, help="run directory with it")
    ap.add_argument("--without-label", default="camera, IMU, wheels fused")
    ap.add_argument("--with-label", default="+ wheel speed inside the VIO")
    ap.add_argument("--title", default="Localizing among 64 people (RNE simulation)")
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--start-s", type=float, default=0.0)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only-s", type=float, help="write this one moment as a PNG to --out")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    gt, runs, people = load(a)
    with ProcessPoolExecutor(a.jobs) as pool:
        cover = np.array(sorted(pool.map(coverage, (a.query / "mav0/cam0_mask").glob("*.png"), chunksize=16))).T
        for name, _, _, _, err, _, drift in runs:
            score = f"RMSE {np.sqrt((err ** 2).mean()):.1f} max {err.max():.1f} cm" if len(err) else "none"
            print(f"{name}: {len(err)} map poses, {score}; VIO up to {distance(drift.max())} off")
        stamps = {n: np.array(sorted(int(f.stem) for f in (a.query / n).glob("*.png")))
                  for n in ("preview_rgb/cam0",)}
        if a.overview:
            stamps["preview_fixed"] = np.array(sorted(int(f.stem) for f in (a.overview / "preview_fixed").glob("*.png")))
        people_t = np.array(sorted(people))
        everyone = np.vstack([np.array(v) for v in people.values()])
        lo, hi = everyone.min(0) - 0.3, everyone.max(0) + 0.3
        top = (lo[0], hi[0], lo[1], hi[1])

        def latest(folder, now, root=a.query):
            s = stamps[folder]
            return root / folder / f"{s[max(np.searchsorted(s, now * 1e9 + 1e6) - 1, 0)]}.png"

        with tempfile.TemporaryDirectory() as tmp:
            times = [a.only_s] if a.only_s is not None else np.arange(a.start_s, cover[0][-1], a.speed / a.fps)
            jobs = []
            for k, now in enumerate(times):
                crowd = people[people_t[max(np.searchsorted(people_t, now * 1e9 + 1e6) - 1, 0)]]
                out = str(a.out) if a.only_s is not None else f"{tmp}/{k:05d}.png"
                jobs.append((a, out, now, latest("preview_rgb/cam0", now),
                             a.overview and latest("preview_fixed", now, a.overview), gt, runs, crowd, cover, top))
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
