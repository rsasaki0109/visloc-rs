#!/usr/bin/env python3
"""GIF or MP4: a companion walking alongside drags the VIO; a fixed mask fixes it.

Left: camera 0, the masked corner blurred and tinted red, the rest blurred
lightly so that no passer-by can be recognized. Right: the distance walked
over time (ground truth against both VIO runs), and a top-down strip. Each
VIO is put on the ground truth by one rigid fit over its first seconds,
so both start where the wearer did.

    python3 scripts/make_companion_mask_gif.py --query WORK/ic/cafe_exit \\
        --mask WORK/ic/cafe_exit_fixmask.png \\
        --unmasked WORK/ic/cafe_slam/trajectory_vio.tum \\
        --masked WORK/ic/cafe_vio_mask/trajectory_vio.tum \\
        --out docs/assets/companion_mask_incrowd.gif

Needs ffmpeg on the PATH (palette GIF, or H.264 for an .mp4 output).
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageFilter  # noqa: E402

RED, BLUE = "#d1495b", "#2e86de"


def read_tum(path):
    rows = np.loadtxt(path, comments="#", ndmin=2)
    stamps = rows[:, 0]
    if stamps[0] > 1e12:  # nanoseconds
        stamps = stamps / 1e9
    return stamps, rows[:, 1:4]


def rigid_fit(a, b):
    ma, mb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((b - mb).T @ (a - ma))
    d = np.eye(3)
    d[2, 2] = np.sign(np.linalg.det(u @ vt))
    r = u @ d @ vt
    return r, mb - r @ ma


def path_length(p):
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--query", type=Path, required=True, help="EuRoC-layout sequence")
    ap.add_argument("--mask", type=Path, required=True, help="camera-0 mask (nonzero = masked)")
    ap.add_argument("--unmasked", type=Path, required=True, help="VIO TUM, companion in view")
    ap.add_argument("--masked", type=Path, required=True, help="VIO TUM, companion masked")
    ap.add_argument("--out", type=Path, required=True, help=".gif or .mp4")
    ap.add_argument("--title", default='A companion walking alongside drags the VIO: InCrowd-VI "Cafe exit"')
    ap.add_argument("--speed", type=float, default=4.0, help="playback speed-up")
    ap.add_argument("--fps", type=float, default=15.0, help="output frame rate (GIF: --gif-fps)")
    ap.add_argument("--gif-fps", type=float, default=7.0)
    ap.add_argument("--gif-width", type=int, default=760)
    ap.add_argument("--align-s", type=float, default=10.0, help="rigid fit over the first this many s")
    ap.add_argument("--bystander-blur", type=float, default=2.5, help="blur radius (px) outside the mask")
    a = ap.parse_args()

    gt = np.loadtxt(a.query / "mav0/state_groundtruth_estimate0/data.csv", delimiter=",", comments="#")
    tg, pg = gt[:, 0] / 1e9, gt[:, 1:4]
    t0 = tg[0]

    runs = []
    for name, color, path in (("VIO, companion in view", RED, a.unmasked),
                              ("VIO, companion masked", BLUE, a.masked)):
        t, p = read_tum(path)
        first = t - t0 < a.align_s
        j = np.searchsorted(tg, t[first]).clip(0, len(tg) - 1)
        r, s = rigid_fit(p[first], pg[j])
        runs.append((name, color, t, (r @ p.T).T + s))

    mask = np.asarray(Image.open(a.mask).convert("L")) > 0
    cam_dir = a.query / "mav0/cam0/data"
    frames = sorted(cam_dir.glob("*.png"), key=lambda f: int(f.stem))
    frame_t = np.array([int(f.stem) for f in frames]) / 1e9

    # Turn the top-down view so the walk runs left to right.
    dxy = pg[-1, :2] - pg[0, :2]
    th = -np.arctan2(dxy[1], dxy[0])
    rz = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    flat = lambda p: (rz @ p[:, :2].T).T  # noqa: E731
    g2 = flat(pg)
    every = np.vstack([g2] + [flat(p) for *_, p in runs])
    lo, hi = every.min(0) - 3, every.max(0) + 3
    walked_gt = path_length(pg)
    walked = [path_length(p) for *_, p in runs]

    with tempfile.TemporaryDirectory() as tmp:
        count = int((tg[-1] - t0) / a.speed * a.fps)
        for k in range(count):
            now = t0 + k * a.speed / a.fps
            image = Image.open(frames[np.searchsorted(frame_t, now).clip(0, len(frames) - 1)]).convert("L")
            plain = np.asarray(image.filter(ImageFilter.GaussianBlur(a.bystander_blur)), dtype=np.float32)
            heavy = np.asarray(image.filter(ImageFilter.GaussianBlur(18)), dtype=np.float32)
            rgb = np.stack([plain] * 3, -1)
            tinted = np.stack([heavy * 0.55] * 3, -1)
            tinted[..., 0] += 70
            rgb[mask] = np.clip(tinted[mask], 0, 255)
            # Aria's camera 0 is mounted on its side.
            cam = Image.fromarray(rgb.astype(np.uint8)).rotate(-90, expand=True)

            fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#111")
            fig.suptitle(f"{a.title}   t = {now - t0:5.1f} s ({a.speed:.0f}x)", color="w", fontsize=13, y=0.975)
            ax0 = fig.add_axes([0.005, 0.03, 0.33, 0.86])
            ax0.imshow(cam)
            ax0.axis("off")
            ax0.set_title("camera 0 (red: masked; the companion\nwalks at the shoulder the whole way)",
                          color="w", fontsize=11)

            ax = fig.add_axes([0.41, 0.40, 0.57, 0.48], facecolor="#111")
            m = tg <= now
            ax.plot(tg[m] - t0, walked_gt[m], color="#aaa", lw=5, alpha=0.6,
                    label=f"ground truth: {walked_gt[m][-1] if m.any() else 0.0:5.1f} m")
            for (name, color, t, _), w in zip(runs, walked):
                m = t <= now
                if m.any():
                    ax.plot(t[m] - t0, w[m], color=color, lw=2.4, label=f"{name}: {w[m][-1]:5.1f} m")
                    ax.plot(t[m][-1] - t0, w[m][-1], "o", color=color, ms=7)
            ax.set_xlim(0, tg[-1] - t0)
            ax.set_ylim(0, walked_gt[-1] * 1.08)
            ax.set_ylabel("distance walked (m)", color="#bbb")
            ax.set_xlabel("time (s)", color="#bbb")
            ax.legend(loc="upper left", facecolor="#222", edgecolor="#444", labelcolor="w",
                      prop={"family": "monospace", "size": 10})

            ax2 = fig.add_axes([0.41, 0.06, 0.57, 0.22], facecolor="#111")
            m = tg <= now
            ax2.plot(g2[m, 0], g2[m, 1], color="#aaa", lw=5, alpha=0.6)
            for _, color, t, p in runs:
                q = flat(p[t <= now])
                if len(q):
                    ax2.plot(q[:, 0], q[:, 1], color=color, lw=2.2)
                    ax2.plot(*q[-1], "o", color=color, ms=6)
            ax2.set_xlim(lo[0], hi[0])
            ax2.set_ylim(lo[1], hi[1])
            ax2.set_aspect("equal")
            ax2.set_title("top-down (m), each VIO started on the truth", color="#bbb", fontsize=10)
            for axis in (ax, ax2):
                for spine in axis.spines.values():
                    spine.set_color("#555")
                axis.tick_params(colors="#888")
            fig.savefig(f"{tmp}/{k:05d}.png", facecolor=fig.get_facecolor())
            plt.close(fig)

        source = ["-framerate", f"{a.fps}", "-i", f"{tmp}/%05d.png"]
        if a.out.suffix == ".mp4":
            cmd = ["ffmpeg", "-loglevel", "error", "-y", *source, "-vf", "scale=1280:720,format=yuv420p",
                   "-c:v", "libx264", "-crf", "22", "-movflags", "+faststart", str(a.out)]
        else:
            cmd = ["ffmpeg", "-loglevel", "error", "-y", *source, "-vf",
                   f"fps={a.gif_fps},scale={a.gif_width}:-1:flags=lanczos,split[x][y];"
                   "[x]palettegen=max_colors=64[p];[y][p]paletteuse=dither=bayer:bayer_scale=4",
                   str(a.out)]
        subprocess.run(cmd, check=True)
    print(f"{count} frames -> {a.out}")


if __name__ == "__main__":
    main()
