#!/usr/bin/env python3
"""Render the landmarks demo GIF: a KITTI raw drive with the obstacle
candidates from the stereo pair, the ones the verifier accepts as trees or
poles, and where they fall on a map against the labelled landmarks.

    python3 scripts/render_landmarks_gif.py --euroc WORK/06/euroc \\
        --candidates candidates.csv --drive 06 \\
        --verdicts tree=tree.csv pole=pole.csv \\
        --landmarks WORK/06/landmarks.csv --out landmarks_06.gif

- **Top:** cam0 with every candidate box. A box the verifier accepts is
  coloured by its type and labelled with it (and the trunk's width at
  breast height when one was found); a rejected one is a thin grey box.
- **Bottom left:** a top view that follows the camera, heading up, with a
  ring every 10 m: the labelled landmarks as hollow rings and the accepted
  candidates of this frame as dots.
- **Bottom right:** the whole drive from above: the camera's path so far
  and every candidate accepted so far, over the labelled landmarks.

Inputs: `--euroc` is `kitti_raw_to_euroc.py`'s output (cam0 and
`gt_imu.tum`). `--candidates` is `evaluate_kitti_landmarks.py
--candidates`'s output (one row per candidate, with `drive`, `type`,
`timestamp_ns`, the box `u_min..v_max`, the footprint `x, y` and the
camera's `camera_x, camera_y`). Each `--verdicts TYPE=FILE` is
`objects_verifier_eval --predictions`' output for `--real-type TYPE`, one
row per candidate in the same order. Run it with `--causal` so that each
frame's verdict uses only the frames up to it, as a verifier running live
would. `--landmarks` is `semantic_kitti_landmarks.py`'s output.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = Path("/usr/share/fonts/opentype/inter")

CANVAS = (17, 17, 16)
SURFACE = (26, 26, 25)
GRID = (58, 58, 55)
MUTED = (128, 127, 120)
TEXT2 = (195, 194, 183)
TEXT = (240, 239, 236)
BLUE = (57, 135, 229)  # the camera
GREY_BOX = (110, 109, 104)
TYPE_COLORS = {"tree": (74, 178, 110), "pole": (230, 180, 60), "sign": (214, 102, 180)}
SS = 2  # supersampling of the map panels


def font(weight: str, size: int) -> ImageFont.FreeTypeFont:
    path = FONTS / f"Inter-{weight}.otf"
    if path.exists():
        return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size)


def dim(color: tuple[int, int, int], share: float) -> tuple[int, int, int]:
    return tuple(int(SURFACE[i] + (color[i] - SURFACE[i]) * share) for i in range(3))


def build_palette(grey_levels: int) -> Image.Image:
    """One palette for every frame: a grey ramp for the video and the
    interface's colours, each with a few steps towards the surface for the
    anti-aliased edges of text and dots."""
    colors = [tuple(round(255 * i / (grey_levels - 1)) for _ in range(3)) for i in range(grey_levels)]
    for c in (CANVAS, SURFACE, GRID, MUTED, TEXT2, TEXT, BLUE, GREY_BOX, *TYPE_COLORS.values()):
        colors += [dim(c, share) for share in (1.0, 0.75, 0.5, 0.35)]
    flat = [v for c in colors[:256] for v in c]
    flat += flat[:3] * (256 - len(flat) // 3)
    image = Image.new("P", (1, 1))
    image.putpalette(flat)
    return image


def load_tum(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Times (ns) and headings (rad, the body x axis in the world plane)."""
    times, headings = [], []
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        v = [float(x) for x in line.split()]
        qx, qy, qz, qw = v[4:8]
        # The rotation's first column, projected on the plane.
        x = 1 - 2 * (qy * qy + qz * qz)
        y = 2 * (qx * qy + qz * qw)
        times.append(int(round(v[0] * 1e9)) if v[0] < 1e12 else int(v[0]))
        headings.append(np.arctan2(y, x))
    return np.array(times), np.array(headings)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--euroc", required=True, type=Path)
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--drive", required=True)
    parser.add_argument("--verdicts", required=True, nargs="+", help="TYPE=FILE")
    parser.add_argument("--landmarks", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--title", default="SemanticKITTI 06 (KITTI raw 2011_09_30_drive_0020)")
    parser.add_argument("--start", type=float, default=0.0, help="seconds into the drive")
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--width", type=int, default=800)
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--grey-levels", type=int, default=24, help="grey levels for the video")
    parser.add_argument("--hold", type=float, default=2.5, help="seconds on the last frame")
    parser.add_argument("--range", type=float, default=30.0, help="metres ahead in the top view")
    parser.add_argument("--only", type=int, nargs="*", help="render these GIF frames to PNGs instead")
    args = parser.parse_args()

    rows = list(csv.DictReader(args.candidates.open()))
    verdicts: dict[str, list[dict[str, str]]] = {}
    for item in args.verdicts:
        kind, path = item.split("=", 1)
        verdicts[kind] = list(csv.DictReader(open(path)))
        if len(verdicts[kind]) != len(rows):
            raise SystemExit(f"{path}: {len(verdicts[kind])} rows, candidates have {len(rows)}")

    # Per frame: (box, footprint, accepted type or None, trunk width).
    frames: dict[int, list[tuple]] = {}
    cameras: dict[int, tuple[float, float]] = {}
    for i, r in enumerate(rows):
        if r["drive"] != args.drive:
            continue
        t = int(r["timestamp_ns"])
        best = None
        for kind, v in verdicts.items():
            if v[i]["accepted"] in ("1", "true"):
                p = float(v[i]["probability"])
                if best is None or p > best[1]:
                    best = (kind, p)
        box = tuple(float(r[k]) for k in ("u_min", "v_min", "u_max", "v_max"))
        width = float(r["trunk_width"]) if r.get("trunk_width") else None
        frames.setdefault(t, []).append(
            (box, (float(r["x"]), float(r["y"])), best[0] if best else None, width))
        cameras[t] = (float(r["camera_x"]), float(r["camera_y"]))
    times = sorted(frames)
    if not times:
        raise SystemExit(f"no candidates for drive {args.drive}")
    t0 = times[0]
    shown = [t for t in times if args.start <= (t - t0) * 1e-9 < args.start + args.seconds]

    landmarks = [(r["kind"], float(r["x"]), float(r["y"])) for r in csv.DictReader(args.landmarks.open())
                 if r["kind"] in verdicts]
    tum_times, headings = load_tum(args.euroc / "gt_imu.tum")
    images = {int(p.stem): p for p in (args.euroc / "mav0/cam0/data").glob("*.png")}
    image_times = np.array(sorted(images))

    def heading_at(t: int) -> float:
        return float(headings[np.abs(tum_times - t).argmin()])

    def image_at(t: int) -> Image.Image:
        nearest = int(image_times[np.abs(image_times - t).argmin()])
        return Image.open(images[nearest]).convert("RGB")

    width = args.width
    first = image_at(shown[0])
    scale = width / first.width
    cam_h = int(round(first.height * scale))
    header_h = 34
    panel_h = 300
    height = header_h + cam_h + panel_h
    half = width // 2

    # The map shows the stretch the GIF covers, with a margin.
    path_shown = np.array([cameras[t] for t in shown])
    lo, hi = path_shown.min(0) - 20, path_shown.max(0) + 20
    map_w, map_h = half - 20, panel_h - 50
    map_scale = min(map_w / (hi[0] - lo[0]), map_h / (hi[1] - lo[1]))

    def to_map(x: float, y: float) -> tuple[float, float]:
        mx = 10 + (x - lo[0]) * map_scale + (map_w - (hi[0] - lo[0]) * map_scale) / 2
        my = 26 + map_h - ((y - lo[1]) * map_scale + (map_h - (hi[1] - lo[1]) * map_scale) / 2)
        return mx * SS, my * SS

    title_font, label_font, small_font = font("SemiBold", 15), font("Medium", 12), font("Regular", 11)
    accepted_so_far: list[tuple[str, float, float]] = []
    counts: dict[str, int] = {k: 0 for k in verdicts}
    out_frames = []
    for n, t in enumerate(times):
        for box, foot, kind, _ in frames[t]:
            if kind:
                accepted_so_far.append((kind, *foot))
                counts[kind] += 1
        if t not in shown:
            continue
        index = shown.index(t)
        if args.only is not None and index not in args.only:
            continue
        # Bottom left: the top view, heading up, on its own panel.
        view = Image.new("RGB", (half * SS - SS, panel_h * SS), SURFACE)
        draw = ImageDraw.Draw(view)
        cx, cy = cameras[t]
        h = heading_at(t)
        view_scale = (panel_h - 60) / args.range
        origin = (half / 2, panel_h - 30)

        def to_view(x: float, y: float) -> tuple[float, float]:
            dx, dy = x - cx, y - cy
            ahead = dx * np.cos(h) + dy * np.sin(h)
            left = -dx * np.sin(h) + dy * np.cos(h)
            return (origin[0] - left * view_scale) * SS, (origin[1] - ahead * view_scale) * SS

        for r in range(10, int(args.range) + 1, 10):
            rr = r * view_scale * SS
            draw.arc([origin[0] * SS - rr, origin[1] * SS - rr, origin[0] * SS + rr, origin[1] * SS + rr],
                     180, 360, fill=GRID, width=SS)
        for kind, x, y in landmarks:
            px, py = to_view(x, y)
            r = 5 * SS
            draw.ellipse([px - r, py - r, px + r, py + r], outline=dim(TYPE_COLORS[kind], 0.6), width=SS)
        for _, (x, y), kind, _ in sorted(frames[t], key=lambda f: f[2] is not None):
            px, py = to_view(x, y)
            r = 3 * SS
            draw.ellipse([px - r, py - r, px + r, py + r], fill=TYPE_COLORS[kind] if kind else GREY_BOX)
        ox, oy = origin[0] * SS, origin[1] * SS
        draw.polygon([(ox, oy - 7 * SS), (ox - 5 * SS, oy + 4 * SS), (ox + 5 * SS, oy + 4 * SS)], fill=BLUE)

        # Bottom right: the drive so far, on its own panel.
        area = Image.new("RGB", (half * SS - SS, panel_h * SS), SURFACE)
        draw = ImageDraw.Draw(area)
        for kind, x, y in landmarks:
            px, py = to_map(x, y)
            draw.ellipse([px - 2 * SS, py - 2 * SS, px + 2 * SS, py + 2 * SS], fill=dim(TYPE_COLORS[kind], 0.35))
        path = [to_map(*cameras[s]) for s in times[: n + 1]]
        if len(path) > 1:
            draw.line(path, fill=BLUE, width=2 * SS)
        for kind, x, y in accepted_so_far:
            px, py = to_map(x, y)
            draw.ellipse([px - 1.5 * SS, py - 1.5 * SS, px + 1.5 * SS, py + 1.5 * SS], fill=TYPE_COLORS[kind])

        canvas = Image.new("RGB", (width, height), CANVAS)
        top = header_h + cam_h
        canvas.paste(view.resize((half - 1, panel_h), Image.LANCZOS), (0, top))
        canvas.paste(area.resize((half - 1, panel_h), Image.LANCZOS), (half + 1, top))
        draw = ImageDraw.Draw(canvas)

        # Top: the camera image and the boxes.
        frame = image_at(t).resize((width, cam_h), Image.LANCZOS)
        canvas.paste(frame, (0, header_h))
        for box, _, kind, trunk in sorted(frames[t], key=lambda f: f[2] is not None):
            u0, v0, u1, v1 = (c * scale for c in box)
            u0, u1 = max(u0, 0), min(u1, width - 1)
            v0, v1 = max(v0, 0) + header_h, min(v1, cam_h - 1) + header_h
            if kind is None:
                draw.rectangle([u0, v0, u1, v1], outline=GREY_BOX, width=1)
                continue
            color = TYPE_COLORS[kind]
            draw.rectangle([u0, v0, u1, v1], outline=color, width=2)
            label = kind if trunk is None or kind != "tree" else f"{kind} {trunk:.2f} m"
            tw = draw.textlength(label, font=label_font)
            ly = max(header_h, v0 - 16)
            draw.rectangle([u0, ly, u0 + tw + 6, ly + 15], fill=color)
            draw.text((u0 + 3, ly + 1), label, font=label_font, fill=CANVAS)

        # Header and panel captions.
        draw.text((10, 9), args.title, font=title_font, fill=TEXT)
        seconds = f"{(t - t0) * 1e-9:5.1f} s"
        draw.text((width - 10 - draw.textlength(seconds, font=title_font), 9), seconds, font=title_font, fill=TEXT2)
        py = header_h + cam_h + 8
        draw.text((10, py), "Top view, heading up (ring every 10 m)", font=small_font, fill=MUTED)
        draw.text((half + 10, py), "Accepted so far (dots) on the labelled landmarks (faint)", font=small_font, fill=MUTED)
        legend_y = height - 18
        x = 10
        for kind in verdicts:
            draw.ellipse([x, legend_y + 3, x + 8, legend_y + 11], fill=TYPE_COLORS[kind])
            text = f"{kind} ({counts[kind]} so far)"
            draw.text((x + 12, legend_y), text, font=small_font, fill=TEXT2)
            x += 20 + draw.textlength(text, font=small_font)
        draw.rectangle([x, legend_y + 3, x + 8, legend_y + 11], outline=GREY_BOX)
        draw.text((x + 12, legend_y), "rejected   ○ labelled   ▲ camera", font=small_font, fill=TEXT2)

        if args.only is not None:
            out = args.out.with_name(f"{args.out.stem}_{index:03d}.png")
            canvas.save(out)
            print(out)
        else:
            out_frames.append(canvas)

    if args.only is not None:
        return 0
    duration = int(1000 / args.fps)
    durations = [duration] * len(out_frames)
    durations[-1] = int(args.hold * 1000)
    palette = build_palette(args.grey_levels)
    frames_p = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in out_frames]
    frames_p[0].save(args.out, save_all=True, append_images=frames_p[1:], duration=durations, loop=0,
                     optimize=True, disposal=1)
    print(f"{args.out}: {len(out_frames)} frames, {args.out.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
