#!/usr/bin/env python3
"""Packs a recording for the page's example (web/demo).

    make_demo.py --video-frames rgb/ --prefix csv/office --frames 2400

`--prefix` names the CSVs of `examples/objects_room_map.rs` (.poses, .tracks,
.boxes). Writes office.json, office.bin (tracks, see web/replay.js) and
office.mp4 (needs ffmpeg) unless it is there.
"""
import argparse
import json
import pathlib
import subprocess
import tempfile

import numpy as np

a = argparse.ArgumentParser()
a.add_argument("--video-frames", required=True)
a.add_argument("--prefix", required=True)
a.add_argument("--frames", type=int, default=2400)
a.add_argument("--fps", type=float, default=30)
a.add_argument("--every", type=int, default=5, help="of the tracked frames")
a.add_argument("--camera", default="535.4,539.2,320.1,247.6")
a.add_argument("--out", default=str(pathlib.Path(__file__).parent.parent / "web/demo"))
o = a.parse_args()
out = pathlib.Path(o.out)


def table(name):
    rows = np.loadtxt(f"{o.prefix}.{name}", delimiter=",", skiprows=1)
    return rows[rows[:, 0] < o.frames]


poses, tracks, boxes = table("poses"), table("tracks"), table("boxes")
kept = np.arange(0, o.frames, o.every)
words = []
for f in kept:
    t = tracks[tracks[:, 0] == f]
    words += [len(t), *t[:, 1].astype(int), *np.round(t[:, 2:4] * 64).astype(int).ravel()]
np.array(words, dtype="<u2").tofile(out / "office.bin")
seen = {}
for r in boxes[boxes[:, 0] % o.every == 0]:
    seen.setdefault(int(r[0]), []).extend([int(r[1]), round(r[2], 2), *np.round(r[3:]).astype(int).tolist()])
fx, fy, cx, cy = map(float, o.camera.split(","))
(out / "office.json").write_text(json.dumps({
    "fps": o.fps,
    "every": o.every,
    "rig": {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "width": 640, "height": 480},
    "poses": [round(v, 4) for r in poses for v in (*r[4:8], *r[1:4])],
    "boxes": seen,
}, separators=(",", ":")))
if (out / "office.mp4").exists():
    raise SystemExit
with tempfile.TemporaryDirectory() as d:
    for i, f in enumerate(sorted(pathlib.Path(o.video_frames).glob("*.png"))[: o.frames]):
        (pathlib.Path(d) / f"{i:05}.png").symlink_to(f.resolve())
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(o.fps), "-i", f"{d}/%05d.png",
                    "-c:v", "libx264", "-preset", "slow", "-crf", "30", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(out / "office.mp4")], check=True)
