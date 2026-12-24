#!/usr/bin/env python3
"""The page's demos (web/demo/home, web/demo/room) from a recording of
scripts/floor_plan/make_test_home.py or arkit_home.py and its disparity maps
(scripts/floor_plan/estimate_depth.py).

    python3 tools/make_demo.py --name home --home home --depth depth.bin
    python3 tools/make_demo.py --name room --home room --depth depth.bin \\
        --video 42446137 --frames 1780

`walk.mp4` is the video; `walk.json` has the frame times, the IMU samples and
the rig, as bindings/wasm's demo does; `depth.bin` is the maps' file. With
`--video`, of ARKitScenes, `walk.json` also has the real room's outline and
ARKit's path, to lay it on the plan. For the virtual home, `check.jpg` is the
frame that depth-worker.js tries the network on.
"""
import argparse
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

CHECK_FRAME = 172  # as in web/depth-worker.js
WEB_DEMO = Path(__file__).parents[1] / "web/demo"


def read_real(video, home, start):
    """The real room, metres, and ARKit's path as (seconds, x, y)."""
    sys.path.insert(0, str(Path(__file__).parents[3] / "scripts/floor_plan"))
    import cv2
    from score_plan import CELLS, read_room

    (room, _, low), times, path = read_room(video, home)
    fine = 8  # a contour runs through the outer cells' middles: make them small
    room = cv2.resize(room, None, fx=fine, fy=fine, interpolation=cv2.INTER_NEAREST)
    outlines, _ = cv2.findContours(room, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    largest = cv2.approxPolyDP(max(outlines, key=cv2.contourArea), 0.07 * CELLS * fine, True)[:, 0]
    return {
        "outline": [[round(float(v), 3) for v in (p + 0.5) / fine / CELLS + low] for p in largest],
        "path": [[round((t - start) / 1e9, 3), *(round(float(v), 3) for v in p)] for t, p in zip(times[::3], path[::3])],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", choices=["home", "room"], required=True)
    ap.add_argument("--home", type=Path, required=True, help="the recording's folder")
    ap.add_argument("--depth", type=Path, required=True)
    ap.add_argument("--video", help="its video_id, if it is of ARKitScenes")
    ap.add_argument("--frames", type=int, help="keep only the first ones")
    args = ap.parse_args()
    out = WEB_DEMO / args.name
    with open(args.home / "phone.vrec", "rb") as f:
        assert f.read(8) == b"VLOCREC2", "a phone.vrec is expected"
        header = json.loads(f.read(struct.unpack("<I", f.read(4))[0]))
        samples = list(struct.iter_unpack("<7d", f.read(56 * header["imu"])))
    frames = header["frames"][:args.frames]
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "30", "-i", str(args.home / "frames/%06d.jpg"),
                    "-frames:v", str(len(frames)), "-vf", "scale=540:-2", "-c:v", "libx264", "-crf", "24" if args.name == "home" else "29", "-preset", "slow", "-pix_fmt", "yuv420p", "-g", "60",
                    "-movflags", "+faststart", str(out / "walk.mp4")], check=True)
    start = samples[0][0]  # times in seconds from the first IMU sample
    doc = {
        "fps": 30,
        "frameTimes": [round((t - start) / 1e9, 6) for t in frames],
        "imu": [[round((s[0] - start) / 1e9, 6), *(round(v, 5) for v in s[1:])] for s in samples if s[0] < frames[-1] + 1e8],
        "rig": {**header["rig"], "width": header["width"], "height": header["height"]},
    }
    if args.video:
        doc["real"] = read_real(args.video, args.home, start)
    (out / "walk.json").write_text(json.dumps(doc, separators=(",", ":")))
    maps = args.depth.read_bytes()
    width, height, count = struct.unpack("<3I", maps[8:20])
    step = 4 + 2 * width * height
    maps = [maps[i:i + step] for i in range(20, 20 + count * step, step)]
    maps = [m for m in maps if struct.unpack("<I", m[:4])[0] < len(frames)]
    (out / "depth.bin").write_bytes(b"DEPTH1\0\0" + struct.pack("<3I", width, height, len(maps)) + b"".join(maps))
    if args.name == "home":
        shutil.copy(args.home / f"frames/{CHECK_FRAME:06d}.jpg", WEB_DEMO / "check.jpg")


if __name__ == "__main__":
    main()
