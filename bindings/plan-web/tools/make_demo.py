#!/usr/bin/env python3
"""The page's demo (web/demo) from a home made by
scripts/floor_plan/make_test_home.py and its disparity maps
(scripts/floor_plan/estimate_depth.py --every 5).

    python3 tools/make_demo.py --home home --depth depth.bin [--out web/demo]

`home.mp4` is the video; `home.json` has the frame times, the IMU samples and
the rig, as bindings/wasm's demo does; `depth.bin` is the maps' file, and
`check.jpg` the frame that depth-worker.js tries the network on.
"""
import argparse
import json
import shutil
import struct
import subprocess
from pathlib import Path

CHECK_FRAME = 172  # as in web/depth-worker.js


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--home", type=Path, required=True)
    ap.add_argument("--depth", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).parents[1] / "web/demo")
    args = ap.parse_args()
    with open(args.home / "phone.vrec", "rb") as f:
        assert f.read(8) == b"VLOCREC2", "a recording of make_test_home.py is expected"
        header = json.loads(f.read(struct.unpack("<I", f.read(4))[0]))
        samples = list(struct.iter_unpack("<7d", f.read(56 * header["imu"])))
    args.out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "30", "-i", str(args.home / "frames/%06d.jpg"),
                    "-c:v", "libx264", "-crf", "24", "-preset", "slow", "-pix_fmt", "yuv420p", "-g", "60",
                    "-movflags", "+faststart", str(args.out / "home.mp4")], check=True)
    start = samples[0][0]  # times in seconds from the first IMU sample
    doc = {
        "fps": 30,
        "frameTimes": [round((t - start) / 1e9, 6) for t in header["frames"]],
        "imu": [[round((s[0] - start) / 1e9, 6), *(round(v, 5) for v in s[1:])] for s in samples],
        "rig": {**header["rig"], "width": header["width"], "height": header["height"]},
    }
    (args.out / "home.json").write_text(json.dumps(doc, separators=(",", ":")))
    shutil.copy(args.depth, args.out / "depth.bin")
    shutil.copy(args.home / f"frames/{CHECK_FRAME:06d}.jpg", args.out / "check.jpg")


if __name__ == "__main__":
    main()
