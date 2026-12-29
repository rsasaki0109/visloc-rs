#!/usr/bin/env python3
"""The page's demo (web/demo) from a store made by
scripts/store_map/make_test_store.py and its product boxes.

    python3 tools/make_demo.py --store store --boxes boxes.csv [--out web/demo]

`store.mp4` is the video; `store.json` has the frame times, the IMU samples
and the rig, as bindings/wasm's demo does, and `boxes`: per frame, x_min,
y_min, x_max, y_max of every box in the video's pixels.
"""
import argparse
import csv
import json
import struct
import subprocess
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--boxes", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).parents[1] / "web/demo")
    args = ap.parse_args()
    with open(args.store / "phone.vrec", "rb") as f:
        assert f.read(8) == b"VLOCREC2", "a recording of make_test_store.py is expected"
        header = json.loads(f.read(struct.unpack("<I", f.read(4))[0]))
        samples = list(struct.iter_unpack("<7d", f.read(56 * header["imu"])))
    names = sorted(p.name for p in (args.store / "frames").glob("*.jpg"))
    boxes = {n: [] for n in names}
    with open(args.boxes) as f:
        for row in csv.DictReader(f):
            boxes[row["frame"]] += [round(float(row[k])) for k in ("x_min", "y_min", "x_max", "y_max")]
    args.out.mkdir(parents=True, exist_ok=True)
    fps = 30
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(fps), "-i", str(args.store / "frames/%06d.jpg"),
                    "-c:v", "libx264", "-crf", "25", "-preset", "slow", "-pix_fmt", "yuv420p", "-g", "60",
                    "-movflags", "+faststart", str(args.out / "store.mp4")], check=True)
    # Times in seconds from the first IMU sample.
    start = samples[0][0]
    rig = {**header["rig"], "width": header["width"], "height": header["height"]}
    doc = {
        "fps": fps,
        "frameTimes": [round((t - start) / 1e9, 6) for t in header["frames"][:len(names)]],
        "imu": [[round((s[0] - start) / 1e9, 6), *(round(v, 5) for v in s[1:])] for s in samples],
        "rig": rig,
        "boxes": [boxes[n] for n in names],
    }
    (args.out / "store.json").write_text(json.dumps(doc, separators=(",", ":")))


if __name__ == "__main__":
    main()
