#!/usr/bin/env python3
"""A virtual furnished home and a phone's walk through it: input with ground
truth for the floor plan.

    python3 scripts/floor_plan/make_test_home.py --three three.module.js --out home

Writes `frames/%06d.jpg`; `phone.vrec`, the grey frames with a simulated IMU,
for `replay` (bindings/wasm); and `truth.json`: the camera, its poses, and the
rooms' outlines, doors and windows. Metres, z up.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import CubicSpline

sys.path.insert(0, str(Path(__file__).parents[1] / "store_map"))
import make_test_store as phone  # noqa: E402
from browser import render  # noqa: E402

WIDTH, HEIGHT, FPS = 540, 960, 30
FOCAL = phone.FOCAL * WIDTH / phone.WIDTH
CEILING = 2.4
# Counter-clockwise, inner faces of the walls.
ROOMS = [
    {"name": "living", "outline": [[0, 0], [5.4, 0], [5.4, 3.8], [1.7, 3.8], [1.7, 2.9], [0, 2.9]]},
    {"name": "bedroom", "outline": [[5.52, 0], [8.6, 0], [8.6, 3.3], [5.52, 3.3]]},
]
# In a wall: from, to, sill and lintel.
DOORS = [{"from": [5.46, 2.2], "to": [5.46, 3.0], "bottom": 0, "top": 2.05, "rooms": [0, 1]}]
WINDOWS = [
    {"from": [1.4, 0], "to": [3.4, 0], "bottom": 0.75, "top": 2.05},
    {"from": [8.6, 1.0], "to": [8.6, 2.4], "bottom": 0.8, "top": 2.0},
]


class Walk(phone.Walk):
    def __init__(self, seconds, rng):
        # x, y (m), heading and pitch (degrees), evenly spaced in time.
        keys = [
            (0.9, 1.5, 20, -6), (1.0, 1.4, -25, -6), (1.3, 1.6, -70, -5), (1.7, 1.9, -120, -6),
            (2.2, 1.9, -175, -6), (2.7, 1.7, -225, -5), (3.1, 1.6, -270, -5), (3.4, 1.6, -315, -6),
            (3.7, 1.9, -350, -6), (4.2, 2.4, -362, -5), (4.9, 2.6, -362, -5), (5.6, 2.62, -368, -5),
            (6.3, 2.4, -385, -5), (6.8, 2.1, -430, -6), (7.1, 1.8, -480, -6), (7.3, 1.6, -530, -6),
            (7.3, 1.5, -585, -6), (7.2, 1.5, -640, -6), (7.0, 1.6, -690, -6),
        ]
        self.path = CubicSpline(np.linspace(self.STILL, seconds + 0.1, len(keys)), np.array(keys, float),
                                bc_type="clamped")
        self.shake = [(rng.uniform(0.3, 1.6), rng.uniform(0, 6.28), rng.uniform(0.3, 0.8)) for _ in range(12)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--three", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seconds", type=float, default=26.0)
    ap.add_argument("--only", type=int, nargs="*", help="render these frames only")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    work, frames = args.out / "scene", args.out / "frames"
    work.mkdir(parents=True, exist_ok=True)
    frames.mkdir(exist_ok=True)
    walk = Walk(args.seconds, random.Random(3))
    poses = [walk(i / FPS).tolist() for i in range(int(args.seconds * FPS))]
    scene = {"width": WIDTH, "height": HEIGHT, "focal": FOCAL, "fps": FPS, "poses": poses, "ceiling": CEILING,
             "rooms": ROOMS, "doors": DOORS, "windows": WINDOWS}
    (work / "scene.json").write_text(json.dumps(scene))
    (args.out / "truth.json").write_text(json.dumps(scene))
    noise = np.random.default_rng(1)

    def save(i, png):
        image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR).astype(np.float32)
        image += noise.normal(0, 2.0, image.shape[:2])[:, :, None]  # sensor noise
        cv2.imwrite(str(frames / f"{i:06d}.jpg"), image.clip(0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 92])

    render(Path(__file__).with_name("test_home.html"), work, args.three, (WIDTH, HEIGHT),
           args.only or range(len(poses)), save, args.workers)
    if not args.only:
        phone.WIDTH, phone.HEIGHT, phone.FOCAL = WIDTH, HEIGHT, FOCAL
        phone.write_recording(args.out / "phone.vrec", frames, len(poses),
                              phone.simulate_imu(walk, args.seconds, noise))


if __name__ == "__main__":
    main()
