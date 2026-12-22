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
# Per home: rooms counter-clockwise, by the inner faces of the walls; doors and
# windows from, to, sill and lintel; the phone's keys, evenly spaced in time:
# x, y (m), heading and pitch (degrees). test_home.html furnishes them.
HOMES = {
    "two-rooms": {
        "seconds": 26.0,
        "ceiling": 2.4,
        "rooms": [
            {"name": "living", "outline": [[0, 0], [5.4, 0], [5.4, 3.8], [1.7, 3.8], [1.7, 2.9], [0, 2.9]]},
            {"name": "bedroom", "outline": [[5.52, 0], [8.6, 0], [8.6, 3.3], [5.52, 3.3]]},
        ],
        "doors": [{"from": [5.46, 2.2], "to": [5.46, 3.0], "bottom": 0, "top": 2.05, "rooms": [0, 1]}],
        "windows": [
            {"from": [1.4, 0], "to": [3.4, 0], "bottom": 0.75, "top": 2.05},
            {"from": [8.6, 1.0], "to": [8.6, 2.4], "bottom": 0.8, "top": 2.0},
        ],
        "walk": [
            (0.9, 1.5, 20, -6), (1.0, 1.4, -25, -6), (1.3, 1.6, -70, -5), (1.7, 1.9, -120, -6),
            (2.2, 1.9, -175, -6), (2.7, 1.7, -225, -5), (3.1, 1.6, -270, -5), (3.4, 1.6, -315, -6),
            (3.7, 1.9, -350, -6), (4.2, 2.4, -362, -5), (4.9, 2.6, -362, -5), (5.6, 2.62, -368, -5),
            (6.3, 2.4, -385, -5), (6.8, 2.1, -430, -6), (7.1, 1.8, -480, -6), (7.3, 1.6, -530, -6),
            (7.3, 1.5, -585, -6), (7.2, 1.5, -640, -6), (7.0, 1.6, -690, -6),
        ],
    },
    "corridor": {
        "seconds": 36.0,
        "ceiling": 2.5,
        "rooms": [
            {"name": "living", "outline": [[4.12, 0], [8.6, 0], [8.6, 4.4], [4.12, 4.4]]},
            {"name": "bedroom", "outline": [[0, 1.22], [3.0, 1.22], [3.0, 4.1], [0, 4.1]]},
            {"name": "corridor", "outline": [[0, 0], [4.0, 0], [4.0, 1.1], [0, 1.1]]},
        ],
        "doors": [
            {"from": [4.06, 0.15], "to": [4.06, 0.95], "bottom": 0, "top": 2.0, "rooms": [0, 2]},
            {"from": [1.5, 1.16], "to": [2.3, 1.16], "bottom": 0, "top": 2.0, "rooms": [1, 2]},
        ],
        "windows": [
            {"from": [5.2, 4.4], "to": [7.6, 4.4], "bottom": 0.1, "top": 2.1},
            {"from": [0, 2.0], "to": [0, 3.3], "bottom": 0.9, "top": 2.0},
        ],
        "walk": [
            (6.9, 2.9, 200, -5), (6.8, 2.8, 160, -5), (6.6, 2.6, 110, -5), (6.5, 2.4, 60, -6),
            (6.5, 2.2, 10, -6), (6.5, 2.0, -40, -5), (6.4, 1.8, -90, -5), (6.2, 1.6, -135, -6),
            (5.7, 1.2, -165, -6), (5.0, 0.7, -178, -5), (4.2, 0.55, -180, -5), (3.4, 0.55, -180, -4),
            (2.7, 0.55, -195, -5), (2.1, 0.65, -245, -5), (1.9, 1.2, -270, -5), (1.9, 1.9, -280, -5),
            (1.8, 2.4, -325, -6), (1.7, 2.6, -375, -6), (1.6, 2.7, -425, -6), (1.5, 2.6, -475, -6),
            (1.4, 2.5, -525, -6), (1.4, 2.4, -575, -6), (1.5, 2.4, -625, -6),
        ],
    },
}


class Walk(phone.Walk):
    def __init__(self, keys, seconds, rng):
        self.path = CubicSpline(np.linspace(self.STILL, seconds + 0.1, len(keys)), np.array(keys, float),
                                bc_type="clamped")
        self.shake = [(rng.uniform(0.3, 1.6), rng.uniform(0, 6.28), rng.uniform(0.3, 0.8)) for _ in range(12)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--three", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--home", choices=HOMES, default="two-rooms")
    ap.add_argument("--seconds", type=float, help="of the walk; the home has its own default")
    ap.add_argument("--only", type=int, nargs="*", help="render these frames only")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    work, frames = args.out / "scene", args.out / "frames"
    work.mkdir(parents=True, exist_ok=True)
    frames.mkdir(exist_ok=True)
    home = HOMES[args.home]
    args.seconds = args.seconds or home["seconds"]
    walk = Walk(home["walk"], args.seconds, random.Random(3))
    poses = [walk(i / FPS).tolist() for i in range(int(args.seconds * FPS))]
    scene = {"width": WIDTH, "height": HEIGHT, "focal": FOCAL, "fps": FPS, "poses": poses, "home": args.home,
             **{k: home[k] for k in ("ceiling", "rooms", "doors", "windows")}}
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
