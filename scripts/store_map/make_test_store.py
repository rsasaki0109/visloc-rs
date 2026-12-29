#!/usr/bin/env python3
"""A virtual store with real product pictures, and a phone's walk through it:
input with ground truth for the store map (docs/store_map.md).

    python3 scripts/store_map/make_test_store.py --photos sku/img --annotations sku/annotations.json \
        --three three.module.js --out store

The products are cut out of shelf photos by their COCO boxes, such as
https://huggingface.co/datasets/shelfwise-by-form/SKUs_on_shelves_PL (CC BY
4.0), and stand on simple shelves. Writes `frames/%06d.jpg`; `phone.vrec`,
the grey frames with a simulated IMU, for `replay` (bindings/wasm); and
`truth.json`: the camera, its poses, the shelf fronts and every product's
rectangle.
Metres, z up. `--three` is three.js's `build/three.module.js`, with
`three.core.js` next to it.
"""
import argparse
import json
import math
import random
import struct
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import CubicSpline

from browser import render

WIDTH, HEIGHT, FPS = 720, 1280, 30
FOCAL = 931.0  # a phone's main camera (26 mm equivalent), held upright

# Shelf runs: left end of the front as seen from the aisle, direction of the
# front to the right, length.
RUNS = [
    {"name": "wall", "start": (0.0, -0.95), "yaw": 180.0, "length": 6.0, "flip": True},
    {"name": "island south", "start": (0.6, 0.95), "yaw": 0.0, "length": 4.8},
    {"name": "end", "start": (8.0, 4.0), "yaw": -90.0, "length": 4.6},
    {"name": "island north", "start": (5.4, 1.95), "yaw": 180.0, "length": 4.8},
    {"name": "far wall", "start": (0.6, 3.9), "yaw": 0.0, "length": 5.2},
]
BOARDS = [0.14, 0.47, 0.80, 1.13, 1.46]
DEPTH = 0.45


def cut_products(photos, annotations, out, rng):
    """Upright, sharp cut-outs, grouped by photo and product."""
    a = json.loads(Path(annotations).read_text())
    names = {i["id"]: i["file_name"] for i in a["images"]}
    boxes = {}
    for x in a["annotations"]:
        boxes.setdefault(x["image_id"], []).append(x)
    groups = []
    for image_id, name in sorted(names.items()):
        path = Path(photos) / name
        if not path.exists():
            continue
        image = cv2.imread(str(path))
        by_product = {}
        for x in boxes.get(image_id, []):
            u, v, w, h = (int(round(t)) for t in x["bbox"])
            if h < 180 or not 0.25 < w / h < 1.3 or u < 2 or v < 2 \
                    or u + w > image.shape[1] - 2 or v + h > image.shape[0] - 2:
                continue
            crop = image[v:v + h, u:u + w]
            grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            if grey.mean() < 60 or cv2.Laplacian(cv2.resize(grey, (128, 160)), cv2.CV_64F).var() < 250:
                continue
            by_product.setdefault(x["category_id"], []).append(crop)
        for crops in by_product.values():
            files = []
            for crop in crops[:3]:
                s = min(1.0, 420 / crop.shape[0])
                file = f"products/{sum(len(g) for g in groups) + len(files):04d}.jpg"
                cv2.imwrite(str(out / file), cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA),
                            [cv2.IMWRITE_JPEG_QUALITY, 93])
                b, g, r = crop.reshape(-1, 3).mean(0)
                files.append({"file": file, "aspect": crop.shape[1] / crop.shape[0],
                              "color": f"rgb({r * .6:.0f},{g * .6:.0f},{b * .6:.0f})"})
            groups.append(files)
    rng.shuffle(groups)
    return groups


def stock(groups, rng):
    """Shelves and products; a product stands in 1 to 4 facings."""
    shelves, products, textures = [], [], []
    supply = iter(groups * 20)
    for index, run in enumerate(RUNS):
        yaw = math.radians(run["yaw"])
        start = np.array(run["start"])
        if run.get("flip"):  # the front looks to +y: its left end is at the far x
            start = start + [run["length"], 0]
        along = np.array([math.cos(yaw), math.sin(yaw)])
        normal = np.array([along[1], -along[0]])
        shelves.append({"name": run["name"], "start": start.tolist(), "yaw": yaw, "length": run["length"],
                        "normal": normal.tolist(), "boards": BOARDS, "depth": DEPTH, "top": 1.8})
        for z in BOARDS:
            u = 0.04
            while u < run["length"] - 0.1:
                files = next(supply)
                height = min(0.28, rng.uniform(0.2, 0.28))
                for _ in range(rng.randint(1, 4)):
                    f = rng.choice(files)
                    w = height * f["aspect"]
                    if u + w > run["length"] - 0.03:
                        break
                    if rng.random() > 0.03:  # now and then sold out
                        if f not in textures:
                            textures.append(f)
                        inset = rng.uniform(0.0, 0.03)
                        at = start + along * (u + w / 2) - normal * inset
                        products.append({"shelf": index, "texture": textures.index(f), "at": [*at.tolist(), z],
                                         "u": u, "w": w, "h": height, "yaw": yaw + rng.gauss(0, 0.03)})
                    u += w + rng.uniform(0.004, 0.015)
                u += rng.uniform(0.01, 0.03)
    return shelves, products, textures


class Walk:
    """The phone's motion, at any time: smooth enough to differentiate twice."""

    STILL = 0.7  # seconds held still before setting off

    def __init__(self, seconds, rng):
        # x, y (m), heading and pitch (degrees), evenly spaced in time.
        keys = [
            (0.2, -0.25, 42, -6), (1.0, -0.3, 48, -8), (1.8, -0.2, 36, -6), (2.6, 0.0, -5, -5),
            (3.4, 0.15, -44, -8), (4.2, 0.15, -40, -8), (5.0, 0.0, -8, -5), (5.9, 0.1, 18, -5),
            (6.4, 0.7, 42, -6), (6.6, 1.5, 62, -6), (6.5, 2.2, 100, -5), (6.1, 2.8, 150, -5),
            (5.4, 3.0, 200, -8), (4.6, 3.05, 222, -8), (3.8, 2.95, 210, -6), (3.0, 2.8, 165, -6),
            (2.4, 2.75, 135, -8), (1.7, 2.75, 140, -8),
        ]
        self.path = CubicSpline(np.linspace(self.STILL, seconds + 0.1, len(keys)), np.array(keys, float),
                                bc_type="clamped")
        self.shake = [(rng.uniform(0.3, 1.6), rng.uniform(0, 6.28), rng.uniform(0.3, 0.8)) for _ in range(12)]

    def __call__(self, t):
        """Camera to world, 3x4: columns right, down, forward, position."""
        x, y, heading, pitch = self.path(max(t, self.STILL))
        moving = np.clip((t - self.STILL) / 1.0, 0, 1)
        moving = moving**3 * (10 - 15 * moving + 6 * moving**2)
        n = [sum(a * math.sin(2 * math.pi * f * t + p) for f, p, a in self.shake[3 * j:3 * j + 3]) for j in range(4)]
        n = [v * (0.15 + 0.85 * moving) for v in n]
        step = 2 * math.pi * 1.8 * t
        z = 1.45 + 0.012 * moving * math.sin(step) + 0.008 * n[3]
        h, e, r = (math.radians(v) for v in (
            heading + 0.7 * n[0], pitch + 0.6 * n[1] + 0.25 * moving * math.sin(step), 0.8 * n[2]))
        forward = np.array([math.cos(h) * math.cos(e), math.sin(h) * math.cos(e), math.sin(e)])
        right = np.array([math.sin(h), -math.cos(h), 0.0])
        down = np.cross(forward, right)
        right, down = right * math.cos(r) + down * math.sin(r), down * math.cos(r) - right * math.sin(r)
        return np.column_stack([right, down, forward, [x, y, z]])


IMU_HZ = 100
GRAVITY = 9.81
START_NS = 1_000_000_000


def simulate_imu(walk, seconds, noise):
    """`[t_ns, gyro, accelerometer]` rows in the phone's axes (x right, y up
    the screen, z out of it), with a phone's noise and constant biases."""
    device = np.diag([1.0, -1.0, -1.0])  # camera axes to the phone's
    gyro_bias, accel_bias = noise.normal(0, 0.003, 3), noise.normal(0, 0.04, 3)
    h, rows = 1e-3, []
    for t in np.arange(0, seconds, 1 / IMU_HZ):
        before, now, after = walk(t - h), walk(t), walk(t + h)
        rotation = now[:, :3] @ device
        turn = now[:, :3].T @ (after[:, :3] - before[:, :3]) / (2 * h)
        rate = device @ np.array([turn[2, 1] - turn[1, 2], turn[0, 2] - turn[2, 0], turn[1, 0] - turn[0, 1]]) / 2
        push = (after[:, 3] - 2 * now[:, 3] + before[:, 3]) / h**2 + [0, 0, GRAVITY]
        gyro = rate + gyro_bias + noise.normal(0, 2e-4 * IMU_HZ**0.5, 3)
        accel = rotation.T @ push + accel_bias + noise.normal(0, 2e-3 * IMU_HZ**0.5, 3)
        rows.append([round(t * 1e9) + START_NS, *gyro, *accel])
    return np.array(rows)


def write_recording(path, frames, count, imu, width=360):
    """A `.vrec`, as the phone page records it (bindings/wasm/src/recording.rs)."""
    s = width / WIDTH
    height = round(HEIGHT * s)
    header = {
        "rig": {"width": width, "height": height, "fx": FOCAL * s, "fy": FOCAL * s,
                "cx": width / 2 - 0.5, "cy": height / 2 - 0.5, "distortion": [0, 0, 0, 0],
                "imuFromCamera": [0, 1, 0, 0, 0, 0, 0], "imuRateHz": IMU_HZ, "accelNoise": 0.0144,
                "gyroNoise": 0.0072, "accelBiasWalk": 6.3e-4, "gyroBiasWalk": 1.53e-4, "frameRateHz": FPS},
        "width": width, "height": height, "imu": len(imu),
        "frames": [round(i * 1e9 / FPS) + START_NS for i in range(count)],
    }
    text = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(b"VLOCREC2" + struct.pack("<I", len(text)) + text + imu.astype("<f8").tobytes())
        for i in range(count):
            grey = cv2.imread(str(frames / f"{i:06d}.jpg"), cv2.IMREAD_GRAYSCALE)
            f.write(cv2.resize(grey, (width, height), interpolation=cv2.INTER_AREA).tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", type=Path, required=True)
    ap.add_argument("--annotations", type=Path, required=True)
    ap.add_argument("--three", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seconds", type=float, default=17.0)
    ap.add_argument("--only", type=int, nargs="*", help="render these frames only")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    rng = random.Random(11)
    work = args.out / "scene"
    (work / "products").mkdir(parents=True, exist_ok=True)
    groups = cut_products(args.photos, args.annotations, work, rng)
    shelves, products, textures = stock(groups, rng)
    walk = Walk(args.seconds, rng)
    poses = [walk(i / FPS).tolist() for i in range(int(args.seconds * FPS))]
    scene = {"width": WIDTH, "height": HEIGHT, "focal": FOCAL, "fps": FPS, "poses": poses,
             "shelves": shelves, "products": products, "textures": textures}
    (work / "scene.json").write_text(json.dumps(scene))
    (args.out / "truth.json").write_text(json.dumps({k: v for k, v in scene.items() if k != "textures"}))
    print(f"{len(groups)} different products, {len(products)} on the shelves, {len(poses)} frames")

    noise = np.random.default_rng(1)
    frames = args.out / "frames"
    frames.mkdir(exist_ok=True)

    def save(i, png):
        image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR).astype(np.float32)
        image += noise.normal(0, 2.5, image.shape[:2])[:, :, None]  # sensor noise
        cv2.imwrite(str(frames / f"{i:06d}.jpg"), image.clip(0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 92])

    render(Path(__file__).with_name("test_store.html"), work, args.three, (WIDTH, HEIGHT),
           args.only or range(len(poses)), save, args.workers)
    if not args.only:
        write_recording(args.out / "phone.vrec", frames, len(poses), simulate_imu(walk, args.seconds, noise))


if __name__ == "__main__":
    main()
