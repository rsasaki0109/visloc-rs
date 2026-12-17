#!/usr/bin/env python3
"""Train a small CNN that names what an obstacle candidate's box shows in
camera 0, with SemanticKITTI's LiDAR labels as the answers, and add its
held-out class probabilities to the candidates as `crop_*` columns for
`objects_verifier_eval --obstacles`.

    python3 scripts/train_crop_classifier.py --candidates lm_candidates.csv \\
        --work WORK --raw data/kitti_raw --semantic data/semantickitti/sequences \\
        --out lm_candidates_crop.csv [--epochs 8] [--seed 0] [--nested] \\
        [--save-weights DIR] [--size 64] [--channels 16,32,64,96]

- **Answers:** for each candidate, the SemanticKITTI classes of the LiDAR
  points inside its footprint grown by 0.3 m, from every labelled scan read
  (as `semantic_kitti_landmarks.py` reads them): the most common of pole,
  sign, trunk, vegetation, building, fence, other (structure or object),
  vehicle and person, or `none` under 5 points.
- **Input:** the candidate's box in camera 0 (`u_min..v_max`), grown by 10 %
  and resized to 64 x 64 grey levels. Only the camera is needed to run the
  network; the LiDAR only makes the answers.
- **Network:** four blocks of two 3 x 3 convolutions (16 to 96 channels),
  global pooling and a linear layer; class weights by the inverse square root
  of the class's share. Leave one drive out: each drive's probabilities come
  from a network trained on the others.
- **`--nested`:** the verifier, held out on drive H, trains on the other
  drives' probabilities, and those came from networks that saw H. With
  `--nested` one more network per pair of drives (ten for five) is trained
  on the rest, and `OUT_held_H.csv` gives every drive but H the
  probabilities of the network that saw neither: run the verifier on it
  and keep only drive H's predictions.

`--work` holds one directory per sequence (`00`, `05`, ...) with
`kitti_raw_to_euroc.py`'s output in `euroc/`. `--raw` holds the KITTI raw
days (`2011_09_30/...`), `--semantic` SemanticKITTI's `sequences/`. The
sequence-to-drive table is `DRIVES` below. Needs PyTorch (CPU is enough:
about 20 minutes a drive held out on 4 cores for 90,000 candidates).

With `--save-weights DIR`, each leave-one-out network goes to
`DIR/held_<drive>.bin`, and one more, trained on every drive, to
`DIR/all.bin`, for `obstacles_offline --crop-classifier`
(`visloc_objects::CropClassifier`, the same network in Rust).

The network is trained on SemanticKITTI (CC BY-NC-SA 4.0): keep the weights
and the probabilities for evaluation.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from semantic_kitti_landmarks import read_calib, read_tum  # noqa: E402

# SemanticKITTI sequence -> (raw day, raw drive).
DRIVES = {
    "00": ("2011_10_03", "2011_10_03_drive_0027"),
    "05": ("2011_09_30", "2011_09_30_drive_0018"),
    "06": ("2011_09_30", "2011_09_30_drive_0020"),
    "07": ("2011_09_30", "2011_09_30_drive_0027"),
    "09": ("2011_09_30", "2011_09_30_drive_0033"),
}
NAMES = ["none", "pole", "sign", "trunk", "vegetation", "building", "fence", "other", "vehicle", "person"]
CLASSES = {
    80: "pole", 81: "sign", 71: "trunk", 70: "vegetation", 50: "building", 51: "fence",
    52: "other", 99: "other", 10: "vehicle", 11: "vehicle", 13: "vehicle", 15: "vehicle",
    18: "vehicle", 20: "vehicle", 30: "person", 31: "person", 32: "person",
}
SIZE = 64


def labelled_points(raw: Path, semantic: Path, euroc: Path, day: str, drive: str):
    """The world (x, y) and class index of the labelled points, sorted by a
    2 m grid cell key for lookups."""
    t_imu_velo = np.linalg.inv(read_calib(raw / day / "calib_imu_to_velo.txt"))
    poses = read_tum(euroc / "gt_imu.tum")
    frame_time = {int(r["frame"]): int(r["timestamp_ns"]) for r in csv.DictReader(open(euroc / "frames.csv"))}
    lookup = np.zeros(256, np.int8)
    for k, name in CLASSES.items():
        lookup[k] = NAMES.index(name)
    points, classes = [], []
    for label_path in sorted(semantic.glob("*.label")):
        frame = int(label_path.stem)
        velodyne = raw / day / f"{drive}_sync/velodyne_points/data/{frame:010d}.bin"
        pose = poses.get(frame_time.get(frame, -1))
        if not velodyne.exists() or pose is None:
            continue
        xyz = np.fromfile(velodyne, np.float32).reshape(-1, 4)[:, :3].astype(float)
        sem = np.fromfile(label_path, np.uint32) & 0xFFFF
        keep = np.isin(sem, list(CLASSES)) & (np.linalg.norm(xyz[:, :2], axis=1) <= 40)
        world = (pose @ t_imu_velo @ np.column_stack([xyz[keep], np.ones(keep.sum())]).T).T[:, :2]
        points.append(world)
        classes.append(lookup[sem[keep]])
    points, classes = np.concatenate(points), np.concatenate(classes)
    cell = np.floor(points / 2).astype(np.int64)
    key = cell[:, 0] * 1_000_003 + cell[:, 1]
    order = np.argsort(key)
    return key[order], points[order], classes[order]


def answer(c: dict, key, points, classes) -> int:
    """The most common class inside the candidate's footprint grown 0.3 m."""
    x, y = float(c["x"]), float(c["y"])
    r = math.hypot(float(c["length"]), float(c["width"])) / 2 + 0.3
    idx = []
    for cx in range(math.floor((x - r) / 2), math.floor((x + r) / 2) + 1):
        for cy in range(math.floor((y - r) / 2), math.floor((y + r) / 2) + 1):
            k = cx * 1_000_003 + cy
            a, b = np.searchsorted(key, [k, k + 1])
            idx.append(np.arange(a, b))
    idx = np.concatenate(idx)
    dx, dy = points[idx, 0] - x, points[idx, 1] - y
    co, si = math.cos(float(c["yaw"])), math.sin(float(c["yaw"]))
    u, v = co * dx + si * dy, -si * dx + co * dy
    inside = (np.abs(u) <= float(c["length"]) / 2 + 0.3) & (np.abs(v) <= float(c["width"]) / 2 + 0.3)
    counts = np.bincount(classes[idx][inside], minlength=len(NAMES))
    return int(counts.argmax()) if counts.sum() >= 5 else 0


def crop(image: Image.Image, c: dict, size: int = SIZE) -> np.ndarray | None:
    if not c.get("u_min"):
        return None
    u0, v0, u1, v1 = (float(c[k]) for k in ("u_min", "v_min", "u_max", "v_max"))
    w, h = u1 - u0, v1 - v0
    u0, u1, v0, v1 = u0 - 0.1 * w, u1 + 0.1 * w, v0 - 0.1 * h, v1 + 0.1 * h
    if u1 - u0 < 4 or v1 - v0 < 4:
        return None
    box = (max(u0, 0), max(v0, 0), min(u1, image.width), min(v1, image.height))
    return np.asarray(image.resize((size, size), Image.BILINEAR, box=box))


def network(classes: int, channels: tuple[int, ...] = (16, 32, 64, 96)):
    import torch.nn as nn

    def block(a: int, b: int):
        return nn.Sequential(
            nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(),
            nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(),
            nn.MaxPool2d(2),
        )

    return nn.Sequential(
        *(block(a, b) for a, b in zip((1, *channels), channels)),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(channels[-1], classes),
    )


def save_weights(model, path: Path, size: int = SIZE) -> None:
    """Writes `model` for `visloc_objects::CropClassifier`: a text header,
    then little-endian f32s, the batch normalisation folded into each
    convolution (as in evaluation)."""
    import torch.nn as nn

    convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    norms = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    linear = [m for m in model.modules() if isinstance(m, nn.Linear)][0]
    header = (f"visloc-crop-cnn 1\nsize {size}\nmean 0.45\nstd 0.25\nclasses {','.join(NAMES)}\n"
              f"channels {','.join(str(c.out_channels) for c in convs[::2])}\nend\n")
    parts = []
    for conv, norm in zip(convs, norms):
        w = conv.weight.detach().double().numpy()
        scale = norm.weight.detach().double().numpy() / np.sqrt(norm.running_var.double().numpy() + norm.eps)
        bias = norm.bias.detach().double().numpy() - norm.running_mean.double().numpy() * scale
        parts += [w * scale[:, None, None, None], bias]
    parts += [linear.weight.detach().double().numpy(), linear.bias.detach().double().numpy()]
    with path.open("wb") as f:
        f.write(header.encode())
        for part in parts:
            f.write(part.astype("<f4").ravel().tobytes())
    print(f"{path}: weights", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--semantic", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--size", type=int, default=SIZE, help="crop side in pixels (default 64)")
    parser.add_argument("--channels", default="16,32,64,96",
                        help="channels of each block of two convolutions (default 16,32,64,96)")
    parser.add_argument("--save-weights", type=Path, metavar="DIR",
                        help="write each network for obstacles_offline --crop-classifier: "
                             "held_<drive>.bin, and all.bin trained on every drive")
    parser.add_argument("--nested", action="store_true",
                        help="also write OUT_held_<drive> tables for nested evaluation")
    args = parser.parse_args()
    args.channels = tuple(int(c) for c in args.channels.split(","))
    if args.size % 2 ** len(args.channels):
        parser.error(f"--size must be a multiple of {2 ** len(args.channels)} for {len(args.channels)} blocks")
    if args.save_weights:
        args.save_weights.mkdir(parents=True, exist_ok=True)

    import torch
    import torch.nn as nn

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    rows = list(csv.DictReader(args.candidates.open()))
    labels = np.zeros(len(rows), np.int64)
    crops = np.zeros((len(rows), args.size, args.size), np.uint8)
    has_crop = np.zeros(len(rows), bool)
    drives = np.array([r["drive"] for r in rows])
    for seq in sorted(set(drives)):
        day, drive = DRIVES[seq]
        euroc = args.work / seq / "euroc"
        key, points, classes = labelled_points(args.raw, args.semantic / seq / "labels", euroc, day, drive)
        current = (None, None)
        for i, c in enumerate(rows):
            if c["drive"] != seq:
                continue
            labels[i] = answer(c, key, points, classes)
            if current[0] != c["timestamp_ns"]:
                path = euroc / "mav0/cam0/data" / f"{c['timestamp_ns']}.png"
                current = (c["timestamp_ns"], Image.open(path).convert("L"))
            patch = crop(current[1], c, args.size)
            if patch is not None:
                crops[i], has_crop[i] = patch, True
        print(f"{seq}: answers and crops", flush=True)
    print("answers: " + ", ".join(f"{n} {int((labels == k).sum())}" for k, n in enumerate(NAMES)), flush=True)

    def batch(idx: np.ndarray, augment: bool):
        x = torch.from_numpy(crops[idx]).float().unsqueeze(1) / 255.0
        if augment:
            flip = torch.rand(len(idx)) < 0.5
            x[flip] = x[flip].flip(-1)
            x = x * (0.8 + 0.4 * torch.rand(len(idx), 1, 1, 1)) + 0.1 * (torch.rand(len(idx), 1, 1, 1) - 0.5)
        return (x - 0.45) / 0.25

    def fit(train: np.ndarray, test: np.ndarray, probs: np.ndarray, name: str):
        counts = np.bincount(labels[train], minlength=len(NAMES)).astype(float)
        weight = torch.tensor((counts.max() / np.maximum(counts, 1)) ** 0.5, dtype=torch.float32)
        model = network(len(NAMES), args.channels)
        opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-4)
        steps = args.epochs * ((len(train) + 255) // 256)
        schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps)
        loss_f = nn.CrossEntropyLoss(weight=weight)
        started = time.time()
        for epoch in range(args.epochs):
            model.train()
            order = rng.permutation(train)
            for b in range(0, len(order), 256):
                idx = order[b:b + 256]
                loss = loss_f(model(batch(idx, True)), torch.from_numpy(labels[idx]))
                opt.zero_grad()
                loss.backward()
                opt.step()
                schedule.step()
        model.eval()
        with torch.no_grad():
            for b in range(0, len(test), 1024):
                idx = test[b:b + 1024]
                probs[idx] = torch.softmax(model(batch(idx, False)), 1).numpy()
        if len(test):
            accuracy = (probs[test].argmax(1) == labels[test]).mean()
            print(f"{name} held out: accuracy {accuracy:.3f} ({time.time() - started:.0f} s)", flush=True)
        return model

    def write(path: Path, probs: np.ndarray) -> None:
        with args.candidates.open() as f, path.open("w", newline="") as g:
            reader, writer = csv.reader(f), csv.writer(g)
            writer.writerow(next(reader) + [f"crop_{n}" for n in NAMES])
            for i, row in enumerate(reader):
                writer.writerow(row + [f"{p:.4f}" for p in probs[i]])
        print(f"{path}: {len(rows)} candidates with crop_* columns", flush=True)

    probs = np.zeros((len(rows), len(NAMES)), np.float32)
    seqs = sorted(set(drives))
    for held in seqs:
        model = fit(np.where((drives != held) & has_crop)[0], np.where((drives == held) & has_crop)[0], probs, held)
        if args.save_weights:
            save_weights(model, args.save_weights / f"held_{held}.bin", args.size)
    write(args.out, probs)
    if args.save_weights:
        model = fit(np.where(has_crop)[0], np.array([], np.int64), probs.copy(), "all")
        save_weights(model, args.save_weights / "all.bin", args.size)
    if not args.nested:
        return 0

    # One network per pair of drives, trained on the rest: in the table for
    # held drive H, every other drive T's rows come from the network that saw
    # neither H nor T, so the verifier's training drives say nothing of H.
    pair = {}
    for i, a in enumerate(seqs):
        for b in seqs[i + 1:]:
            p = np.zeros_like(probs)
            fit(np.where((drives != a) & (drives != b) & has_crop)[0],
                np.where(((drives == a) | (drives == b)) & has_crop)[0], p, f"{a}+{b}")
            pair[a, b] = pair[b, a] = p
    for held in seqs:
        p = probs.copy()
        for other in seqs:
            if other != held:
                p[drives == other] = pair[held, other][drives == other]
        write(args.out.with_name(f"{args.out.stem}_held_{held}{args.out.suffix}"), p)
    return 0
    with args.candidates.open() as f, args.out.open("w", newline="") as g:
        reader, writer = csv.reader(f), csv.writer(g)
        writer.writerow(next(reader) + [f"crop_{n}" for n in NAMES])
        for i, row in enumerate(reader):
            writer.writerow(row + [f"{p:.4f}" for p in probs[i]])
if __name__ == "__main__":
    raise SystemExit(main())
