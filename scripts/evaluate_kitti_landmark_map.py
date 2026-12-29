#!/usr/bin/env python3
"""Score a landmark map (`obstacles_offline --verifier ... --map`) against
the trees and poles of `semantic_kitti_landmarks.py`.

    python3 scripts/evaluate_kitti_landmark_map.py --landmarks landmarks.csv \\
        --map map.csv --obstacles obstacles.csv --trajectory gt_imu.tum \\
        [--radius 1.5] [--summary summary.csv --label SEQ]

- **Seen:** a true landmark counts when, in at least one frame of
  `obstacles.csv`, it stands 3 to `--max-distance` m from the camera and
  within `--half-fov` degrees of the vehicle's heading (as
  `evaluate_kitti_landmarks.py` counts it).
- **Matched:** map landmarks and seen true landmarks of the same kind are
  paired one to one, nearest first, up to `--radius` m apart on the ground.
  Precision is over the map, recall over the seen landmarks; the error is
  the paired distance on the ground.
- **Other kind:** an unmatched map landmark within `--radius` of a true
  landmark of another kind (a pole mapped as a tree, say) is counted
  apart.

The trajectory must be the one obstacles_offline used, and the landmarks
must be in its frame (`gt_imu.tum`).
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from semantic_kitti_landmarks import read_tum


def seen_landmarks(landmarks, obstacles: Path, trajectory: Path, max_distance: float, half_fov: float):
    where = np.array([[float(r["x"]), float(r["y"])] for r in landmarks]).reshape(-1, 2)
    poses = read_tum(trajectory)
    times = sorted({int(r["timestamp_ns"]) for r in csv.DictReader(open(obstacles))})
    seen = np.zeros(len(landmarks), bool)
    for t in times:
        pose = poses.get(t)
        if pose is None:
            continue
        heading = pose[:2, 0] / np.linalg.norm(pose[:2, 0])
        offset = where - pose[:2, 3]
        dist = np.linalg.norm(offset, axis=1)
        cos = (offset @ heading) / np.maximum(dist, 1e-9)
        seen |= (dist >= 3) & (dist <= max_distance) & (cos >= math.cos(math.radians(half_fov)))
    return seen


def pair(a, b, radius: float):
    """One-to-one pairs of points a and b, nearest first, up to radius."""
    pairs = sorted((math.dist(p, q), i, j) for i, p in enumerate(a) for j, q in enumerate(b)
                   if math.dist(p, q) <= radius)
    used_a, used_b, out = set(), set(), []
    for d, i, j in pairs:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        out.append((i, j, d))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--landmarks", required=True, type=Path)
    parser.add_argument("--map", required=True, type=Path)
    parser.add_argument("--obstacles", required=True, type=Path)
    parser.add_argument("--trajectory", required=True, type=Path)
    parser.add_argument("--radius", type=float, default=1.5)
    parser.add_argument("--max-distance", type=float, default=25.0)
    parser.add_argument("--half-fov", type=float, default=38.0)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--label", default="")
    args = parser.parse_args()

    landmarks = list(csv.DictReader(open(args.landmarks)))
    seen = seen_landmarks(landmarks, args.obstacles, args.trajectory, args.max_distance, args.half_fov)
    mapped = list(csv.DictReader(open(args.map)))
    rows = []
    print(f"{'kind':<5} {'map':>5} {'seen':>5} {'matched':>7} {'P':>5} {'R':>5} "
          f"{'error':>6} {'other kind':>10}")
    for kind in sorted({m["kind"] for m in mapped}):
        mine = [(float(m["x"]), float(m["y"])) for m in mapped if m["kind"] == kind]
        truth = [(float(r["x"]), float(r["y"])) for r, s in zip(landmarks, seen) if s and r["kind"] == kind]
        others = [(float(r["x"]), float(r["y"])) for r in landmarks if r["kind"] != kind]
        matched = pair(mine, truth, args.radius)
        left = set(range(len(mine))) - {i for i, _, _ in matched}
        other = sum(1 for i in left if any(math.dist(mine[i], o) <= args.radius for o in others))
        errors = [d for _, _, d in matched]
        median = float(np.median(errors)) if errors else float("nan")
        p = len(matched) / max(len(mine), 1)
        r = len(matched) / max(len(truth), 1)
        print(f"{kind:<5} {len(mine):>5} {len(truth):>5} {len(matched):>7} {p:>5.2f} {r:>5.2f} "
              f"{median:>5.2f}m {other:>10}")
        rows.append(f"{args.label},{kind},{len(mine)},{len(truth)},{len(matched)},{other},"
                    f"{sum(errors):.3f}")
    if args.summary:
        new = not args.summary.exists()
        with open(args.summary, "a") as f:
            if new:
                f.write("label,kind,map,seen,matched,other_kind,error_sum\n")
            f.write("\n".join(rows) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
