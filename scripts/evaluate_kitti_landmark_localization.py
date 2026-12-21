#!/usr/bin/env python3
"""Localise against a landmark map where a drive comes back to a place it
has seen: does the map of `obstacles_offline --map` bring a wrong pose back?

    python3 scripts/evaluate_kitti_landmark_localization.py \\
        --obstacles obstacles.csv --trajectory gt_imu.tum \\
        [--layers tree,pole | --layers static | --layers all] \\
        [--offset 2] [--yaw 5] [--window 10] [--seed 0] [--summary out.csv --label SEQ]

- **Revisits:** a frame of `obstacles.csv` whose position lies within
  `--revisit` m (5) of the trajectory more than `--min-age` s (60) earlier.
- **Map:** for each revisit, built from the rows more than `--min-age` s
  older, as `visloc_objects::landmark_map` builds it (one landmark per
  track seen `--min-sightings` times, at the median of its positions;
  tracks within `--merge` m merged by sightings, the best-seen first).
  `--layers tree,pole` takes the rows `obstacles_offline --verifier`
  accepted as each kind (`<kind>_accepted`); `static` the rows whose
  `crop_*` columns do not make them a vehicle or a person (as
  `--map-static`); `all` every row.
- **Observations:** the same rows in the last `--window` frames, put in
  the vehicle's frame with the trajectory (short-term odometry taken as
  exact).
- **Localising:** from the true pose moved `--offset` m in a random
  direction and turned `--yaw` degrees, 2D ICP: each observation pairs with
  the nearest map landmark of its layer within a gate (3, then 2, then
  1 m, ten iterations each), and the rigid motion of the pairs is solved.
  A revisit succeeds when the pose ends within `--success` m (0.5) and
  `--success-yaw` degrees (2) of the true one; under 3 pairs it fails.

The map's positions come from the same trajectory: this measures how well
the landmarks pin a pose, not how a drifting trajectory would build them.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from semantic_kitti_landmarks import read_tum


def layer_rows(rows, layers):
    """(layer, row) for each row each layer takes."""
    crops = [k for k in rows[0] if k.startswith("crop_")] if rows else []
    out = []
    for r in rows:
        for layer in layers:
            if layer == "all":
                take = True
            elif layer == "static":
                if crops and r[crops[0]] != "":
                    best = max(crops, key=lambda k: float(r[k]))  # the first on a tie
                    take = best not in ("crop_vehicle", "crop_person")
                else:
                    take = True
            else:
                take = r.get(f"{layer}_accepted") == "1"
            if take:
                out.append((layer, r))
    return out


def landmark_map(rows, min_sightings: int, merge: float) -> np.ndarray:
    """As visloc_objects::landmark_map, on the ground plane."""
    tracks = defaultdict(list)
    for r in rows:
        tracks[int(r["track_id"])].append((float(r["x"]), float(r["y"])))
    found = [(len(v), track, statistics.median(p[0] for p in v), statistics.median(p[1] for p in v))
             for track, v in tracks.items() if len(v) >= max(min_sightings, 1)]
    found.sort(key=lambda a: (-a[0], a[1]))
    out = []  # [sightings, x, y]
    for n, _, x, y in found:
        near = [(math.hypot(l[1] - x, l[2] - y), i) for i, l in enumerate(out)]
        near = [a for a in near if a[0] <= merge]
        if near:
            l = out[min(near)[1]]
            total = l[0] + n
            l[1] = (l[1] * l[0] + x * n) / total
            l[2] = (l[2] * l[0] + y * n) / total
            l[0] = total
        else:
            out.append([n, x, y])
    return np.array([[l[1], l[2]] for l in out]).reshape(-1, 2)


def icp(points, layers, maps, start):
    """2D ICP from `start` (x, y, yaw); None under 3 pairs."""
    tx, ty, yaw = start
    for it in range(30):
        gate = 3.0 if it < 10 else 2.0 if it < 20 else 1.0
        c, s = math.cos(yaw), math.sin(yaw)
        world = points @ np.array([[c, s], [-s, c]]) + [tx, ty]
        a, b = [], []
        for w, p, layer in zip(world, points, layers):
            m = maps[layer]
            if len(m) == 0:
                continue
            d = np.linalg.norm(m - w, axis=1)
            j = int(d.argmin())
            if d[j] <= gate:
                a.append(p)
                b.append(m[j])
        if len(a) < 3:
            return None
        a, b = np.array(a), np.array(b)
        ma, mb = a.mean(0), b.mean(0)
        h = (a - ma).T @ (b - mb)
        yaw = math.atan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])
        c, s = math.cos(yaw), math.sin(yaw)
        tx, ty = mb - np.array([[c, -s], [s, c]]) @ ma
    return tx, ty, yaw


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--obstacles", required=True, type=Path)
    parser.add_argument("--trajectory", required=True, type=Path)
    parser.add_argument("--layers", default="tree,pole")
    parser.add_argument("--offset", type=float, default=2.0)
    parser.add_argument("--yaw", type=float, default=5.0)
    parser.add_argument("--window", type=int, default=10)
    parser.add_argument("--revisit", type=float, default=5.0)
    parser.add_argument("--min-age", type=float, default=60.0)
    parser.add_argument("--min-sightings", type=int, default=3)
    parser.add_argument("--merge", type=float, default=1.0)
    parser.add_argument("--success", type=float, default=0.5)
    parser.add_argument("--success-yaw", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--label", default="")
    args = parser.parse_args()

    layers = args.layers.split(",")
    rng = np.random.default_rng(args.seed)
    poses = read_tum(args.trajectory)
    by_time = defaultdict(list)
    for layer, r in layer_rows(list(csv.DictReader(open(args.obstacles))), layers):
        by_time[int(r["timestamp_ns"])].append((layer, r))
    frames = sorted({int(r["timestamp_ns"]) for r in csv.DictReader(open(args.obstacles))} & set(poses))
    seconds = np.array(frames) * 1e-9
    where = np.array([poses[t][:2, 3] for t in frames]).reshape(-1, 2)

    revisits = succeeded = 0
    errors, turns = [], []
    for i, t in enumerate(frames):
        old = seconds[i] - seconds > args.min_age
        if not old.any() or np.min(np.linalg.norm(where[old] - where[i], axis=1)) >= args.revisit:
            continue
        revisits += 1
        maps = {}
        for layer in layers:
            past = [r for u in frames if seconds[i] - u * 1e-9 > args.min_age
                    for k, r in by_time[u] if k == layer]
            maps[layer] = landmark_map(past, args.min_sightings, args.merge)
        pose = poses[t]
        rotation, origin = pose[:2, :2], pose[:2, 3]
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        points, kinds = [], []
        for u in frames[max(0, i - args.window + 1):i + 1]:
            for layer, r in by_time[u]:
                points.append(rotation.T @ (np.array([float(r["x"]), float(r["y"])]) - origin))
                kinds.append(layer)
        angle = rng.uniform(0, 2 * math.pi)
        start = (origin[0] + args.offset * math.cos(angle), origin[1] + args.offset * math.sin(angle),
                 yaw + math.radians(args.yaw) * rng.choice([-1, 1]))
        found = icp(np.array(points).reshape(-1, 2), kinds, maps, start) if len(points) >= 3 else None
        if found is None:
            continue
        error = math.hypot(found[0] - origin[0], found[1] - origin[1])
        turn = math.degrees(abs((found[2] - yaw + math.pi) % (2 * math.pi) - math.pi))
        errors.append(error)
        turns.append(turn)
        succeeded += error <= args.success and turn <= args.success_yaw

    median = statistics.median(errors) if errors else float("nan")
    median_turn = statistics.median(turns) if turns else float("nan")
    print(f"{args.label} {args.layers}: {revisits} revisits, {len(errors)} solved, "
          f"{succeeded} within {args.success} m and {args.success_yaw} deg "
          f"({100 * succeeded / max(revisits, 1):.0f} %), median error {median:.2f} m, {median_turn:.2f} deg")
    if args.summary:
        new = not args.summary.exists()
        with open(args.summary, "a") as f:
            if new:
                f.write("label,layers,revisits,solved,succeeded,median_error,median_yaw\n")
            f.write(f"{args.label},{args.layers.replace(',', ';')},{revisits},{len(errors)},"
                    f"{succeeded},{median:.3f},{median_turn:.3f}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
