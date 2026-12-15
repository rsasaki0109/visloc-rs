#!/usr/bin/env python3
"""Trees, poles and traffic signs of a KITTI odometry sequence, from the
SemanticKITTI point labels, in the frame of `kitti_raw_to_euroc.py`'s
`gt_imu.tum`.

    python3 scripts/semantic_kitti_landmarks.py --raw data/kitti_raw/2011_09_30 \
        --drive 2011_09_30_drive_0027 --labels sequences/07/labels \
        --euroc data/kitti_euroc/07 --out landmarks.csv [--first-frame 0]

The odometry sequences are cut from raw drives (sequence 07 is
`2011_09_30_drive_0027`, frames 0 to 1100; the KITTI odometry devkit lists
them all); `--first-frame` is the raw frame of the sequence's scan 0. Only
the scans whose velodyne file was fetched are read, so every n-th scan is
enough for objects that do not move.

- **Points:** each labelled scan's points of the classes used below, within
  `--max-range` m of the scanner, go to the world frame with the OXTS pose of
  their frame (`gt_imu.tum`, `frames.csv`) and the IMU-to-velodyne
  calibration.
- **Landmarks:** the points of a class (trunk 71, pole 80, traffic sign 81)
  are binned in a 0.3 m bird's-eye grid; 8-connected cells make one
  landmark, kept with at least `--min-points` points from at least two scans.
- **Ground:** the median height of the ground points (road, parking,
  sidewalk, other ground, terrain) within 2 m, else the landmark's lowest
  point.
- **Trees** (trunks) also get:
  - a trunk diameter at breast height: in each scan with five or more
    trunk points 1.0 to 1.6 m above the ground, their spread (5th to 95th
    percentile) across the line of sight from the scanner, which is the
    silhouette a camera sees too; the median over the scans. Empty without
    such a scan;
  - the height: the highest vegetation point within `--crown-radius` m,
    above the ground;
  - the crown width: twice the 90th percentile distance from the trunk of
    the vegetation points within `--crown-radius` m and 2 m or more above
    the ground. Neighbouring crowns blur both.

Output: `kind,x,y,z_ground,height,trunk_diameter,crown_width,points,scans`
(`kind` is tree, pole or sign; metres).
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

TRUNK, POLE, SIGN, VEGETATION = 71, 80, 81, 70
GROUND = (40, 44, 48, 49, 72)
KINDS = {TRUNK: "tree", POLE: "pole", SIGN: "sign"}


def read_calib(path: Path) -> np.ndarray:
    values = {}
    for line in path.read_text().splitlines():
        key, _, rest = line.partition(":")
        values[key.strip()] = rest
    m = np.eye(4)
    m[:3, :3] = np.array(values["R"].split(), float).reshape(3, 3)
    m[:3, 3] = np.array(values["T"].split(), float)
    return m


def read_tum(path: Path) -> dict[int, np.ndarray]:
    out = {}
    for line in path.read_text().splitlines():
        v = line.split()
        if len(v) < 8 or line.startswith("#"):
            continue
        seconds, _, fraction = v[0].partition(".")
        t = int(seconds) * 1_000_000_000 + int(fraction.ljust(9, "0")[:9])
        x, y, z, w = map(float, v[4:8])
        m = np.eye(4)
        m[:3, :3] = [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
        m[:3, 3] = [float(c) for c in v[1:4]]
        out[t] = m
    return out


def components(xy: np.ndarray, cell: float) -> list[np.ndarray]:
    """Indices of the points in each 8-connected group of occupied cells."""
    keys = np.floor(xy / cell).astype(np.int64)
    cells = defaultdict(list)
    for i, k in enumerate(map(tuple, keys)):
        cells[k].append(i)
    seen, groups = set(), []
    for start in cells:
        if start in seen:
            continue
        seen.add(start)
        stack, members = [start], []
        while stack:
            c = stack.pop()
            members.extend(cells[c])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    n = (c[0] + dx, c[1] + dy)
                    if n in cells and n not in seen:
                        seen.add(n)
                        stack.append(n)
        groups.append(np.asarray(members))
    return groups


def silhouette_width(xy: np.ndarray, scan_of: np.ndarray, sensors: dict[int, np.ndarray]) -> float:
    """Median over the scans of the points' spread across the line of sight
    from that scan's sensor position, or NaN."""
    widths = []
    for scan in np.unique(scan_of):
        pts = xy[scan_of == scan]
        if len(pts) < 5:
            continue
        ray = pts.mean(0) - sensors[int(scan)]
        across = np.array([-ray[1], ray[0]]) / np.linalg.norm(ray)
        t = pts @ across
        widths.append(float(np.percentile(t, 95) - np.percentile(t, 5)))
    return float(np.median(widths)) if widths else float("nan")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--raw", required=True, type=Path, help="the date's directory")
    parser.add_argument("--drive", required=True)
    parser.add_argument("--labels", required=True, type=Path, help="SemanticKITTI sequences/NN/labels")
    parser.add_argument("--euroc", required=True, type=Path, help="kitti_raw_to_euroc.py's output")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--first-frame", type=int, default=0)
    parser.add_argument("--max-range", type=float, default=30.0)
    parser.add_argument("--min-points", type=int, default=30)
    parser.add_argument("--crown-radius", type=float, default=4.0)
    args = parser.parse_args()

    t_imu_velo = np.linalg.inv(read_calib(args.raw / "calib_imu_to_velo.txt"))
    poses = read_tum(args.euroc / "gt_imu.tum")
    frame_time = {int(r["frame"]): int(r["timestamp_ns"]) for r in csv.DictReader(open(args.euroc / "frames.csv"))}
    velodyne = args.raw / f"{args.drive}_sync" / "velodyne_points" / "data"

    points = defaultdict(list)  # class -> [(N, 3) world points]
    scans = defaultdict(list)  # class -> [(N,) scan index]
    used = 0
    sensors = {}  # scan -> the scanner's ground position
    for label_path in sorted(args.labels.glob("*.label")):
        scan = int(label_path.stem)
        frame = scan + args.first_frame
        bin_path = velodyne / f"{frame:010d}.bin"
        pose = poses.get(frame_time.get(frame, -1))
        if not bin_path.exists() or pose is None:
            continue
        xyz = np.fromfile(bin_path, np.float32).reshape(-1, 4)[:, :3].astype(float)
        sem = np.fromfile(label_path, np.uint32) & 0xFFFF
        if len(sem) != len(xyz):
            raise SystemExit(f"{label_path}: {len(sem)} labels for {len(xyz)} points")
        near = np.linalg.norm(xyz[:, :2], axis=1) <= args.max_range
        world = (pose @ t_imu_velo @ np.column_stack([xyz, np.ones(len(xyz))]).T).T[:, :3]
        used += 1
        sensors[scan] = (pose @ t_imu_velo)[:2, 3]
        for cls in (TRUNK, POLE, SIGN, VEGETATION, *GROUND):
            pick = near & (sem == cls)
            if cls in GROUND or cls == VEGETATION:
                pick &= np.arange(len(sem)) % 4 == 0
            if pick.any():
                points[cls].append(world[pick])
                scans[cls].append(np.full(pick.sum(), scan))
    if not used:
        raise SystemExit("no scan with both a label file and a velodyne file")

    def stack(classes) -> tuple[np.ndarray, np.ndarray]:
        p = [a for c in classes for a in points[c]]
        s = [a for c in classes for a in scans[c]]
        return (np.concatenate(p), np.concatenate(s)) if p else (np.zeros((0, 3)), np.zeros(0))

    ground, _ = stack(GROUND)
    vegetation, _ = stack([VEGETATION])
    rows = []
    for cls, kind in KINDS.items():
        pts, scan_of = stack([cls])
        if not len(pts):
            continue
        for idx in components(pts[:, :2], 0.3):
            if len(idx) < args.min_points or len(set(scan_of[idx])) < 2:
                continue
            p = pts[idx]
            cx, cy = np.median(p[:, 0]), np.median(p[:, 1])
            near_ground = ground[np.hypot(ground[:, 0] - cx, ground[:, 1] - cy) <= 2.0] if len(ground) else ground
            z0 = float(np.median(near_ground[:, 2])) if len(near_ground) >= 5 else float(p[:, 2].min())
            height = float(p[:, 2].max() - z0)
            diameter = crown = float("nan")
            if kind == "tree":
                in_band = (p[:, 2] >= z0 + 1.0) & (p[:, 2] <= z0 + 1.6)
                diameter = silhouette_width(p[in_band][:, :2], scan_of[idx][in_band], sensors)
                if len(vegetation):
                    d = np.hypot(vegetation[:, 0] - cx, vegetation[:, 1] - cy)
                    leaves = vegetation[d <= args.crown_radius]
                    if len(leaves):
                        height = max(height, float(leaves[:, 2].max() - z0))
                        high = d[(d <= args.crown_radius) & (vegetation[:, 2] >= z0 + 2.0)]
                        if len(high) >= 10:
                            crown = 2 * float(np.percentile(high, 90))
            rows.append((kind, cx, cy, z0, height, diameter, crown, len(idx), len(set(scan_of[idx]))))

    with open(args.out, "w") as f:
        f.write("kind,x,y,z_ground,height,trunk_diameter,crown_width,points,scans\n")
        for kind, x, y, z, h, dbh, crown, n, s in rows:
            fmt = lambda v: "" if v != v else f"{v:.3f}"  # noqa: E731
            f.write(f"{kind},{x:.3f},{y:.3f},{z:.3f},{h:.3f},{fmt(dbh)},{fmt(crown)},{n},{s}\n")
    counts = defaultdict(int)
    for r in rows:
        counts[r[0]] += 1
    print(f"{used} scans: " + ", ".join(f"{counts[k]} {k}s" for k in ("tree", "pole", "sign")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
