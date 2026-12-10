#!/usr/bin/env python3
"""Check a saved mapper map's landmark tracks against ground-truth poses.

Each landmark of a map saved with `basalt_euroc_online_slam_demo --save-map`
is re-triangulated from its observations using the ground-truth camera
poses instead of the map's. A track that joins observations of one physical
point has small ray residuals under the true poses. A track that merged
look-alike points (repetitive texture) does not, whatever the map did to
fit it.

  python3 scripts/check_map_track_consistency.py --map MAP_DIR \\
      --sequence SEQ --calibration CALIB [--max-residual-deg 1.0]

The sequence is a converted EuRoC-format sequence with `gt_base.tum` and
`extrinsics.json` (`T_base_imu`), as the field docs use. Prints, for tracks
with at least 3 observations, the share whose largest ray residual exceeds
the threshold, under the ground-truth poses and under the map's own poses.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def quat_to_matrix(q):  # x, y, z, w
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def se3(rotation, translation):
    t = np.eye(4)
    t[:3, :3] = rotation
    t[:3, 3] = translation
    return t


def ds_unproject(u, v, i):
    """Basalt's Double Sphere unprojection to a unit ray."""
    fx, fy, cx, cy, xi, alpha = (i[k] for k in ("fx", "fy", "cx", "cy", "xi", "alpha"))
    mx, my = (u - cx) / fx, (v - cy) / fy
    r2 = mx * mx + my * my
    mz = (1 - alpha * alpha * r2) / (alpha * np.sqrt(max(1 - (2 * alpha - 1) * r2, 0)) + 1 - alpha)
    k = (mz * xi + np.sqrt(mz * mz + (1 - xi * xi) * r2)) / (mz * mz + r2)
    ray = np.array([k * mx, k * my, k * mz - xi])
    return ray / np.linalg.norm(ray)


def triangulate(centers, directions):
    """Least-squares point closest to all rays."""
    a = np.zeros((3, 3))
    b = np.zeros(3)
    for c, d in zip(centers, directions):
        p = np.eye(3) - np.outer(d, d)
        a += p
        b += p @ c
    return np.linalg.lstsq(a, b, rcond=None)[0]


def max_residual_deg(centers, directions):
    x = triangulate(centers, directions)
    worst = 0.0
    for c, d in zip(centers, directions):
        v = x - c
        n = np.linalg.norm(v)
        if n < 1e-9:
            return 180.0
        worst = max(worst, np.degrees(np.arccos(np.clip(d @ (v / n), -1, 1))))
    return worst


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--map", type=Path, required=True)
    p.add_argument("--sequence", type=Path, required=True)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--max-residual-deg", type=float, default=1.0)
    p.add_argument("--trajectory", type=Path,
                   help="use these IMU poses (TUM, T_w_imu, e.g. trajectory_vio.tum) "
                        "instead of gt_base.tum as the reference poses")
    p.add_argument("--json", type=Path)
    args = p.parse_args()

    calib = json.loads(args.calibration.read_text())["value0"]
    intrinsics = [c["intrinsics"] for c in calib["intrinsics"]]
    t_imu_cam = [
        se3(quat_to_matrix([e["qx"], e["qy"], e["qz"], e["qw"]]), [e["px"], e["py"], e["pz"]])
        for e in calib["T_imu_cam"]
    ]
    t_base_imu = np.array(json.loads((args.sequence / "extrinsics.json").read_text())["T_base_imu"])
    gt = np.loadtxt(args.trajectory or args.sequence / "gt_base.tum")
    if args.trajectory:
        t_base_imu = np.eye(4)  # the trajectory already holds IMU poses

    def gt_cam(ts_ns, cam):
        t = ts_ns * 1e-9
        i = int(np.argmin(np.abs(gt[:, 0] - t)))
        if abs(gt[i, 0] - t) > 0.02:
            return None
        pos = np.array([np.interp(t, gt[:, 0], gt[:, k]) for k in (1, 2, 3)])
        return se3(quat_to_matrix(gt[i, 4:8]), pos) @ t_base_imu @ t_imu_cam[cam]

    rows = {int(r["image_id"]): r for r in csv.DictReader(open(args.map / "images.csv"))}
    sparse = next(p for p in [args.map / "sparse", args.map / "sparse" / "0", args.map] if (p / "images.txt").exists())
    tracks: dict[int, list] = {}
    map_cams = {}
    lines = [l for l in open(sparse / "images.txt") if not l.startswith("#")]
    for header, points in zip(lines[0::2], lines[1::2]):
        h = header.split()
        image_id = int(h[0])
        qw, qx, qy, qz = map(float, h[1:5])
        r_cw = quat_to_matrix([qx, qy, qz, qw])
        t_cw = np.array(list(map(float, h[5:8])))
        map_cams[image_id] = se3(r_cw.T, -r_cw.T @ t_cw)  # T_w_c
        v = points.split()
        for k in range(0, len(v), 3):
            pid = int(v[k + 2])
            if pid >= 0:
                tracks.setdefault(pid, []).append((image_id, float(v[k]), float(v[k + 1])))

    stats = {"tracks": 0, "gt_bad": 0, "map_bad": 0}
    gt_res, map_res = [], []
    for obs in tracks.values():
        if len(obs) < 3:
            continue
        gc, gd, mc, md = [], [], [], []
        for image_id, u, v in obs:
            row = rows.get(image_id)
            if row is None or not row["timestamp_ns"]:
                break
            cam = int(row["cam_id"])
            pose = gt_cam(int(row["timestamp_ns"]), cam)
            if pose is None:
                break
            ray = ds_unproject(u, v, intrinsics[cam])
            gc.append(pose[:3, 3]); gd.append(pose[:3, :3] @ ray)
            mp = map_cams[image_id]
            mc.append(mp[:3, 3]); md.append(mp[:3, :3] @ ray)
        else:
            stats["tracks"] += 1
            g = max_residual_deg(gc, gd)
            m = max_residual_deg(mc, md)
            gt_res.append(g); map_res.append(m)
            stats["gt_bad"] += g > args.max_residual_deg
            stats["map_bad"] += m > args.max_residual_deg
    gt_res, map_res = np.array(gt_res), np.array(map_res)
    out = {
        "tracks_checked": stats["tracks"],
        "reference_poses": str(args.trajectory or "gt_base.tum"),
        "share_bad_under_gt_poses": round(stats["gt_bad"] / max(1, stats["tracks"]), 4),
        "share_bad_under_map_poses": round(stats["map_bad"] / max(1, stats["tracks"]), 4),
        "gt_max_residual_deg_p50_p90_p99": np.percentile(gt_res, [50, 90, 99]).round(3).tolist() if len(gt_res) else [],
        "map_max_residual_deg_p50_p90_p99": np.percentile(map_res, [50, 90, 99]).round(3).tolist() if len(map_res) else [],
        "threshold_deg": args.max_residual_deg,
    }
    print(json.dumps(out))
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
