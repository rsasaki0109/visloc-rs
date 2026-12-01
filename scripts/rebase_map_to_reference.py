#!/usr/bin/env python3
"""Put a saved map's keyframes at reference poses (e.g. a dataset's ground truth).

A map saved by `basalt_euroc_online_slam_demo --save-map` is only as good as
the SLAM run that built it: through a crowded 350 m loop at an airport
(InCrowd-VI) it is bent by metres, so localizing in it measures the map. This
moves every keyframe (`sparse/images.txt`) to the reference pose at its time
(world <- IMU from a EuRoC `data.csv`, times `T_imu_cam` from the Basalt
calibration), and every landmark with the keyframes that see it: its
position in each of them, carried to the reference, median over them. The
local structure stays the SLAM's; the map's world becomes the reference's
(z up for EuRoC-style ground truth). Descriptors and `images.csv` are copied.

    python3 scripts/rebase_map_to_reference.py --map runs/loop_map \\
        --reference loop/mav0/state_groundtruth_estimate0/data.csv \\
        --calibration loop/calibration.json --out runs/loop_map_ref
"""

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def transform(rotation, translation):
    m = np.eye(4)
    m[:3, :3] = rotation
    m[:3, 3] = translation
    return m


class Reference:
    """World <- camera at a time, from world <- IMU and the camera's T_imu_cam."""

    def __init__(self, data_csv, calibration):
        g = np.loadtxt(data_csv, delimiter=",", comments="#")
        self.stamps = g[:, 0].astype(np.int64)
        self.positions = g[:, 1:4]
        self.slerp = Slerp(self.stamps.astype(float), Rotation.from_quat(g[:, [5, 6, 7, 4]]))
        with Path(calibration).open() as f:
            value = json.load(f)["value0"]
        self.imu_cam = [
            transform(Rotation.from_quat([t["qx"], t["qy"], t["qz"], t["qw"]]).as_matrix(),
                      [t["px"], t["py"], t["pz"]])
            for t in value["T_imu_cam"]
        ]

    def world_camera(self, stamp_ns, camera):
        if not self.stamps[0] <= stamp_ns <= self.stamps[-1]:
            return None
        rotation = self.slerp([float(stamp_ns)]).as_matrix()[0]
        position = [np.interp(stamp_ns, self.stamps, self.positions[:, k]) for k in range(3)]
        return transform(rotation, position) @ self.imu_cam[camera]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True, help="EuRoC data.csv: world <- IMU")
    ap.add_argument("--calibration", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    reference = Reference(args.reference, args.calibration)

    with (args.map / "images.csv").open() as f:
        meta = {int(r["image_id"]): (int(r["timestamp_ns"]), int(r["cam_id"])) for r in csv.DictReader(f)}
    lines = (args.map / "sparse/images.txt").read_text().split("\n")
    header = [line for line in lines if line.startswith("#")]
    body = [line for line in lines if line and not line.startswith("#")]
    old_wc, new_wc, images = {}, {}, []
    for k in range(0, len(body), 2):
        fields = body[k].split()
        image_id = int(fields[0])
        qw, qx, qy, qz, tx, ty, tz = map(float, fields[1:8])
        camera_world = transform(Rotation.from_quat([qx, qy, qz, qw]).as_matrix(), [tx, ty, tz])
        old_wc[image_id] = np.linalg.inv(camera_world)
        new_wc[image_id] = reference.world_camera(*meta[image_id])
        images.append((image_id, fields, body[k + 1]))

    points, moved = [], []
    for line in (args.map / "sparse/points3D.txt").read_text().split("\n"):
        if not line or line.startswith("#"):
            points.append(line)
            continue
        fields = line.split()
        p = np.array([*map(float, fields[1:4]), 1.0])
        seen_by = set(map(int, fields[8::2]))
        carried = [new_wc[i] @ np.linalg.solve(old_wc[i], p) for i in seen_by if new_wc.get(i) is not None]
        if carried:
            q = np.median(np.array(carried)[:, :3], axis=0)
            moved.append(np.linalg.norm(q - p[:3]))
            fields[1:4] = [f"{v:.9f}" for v in q]
        points.append(" ".join(fields))

    if args.out.exists():
        shutil.rmtree(args.out)
    shutil.copytree(args.map, args.out)
    out_images = header[:]
    for image_id, fields, observations in images:
        world_camera = new_wc[image_id]
        if world_camera is not None:
            camera_world = np.linalg.inv(world_camera)
            x, y, z, w = Rotation.from_matrix(camera_world[:3, :3]).as_quat()
            fields[1:8] = [f"{v:.12f}" for v in (w, x, y, z, *camera_world[:3, 3])]
        out_images += [" ".join(fields), observations]
    (args.out / "sparse/images.txt").write_text("\n".join(out_images) + "\n")
    (args.out / "sparse/points3D.txt").write_text("\n".join(points))
    missing = sum(1 for v in new_wc.values() if v is None)
    print(f"images {len(images)} (no reference: {missing}), landmarks moved median "
          f"{np.median(moved):.2f} m, max {np.max(moved):.1f} m -> {args.out}")


if __name__ == "__main__":
    main()
