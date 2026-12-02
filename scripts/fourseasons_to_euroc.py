#!/usr/bin/env python3
"""Convert a 4Seasons recording (undistorted stereo) to EuRoC/ASL.

4Seasons (https://cvg.cit.tum.de/data/datasets/4seasons-dataset, Wenzel et
al., GCPR 2020) drives a car with a 30 cm stereo pair (800x400, 30 Hz) and
a 2 kHz IMU through Munich in all seasons; the reference poses fuse
visual-inertial odometry with RTK-GNSS. The "undistorted" images are
already rectified pinhole images with one shared intrinsic matrix, so they
are linked, not copied (Double Sphere with xi = alpha = 0).

Input: an extracted recording directory (undistorted_images/cam{0,1},
imu.txt, result.txt, Transformations.txt) and the dataset's calibration/
folder (undistorted_calib_0.txt, undistorted_calib_stereo.txt).

The rectified left camera's pose in the IMU frame is the inverse of
`TS_cam_imu` in Transformations.txt; the right camera sits the stereo
baseline along +x from it. `result.txt` (the reference poses of the left
camera) becomes gt_base.tum, with extrinsics.json's T_base_imu =
transform_S_AS * TS_cam_imu for `fomo_eval.py`: the reference frame is
rotated from the camera by transform_S_AS (about 5.5 degrees).

  python3 scripts/fourseasons_to_euroc.py --recording /data/4s/recording_2020-12-22_12-04-35 \\
      --calib /data/4s/calibration --out /data/4s/euroc/parking_garage_1
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from openloris_to_euroc import transform_json  # noqa: E402


def quat_matrix(x, y, z, w):
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def transformations(path: Path) -> dict[str, np.ndarray]:
    out, name = {}, None
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith("#"):
            name = line[1:].split(":")[0].strip()
        elif line and name:
            v = [float(x) for x in line.split(",")]
            if len(v) == 7:
                t = np.eye(4)
                t[:3, :3] = quat_matrix(*v[3:7])
                t[:3, 3] = v[:3]
                out[name] = t
            name = None
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--calib", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--accel-noise-std", type=float, default=0.02)
    parser.add_argument("--gyro-noise-std", type=float, default=0.002)
    parser.add_argument("--accel-bias-std", type=float, default=0.001)
    parser.add_argument("--gyro-bias-std", type=float, default=0.0001)
    args = parser.parse_args()

    k = (args.calib / "undistorted_calib_0.txt").read_text().split()
    fx, fy, cx, cy = (float(v) for v in k[1:5])
    width, height = int(k[9]), int(k[10])
    stereo = np.array([float(v) for v in (args.calib / "undistorted_calib_stereo.txt").read_text().split()])
    baseline = -stereo.reshape(4, 4)[0, 3]  # T_cam1_cam0 translation is -b along x
    tf = transformations(args.recording / "Transformations.txt")
    cam_imu = tf["TS_cam_imu"]  # rectified left camera <- IMU
    # result.txt holds T_w_S. S is the camera frame rotated by
    # transform_S_AS (about 5.5 degrees in the 4Seasons recordings).
    # Without it the reference orientation is off by that rotation.
    s_as = tf.get("transform_S_AS", np.eye(4))
    imu_cam0 = np.linalg.inv(cam_imu)
    cam0_cam1 = np.eye(4)
    cam0_cam1[0, 3] = baseline
    imu_cam1 = imu_cam0 @ cam0_cam1

    intr = {"camera_type": "ds", "intrinsics": {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "xi": 0.0, "alpha": 0.0}}
    calibration = {"value0": {
        "T_imu_cam": [transform_json(imu_cam0), transform_json(imu_cam1)],
        "intrinsics": [intr, json.loads(json.dumps(intr))],
        "resolution": [[width, height], [width, height]],
        "vignette": [],
        "calib_accel_bias": [0.0] * 9,
        "calib_gyro_bias": [0.0] * 12,
        "imu_update_rate": 2000.0,
        "accel_noise_std": [args.accel_noise_std] * 3,
        "gyro_noise_std": [args.gyro_noise_std] * 3,
        "accel_bias_std": [args.accel_bias_std] * 3,
        "gyro_bias_std": [args.gyro_bias_std] * 3,
        "T_mocap_world": transform_json(np.eye(4)),
        "T_imu_marker": transform_json(np.eye(4)),
        "mocap_time_offset_ns": 0,
        "mocap_to_imu_offset_ns": 0,
        "cam_time_offset_ns": 0,
    }}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "calibration.json").write_text(json.dumps(calibration, indent=2) + "\n")

    mav0 = args.out / "mav0"
    images = {}
    for cam in ("cam0", "cam1"):
        src = (args.recording / "undistorted_images" / cam).resolve()
        (mav0 / cam).mkdir(parents=True, exist_ok=True)
        link = mav0 / cam / "data"
        if not link.exists():
            os.symlink(src, link)
        images[cam] = sorted(p.name for p in src.iterdir() if p.suffix == ".png")
    common = sorted(set(images["cam0"]) & set(images["cam1"]), key=lambda n: int(n[:-4]))
    for cam in ("cam0", "cam1"):
        (mav0 / cam / "data.csv").write_text("#timestamp [ns],filename\n" + "\n".join(
            f"{n[:-4]},{n}" for n in common) + "\n")

    rows = ["#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],"
            "a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]"]
    previous = None
    for line in (args.recording / "imu.txt").read_text().splitlines():
        v = line.split()
        if len(v) < 7 or line.startswith("#"):
            continue
        t = int(v[0])
        if previous is not None and t <= previous:
            continue
        rows.append(",".join(v[:7]))
        previous = t
    (mav0 / "imu0").mkdir(parents=True, exist_ok=True)
    (mav0 / "imu0" / "data.csv").write_text("\n".join(rows) + "\n")

    gt = [l.split() for l in (args.recording / "result.txt").read_text().splitlines() if l.strip()]
    (args.out / "gt_base.tum").write_text("\n".join(" ".join(r[:8]) for r in gt) + "\n")
    p = np.array([[float(x) for x in r[1:4]] for r in gt])
    (args.out / "extrinsics.json").write_text(json.dumps({
        "T_base_imu": (s_as @ cam_imu).tolist(),
        "note": "ground truth (result.txt) is the S frame: T_S_imu = transform_S_AS * TS_cam_imu",
        "baseline_m": baseline}, indent=2) + "\n")
    print(json.dumps({"stereo_pairs": len(common), "imu_samples": len(rows) - 1,
                      "ground_truth_samples": len(gt), "baseline_m": baseline,
                      "ground_truth_length_m": float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
