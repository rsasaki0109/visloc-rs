#!/usr/bin/env python3
"""Convert an AQUALOC underwater sequence (raw data) to EuRoC/ASL, monocular.

AQUALOC (https://www.lirmm.fr/aqualoc/, Ferrera et al., IJRR 2019) films the
seabed from remotely operated vehicles: a harbor a few metres deep and two
archaeological sites 270 m and 380 m deep, lit only by the vehicle's lamps.
One monochrome camera (640x512, 20 Hz), a MEMS IMU (200 Hz) and a pressure
sensor share one enclosure. The ground truth is an offline COLMAP
reconstruction (camera poses of every 5th image, scaled with the depth
sensor; the `new_*` files of 2021).

Input: the extracted `*_raw_data.tar.gz` (raw_data/ with *_img_*.csv,
*_imu_*.csv and the image folder), the site's Kalibr `*_imu_camera_calib.yaml`
and `*_imu_noises.yaml`, and the sequence's ground-truth file.

The harbor camera is equidistant (Kannala-Brandt); this port of Basalt reads
Double Sphere only, so those images are resampled to the closest Double
Sphere model (as in uzhfpv_to_euroc.py). The archaeological-site camera is
radial-tangential; its images are undistorted to a pinhole (Double Sphere
with xi = alpha = 0) with the same intrinsics. Image and ground-truth stamps are moved onto the
IMU clock with Kalibr's `timeshift_cam_imu`. Writes calibration.json (one
camera; run with `--mono`), mav0/{cam0,imu0,depth0}, and for `fomo_eval.py`
gt_base.tum (camera positions) with extrinsics.json (T_base_imu = T_cam_imu).

  python3 scripts/aqualoc_to_euroc.py --raw /data/aqualoc/harbor_01/raw_data \\
      --calib harbor_imu_camera_calib.yaml --noises harbor_imu_noises.yaml \\
      --groundtruth new_harbor_colmap_traj_sequence_01.txt --out /data/aqualoc/euroc/harbor_01
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from openloris_to_euroc import (  # noqa: E402
    fit_double_sphere, resample, resampling_map, transform_json)
from uzhfpv_to_euroc import kalibr_camchain  # noqa: E402


def radtan_map(intrinsics, distortion, width, height):
    """Source (distorted, radtan) pixel for every pixel of the undistorted
    pinhole image with the same intrinsics."""
    fx, fy, cx, cy = intrinsics
    k1, k2, p1, p2 = distortion
    us, vs = np.meshgrid(np.arange(width, dtype=float), np.arange(height, dtype=float))
    x, y = (us - cx) / fx, (vs - cy) / fy
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2 * r2
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    source = np.stack([fx * xd + cx, fy * yd + cy], axis=-1)
    inside = (source[..., 0] >= 0) & (source[..., 0] <= width - 1) & \
        (source[..., 1] >= 0) & (source[..., 1] <= height - 1)
    return source, inside


def noise(text: str, key: str) -> float:
    return float(re.search(rf"{key}:\s*(\S+)", text).group(1))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, required=True, help="the extracted raw_data directory")
    parser.add_argument("--calib", type=Path, required=True)
    parser.add_argument("--noises", type=Path, required=True)
    parser.add_argument("--groundtruth", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    from PIL import Image

    cam = kalibr_camchain(args.calib)["cam0"]
    width, height = cam["resolution"]
    kb4 = cam["intrinsics"] + cam["distortion"]
    if cam["model"] == "equidistant":  # harbor
        ds, rms, worst, _ = fit_double_sphere(kb4, width, height)
        source, inside = resampling_map(kb4, ds, width, height)
    elif cam["model"] == "radtan":  # archaeological sites: undistort to a pinhole
        ds = np.array(cam["intrinsics"] + [0.0, 0.0])  # Double Sphere with xi = alpha = 0
        source, inside = radtan_map(cam["intrinsics"], cam["distortion"], width, height)
        rms = worst = 0.0
    else:
        raise SystemExit(f"unsupported distortion model {cam['model']}")
    shift_ns = int(round(cam["timeshift"] * 1e9))
    noises = args.noises.read_text()

    calibration = {"value0": {
        "T_imu_cam": [transform_json(np.linalg.inv(cam["T_cam_imu"]))],
        "intrinsics": [{"camera_type": "ds", "intrinsics": dict(zip(
            ("fx", "fy", "cx", "cy", "xi", "alpha"), map(float, ds)))}],
        "resolution": [[width, height]],
        "vignette": [],
        "calib_accel_bias": [0.0] * 9,
        "calib_gyro_bias": [0.0] * 12,
        "imu_update_rate": noise(noises, "update_rate"),
        "accel_noise_std": [noise(noises, "accelerometer_noise_density")] * 3,
        "gyro_noise_std": [noise(noises, "gyroscope_noise_density")] * 3,
        "accel_bias_std": [noise(noises, "accelerometer_random_walk")] * 3,
        "gyro_bias_std": [noise(noises, "gyroscope_random_walk")] * 3,
        "T_mocap_world": transform_json(np.eye(4)),
        "T_imu_marker": transform_json(np.eye(4)),
        "mocap_time_offset_ns": 0,
        "mocap_to_imu_offset_ns": 0,
        "cam_time_offset_ns": 0,
    }}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "calibration.json").write_text(json.dumps(calibration, indent=2) + "\n")
    mav0 = args.out / "mav0"

    img_csv = next(args.raw.glob("*img_*.csv"))
    img_dir = next(p for p in args.raw.iterdir() if p.is_dir() and "images" in p.name)
    frames = [line.split(",") for line in img_csv.read_text().splitlines()
              if line.strip() and not line.startswith("#")]
    frames = [(int(t) + shift_ns, name.strip()) for t, name in frames]
    data = mav0 / "cam0" / "data"
    data.mkdir(parents=True, exist_ok=True)

    def convert(frame):
        ns, name = frame
        target = data / f"{ns}.png"
        if not target.exists():
            image = np.asarray(Image.open(img_dir / name).convert("L"))
            Image.fromarray(resample(image, source, inside)).save(target)
        return f"{ns},{ns}.png"

    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(convert, frames))
    (mav0 / "cam0" / "data.csv").write_text("#timestamp [ns],filename\n" + "\n".join(rows) + "\n")

    imu_csv = next(args.raw.glob("*imu_*.csv"))
    (mav0 / "imu0").mkdir(parents=True, exist_ok=True)
    (mav0 / "imu0" / "data.csv").write_text(imu_csv.read_text())

    # Pressure-sensor depth (metres, positive down) for basalt_euroc_vio_demo --depth-csv.
    depth_csv = next(args.raw.glob("*depth_*.csv"), None)
    if depth_csv is not None:
        (mav0 / "depth0").mkdir(parents=True, exist_ok=True)
        (mav0 / "depth0" / "data.csv").write_text(depth_csv.read_text())

    # Ground truth: "img_number tx ty tz qx qy qz qw", the camera's pose.
    gt_rows = []
    for line in args.groundtruth.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        v = line.split()
        index = int(float(v[0]))
        if index >= len(frames):
            continue
        ns = frames[index][0]
        gt_rows.append(f"{ns // 1_000_000_000}.{ns % 1_000_000_000:09d} " + " ".join(v[1:8]))
    (args.out / "gt_base.tum").write_text("\n".join(gt_rows) + "\n")
    p = np.array([[float(x) for x in r.split()[1:4]] for r in gt_rows])
    (args.out / "extrinsics.json").write_text(json.dumps({
        "T_base_imu": cam["T_cam_imu"].tolist(),
        "note": "ground truth is the camera pose (COLMAP); base = camera",
        "timeshift_cam_imu_ns": shift_ns,
        "double_sphere_fit": {"kb4": kb4, "ds": list(map(float, ds)),
                              "fit_within_60_deg_rms_px": rms, "fit_within_60_deg_max_px": worst,
                              "resampled_pixels_with_data": float(inside.mean())}}, indent=2) + "\n")
    print(json.dumps({"images": len(frames), "imu_samples": imu_csv.read_text().count("\n") - 1,
                      "ground_truth_samples": len(gt_rows),
                      "ground_truth_length_m": float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()),
                      "fit_rms_px": rms}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
