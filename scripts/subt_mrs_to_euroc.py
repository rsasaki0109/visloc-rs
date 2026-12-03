#!/usr/bin/env python3
"""Convert a SubT-MRS visual-inertial sequence (e.g. SmokeRoom) to EuRoC/ASL.

SubT-MRS (https://superodometry.com/datasets, Zhao et al., CVPR 2024)
records degraded scenes: smoke, dust, darkness. Its "extracted folder"
zips hold `cam_0/` (RGB PNGs + timestamps.txt), `imu/imu_data.csv` and a
thermal camera. The RGB camera is a wide-angle MEI (unified) model with
radial-tangential distortion, which the VIO does not support, so each
image is remapped to a pinhole camera (Double Sphere with xi = alpha = 0)
and converted to grayscale. The PNGs are read from the zip one at a time,
so the zip does not need to be extracted.

`--camera thermal` converts the 16-bit thermal camera instead: undistorted
to its own pinhole, and tone-mapped to 8 bit with a slowly following
percentile stretch.

The ground truth (`integrated_odom/odometry_data.csv` from the separate
ground-truth zip) is the IMU pose: gt_base.tum with T_base_imu = identity.

  python3 scripts/subt_mrs_to_euroc.py --zip SmokeRoom.zip \\
      --intrinsics smoke_intrinsics.yaml --extrinsics smoke_extrinsics.yaml \\
      --ground-truth odometry_data.csv --out /data/subt/euroc/smoke_room
"""

from __future__ import annotations

import argparse
import io
import json
import re
import zipfile
from pathlib import Path

import cv2
import numpy as np


def yaml_number(text: str, key: str) -> float:
    match = re.search(rf"\b{key}:\s*([-+0-9.eE]+)", text)
    if not match:
        raise ValueError(f"{key} not found")
    return float(match.group(1))


def yaml_matrix(text: str, key: str) -> np.ndarray:
    block = text[text.index(key):]
    data = block[block.index("[") + 1:block.index("]")]
    return np.array([float(v) for v in data.replace("\n", " ").split(",")]).reshape(4, 4)


def mei_maps(intr: str, width: int, height: int, focal: float):
    """cv2.remap maps from a pinhole image to the MEI source image."""
    section = intr[intr.index("rgb_camera"):intr.index("thermal_camera")]
    xi = yaml_number(section, "xi")
    k1, k2, p1, p2 = (yaml_number(section, k) for k in ("k1", "k2", "p1", "p2"))
    g1, g2, u0, v0 = (yaml_number(section, k) for k in ("gamma1", "gamma2", "u0", "v0"))
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    ray = np.stack([(u - width / 2) / focal, (v - height / 2) / focal, np.ones_like(u)], -1)
    ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
    mx = ray[..., 0] / (ray[..., 2] + xi)
    my = ray[..., 1] / (ray[..., 2] + xi)
    r2 = mx * mx + my * my
    radial = 1 + k1 * r2 + k2 * r2 * r2
    xd = mx * radial + 2 * p1 * mx * my + p2 * (r2 + 2 * mx * mx)
    yd = my * radial + p1 * (r2 + 2 * my * my) + 2 * p2 * mx * my
    return (g1 * xd + u0).astype(np.float32), (g2 * yd + v0).astype(np.float32)


def pinhole_maps(intr: str, width: int, height: int):
    """cv2.remap maps undistorting the thermal camera (pinhole + radtan) to
    the same pinhole without distortion, and that pinhole's (fx, fy, cx, cy)."""
    section = intr[intr.index("thermal_camera"):]
    k1, k2, p1, p2 = (yaml_number(section, k) for k in ("k1", "k2", "p1", "p2"))
    fx, fy, cx, cy = (yaml_number(section, k) for k in ("fx", "fy", "cx", "cy"))
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    map_x, map_y = cv2.initUndistortRectifyMap(k, np.array([k1, k2, p1, p2]), None, k,
                                               (width, height), cv2.CV_32FC1)
    return map_x, map_y, (fx, fy, cx, cy)


class ToneMap:
    """16-bit thermal to 8-bit: a 1-99 percentile stretch whose range follows
    the scene slowly (exponential average), so that the brightness does not
    jump from frame to frame and break the optical-flow tracking."""

    def __init__(self, rate: float = 0.05):
        self.rate, self.lo, self.hi = rate, None, None

    def __call__(self, image: np.ndarray) -> np.ndarray:
        lo, hi = np.percentile(image, [1, 99])
        if self.lo is None:
            self.lo, self.hi = lo, hi
        else:
            self.lo += self.rate * (lo - self.lo)
            self.hi += self.rate * (hi - self.hi)
        scale = 255.0 / max(self.hi - self.lo, 1.0)
        return np.clip((image.astype(np.float32) - self.lo) * scale, 0, 255).astype(np.uint8)


def transform_json(t: np.ndarray) -> dict:
    r = t[:3, :3]
    w = np.sqrt(max(1e-12, 1 + np.trace(r))) / 2
    q = np.array([(r[2, 1] - r[1, 2]) / (4 * w), (r[0, 2] - r[2, 0]) / (4 * w),
                  (r[1, 0] - r[0, 1]) / (4 * w), w])
    q /= np.linalg.norm(q)
    return {"px": t[0, 3], "py": t[1, 3], "pz": t[2, 3],
            "qx": q[0], "qy": q[1], "qz": q[2], "qw": q[3]}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zip", type=Path, required=True)
    p.add_argument("--intrinsics", type=Path, required=True)
    p.add_argument("--extrinsics", type=Path, required=True)
    p.add_argument("--ground-truth", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--camera", choices=["rgb", "thermal"], default="rgb",
                   help="rgb: cam_0 (MEI, remapped to pinhole, grayscale); thermal: the "
                        "16-bit thermal camera (undistorted, tone-mapped to 8 bit)")
    p.add_argument("--focal", type=float, default=300.0, help="rgb: pinhole focal length (px)")
    p.add_argument("--mask-bottom", type=int, default=0,
                   help="black out this many bottom rows (the robot's own body)")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--accel-noise-std", type=float, default=0.016)
    p.add_argument("--gyro-noise-std", type=float, default=0.0016)
    p.add_argument("--accel-bias-std", type=float, default=0.001)
    p.add_argument("--gyro-bias-std", type=float, default=0.0001)
    args = p.parse_args()

    intr = args.intrinsics.read_text()
    thermal = args.camera == "thermal"
    t_imu_cam = yaml_matrix(args.extrinsics.read_text(),
                            "thermal_camera_to_imu" if thermal else "rgb_camera_to_imu")
    t_imu_cam[3] = [0, 0, 0, 1]  # the thermal entry's last row is all zeros in the file
    if thermal:
        args.width, args.height = 640, 512
        map_x, map_y, (fx, fy, cx, cy) = pinhole_maps(intr, args.width, args.height)
        tone = ToneMap()
    else:
        map_x, map_y = mei_maps(intr, args.width, args.height, args.focal)
        fx = fy = args.focal
        cx, cy = args.width / 2, args.height / 2
    folder = "thermal" if thermal else "cam_0"

    z = zipfile.ZipFile(args.zip)
    names = z.namelist()
    prefix = next(n for n in names if n.endswith("cam_0/timestamps.txt"))[:-len("cam_0/timestamps.txt")]
    stamps = [int(s) for s in z.read(prefix + f"{folder}/timestamps.txt").split()]
    cam_dir = args.out / "mav0" / "cam0" / "data"
    cam_dir.mkdir(parents=True, exist_ok=True)
    rows = ["#timestamp [ns],filename"]
    for index, stamp in enumerate(stamps):
        name = f"{prefix}{folder}/{index}.png"
        if name not in names:
            continue
        out = cam_dir / f"{stamp}.png"
        if thermal:
            # Tone-map every frame in order, so the running range is right.
            image = tone(cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_UNCHANGED))
        elif not out.exists():
            image = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_GRAYSCALE)
        else:
            image = None
        if image is not None and not out.exists():
            image = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            if args.mask_bottom:
                image[-args.mask_bottom:] = 0
            cv2.imwrite(str(out), image)
        rows.append(f"{stamp},{stamp}.png")
    (args.out / "mav0" / "cam0" / "data.csv").write_text("\n".join(rows) + "\n")

    imu_dir = args.out / "mav0" / "imu0"
    imu_dir.mkdir(parents=True, exist_ok=True)
    imu = [l.split(",") for l in z.read(prefix + "imu/imu_data.csv").decode().splitlines()[1:] if l.strip()]
    lines = ["#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],"
             "a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]"]
    lines += [",".join([r[0].strip()] + [v.strip() for v in r[5:11]]) for r in imu]
    (imu_dir / "data.csv").write_text("\n".join(lines) + "\n")

    intr_json = {"camera_type": "ds", "intrinsics": {
        "fx": fx, "fy": fy, "cx": cx, "cy": cy,
        "xi": 0.0, "alpha": 0.0}}
    calibration = {"value0": {
        "T_imu_cam": [transform_json(t_imu_cam)],
        "intrinsics": [intr_json],
        "resolution": [[args.width, args.height]],
        "vignette": [],
        "calib_accel_bias": [0.0] * 9,
        "calib_gyro_bias": [0.0] * 12,
        "imu_update_rate": round(1e9 / np.median(np.diff([int(r[0]) for r in imu]))),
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
    (args.out / "calibration.json").write_text(json.dumps(calibration, indent=2) + "\n")

    gt = [l.split(",") for l in args.ground_truth.read_text().splitlines()[1:] if l.strip()]
    (args.out / "gt_base.tum").write_text("\n".join(
        f"{int(r[0]) * 1e-9:.9f} " + " ".join(v.strip() for v in r[1:8]) for r in gt) + "\n")
    (args.out / "extrinsics.json").write_text(json.dumps(
        {"T_base_imu": np.eye(4).tolist(), "note": "ground truth is the IMU pose"}, indent=2) + "\n")
    p_gt = np.array([[float(v) for v in r[1:4]] for r in gt])
    print(json.dumps({"frames": len(rows) - 1, "imu_samples": len(imu), "ground_truth_samples": len(gt),
                      "ground_truth_length_m": float(np.linalg.norm(np.diff(p_gt, axis=0), axis=1).sum()),
                      "duration_s": (stamps[-1] - stamps[0]) * 1e-9}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
