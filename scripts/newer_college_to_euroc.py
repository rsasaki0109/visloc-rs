#!/usr/bin/env python3
"""Turn a Newer College (2021, Alphasense) sequence into the EuRoC layout.

    python scripts/newer_college_to_euroc.py bag --out DIR/quad-easy \\
        --gt GT.csv --cam-shift-s 0.0018008 BAG [BAG ...]
    python scripts/newer_college_to_euroc.py calib --kalibr CAMCHAIN_IMUCAM.yaml --out CALIB.json

`bag` reads the sequence's ROS bags (local paths or https URLs, in time
order; Park comes in 8 parts) as a stream and keeps only the front stereo
pair and the Alphasense IMU: DIR/mav0/cam0, cam1 (8-bit PNG, the stereo pairs
present in both), imu0 (EuRoC columns) and mocap0 (the ground truth, moved
from the `base` frame to the IMU frame with halo_description's URDF, in the
layout of TUM-VI's mocap0). The bags, mostly Ouster LiDAR packets, are not
stored. Image stamps are moved onto the IMU clock by Kalibr's
timeshift_cam_imu (t_imu = t_cam + shift).

`calib` writes a Basalt calibration from the Kalibr camera-IMU calibration
shipped with each collection: the pinhole-equidistant (Kannala-Brandt)
cameras are refitted with the double-sphere model, the only one visloc's
Basalt reads, and the fit's reprojection RMS over the image is printed. The
IMU noise is not in the dataset; the BMI085's is taken as TUM-VI's BMI160's.
"""
import argparse
import csv
import io
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rosbag_stream

CAM_TOPICS = ("/alphasense_driver_ros/cam0/compressed", "/alphasense_driver_ros/cam1/compressed")
IMU_TOPIC = "/alphasense_driver_ros/imu"
# halo_description (urdf/halo.urdf): base -> alphasense_mount (identity) -> imu_link.
BASE_T_IMU = np.array([6e-3, -8.55e-3, 17.4e-3])
BASE_R_IMU = np.diag([1.0, -1.0, -1.0])  # roll pi
# TUM-VI's BMI160 noise (configs/basalt/tumvi/tumvi_512_ds_calib.json).
IMU_NOISE = {
    "accel_noise_std": [0.016] * 3,
    "gyro_noise_std": [0.000282] * 3,
    "accel_bias_std": [0.001] * 3,
    "gyro_bias_std": [0.0001] * 3,
}


def parse_imu(data):
    stamp, i = rosbag_stream.header_stamp_ns(data)
    i += 4 * 8 + 9 * 8  # orientation, its covariance
    gyro = struct.unpack_from("<3d", data, i)
    accel = struct.unpack_from("<3d", data, i + 3 * 8 + 9 * 8)
    return stamp, gyro, accel


def parse_compressed_image(data):
    stamp, i = rosbag_stream.header_stamp_ns(data)
    (fmt_len,) = struct.unpack_from("<I", data, i)
    i += 4 + fmt_len
    (n,) = struct.unpack_from("<I", data, i)
    return stamp, data[i + 4 : i + 4 + n]


def quat_wxyz_to_matrix(w, x, y, z):
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_to_quat_wxyz(r):
    w = np.sqrt(max(0.0, 1 + r[0, 0] + r[1, 1] + r[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + r[0, 0] - r[1, 1] - r[2, 2])) / 2, r[2, 1] - r[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - r[0, 0] + r[1, 1] - r[2, 2])) / 2, r[0, 2] - r[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - r[0, 0] - r[1, 1] + r[2, 2])) / 2, r[1, 0] - r[0, 1])
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def ground_truth_to_imu(rows):
    """Newer College GT rows (sec, nsec, x, y, z, qx, qy, qz, qw) of `base` -> IMU poses."""
    out = []
    for sec, nsec, x, y, z, qx, qy, qz, qw in rows:
        r = quat_wxyz_to_matrix(qw, qx, qy, qz)
        p = np.array([x, y, z]) + r @ BASE_T_IMU
        q = matrix_to_quat_wxyz(r @ BASE_R_IMU)
        out.append((int(sec) * 1_000_000_000 + int(nsec), *p, *q))
    return out


def convert_bags(sources, out, gt_rows, cam_shift_ns, log=print, messages=rosbag_stream.messages):
    from PIL import Image

    mav0 = Path(out) / "mav0"
    for cam in ("cam0", "cam1"):
        (mav0 / cam / "data").mkdir(parents=True, exist_ok=True)
    (mav0 / "imu0").mkdir(parents=True, exist_ok=True)
    stamps = {"cam0": set(), "cam1": set()}
    imu = []
    for source in sources:
        log(f"reading {source}")
        for topic, data in messages(source, CAM_TOPICS + (IMU_TOPIC,), log):
            if topic == IMU_TOPIC:
                imu.append(parse_imu(data))
                continue
            cam = "cam0" if topic == CAM_TOPICS[0] else "cam1"
            stamp, payload = parse_compressed_image(data)
            stamp += cam_shift_ns
            Image.open(io.BytesIO(payload)).convert("L").save(mav0 / cam / "data" / f"{stamp}.png")
            stamps[cam].add(stamp)
    pairs = sorted(stamps["cam0"] & stamps["cam1"])
    for cam in ("cam0", "cam1"):
        for stamp in stamps[cam].difference(pairs):
            (mav0 / cam / "data" / f"{stamp}.png").unlink()
        with open(mav0 / cam / "data.csv", "w", newline="") as f:
            f.write("#timestamp [ns],filename\n")
            f.writelines(f"{s},{s}.png\n" for s in pairs)
    imu.sort()
    with open(mav0 / "imu0" / "data.csv", "w", newline="") as f:
        f.write(
            "#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],"
            "a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]\n"
        )
        last = None
        for stamp, g, a in imu:
            if stamp == last:
                continue
            last = stamp
            f.write(f"{stamp},{g[0]:.10f},{g[1]:.10f},{g[2]:.10f},{a[0]:.10f},{a[1]:.10f},{a[2]:.10f}\n")
    if gt_rows:
        (mav0 / "mocap0").mkdir(parents=True, exist_ok=True)
        with open(mav0 / "mocap0" / "data.csv", "w", newline="") as f:
            f.write("#timestamp [ns], p_RS_R_x [m], p_RS_R_y [m], p_RS_R_z [m], q_RS_w [], q_RS_x [], q_RS_y [], q_RS_z []\n")
            f.writelines(f"{row[0]}," + ",".join(f"{v:.9f}" for v in row[1:]) + "\n" for row in ground_truth_to_imu(gt_rows))
    unpaired = len(stamps["cam0"]) + len(stamps["cam1"]) - 2 * len(pairs)
    log(f"{len(pairs)} stereo pairs ({unpaired} unpaired images dropped), {len(imu)} IMU samples")
    return len(pairs), len(imu)


def kb4_project(p, fx, fy, cx, cy, k):
    x, y, z = p
    r = np.hypot(x, y)
    theta = np.arctan2(r, z)
    t2 = theta * theta
    d = theta * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))))
    s = np.where(r > 1e-12, d / np.maximum(r, 1e-12), 1.0)
    return np.stack([fx * x * s + cx, fy * y * s + cy])


def kb4_unproject(uv, fx, fy, cx, cy, k):
    mx, my = (uv[0] - cx) / fx, (uv[1] - cy) / fy
    rd = np.hypot(mx, my)
    theta = rd.copy()
    for _ in range(20):
        t2 = theta * theta
        f = theta * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3])))) - rd
        df = 1 + t2 * (3 * k[0] + t2 * (5 * k[1] + t2 * (7 * k[2] + 9 * t2 * k[3])))
        theta -= f / df
    s = np.where(rd > 1e-12, np.sin(theta) / np.maximum(rd, 1e-12), 1.0)
    return np.stack([mx * s, my * s, np.cos(theta)])


def ds_project(p, fx, fy, cx, cy, xi, alpha):
    x, y, z = p
    d1 = np.sqrt(x * x + y * y + z * z)
    zx = xi * d1 + z
    d2 = np.sqrt(x * x + y * y + zx * zx)
    den = alpha * d2 + (1 - alpha) * zx
    return np.stack([fx * x / den + cx, fy * y / den + cy])


def fit_double_sphere(intrinsics, distortion, resolution, step=10):
    """Double-sphere parameters reproducing a Kannala-Brandt camera over its image."""
    from scipy.optimize import least_squares

    fx, fy, cx, cy = intrinsics
    w, h = resolution
    u, v = np.meshgrid(np.arange(0, w, step, dtype=float), np.arange(0, h, step, dtype=float))
    uv = np.stack([u.ravel(), v.ravel()])
    rays = kb4_unproject(uv, fx, fy, cx, cy, distortion)
    assert np.abs(kb4_project(rays, fx, fy, cx, cy, distortion) - uv).max() < 1e-6

    def residual(params):
        return (ds_project(rays, *params) - uv).ravel()

    fit = least_squares(residual, [fx, fy, cx, cy, 0.0, 0.5], bounds=([0, 0, 0, 0, -1, 0], [np.inf] * 4 + [1, 1]))
    rms = float(np.sqrt(np.mean(fit.fun**2)))
    return dict(zip(("fx", "fy", "cx", "cy", "xi", "alpha"), map(float, fit.x))), rms


def basalt_calibration(kalibr):
    cams = [kalibr[name] for name in ("cam0", "cam1")]
    t_imu_cam, intrinsics, fits = [], [], []
    for cam in cams:
        if cam["camera_model"] != "pinhole" or cam["distortion_model"] != "equidistant":
            raise ValueError("expected Kalibr pinhole-equidistant cameras")
        t = np.linalg.inv(np.array(cam["T_cam_imu"], dtype=float))
        q = matrix_to_quat_wxyz(t[:3, :3])
        t_imu_cam.append({"px": t[0, 3], "py": t[1, 3], "pz": t[2, 3], "qx": q[1], "qy": q[2], "qz": q[3], "qw": q[0]})
        ds, rms = fit_double_sphere(cam["intrinsics"], cam["distortion_coeffs"], cam["resolution"])
        intrinsics.append({"camera_type": "ds", "intrinsics": ds})
        fits.append(rms)
    identity = {"px": 0.0, "py": 0.0, "pz": 0.0, "qx": 0.0, "qy": 0.0, "qz": 0.0, "qw": 1.0}
    calib = {
        "T_imu_cam": t_imu_cam,
        "intrinsics": intrinsics,
        "resolution": [list(cam["resolution"]) for cam in cams],
        "calib_accel_bias": [0.0] * 9,
        "calib_gyro_bias": [0.0] * 12,
        "imu_update_rate": 200.0,
        **IMU_NOISE,
        "T_mocap_world": identity,
        "T_imu_marker": identity,
        "mocap_time_offset_ns": 0,
        "mocap_to_imu_offset_ns": 0,
        "cam_time_offset_ns": 0,
    }
    return {"value0": calib}, fits


def read_gt(path):
    with open(path, encoding="utf-8") as f:
        return [tuple(float(v) for v in row) for row in csv.reader(f) if row and not row[0].startswith("#")]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    bag = sub.add_parser("bag")
    bag.add_argument("bags", nargs="+", help="the sequence's bags, paths or URLs, in time order")
    bag.add_argument("--out", required=True, type=Path)
    bag.add_argument("--gt", help="the sequence's ground-truth CSV (sec,nsec,x,y,z,qx,qy,qz,qw)")
    bag.add_argument("--cam-shift-s", type=float, default=0.0, help="Kalibr timeshift_cam_imu of cam0")
    cal = sub.add_parser("calib")
    cal.add_argument("--kalibr", required=True, help="the collection's cam0-1 camchain-imucam.yaml")
    cal.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    log = lambda m: print(m, flush=True)
    if args.command == "bag":
        gt = read_gt(args.gt) if args.gt else None
        convert_bags(args.bags, args.out, gt, round(args.cam_shift_s * 1e9), log)
    else:
        import yaml

        with open(args.kalibr, encoding="utf-8") as f:
            calib, fits = basalt_calibration(yaml.safe_load(f))
        args.out.write_text(json.dumps(calib, indent=4), encoding="utf-8")
        log(f"double-sphere fit RMS over the image: cam0 {fits[0]:.4f} px, cam1 {fits[1]:.4f} px -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
