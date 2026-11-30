#!/usr/bin/env python3
"""Check a VIO trajectory's metric scale against its own IMU (no ground truth).

Over short windows, the velocity change of the trajectory must equal the
integrated IMU acceleration: s * dv_traj = sum(R (f - b_a) + g) dt.
`s` (the factor the trajectory must be multiplied by) and a constant
body-frame accelerometer bias b_a are fitted by least squares. A trajectory
whose stereo depth is biased (e.g. a stereo yaw error, see
docs/uzh_fpv_drone_racing.md) shows up as s != 1.

Input: an EuRoC/ASL sequence (mav0/imu0/data.csv, raw IMU) and a TUM
trajectory of IMU poses (timestamps in seconds, world z up, gravity -9.81).

  python3 scripts/vio_imu_scale_check.py --sequence /data/fpv/indoor_forward_9 \\
      --estimate target/fpv_if9/trajectory.tum
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def quat_matrices(q):
    x, y, z, w = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], 1)


def slerp_rotations(times, quats, query):
    """Nearest-neighbour-in-between rotation (normalised linear quaternion
    interpolation), good enough at 15-30 Hz keyframe spacing."""
    idx = np.clip(np.searchsorted(times, query) - 1, 0, len(times) - 2)
    t0, t1 = times[idx], times[idx + 1]
    a = ((query - t0) / np.maximum(t1 - t0, 1e-9)).clip(0, 1)[:, None]
    q0, q1 = quats[idx], quats[idx + 1].copy()
    q1[(q0 * q1).sum(1) < 0] *= -1
    return quat_matrices(q0 * (1 - a) + q1 * a)


def scale_check(sequence: Path, estimate: Path, window_s=0.5, skip_s=2.0):
    imu = np.loadtxt(sequence / "mav0/imu0/data.csv", delimiter=",", skiprows=1)
    t_imu = imu[:, 0] * 1e-9
    gyro, accel = imu[:, 1:4], imu[:, 4:7]
    est = np.loadtxt(estimate)
    est = est[np.argsort(est[:, 0])]
    t, p, q = est[:, 0], est[:, 1:4], est[:, 4:8]
    m = (t_imu >= t[0] + skip_s) & (t_imu <= t[-1])
    t_imu, accel = t_imu[m], accel[m]
    rot = slerp_rotations(t, q, t_imu)
    dt = np.gradient(t_imu)
    g = np.array([0.0, 0.0, -9.81])
    # velocity of the trajectory from smoothed central differences
    h = 0.05
    def vel(tq):
        return (np.stack([np.interp(tq + h, t, p[:, i]) for i in range(3)], 1)
                - np.stack([np.interp(tq - h, t, p[:, i]) for i in range(3)], 1)) / (2 * h)
    starts = np.arange(t_imu[0] + h, t_imu[-1] - window_s - h, window_s / 2)
    rows, rhs = [], []
    cum_world = np.cumsum((np.einsum("nij,nj->ni", rot, accel) + g) * dt[:, None], axis=0)
    cum_rot = np.cumsum(rot * dt[:, None, None], axis=0)
    for a in starts:
        i0, i1 = np.searchsorted(t_imu, [a, a + window_s])
        if i1 - i0 < 10:
            continue
        dv = vel(np.array([a + window_s]))[0] - vel(np.array([a]))[0]
        imu_dv = cum_world[i1 - 1] - cum_world[i0]
        int_r = cum_rot[i1 - 1] - cum_rot[i0]
        # s * dv + int_R b = imu_dv
        for k in range(3):
            rows.append(np.concatenate([[dv[k]], int_r[k]]))
            rhs.append(imu_dv[k])
    a_mat, b_vec = np.array(rows), np.array(rhs)
    w = np.ones(len(b_vec))
    for _ in range(5):  # Huber IRLS
        sol, *_ = np.linalg.lstsq(a_mat * w[:, None], b_vec * w, rcond=None)
        r = a_mat @ sol - b_vec
        sigma = 1.4826 * np.median(np.abs(r))
        w = np.sqrt(np.minimum(1.0, 1.5 * sigma / np.maximum(np.abs(r), 1e-12)))
    return {"scale": float(sol[0]), "accel_bias": sol[1:].round(4).tolist(),
            "windows": len(b_vec) // 3, "residual_m_s": float(sigma)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sequence", type=Path, required=True)
    parser.add_argument("--estimate", type=Path, required=True)
    parser.add_argument("--window-s", type=float, default=0.5)
    args = parser.parse_args()
    print(json.dumps(scale_check(args.sequence, args.estimate, args.window_s)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
