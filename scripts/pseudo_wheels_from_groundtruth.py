#!/usr/bin/env python3
"""Pseudo wheel odometry from a EuRoC ground truth, for data without wheels.

Takes the ground-truth IMU poses (`state_groundtruth_estimate0/data.csv`),
puts the planar errors of `degrade_wheel_odometry.py` on them (position x, y
and heading; the same options), and keeps tilt and height. Writes TUM poses
of the IMU itself, so the localizer takes them with
`--odometry FILE --imu-from-body 0,0,0,0,0,0,1`.

The heading is that of the IMU axis nearest horizontal. It is not a flat
wheel pose: a head-worn IMU tilts with every nod, and the fusion's yaw of a
flat pose would disagree with the VIO's by the tilt (Aria's IMU x axis
points almost straight down).

    scripts/pseudo_wheels_from_groundtruth.py \\
        ramp/mav0/state_groundtruth_estimate0/data.csv wheels_L2.tum \\
        --scale 1.05 --yaw-per-m 3 --yaw-noise 1 --slips 2 --bump-deg 2
"""
import argparse
import importlib.util
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

_spec = importlib.util.spec_from_file_location(
    "degrade_wheel_odometry", Path(__file__).with_name("degrade_wheel_odometry.py"))
degrade_wheel_odometry = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(degrade_wheel_odometry)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("groundtruth", help="EuRoC state_groundtruth_estimate0/data.csv")
    ap.add_argument("output", help="TUM poses of the IMU")
    ap.add_argument("--every", type=int, default=10, help="keep every Nth sample (10)")
    degrade_wheel_odometry.add_arguments(ap)
    a = ap.parse_args()
    g = np.loadtxt(a.groundtruth, delimiter=",", comments="#")[:: a.every]
    rotations = Rotation.from_quat(g[:, [5, 6, 7, 4]])
    axes = rotations.as_matrix()  # columns: the IMU axes in the world
    axis = int(np.argmin(np.abs(axes[:, 2, :]).mean(axis=0)))
    forward = axes[:, :, axis]
    heading = np.unwrap(np.arctan2(forward[:, 1], forward[:, 0]))
    rows = [(t, x, y, h) for t, x, y, h in zip(g[:, 0] * 1e-9, g[:, 1], g[:, 2], heading)]
    out = degrade_wheel_odometry.degrade(rows, **degrade_wheel_odometry.errors(a))
    error = np.array([o[3] for o in out]) - heading
    poses = Rotation.from_euler("z", error[:, None]) * rotations
    q = poses.as_quat()
    with open(a.output, "w") as f:
        f.write("# timestamp tx ty tz qx qy qz qw\n")
        for i, (t, x, y, _h) in enumerate(out):
            f.write(f"{t:.9f} {x:.6f} {y:.6f} {g[i, 3]:.6f} "
                    f"{q[i, 0]:.9f} {q[i, 1]:.9f} {q[i, 2]:.9f} {q[i, 3]:.9f}\n")
    print(f"heading from IMU axis {'xyz'[axis]}")


if __name__ == "__main__":
    main()
