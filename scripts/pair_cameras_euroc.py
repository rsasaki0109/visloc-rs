#!/usr/bin/env python3
"""Pair two mono EuRoC sequences (same IMU, different cameras) into one
two-camera sequence: cam0 from --cam0, cam1 from --cam1.

The VIO reads cam0/cam1 frames with equal timestamps. Two cameras that run
at different rates (SubT-MRS: RGB 24.5 Hz, thermal 30 Hz) never share one,
so each cam0 frame takes the nearest cam1 frame (within --tolerance-ms)
under cam0's timestamp. The images are symlinked, not copied. The
calibration is cam0's with cam1's camera appended.

  python3 scripts/pair_cameras_euroc.py --cam0 smoke_room --cam1 th_ff --out fused
"""

from __future__ import annotations

import argparse
import json
import os
import shutil

import numpy as np


def timestamps(root: str) -> np.ndarray:
    with open(os.path.join(root, "mav0/cam0/data.csv")) as f:
        return np.array([int(line.split(",")[0]) for line in f if line.strip() and line[0] != "#"])


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cam0", required=True, help="EuRoC sequence whose cam0 becomes cam0 (and its IMU)")
    p.add_argument("--cam1", required=True, help="EuRoC sequence whose cam0 becomes cam1")
    p.add_argument("--out", required=True)
    p.add_argument("--tolerance-ms", type=float, default=20.0)
    args = p.parse_args()
    cam0, cam1, out = (os.path.abspath(x) for x in (args.cam0, args.cam1, args.out))

    t0, t1 = timestamps(cam0), timestamps(cam1)
    for cam in ("cam0", "cam1"):
        os.makedirs(os.path.join(out, "mav0", cam, "data"), exist_ok=True)
    imu = os.path.join(out, "mav0/imu0")
    if not os.path.lexists(imu):
        os.symlink(os.path.join(cam0, "mav0/imu0"), imu)

    rows, offsets = ["#timestamp [ns],filename"], []
    for t in t0:
        j = np.searchsorted(t1, t)
        k = min((i for i in (j - 1, j) if 0 <= i < len(t1)), key=lambda i: abs(t1[i] - t))
        if abs(t1[k] - t) > args.tolerance_ms * 1e6:
            continue
        offsets.append(abs(t1[k] - t) * 1e-6)
        for cam, src, stamp in (("cam0", cam0, t), ("cam1", cam1, t1[k])):
            link = os.path.join(out, "mav0", cam, "data", f"{t}.png")
            if not os.path.lexists(link):
                os.symlink(os.path.join(src, "mav0/cam0/data", f"{stamp}.png"), link)
        rows.append(f"{t},{t}.png")
    for cam in ("cam0", "cam1"):
        with open(os.path.join(out, "mav0", cam, "data.csv"), "w") as f:
            f.write("\n".join(rows) + "\n")

    with open(os.path.join(cam0, "calibration.json")) as f:
        calib = json.load(f)
    with open(os.path.join(cam1, "calibration.json")) as f:
        second = json.load(f)["value0"]
    for key in ("T_imu_cam", "intrinsics", "resolution"):
        calib["value0"][key] = calib["value0"][key][:1] + second[key][:1]
    with open(os.path.join(out, "calibration.json"), "w") as f:
        json.dump(calib, f, indent=2)
    for name in ("gt_base.tum", "extrinsics.json"):
        if os.path.exists(os.path.join(cam0, name)):
            shutil.copy(os.path.join(cam0, name), os.path.join(out, name))
    print(json.dumps({"frames": len(rows) - 1, "cam0_frames": len(t0),
                      "offset_ms_median": float(np.median(offsets)), "offset_ms_max": float(max(offsets))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
