#!/usr/bin/env python3
"""Flat-field correction + CLAHE for a converted thermal EuRoC sequence.

The SubT-MRS thermal camera shows a per-pixel fixed pattern (noise and
round blobs from the lens or sensor) that does not move with the scene.
Where the scene itself has little thermal contrast (indoors, everything at
room temperature) the KLT tracker locks onto that pattern, and the VIO
thinks the robot is standing still.

The fixed pattern is estimated as the mean high-pass image over the moving
part of the recording (the scene averages out, the pattern does not),
subtracted from every frame, then the frame is contrast-equalized (CLAHE)
and optionally blurred (`--blur`): the pattern is not removed completely,
and on a blank wall the corners still land on what is left of it.
This uses the whole recording, so it is an offline calibration step, like
a flat-field shot taken once per camera.

  python3 scripts/thermal_flat_field.py --src smoke_room_thermal --dst th_ff \\
      --from-frame 3000 --mask-bottom 80
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True, help="EuRoC directory from subt_mrs_to_euroc.py --camera thermal")
    p.add_argument("--dst", required=True)
    p.add_argument("--from-frame", type=int, default=0,
                   help="estimate the pattern from this frame on (skip a standing start)")
    p.add_argument("--step", type=int, default=10, help="use every n-th frame for the estimate")
    p.add_argument("--sigma", type=float, default=12.0, help="high-pass blur sigma (px)")
    p.add_argument("--clahe-clip", type=float, default=3.0)
    p.add_argument("--blur", type=float, default=0.0,
                   help="Gaussian blur sigma (px) after CLAHE: suppresses the remaining "
                        "pixel-level pattern, so corners land on real structure")
    p.add_argument("--mask-bottom", type=int, default=80)
    args = p.parse_args()

    frames = sorted(glob.glob(os.path.join(args.src, "mav0/cam0/data/*.png")))
    sample = frames[args.from_frame::args.step]
    pattern = np.zeros(cv2.imread(frames[0], cv2.IMREAD_GRAYSCALE).shape)
    for path in sample:
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE).astype(np.float64)
        pattern += image - cv2.GaussianBlur(image, (0, 0), args.sigma)
    pattern /= len(sample)

    clahe = cv2.createCLAHE(clipLimit=args.clahe_clip, tileGridSize=(8, 8))
    out_dir = os.path.join(args.dst, "mav0/cam0/data")
    os.makedirs(out_dir, exist_ok=True)

    def correct(path: str) -> None:
        image = np.clip(cv2.imread(path, cv2.IMREAD_GRAYSCALE) - pattern, 0, 255).astype(np.uint8)
        image = clahe.apply(image)
        if args.blur > 0:
            image = cv2.GaussianBlur(image, (0, 0), args.blur)
        if args.mask_bottom:
            image[-args.mask_bottom:] = 0
        cv2.imwrite(os.path.join(out_dir, os.path.basename(path)), image)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(correct, frames))
    shutil.copy(os.path.join(args.src, "mav0/cam0/data.csv"), os.path.join(args.dst, "mav0/cam0/data.csv"))
    for name in ("calibration.json", "extrinsics.json", "gt_base.tum"):
        shutil.copy(os.path.join(args.src, name), os.path.join(args.dst, name))
    imu = os.path.join(args.dst, "mav0/imu0")
    if not os.path.exists(imu):
        shutil.copytree(os.path.join(args.src, "mav0/imu0"), imu)
    print(f"{len(frames)} frames, pattern from {len(sample)}, pattern rms {pattern.std():.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
