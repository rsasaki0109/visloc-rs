#!/usr/bin/env python3
"""Make EuRoC sequences and calibrations with injected sensor faults.

For testing failure detection (docs/localization_integrity.md) against faults
a deployed system meets, rather than ones injected into logged statistics:

- `imu-shift`: a copy of a sequence whose IMU timestamps are shifted by
  `--shift-ms` (a camera-IMU clock offset), from `--from-fraction` of the
  run on (0: the whole run; 0.5: from the middle, a fault with an onset).
  Images and ground truth are symlinked, so the copy is small.
- `imu-drop`: a copy of a sequence with the IMU samples of `--from-s`
  (seconds from the first IMU sample) to `--from-s + --for-s` removed: an
  IMU dropout. Repeat `--from-s` for several. Images are symlinked.
  `--with-cameras` drops the camera frames of those spans too, as
  `visloc_vio_node` does when its frame queue overflows while the IMU is
  silent: the estimator then sees one IMU interval across the dropout.
- `extrinsic`: a calibration JSON (Basalt format) whose camera rig is
  rotated by `--rotate-deg` about the IMU's (1, 1, 0) axis: every camera's
  `T_imu_cam`, rotation and translation, so the stereo pair stays
  consistent and only the camera-IMU extrinsic is wrong.

Prints the fault's onset (ns, IMU clock) for `imu-shift`.

    python3 scripts/make_euroc_faults.py imu-shift --sequence $D/MH_03_medium \
        --out $F/MH_03_medium_imu30ms_mid --shift-ms 30 --from-fraction 0.5
    python3 scripts/make_euroc_faults.py extrinsic \
        --calibration configs/basalt/variants/official_euroc_ds/euroc_ds_calib.json \
        --out $F/calib_rot3deg.json --rotate-deg 3
"""

import argparse
import json
import math
import os
from pathlib import Path


def quaternion_multiply(a, b):
    """Hamilton product of `[x, y, z, w]` quaternions."""
    x1, y1, z1, w1 = a
    x2, y2, z2, w2 = b
    return [
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ]


def shift_imu(sequence, out, shift_ms, from_fraction):
    source = Path(sequence) / "mav0"
    target = Path(out) / "mav0"
    (target / "imu0").mkdir(parents=True, exist_ok=True)
    for name in os.listdir(source):
        if name != "imu0" and not (target / name).exists():
            os.symlink((source / name).resolve(), target / name)
    lines = (source / "imu0" / "data.csv").read_text(encoding="utf-8").splitlines()
    header = [line for line in lines if line.startswith("#")]
    rows = [line for line in lines if line and not line.startswith("#")]
    stamps = [int(row.split(",", 1)[0]) for row in rows]
    onset = stamps[0] + int(from_fraction * (stamps[-1] - stamps[0]))
    shift_ns = round(shift_ms * 1e6)
    with open(target / "imu0" / "data.csv", "w", encoding="utf-8") as file:
        file.write("\n".join(header) + "\n")
        for row, stamp in zip(rows, stamps):
            shifted = stamp + shift_ns if stamp >= onset else stamp
            file.write(f"{shifted}{row[row.index(','):]}\n")
    print(f"onset_ns {onset}")


def copy_with_imu_rows(sequence, out, keep):
    """Symlinks all but `imu0`; writes the IMU rows whose stamp `keep` accepts."""
    source = Path(sequence) / "mav0"
    target = Path(out) / "mav0"
    (target / "imu0").mkdir(parents=True, exist_ok=True)
    for name in os.listdir(source):
        if name != "imu0" and not (target / name).exists():
            os.symlink((source / name).resolve(), target / name)
    lines = (source / "imu0" / "data.csv").read_text(encoding="utf-8").splitlines()
    header = [line for line in lines if line.startswith("#")]
    rows = [line for line in lines if line and not line.startswith("#")]
    stamps = [int(row.split(",", 1)[0]) for row in rows]
    kept = [row for row, stamp in zip(rows, stamps) if keep(stamp - stamps[0])]
    (target / "imu0" / "data.csv").write_text(
        "\n".join(header + kept) + "\n", encoding="utf-8"
    )
    return stamps[0], len(rows) - len(kept)


def drop_imu(sequence, out, from_s, for_s, with_cameras=False):
    spans = [(round(f * 1e9), round((f + for_s) * 1e9)) for f in from_s]
    first, dropped = copy_with_imu_rows(
        sequence, out, lambda t: not any(a <= t < b for a, b in spans)
    )
    if with_cameras:
        source = Path(sequence) / "mav0"
        target = Path(out) / "mav0"
        for camera in ("cam0", "cam1"):
            if not (source / camera).is_dir():
                continue
            (target / camera).unlink()
            (target / camera).mkdir()
            for name in os.listdir(source / camera):
                if name != "data.csv":
                    os.symlink((source / camera / name).resolve(), target / camera / name)
            lines = (source / camera / "data.csv").read_text(encoding="utf-8").splitlines()
            kept = [
                line
                for line in lines
                if line.startswith("#")
                or not line
                or not any(
                    first + a <= int(line.split(",", 1)[0]) < first + b for a, b in spans
                )
            ]
            (target / camera / "data.csv").write_text("\n".join(kept) + "\n", encoding="utf-8")
            print(f"{camera}_dropped {len(lines) - len(kept)}")
    for a, b in spans:
        print(f"gap_ns {first + a} {first + b}")
    print(f"dropped {dropped}")


def rotate_extrinsic(calibration, out, rotate_deg):
    data = json.loads(Path(calibration).read_text(encoding="utf-8"))
    value = data.get("value0", data)
    half = math.radians(rotate_deg) / 2
    axis = 1 / math.sqrt(2)
    delta = [math.sin(half) * axis, math.sin(half) * axis, 0.0, math.cos(half)]
    inverse = [-delta[0], -delta[1], -delta[2], delta[3]]
    for camera in value["T_imu_cam"]:
        rotation = quaternion_multiply(
            delta, [camera["qx"], camera["qy"], camera["qz"], camera["qw"]]
        )
        camera["qx"], camera["qy"], camera["qz"], camera["qw"] = rotation
        position = quaternion_multiply(
            quaternion_multiply(delta, [camera["px"], camera["py"], camera["pz"], 0.0]),
            inverse,
        )
        camera["px"], camera["py"], camera["pz"] = position[:3]
    Path(out).write_text(json.dumps(data, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    imu = commands.add_parser("imu-shift")
    imu.add_argument("--sequence", required=True, help="EuRoC sequence directory")
    imu.add_argument("--out", required=True)
    imu.add_argument("--shift-ms", type=float, required=True)
    imu.add_argument("--from-fraction", type=float, default=0.0)
    drop = commands.add_parser("imu-drop")
    drop.add_argument("--sequence", required=True, help="EuRoC sequence directory")
    drop.add_argument("--out", required=True)
    drop.add_argument("--from-s", type=float, action="append", required=True)
    drop.add_argument("--for-s", type=float, required=True)
    drop.add_argument("--with-cameras", action="store_true")
    extrinsic = commands.add_parser("extrinsic")
    extrinsic.add_argument("--calibration", required=True)
    extrinsic.add_argument("--out", required=True)
    extrinsic.add_argument("--rotate-deg", type=float, required=True)
    args = parser.parse_args()
    if args.command == "imu-shift":
        if not 0.0 <= args.from_fraction < 1.0:
            parser.error("--from-fraction must be in [0, 1)")
        shift_imu(args.sequence, args.out, args.shift_ms, args.from_fraction)
    elif args.command == "imu-drop":
        if args.for_s <= 0:
            parser.error("--for-s must be positive")
        drop_imu(args.sequence, args.out, args.from_s, args.for_s, args.with_cameras)
    else:
        rotate_extrinsic(args.calibration, args.out, args.rotate_deg)


if __name__ == "__main__":
    main()
