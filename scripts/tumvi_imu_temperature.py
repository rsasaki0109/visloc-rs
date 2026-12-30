#!/usr/bin/env python3
"""Extract the IMU temperature of a TUM-VI sequence from its ROS bag.

    python scripts/tumvi_imu_temperature.py outdoors4 OUT.csv

TUM-VI records the BMI160's temperature, but only its ROS bags carry it: the
EuRoC/ASL export that scripts/tumvi_fetch.py reads has no temperature column.
In the bags, each /imu0 message (sensor_msgs/Imu) holds the temperature in
degrees Celsius in orientation_covariance[1] (Schubert et al., IROS 2018,
section V-B). The bag (calibrated, 512 px; 15-17 GB for the long sequences) is
read as a stream and not stored: only the /imu0 messages are decoded, and
OUT.csv gets one row per message, `timestamp_ns,temperature_c` (the header
stamp, the IMU clock that the EuRoC export's imu0/data.csv uses). A dropped
connection is resumed from the last chunk read (HTTP Range).
"""
import argparse
import csv
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rosbag_stream
from rosbag_stream import (  # noqa: F401  (re-exported)
    MAGIC,
    BagFormatError,
    header_stamp_ns,
)
from tumvi_fetch import SEQUENCES

URL = "https://cdn3.vision.in.tum.de/tumvi/calibrated/512_16/dataset-{sequence}_512_16.bag"


def imu_temperature(data):
    """(header stamp in ns, orientation_covariance[1]) of a serialized sensor_msgs/Imu."""
    stamp, i = header_stamp_ns(data)
    (temperature,) = struct.unpack_from("<d", data, i + 4 * 8 + 8)  # past orientation, covariance[0]
    return stamp, temperature


def extract(url, out, log=print, delay=None):
    kwargs = {} if delay is None else {"delay": delay}
    rows = sorted(imu_temperature(data) for _, data in rosbag_stream.messages(url, ["/imu0"], log, **kwargs))
    if not rows:
        raise BagFormatError("no /imu0 message in the bag")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp_ns", "temperature_c"])
        writer.writerows((stamp, f"{t:.3f}") for stamp, t in rows)
    return len(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sequence", help="room1-6, corridor1-5, magistrale1-6, outdoors1-8, slides1-3")
    p.add_argument("out", type=Path, help="CSV: timestamp_ns,temperature_c")
    p.add_argument("--url", help="read this bag (path or URL) instead of the sequence's on the TUM server")
    args = p.parse_args()
    if args.url is None and args.sequence not in SEQUENCES:
        p.error(f"unknown TUM-VI sequence {args.sequence!r}")
    t0 = time.time()
    n = extract(args.url or URL.format(sequence=args.sequence), args.out, log=lambda m: print(m, flush=True))
    print(f"{n} IMU temperatures -> {args.out} in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
