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
import bz2
import csv
import http.client
import struct
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from http_zip import retry_delay
from tumvi_fetch import SEQUENCES

URL = "https://cdn3.vision.in.tum.de/tumvi/calibrated/512_16/dataset-{sequence}_512_16.bag"
MAGIC = b"#ROSBAG V2.0\n"
OP_MSG_DATA, OP_CONNECTION, OP_CHUNK = 0x02, 0x07, 0x05
ATTEMPTS = 8


class BagFormatError(ValueError):
    pass


def read_exact(stream, n):
    parts = []
    while n:
        block = stream.read(n)
        if not block:
            raise EOFError("bag ends inside a record")
        parts.append(block)
        n -= len(block)
    return b"".join(parts)


def parse_header(raw):
    fields, i = {}, 0
    while i < len(raw):
        (n,) = struct.unpack_from("<I", raw, i)
        name, _, value = raw[i + 4 : i + 4 + n].partition(b"=")
        fields[name.decode()] = value
        i += 4 + n
    return fields


def records(buffer):
    """The (header fields, data) records packed in a bytes-like buffer."""
    i = 0
    while i < len(buffer):
        (hlen,) = struct.unpack_from("<I", buffer, i)
        header = parse_header(bytes(buffer[i + 4 : i + 4 + hlen]))
        i += 4 + hlen
        (dlen,) = struct.unpack_from("<I", buffer, i)
        yield header, buffer[i + 4 : i + 4 + dlen]
        i += 4 + dlen


def imu_temperature(data):
    """(header stamp in ns, orientation_covariance[1]) of a serialized sensor_msgs/Imu."""
    _seq, sec, nsec, frame_len = struct.unpack_from("<IIII", data, 0)
    i = 16 + frame_len + 4 * 8  # frame_id, then orientation (4 float64)
    (temperature,) = struct.unpack_from("<d", data, i + 8)
    return sec * 1_000_000_000 + nsec, temperature


def decompress(header, data):
    kind = header.get("compression", b"none")
    if kind == b"none":
        return data
    if kind == b"bz2":
        return bz2.decompress(data)
    if kind == b"lz4":
        try:
            import lz4.frame
        except ImportError as e:
            raise BagFormatError("an lz4-compressed bag needs the lz4 package") from e
        return lz4.frame.decompress(data)
    raise BagFormatError(f"unknown chunk compression {kind!r}")


class Extractor:
    """Walks a bag's top-level records, keeping /imu0 temperatures."""

    def __init__(self, topic="/imu0"):
        self.topic = topic.encode()
        self.connections = set()
        self.rows = []
        self.offset = 0  # bytes of the bag consumed, at a record boundary

    def _record(self, header, data):
        op = header.get("op", b"\0")[0]
        if op == OP_CONNECTION:
            if header.get("topic") == self.topic:
                self.connections.add(header["conn"])
        elif op == OP_MSG_DATA:
            if header.get("conn") in self.connections:
                self.rows.append(imu_temperature(data))
        elif op == OP_CHUNK:
            for inner in records(memoryview(decompress(header, data))):
                self._record(*inner)

    def feed(self, stream, log=print):
        """Reads records from `stream`, positioned at self.offset, to the end."""
        if self.offset == 0:
            if read_exact(stream, len(MAGIC)) != MAGIC:
                raise BagFormatError("not a ROS bag v2.0")
            self.offset = len(MAGIC)
        next_log = self.offset + (1 << 30)
        while True:
            first = stream.read(4)
            if not first:
                return
            if len(first) < 4:
                first += read_exact(stream, 4 - len(first))
            (hlen,) = struct.unpack("<I", first)
            header = parse_header(read_exact(stream, hlen))
            (dlen,) = struct.unpack("<I", read_exact(stream, 4))
            data = read_exact(stream, dlen)
            self._record(header, data)
            self.offset += 8 + hlen + dlen
            if self.offset >= next_log:
                log(f"{self.offset / 1e9:.1f} GB read, {len(self.rows)} IMU messages")
                next_log += 1 << 30


def extract(url, out, log=print):
    extractor = Extractor()
    for attempt in range(ATTEMPTS):
        try:
            request = urllib.request.Request(url)
            if extractor.offset:
                request.add_header("Range", f"bytes={extractor.offset}-")
            with urllib.request.urlopen(request, timeout=120) as r:
                if extractor.offset and r.status != 206:
                    raise OSError(f"server ignored the Range request (HTTP {r.status})")
                extractor.feed(r, log)
            break
        except (OSError, EOFError, http.client.HTTPException) as e:
            if attempt == ATTEMPTS - 1:
                raise
            delay = retry_delay(attempt, e)
            log(f"retry {attempt} from byte {extractor.offset}: {e!r}, waiting {delay} s")
            time.sleep(delay)
    if not extractor.rows:
        raise BagFormatError("no /imu0 message in the bag")
    rows = sorted(extractor.rows)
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
    p.add_argument("--url", help="read this bag instead of the sequence's on the TUM server")
    args = p.parse_args()
    if args.url is None and args.sequence not in SEQUENCES:
        p.error(f"unknown TUM-VI sequence {args.sequence!r}")
    t0 = time.time()
    n = extract(args.url or URL.format(sequence=args.sequence), args.out, log=lambda m: print(m, flush=True))
    print(f"{n} IMU temperatures -> {args.out} in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
