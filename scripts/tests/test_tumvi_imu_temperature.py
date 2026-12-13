import bz2
import csv
import functools
import io
import struct
import sys
import tempfile
import threading
import unittest
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tumvi_imu_temperature as tt


def record(fields, data=b""):
    header = b"".join(
        struct.pack("<I", len(name) + 1 + len(value)) + name + b"=" + value
        for name, value in fields.items()
    )
    return struct.pack("<I", len(header)) + header + struct.pack("<I", len(data)) + data


def connection(conn, topic):
    return record({b"op": b"\x07", b"conn": struct.pack("<I", conn), b"topic": topic})


def imu_message(conn, stamp_ns, temperature):
    sec, nsec = divmod(stamp_ns, 1_000_000_000)
    frame = b"imu0"
    body = struct.pack("<IIII", 7, sec, nsec, len(frame)) + frame
    body += struct.pack("<4d", 0, 0, 0, 1)
    body += struct.pack("<9d", -1, temperature, 0, 0, 0, 0, 0, 0, 0)
    body += struct.pack("<3d9d3d9d", *([0.0] * 24))
    return record({b"op": b"\x02", b"conn": struct.pack("<I", conn), b"time": struct.pack("<II", sec, nsec)}, body)


def chunk(inner, compression=b"none"):
    data = bz2.compress(inner) if compression == b"bz2" else inner
    return record({b"op": b"\x05", b"compression": compression, b"size": struct.pack("<I", len(inner))}, data)


def make_bag():
    first = connection(0, b"/imu0") + connection(1, b"/cam0/image_raw")
    first += imu_message(0, 1_000_000_000, 32.5) + record({b"op": b"\x02", b"conn": struct.pack("<I", 1)}, b"x" * 5000)
    second = imu_message(0, 1_005_000_000, 32.25) + imu_message(0, 1_010_000_000, 31.0)
    index = record({b"op": b"\x04", b"conn": struct.pack("<I", 0), b"count": struct.pack("<I", 1)}, b"\0" * 12)
    return tt.MAGIC + record({b"op": b"\x03"}, b" " * 64) + chunk(first) + index + chunk(second, b"bz2")


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


class RangeHandler(Quiet):
    """Serves the bag, cutting the first full response off after `cut` bytes."""

    cut = None

    def do_GET(self):
        data = Path(self.directory, "bag.bag").read_bytes()
        start = 0
        rng = self.headers.get("Range")
        if rng:
            start = int(rng.split("=")[1].rstrip("-"))
            self.send_response(206)
        else:
            self.send_response(200)
        body = data[start:]
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if not rng and RangeHandler.cut is not None:
            self.wfile.write(body[: RangeHandler.cut])
            RangeHandler.cut = None
            return
        self.wfile.write(body)


class TumviTemperatureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "bag.bag").write_bytes(make_bag())

    def tearDown(self):
        self.tmp.cleanup()

    def serve(self, handler):
        server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(handler, directory=str(self.root)))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}/bag.bag"

    def read_out(self, out):
        with open(out, encoding="utf-8") as f:
            return list(csv.reader(f))

    def test_extracts_the_imu_temperatures_from_plain_and_bz2_chunks(self):
        out = self.root / "t.csv"
        n = tt.extract(self.serve(Quiet), out, log=lambda m: None)
        self.assertEqual(n, 3)
        self.assertEqual(
            self.read_out(out),
            [["timestamp_ns", "temperature_c"], ["1000000000", "32.500"], ["1005000000", "32.250"], ["1010000000", "31.000"]],
        )

    def test_a_dropped_connection_resumes_after_the_last_record(self):
        RangeHandler.cut = len(make_bag()) - 100
        out = self.root / "t.csv"
        original = tt.retry_delay
        tt.retry_delay = lambda attempt, error=None: 0
        try:
            n = tt.extract(self.serve(RangeHandler), out, log=lambda m: None)
        finally:
            tt.retry_delay = original
        self.assertEqual(n, 3)
        self.assertEqual(len(self.read_out(out)), 4)

    def test_rejects_a_file_that_is_not_a_bag(self):
        with self.assertRaises(tt.BagFormatError):
            tt.Extractor().feed(io.BytesIO(b"not a bag at all"))


if __name__ == "__main__":
    unittest.main()
