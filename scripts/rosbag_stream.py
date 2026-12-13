"""Read ROS 1 bags (v2.0) as a stream, from a local path or over HTTP.

Only the messages of the topics asked for are decoded; a bag of mostly LiDAR
packets is read once and nothing of it is stored. Chunks may be uncompressed,
bz2 or lz4 (the last needs the `lz4` package). Over HTTP, a dropped connection
is resumed from the last whole record with a Range request, and no message is
yielded twice: a chunk's messages are yielded only once it has been read whole.
"""
import bz2
import http.client
import struct
import time
import urllib.request

from http_zip import retry_delay

MAGIC = b"#ROSBAG V2.0\n"
OP_MSG_DATA, OP_CHUNK, OP_CONNECTION = 0x02, 0x05, 0x07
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
            raise BagFormatError("an lz4-compressed bag needs the lz4 package (pip install lz4)") from e
        return lz4.frame.decompress(data)
    raise BagFormatError(f"unknown chunk compression {kind!r}")


class BagReader:
    """Walks a bag's top-level records and yields (topic, message bytes)."""

    def __init__(self, topics):
        self.topics = {t.encode() if isinstance(t, str) else t for t in topics}
        self.connections = {}
        self.offset = 0  # bytes of the bag consumed, at a record boundary

    def _messages(self, header, data, out):
        op = header.get("op", b"\0")[0]
        if op == OP_CONNECTION:
            if header.get("topic") in self.topics:
                self.connections[header["conn"]] = header["topic"].decode()
        elif op == OP_MSG_DATA:
            topic = self.connections.get(header.get("conn"))
            if topic is not None:
                out.append((topic, bytes(data)))
        elif op == OP_CHUNK:
            for inner in records(memoryview(decompress(header, data))):
                self._messages(*inner, out)

    def feed(self, stream, log=print):
        """Yields the messages of `stream`, positioned at self.offset, to its end."""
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
            out = []
            self._messages(header, data, out)
            self.offset += 8 + hlen + dlen
            yield from out
            if self.offset >= next_log:
                log(f"{self.offset / 1e9:.1f} GB read")
                next_log += 1 << 30


def messages(source, topics, log=print, delay=retry_delay):
    """Yields (topic, message bytes) of a bag at a local path or an http(s) URL."""
    reader = BagReader(topics)
    if not source.startswith(("http://", "https://")):
        with open(source, "rb") as f:
            yield from reader.feed(f, log)
        return
    for attempt in range(ATTEMPTS):
        try:
            request = urllib.request.Request(source)
            if reader.offset:
                request.add_header("Range", f"bytes={reader.offset}-")
            with urllib.request.urlopen(request, timeout=120) as r:
                if reader.offset and r.status != 206:
                    raise OSError(f"server ignored the Range request (HTTP {r.status})")
                yield from reader.feed(r, log)
            return
        except (OSError, EOFError, http.client.HTTPException) as e:
            if attempt == ATTEMPTS - 1:
                raise
            wait = delay(attempt, e)
            log(f"retry {attempt} from byte {reader.offset}: {e!r}, waiting {wait} s")
            time.sleep(wait)


def header_stamp_ns(data):
    """The std_msgs/Header stamp (ns) at the start of a message, and where it ends."""
    _seq, sec, nsec, frame_len = struct.unpack_from("<IIII", data, 0)
    return sec * 1_000_000_000 + nsec, 16 + frame_len
