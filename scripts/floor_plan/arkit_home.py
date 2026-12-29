#!/usr/bin/env python3
"""A real room of ARKitScenes, as this project's phone recording.

    python3 scripts/floor_plan/arkit_home.py --video 43828402 --out room [--browser]
    python3 scripts/floor_plan/arkit_home.py --score room/traj.csv --out room

ARKitScenes (Baruch et al., 2021, https://github.com/apple/ARKitScenes; read
its licence) are walks through real homes with an iPad. The raw .mov files
carry, in metadata tracks, the accelerometer and gyroscope samples (100 Hz)
and each frame's time and intrinsics. Downloads the video (10 MB a second of
walk) and writes, as make_test_home.py does, `frames/` (30 Hz, upright) and
`phone.vrec`, for bindings/wasm's replay, estimate_depth.py and
examples/objects_floor_plan.rs; and `arkit.npz`, ARKit's camera poses (10 Hz).

The recording starts at the slowest moment of the first 12 s, since the page
asks to hold still first. `--browser` makes the motion what a phone's browser
gives: 60 Hz, rounded, frame times off by 4 ms and an unknown camera place.
Needs ffmpeg, numpy, scipy and opencv.
"""
import argparse
import csv
import io
import json
import plistlib
import struct
import subprocess
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

URL = "https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/raw"
WIDE, ACCELEROMETER, GYROSCOPE = 4, 6, 7  # tracks of the .mov
# The camera in the iPad's motion sensor's place, metres: the same within 1 cm
# in the four videos it was solved for, from ARKit's poses.
CAMERA_OFFSET = [0.046, 0.046, 0.0]
START_NS = 1_000_000_000


def metadata(mov, track):
    """The keyed archives in a metadata track, each as (objects, root)."""
    sizes = subprocess.run(["ffprobe", "-v", "error", "-select_streams", str(track), "-show_entries", "packet=size",
                            "-of", "csv=p=0", mov], capture_output=True, text=True, check=True).stdout
    data = subprocess.run(["ffmpeg", "-v", "error", "-i", mov, "-map", f"0:{track}", "-c", "copy", "-f", "data", "-"],
                          capture_output=True, check=True).stdout
    at = 0
    for size in (int(line.strip(",")) for line in sizes.split()):
        packet, at = data[at:at + size], at + size
        while len(packet) >= 8:
            n = struct.unpack(">I", packet[:4])[0]
            if n < 8:
                break
            start = packet.find(b"bplist", 8, n)
            if start >= 0:
                yield unarchive(packet[start:n])
            packet = packet[n:]


def unarchive(data):
    archive = plistlib.loads(data)
    objects = archive["$objects"]
    return objects, objects[next(iter(archive["$top"].values())).data]


def value(objects, x):
    x = objects[x.data] if isinstance(x, plistlib.UID) else x
    return value(objects, x["NS.data"]) if isinstance(x, dict) and "NS.data" in x else x


def samples(mov, track):
    """Rows of time (s), x, y, z."""
    rows = []
    for objects, root in metadata(mov, track):
        for x in root["NS.objects"]:
            inner, sample = unarchive(value(objects, x))
            rows.append([value(inner, sample[k]) for k in ("t", "x", "y", "z")])
    rows = np.array(sorted(rows), float)
    return rows[np.r_[True, np.diff(rows[:, 0]) > 1e-6]]


def frame_info(mov):
    """Times (s) and fx, fy, cx, cy of the wide camera's frames (1920 x 1440)."""
    times, intrinsics = [], []
    for objects, root in metadata(mov, WIDE):
        if value(objects, root["cameraType"]) == "AVCaptureDeviceTypeBuiltInWideAngleCamera":
            times.append(value(objects, root["timestamp"]))
            matrix = np.frombuffer(value(objects, root["cameraIntrinsics"]), "<f4")
            intrinsics.append(matrix[[0, 5, 8, 9]].astype(float))
    return np.array(times), np.median(intrinsics, axis=0)


def convert(video, out, browser):
    out.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"{URL}/metadata.csv") as f:
        rows = csv.DictReader(io.TextIOWrapper(f))
        row = next(r for r in rows if r["video_id"] == video)
    mov, poses = out / f"{video}.mov", out / "lowres_wide.traj"
    for path in (mov, poses):
        if not path.exists():
            part = path.with_suffix(".part")
            urllib.request.urlretrieve(f"{URL}/{row['fold']}/{video}/{path.name}", part)
            part.rename(path)

    accel, gyro = samples(str(mov), ACCELEROMETER), samples(str(mov), GYROSCOPE)
    times, (f, _, cx, cy) = frame_info(str(mov))
    turns = ["Up", "Left", "Down", "Right"].index(row["sky_direction"])  # clockwise, to stand upright
    frames = out / "frames"
    frames.mkdir(exist_ok=True)
    for old in frames.glob("*.jpg"):
        old.unlink()
    upright = ["", ",transpose=1", ",hflip,vflip", ",transpose=2"][turns]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-noautorotate", "-i", str(mov), "-map", "0:0", "-vf",
                    f"select='not(mod(n\\,2))',scale=960:720:flags=area{upright}", "-fps_mode", "passthrough",
                    "-q:v", "3", "-start_number", "0", str(frames / "%06d.jpg")], check=True)
    count = int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "0", "-count_packets", "-show_entries",
                                "stream=nb_read_packets", "-of", "csv=p=0", str(mov)],
                               capture_output=True, text=True, check=True).stdout.strip().strip(","))
    names = sorted(frames.glob("*.jpg"))
    # The metadata starts some frames before the video; both end together.
    times = times[max(0, len(times) - count):][::2][:len(names)]
    names = names[:len(times)]

    # World to camera, the sensor's axes -> camera to world, upright.
    a = turns * np.pi / 2
    turn = np.round([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
    arkit = np.loadtxt(poses)
    rotation = Rotation.from_rotvec(arkit[:, 1:4]).as_matrix().transpose(0, 2, 1)
    place = -np.einsum("nij,nj->ni", rotation, arkit[:, 4:])
    speed = np.linalg.norm(place[3:] - place[:-3], axis=1) / (arkit[3:, 0] - arkit[:-3, 0])
    slowest = speed[arkit[:-3, 0] <= arkit[0, 0] + 12].argmin()
    first = int(np.searchsorted(times, arkit[slowest, 0]))
    for i, name in enumerate(names):
        name.unlink() if i < first else name.rename(frames / f"{i - first:06d}.jpg")
    times = times[first:]

    zero = accel[0, 0]

    def ns(t):
        return np.round((t - zero) * 1e9 + START_NS)

    turning = [np.interp(accel[:, 0], gyro[:, 0], np.radians(gyro[:, k])) for k in (1, 2, 3)]
    imu = np.column_stack([ns(accel[:, 0]), *turning, -9.81 * accel[:, 1:]])  # iOS: gravity's direction, in g
    offset, rate, stamps = CAMERA_OFFSET, 100, ns(times)
    if browser:
        offset, rate = [0, 0, 0], 60
        t = np.arange(imu[0, 0], imu[-1, 0], 1e9 / rate)
        imu = np.column_stack([np.round(t), *(np.interp(t, imu[:, 0], imu[:, k]) for k in range(1, 7))])
        imu[:, 1:4] = np.radians(np.round(np.degrees(imu[:, 1:4]), 1))
        imu[:, 4:] = np.round(imu[:, 4:], 1)
        stamps = stamps + np.random.default_rng(1).normal(0, 4e6, len(stamps))
        stamps = np.maximum.accumulate(stamps) + np.arange(len(stamps))

    w, h = (960, 720) if turns % 2 == 0 else (720, 960)
    f, cx, cy = f / 2, cx / 2, cy / 2
    cx, cy = [(cx, cy), (719 - cy, cx), (959 - cx, 719 - cy), (cy, 959 - cx)][turns]
    s = 360 / min(w, h)
    size = (round(w * s), round(h * s))
    device = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]]) @ turn  # camera axes to the iPad's
    q = Rotation.from_matrix(device).as_quat()
    rig = {"width": size[0], "height": size[1], "fx": f * s, "fy": f * s, "cx": (cx + 0.5) * s - 0.5,
           "cy": (cy + 0.5) * s - 0.5, "distortion": [0, 0, 0, 0],
           "imuFromCamera": [q[3], q[0], q[1], q[2], *offset], "imuRateHz": rate,
           # bindings/wasm/web/profiles.js, with the plan page's third of its noise
           "accelNoise": 0.0048, "gyroNoise": 0.0024, "accelBiasWalk": 2.1e-5, "gyroBiasWalk": 5.1e-6,
           "frameRateHz": 30}
    header = json.dumps({"rig": rig, "width": size[0], "height": size[1], "imu": len(imu),
                         "frames": [int(t) for t in stamps]}).encode()
    with open(out / "phone.vrec", "wb") as o:
        o.write(b"VLOCREC2" + struct.pack("<I", len(header)) + header + imu.astype("<f8").tobytes())
        for i in range(len(stamps)):
            grey = cv2.imread(str(frames / f"{i:06d}.jpg"), cv2.IMREAD_GRAYSCALE)
            o.write(cv2.resize(grey, size, interpolation=cv2.INTER_AREA).tobytes())
    np.savez(out / "arkit.npz", t=ns(arkit[:, 0]), rotation=rotation @ turn, place=place)
    camera = ",".join(f"{rig[k]:.1f}" for k in ("fx", "fy", "cx", "cy"))
    print(f"{len(stamps)} frames; --camera {camera},{size[0]}")


def score(path, out):
    """The path against ARKit's, after a rigid alignment."""
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r["status"] not in ("wait", "init")]
    t = np.array([float(r["t"]) for r in rows])
    ours = np.array([[float(r[k]) for k in "xyz"] for r in rows])
    arkit = np.load(out / "arkit.npz")
    both = (arkit["t"] >= t[0]) & (arkit["t"] <= t[-1])
    ours = np.column_stack([np.interp(arkit["t"][both], t, ours[:, k]) for k in range(3)])
    true = arkit["place"][both]
    a, b = ours - ours.mean(0), true - true.mean(0)
    u, d, v = np.linalg.svd(b.T @ a)
    sign = np.array([1, 1, np.sign(np.linalg.det(u @ v))])
    error = np.sqrt(np.mean(np.sum((b - a @ (u * sign @ v).T) ** 2, axis=1)))
    scale = np.sum(a**2) / np.sum(d * sign)
    print(f"{error:.3f} m off (rms); distances {100 * (scale - 1):+.1f} %")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", help="a video_id of ARKitScenes' raw data")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--browser", action="store_true")
    ap.add_argument("--score", type=Path, help="replay's --out, to compare with ARKit's path")
    args = ap.parse_args()
    if args.score:
        score(args.score, args.out)
    else:
        convert(args.video, args.out, args.browser)


if __name__ == "__main__":
    main()
