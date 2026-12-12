#!/usr/bin/env python3
"""SIFT keypoints of a LaMAria recording's raw fisheye SLAM images, in the rectified pinhole images' pixels.

    python scripts/lamaria_raw_fisheye_features.py --vrs SEQ.vrs --like WORK/features.npz \
        --calib CALIB_ba.json --work OUT [--clahe --denoise 7] [--rootsift ...]

The ASL release's pinhole images keep 115 x 100 degrees of the SLAM cameras' view; the raw fisheye images keep
all of it. Here SIFT runs on the raw images of the same keyframes as --like (a sparse VRS copy with those records
is enough: lamaria_vrs_fetch.py), each keypoint is unprojected with the device's factory model (Fisheye624: radial,
tangential and thin-prism terms, projectaria_tools) and projected with the pinhole K of --calib, so every later
step (match, loops, online, solve) reads them as it reads the pinhole images' keypoints. A keypoint is located in
the fisheye image to a fisheye pixel; in the pinhole image that is m pixels, m the mapping's local magnification
(the geometric mean of its two singular values), which features.npz keeps as sigma_mult for the solve. Keypoints
more than --max-angle off the axis are dropped (the pinhole pixel runs to infinity at 90 degrees).
"""
import argparse
import multiprocessing as mp
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lamaria_batch_ba as L  # noqa: E402

LABELS = ("camera-slam-left", "camera-slam-right")  # cam0, cam1 of the ASL release
STREAMS = ("1201-1", "1201-2")


def to_pinhole(calib, kmat, xy, max_angle):
    """Raw fisheye pixels -> (pinhole pixels, magnification, kept): unprojected by the factory model."""
    rays = np.array([calib.unproject_no_checks(p.astype(np.float64)) for p in xy]).reshape(-1, 3)
    norm = np.linalg.norm(rays, axis=1)
    keep = np.isfinite(norm) & (rays[:, 2] > np.cos(np.radians(max_angle)) * norm)
    uv = np.full((len(xy), 2), np.nan)
    uv[keep] = rays[keep, :2] / rays[keep, 2:3] * np.diag(kmat)[:2] + kmat[:2, 2]
    # local magnification by central differences of 0.5 px in the fisheye image
    mag = np.full(len(xy), np.nan)
    if keep.any():
        h = 0.5
        jac = np.zeros((keep.sum(), 2, 2))
        for d in range(2):
            step = np.zeros(2)
            step[d] = h
            sides = []
            for sgn in (1, -1):
                r = np.array([calib.unproject_no_checks((p + sgn * step).astype(np.float64)) for p in xy[keep]])
                sides.append(r[:, :2] / r[:, 2:3] * np.diag(kmat)[:2])
            jac[:, :, d] = (sides[0] - sides[1]) / (2 * h)
        sv = np.linalg.svd(jac, compute_uv=False)
        mag[keep] = np.sqrt(sv[:, 0] * sv[:, 1])
    return uv, mag, keep


def fetch_keyframes(url, out, kf_ns):
    """A sparse copy of the recording at url with the SLAM cameras' records at kf_ns (and what a reader needs to
    open it: lamaria_vrs_fetch.keep), unless out already holds one."""
    import struct
    import lamaria_vrs_fetch as F
    if os.path.exists(out + ".done"):
        return
    get = lambda r: F.http_get(url, r)  # noqa: E731
    hdr, total = get([(0, 79)])
    first_user = F.first_user_offset(hdr[0])
    head = get([(0, first_user - 1)])[0][0]
    index_off = struct.unpack(F.FILE_HEADER, head[:struct.calcsize(F.FILE_HEADER)])[5]
    rec_size = struct.unpack(F.RECORD_HEADER, head[index_off:index_off + 32])[0]
    body = head[index_off + 32:index_off + rec_size]
    pos = 4 + 6 * struct.unpack("<I", body[:4])[0]
    n = struct.unpack("<I", body[pos:pos + 4])[0]
    raw, size = F.decompress(body[pos + 4:]), struct.calcsize(F.DISK_RECORD)
    recs, off = [], first_user
    for i in range(n):
        ts, rec, rtype, tid, iid = struct.unpack(F.DISK_RECORD, raw[size * i:size * (i + 1)])
        recs.append((off, rec, rtype, (tid, iid), ts))
        off += rec
    want = set(F.keep([r[:4] for r in recs], set())[0])
    for sid in ((1201, 1), (1201, 2)):
        d = [(o, sz, ts) for o, sz, rt, si, ts in recs if si == sid and rt == F.DATA]
        t = np.array([x[2] for x in d])
        j = np.clip(np.searchsorted(t, kf_ns * 1e-9), 1, len(t) - 1)
        j = np.where(np.abs(t[j - 1] - kf_ns * 1e-9) < np.abs(t[j] - kf_ns * 1e-9), j - 1, j)
        want |= {(d[k][0], d[k][1]) for k in j}
    merged = F.merge(sorted(want), 4096)
    print(f"{url}: {len(want)} records, {sum(e - s + 1 for s, e in merged) / 1e9:.2f} GB", flush=True)
    with open(out, "wb") as f:
        f.truncate(total)
        f.seek(0)
        f.write(head)
        for k in range(0, len(merged), 150):
            chunk = merged[k:k + 150]
            for attempt in range(5):
                try:
                    parts, _ = get([tuple(r) for r in chunk])
                    break
                except OSError:
                    if attempt == 4:
                        raise
                    time.sleep(30 * (attempt + 1))
            for s, e in chunk:
                src = max(q for q in parts if q <= s)
                f.seek(s)
                f.write(parts[src][s - src:e - src + 1])
    open(out + ".done", "w").close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--vrs", required=True, help="the recording's VRS (a sparse copy with the keyframes' records)")
    p.add_argument("--vrs-url", default="", help="fetch --vrs first: the records of the keyframes from this URL")
    p.add_argument("--like", required=True, help="a features.npz whose keyframes (kf_ns) to take")
    p.add_argument("--calib", required=True, help="Basalt calibration of the pinhole images (their K)")
    p.add_argument("--work", required=True)
    p.add_argument("--num-features", type=int, default=1500)
    p.add_argument("--clahe", action="store_true")
    p.add_argument("--denoise", type=float, default=0.0)
    p.add_argument("--denoise-window", type=int, default=21)
    p.add_argument("--rootsift", action="store_true")
    p.add_argument("--contrast-threshold", type=float, default=0.01)
    p.add_argument("--edge-threshold", type=float, default=10.0)
    p.add_argument("--max-angle", type=float, default=80.0, help="largest angle off the axis kept (deg)")
    p.add_argument("--sigma-norm", action="store_true",
                   help="divide sigma_mult by its median: the images' weight against the IMU stays that of the pinhole "
                        "keypoints on average, and only its spread across the view is kept")
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args(argv)

    import cv2
    from projectaria_tools.core import data_provider
    from projectaria_tools.core.sensor_data import TimeDomain, TimeQueryOptions
    from projectaria_tools.core.stream_id import StreamId

    os.makedirs(a.work, exist_ok=True)
    kf_ns = np.load(a.like)["kf_ns"]
    if a.vrs_url:
        fetch_keyframes(a.vrs_url, a.vrs, kf_ns)
    cams, _ = L.load_calib(a.calib)
    prov = data_provider.create_vrs_data_provider(a.vrs)
    dev = prov.get_device_calibration()
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for t in kf_ns:
            for c in range(2):
                sid = StreamId(STREAMS[c])  # the record time: a sparse copy holds only the keyframes' records
                img, rec = prov.get_image_data_by_index(
                    sid, prov.get_index_by_time_ns(sid, int(t), TimeDomain.RECORD_TIME, TimeQueryOptions.CLOSEST))
                if abs(rec.capture_timestamp_ns - int(t)) > 1_000_000:  # the right camera can be ns apart
                    sys.exit(f"no {LABELS[c]} image at {t} (closest {rec.capture_timestamp_ns})")
                path = os.path.join(tmp, f"{t}_{c}.png")
                cv2.imwrite(path, img.to_numpy_array())
                paths.append(path)
        print(f"{len(paths)} raw images, {time.time() - t0:.0f} s", flush=True)
        with mp.Pool(a.jobs) as pool:
            res = pool.map(L._sift_worker, [(q, a.num_features, a.clahe, a.denoise, a.denoise_window, a.rootsift,
                                             a.contrast_threshold, a.edge_threshold) for q in paths], chunksize=8)
    calibs = [dev.get_camera_calib(lab) for lab in LABELS]
    xs, ds, ss, ms, counts = [], [], [], [], []
    dropped = 0
    for i, (xy, des, size) in enumerate(res):
        c = i % 2
        uv, mag, keep = to_pinhole(calibs[c], cams[c]["K"], xy.astype(np.float64), a.max_angle)
        dropped += int((~keep).sum())
        xs.append(uv[keep].astype(np.float32))
        ds.append(des[keep])
        ss.append(size[keep])
        ms.append(mag[keep].astype(np.float32))
        counts.append(int(keep.sum()))
    offsets = np.concatenate([[0], np.cumsum(counts)])
    mags = np.concatenate(ms)
    if a.sigma_norm:
        mags = mags / np.median(mags)
    xy = np.concatenate(xs)
    kp = cams[0]["K"]
    inside = (np.abs(xy[:, 0] - kp[0, 2]) < kp[0, 2]) & (np.abs(xy[:, 1] - kp[1, 2]) < kp[1, 2])
    extra = {"rootsift": np.array(True)} if a.rootsift else {}
    np.savez(os.path.join(a.work, "features.npz"), kf_ns=kf_ns, offsets=offsets, xy=xy, desc=np.concatenate(ds),
             size=np.concatenate(ss), sigma_mult=mags, extractor=np.array("sift"),
             raw_fisheye=np.array(True), **extra)
    print(f"features (sift, raw fisheye): {offsets[-1]} keypoints, {np.mean(counts):.0f}/image, {dropped} beyond "
          f"{a.max_angle} deg dropped, {100 * (1 - inside.mean()):.1f} % outside the pinhole image (approx.), "
          f"magnification median {np.median(np.concatenate(ms)):.2f}, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
