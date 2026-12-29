#!/usr/bin/env python3
"""Score `objects_metric_offline`'s objects on the ground against KITTI's
tracklets.

    python3 scripts/evaluate_kitti_objects.py --gt gt_objects.csv \
        --boxes boxes.csv --ground ground_objects.csv [--out matches.csv]

- **Matching:** each 2D track (`object_id` in `boxes.csv`) goes to the
  tracklet whose projected box overlaps it most (IoU >= 0.3, a compatible
  class) in most of the frames they share; a track that matches nothing in
  half its frames is left out.
- **Height:** the track's median height against the tracklet's `h`. Cyclists
  are left out: KITTI's box holds the rider, YOLOX's "bicycle" box the bike.
- **Distance:** the track's median horizontal distance to its foot, against
  the median distance to the tracklet footprint's nearest point over the
  matched frames (ground contact sees the near edge).
- **Speed:** a line fitted to the tracklet's bottom centre over the matched
  frames, against the track's speed.

`--static objects.csv` also scores the triangulated (static) objects: their
upright box's height, length and width against the tracklet's (length is
the longer side), matched through the object's first 2D track.

**As a 3D detector** (Phase 0 of `docs/object_pipeline_plan.md`), per
KITTI class:

- **Precision:** the objects placed on the ground whose class has KITTI
  ground truth; those matching no tracklet are false positives.
- **Recall:** the tracklets seen well (at least `--min-frames` frames with a
  box `--min-box-height` px tall or more, at most `--max-distance` m away,
  occlusion 0 or 1) that no object on the ground matches. Also the recall of
  the 2D tracks alone, so a miss can be put on the detector and tracker or
  on the ground stage.
- **Position:** with `--trajectory` and `--gt-trajectory`, in each frame of
  `ground_tracks.csv` (next to `--ground`), the distance from the contact
  point to the point of the tracklet's footprint nearest the camera (ground
  contact sees the near edge); an object's error is its median over frames.
  The run's trajectory is aligned to the ground truth (SE(3), no scale) over
  the object's own frames and `--align-margin` s around them, so the score
  is the object's error, not the drift since the start.
- **Boxes on the ground** (the `box_*` columns of `--ground`, Phase 1):
  with the trajectories, the bird's-eye-view IoU with the tracklet's box at
  the box's time, the centre error, the length, width and height errors,
  the heading error (modulo 180 degrees), and the near-edge position error
  as above with the box's near edge in place of the contact point.
- **Static boxes** (`--static`): with the trajectories, also the
  bird's-eye-view IoU of the upright box with the tracklet's, and the
  heading error (modulo 180 degrees).

`--gt` is `kitti_tracklets_to_csv.py`'s output; `--boxes` is
`yolox_track_demo --boxes-csv`'s.
"""

from __future__ import annotations

import argparse
import csv
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

# YOLOX class -> KITTI types it may match.
COMPATIBLE = {
    "person": {"Pedestrian", "Person_sitting"},
    "bicycle": {"Cyclist"},
    "motorcycle": {"Cyclist"},
    "car": {"Car", "Van"},
    "truck": {"Truck", "Van"},
    "bus": {"Tram", "Truck"},
    "train": {"Tram"},
}
COCO = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 6: "train", 7: "truck"}


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def line_speed(times, points) -> float:
    t = np.asarray(times, float) * 1e-9
    p = np.asarray(points, float)
    t -= t.mean()
    if (t * t).sum() <= 0:
        return float("nan")
    v = (t[:, None] * (p - p.mean(0))).sum(0) / (t * t).sum()
    return float(np.linalg.norm(v))


KITTI_CLASSES = {"Car": "car", "Van": "car", "Truck": "truck", "Pedestrian": "pedestrian",
                 "Person_sitting": "pedestrian", "Cyclist": "cyclist", "Tram": "tram"}
# What a YOLOX class is scored as, in the detection table.
SCORED_AS = {"person": "pedestrian", "bicycle": "cyclist", "motorcycle": "cyclist", "car": "car",
             "truck": "truck", "bus": "truck", "train": "tram"}


def read_tum(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Times (ns) and 4x4 poses of a TUM trajectory."""
    times, poses = [], []
    for line in path.read_text().splitlines():
        v = line.split()
        if len(v) < 8 or line.startswith("#"):
            continue
        seconds, _, fraction = v[0].partition(".")
        times.append(int(seconds) * 1_000_000_000 + int(fraction.ljust(9, "0")[:9]))
        x, y, z, w = map(float, v[4:8])
        r = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ])
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = r, [float(c) for c in v[1:4]]
        poses.append(m)
    order = np.argsort(times)
    return np.asarray(times)[order], np.asarray(poses)[order]


def local_alignment(run, gt, t0: int, t1: int, margin_ns: int) -> np.ndarray | None:
    """The SE(3) taking the run's world to the ground truth's, fitted to the
    positions of both trajectories between `t0 - margin` and `t1 + margin`."""
    rt, rp = run
    gt_t, gt_p = gt
    pick = (rt >= t0 - margin_ns) & (rt <= t1 + margin_ns)
    if pick.sum() < 3:
        return None
    src = rp[pick][:, :3, 3]
    gt_pos = gt_p[:, :3, 3]
    dst = np.stack([np.interp(rt[pick], gt_t, gt_pos[:, i]) for i in range(3)], 1)
    a, b = src.mean(0), dst.mean(0)
    u, _, vt = np.linalg.svd((dst - b).T @ (src - a))
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1.0, 1.0, d]) @ vt
    if np.linalg.norm(src - a, axis=1).max() < 1.0:
        # Standing still: the positions fix only the translation; take the
        # rotation from the poses' orientations instead.
        i = int(np.argmin(np.abs(gt_t - rt[pick][len(src) // 2])))
        r = gt_p[i][:3, :3] @ rp[pick][len(src) // 2][:3, :3].T
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = r, b - r @ a
    return m


def footprint(x: float, y: float, yaw: float, length: float, width: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    pts = np.array([[length / 2, width / 2], [length / 2, -width / 2], [-length / 2, -width / 2],
                    [-length / 2, width / 2]])
    return pts @ np.array([[c, s], [-s, c]]) + [x, y]


def polygon_area(p: np.ndarray) -> float:
    return 0.5 * abs(float(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))))


def clip(subject: np.ndarray, clipper: np.ndarray) -> np.ndarray:
    """Sutherland-Hodgman: `subject` clipped by the convex, counter-clockwise
    `clipper`."""
    out = list(subject)
    for a, b in zip(clipper, np.roll(clipper, -1, axis=0)):
        inside = lambda p: (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0  # noqa: E731
        points, out = out, []
        for p, q in zip(points, points[1:] + points[:1]):
            if inside(q):
                if not inside(p):
                    out.append(intersect(p, q, a, b))
                out.append(q)
            elif inside(p):
                out.append(intersect(p, q, a, b))
        if not out:
            return np.zeros((0, 2))
    return np.asarray(out)


def intersect(p, q, a, b):
    d1, d2 = q - p, b - a
    t = ((a[0] - p[0]) * d2[1] - (a[1] - p[1]) * d2[0]) / (d1[0] * d2[1] - d1[1] * d2[0])
    return p + t * d1


def ccw(p: np.ndarray) -> np.ndarray:
    signed = float(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1)))
    return p if signed > 0 else p[::-1]


def bev_iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = ccw(a), ccw(b)
    inter = clip(a, b)
    i = polygon_area(inter) if len(inter) >= 3 else 0.0
    union = polygon_area(a) + polygon_area(b) - i
    return i / union if union > 0 else 0.0


def nearest_point(polygon: np.ndarray, point: np.ndarray) -> np.ndarray:
    """The point of a polygon's outline nearest `point`."""
    best, out = np.inf, polygon[0]
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        edge = b - a
        q = a + np.clip((point - a) @ edge / (edge @ edge), 0.0, 1.0) * edge
        d = float(np.linalg.norm(point - q))
        if d < best:
            best, out = d, q
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--gt", required=True, type=Path)
    parser.add_argument("--boxes", required=True, type=Path)
    parser.add_argument("--ground", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--static", type=Path, help="objects_metric_offline's objects.csv")
    parser.add_argument("--trajectory", type=Path, help="the run's TUM trajectory, for positions")
    parser.add_argument("--gt-trajectory", type=Path, help="gt_imu.tum, for positions")
    parser.add_argument("--align-margin", type=float, default=5.0)
    parser.add_argument("--min-frames", type=int, default=5)
    parser.add_argument("--min-box-height", type=float, default=25.0)
    parser.add_argument("--max-distance", type=float, default=40.0)
    parser.add_argument("--summary", type=Path, help="append this run's detection counts as CSV")
    parser.add_argument("--label", default="", help="the run's name in --summary")
    parser.add_argument("--candidates", type=Path,
                        help="append every object on the ground with its label (matched to a "
                             "tracklet or not), for training a verifier")
    args = parser.parse_args()

    gt_by_time = defaultdict(list)
    gt_rows = defaultdict(dict)
    for r in csv.DictReader(open(args.gt)):
        # KITTI writes "Person (sitting)", which the CSV keeps as "Person_(sitting)".
        r["type"] = r["type"].replace("(", "").replace(")", "")
        t = int(r["timestamp_ns"])
        gt_rows[r["gt_id"]][t] = r
        if r["u_min"]:
            gt_by_time[t].append(r)
    tracks = defaultdict(list)
    for r in csv.DictReader(open(args.boxes)):
        tracks[r["object_id"]].append(r)

    matched = {}
    for track_id, rows in tracks.items():
        cls = COCO.get(int(rows[0]["class_id"]))
        if cls not in COMPATIBLE:
            continue
        votes, frames = Counter(), defaultdict(list)
        for r in rows:
            t = int(r["timestamp_ns"])
            ours = [float(r[k]) for k in ("x_min", "y_min", "x_max", "y_max")]
            best, best_iou = None, 0.3
            for g in gt_by_time.get(t, []):
                if g["type"] not in COMPATIBLE[cls]:
                    continue
                score = iou(ours, [float(g[k]) for k in ("u_min", "v_min", "u_max", "v_max")])
                if score >= best_iou:
                    best, best_iou = g["gt_id"], score
            if best is not None:
                votes[best] += 1
                frames[best].append(t)
        if votes:
            gt_id, n = votes.most_common(1)[0]
            if n >= 0.5 * len(rows):
                matched[track_id] = (gt_id, frames[gt_id])

    results = []
    for r in csv.DictReader(open(args.ground)):
        if r["object_id"] not in matched:
            continue
        gt_id, times = matched[r["object_id"]]
        g = [gt_rows[gt_id][t] for t in times]
        gt_type = g[0]["type"]
        gt_h = float(g[0]["h"])
        gt_near = statistics.median(float(x["near_distance"]) for x in g)
        gt_speed = line_speed(times, [[float(x["x"]), float(x["y"])] for x in g]) if len(times) >= 3 else float("nan")
        results.append({
            "object_id": r["object_id"], "class": r["class"], "gt_id": gt_id, "gt_type": gt_type,
            "frames": len(times), "height": float(r["height"]), "gt_height": gt_h,
            "distance": float(r["distance"]), "gt_near_distance": gt_near,
            "speed": float(r["speed"]), "gt_speed": gt_speed,
        })

    if args.out:
        with open(args.out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()) if results else ["object_id"])
            writer.writeheader()
            writer.writerows(results)

    print(f"{len(tracks)} 2D tracks, {len(matched)} matched to tracklets, {len(results)} placed on the ground")
    print(f"{'class':<10} {'n':>3}  {'height err (median |.|, bias)':>32}  {'distance err':>22}  {'speed err (m/s)':>18}")
    for cls in sorted({x["class"] for x in results}):
        rows = [x for x in results if x["class"] == cls]
        dist = [x["distance"] / x["gt_near_distance"] - 1 for x in rows if x["gt_near_distance"] > 0.5]
        speed = [x["speed"] - x["gt_speed"] for x in rows if x["gt_speed"] == x["gt_speed"]]
        if cls in ("bicycle", "motorcycle"):
            height = "(cyclist boxes differ)"
        else:
            rel = [x["height"] / x["gt_height"] - 1 for x in rows]
            ab = [x["height"] - x["gt_height"] for x in rows]
            height = (f"{statistics.median(map(abs, ab)):.2f} m / {100 * statistics.median(map(abs, rel)):.0f} %, "
                      f"{100 * statistics.median(rel):+.0f} %")
        dtext = f"{100 * statistics.median(map(abs, dist)):.0f} %, {100 * statistics.median(dist):+.0f} %" if dist else "-"
        stext = f"{statistics.median(map(abs, speed)):.2f}, {statistics.median(speed):+.2f}" if speed else "-"
        print(f"{cls:<10} {len(rows):>3}  {height:>32}  {dtext:>22}  {stext:>18}")

    detection_scores(args, gt_rows, tracks, matched)
    if args.candidates:
        write_candidates(args, gt_rows, matched)

    if args.static:
        static = []
        for r in csv.DictReader(open(args.static)):
            if r["object_id"] not in matched:
                continue
            gt_id, _ = matched[r["object_id"]]
            g = next(iter(gt_rows[gt_id].values()))
            static.append((r["class"], [float(r[k]) for k in ("height", "length", "width")],
                           [float(g["h"]), max(float(g["l"]), float(g["w"])), min(float(g["l"]), float(g["w"]))]))
        print(f"\nstatic (triangulated): {len(static)} matched")
        for cls in sorted({c for c, _, _ in static}):
            rows = [(e, g) for c, e, g in static if c == cls]
            errs = ["/".join(f"{100 * statistics.median(abs(e[i] / g[i] - 1) for e, g in rows):.0f}" for i in range(3))]
            print(f"{cls:<10} {len(rows):>3}  height/length/width median |err| {errs[0]} %")
    if args.static and args.trajectory and args.gt_trajectory:
        static_boxes(args, gt_rows, matched)
    if args.out and args.static:
        with open(args.out.with_name("static_matches.csv"), "w") as f:
            f.write("class,height,length,width,gt_height,gt_length,gt_width\n")
            for c, e, g in static:
                f.write(f"{c},{e[0]:.3f},{e[1]:.3f},{e[2]:.3f},{g[0]:.3f},{g[1]:.3f},{g[2]:.3f}\n")
    return 0


def write_candidates(args, gt_rows, matched) -> None:
    """Every object on the ground of a scored class, its columns as
    objects_metric_offline wrote them, with `real` = 1 if it matched a
    tracklet (and the tracklet's type), else 0."""
    rows = [r for r in csv.DictReader(open(args.ground)) if COCO.get(int(r["class_id"])) in SCORED_AS]
    if not rows:
        return
    new = not args.candidates.exists()
    with open(args.candidates, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["drive", "real", "gt_type"] + list(rows[0].keys()))
        if new:
            writer.writeheader()
        for r in rows:
            m = matched.get(r["object_id"])
            gt_type = next(iter(gt_rows[m[0]].values()))["type"] if m else ""
            writer.writerow({"drive": args.label, "real": int(m is not None), "gt_type": gt_type, **r})


def seen_well(rows: list[dict], args) -> bool:
    good = [r for r in rows
            if r["u_min"] and float(r["v_max"]) - float(r["v_min"]) >= args.min_box_height
            and float(r["near_distance"]) <= args.max_distance and int(r["occlusion"]) <= 1]
    return len(good) >= args.min_frames


def detection_scores(args, gt_rows, tracks, matched) -> None:
    """Precision, recall and position of the objects on the ground, as 3D
    detections of KITTI's classes."""
    ground = [r for r in csv.DictReader(open(args.ground)) if COCO.get(int(r["class_id"])) in SCORED_AS]
    gt_class = {g: KITTI_CLASSES.get(next(iter(rows.values()))["type"].replace("(", "").replace(")", ""))
                for g, rows in gt_rows.items()}
    visible = {g for g, rows in gt_rows.items()
               if gt_class[g] and seen_well(list(rows.values()), args)}
    by_ground = {matched[r["object_id"]][0] for r in ground if r["object_id"] in matched}
    by_track = {gt for gt, _ in matched.values()}
    run = gt = None
    if args.trajectory and args.gt_trajectory:
        run, gt = read_tum(args.trajectory), read_tum(args.gt_trajectory)
    # Ground contact sees an object's near edge: in each frame, compare the
    # contact point with the point of the tracklet's footprint nearest the
    # camera, and take the object's median over its frames.
    feet = defaultdict(list)
    tracks_csv = args.ground.with_name("ground_tracks.csv")
    if run is not None and tracks_csv.exists():
        for r in csv.DictReader(open(tracks_csv)):
            feet[r["object_id"]].append(r)
    position = defaultdict(list)
    for r in ground:
        if r["object_id"] not in matched or not feet.get(r["object_id"]):
            continue
        gt_id, times = matched[r["object_id"]]
        m = local_alignment(run, gt, min(times), max(times), int(args.align_margin * 1e9))
        if m is None:
            continue
        errors = []
        for f in feet[r["object_id"]]:
            g = gt_rows[gt_id].get(int(f["timestamp_ns"]))
            if g is None:
                continue
            foot = m @ np.array([float(f["x"]), float(f["y"]), float(f["z"]), 1.0])
            cam = m @ np.array([float(f["camera_x"]), float(f["camera_y"]), float(f["camera_z"]), 1.0])
            # The tracklet's x, y is its bottom centre: the footprint is centred there.
            fp = footprint(float(g["x"]), float(g["y"]), float(g["yaw"]), float(g["l"]), float(g["w"]))
            errors.append(float(np.linalg.norm(foot[:2] - nearest_point(fp, cam[:2]))))
        if errors:
            position[gt_class[gt_id]].append(statistics.median(errors))

    if run is not None:
        ground_boxes(args, ground, matched, gt_rows, gt_class, feet, run, gt)

    print(f"\nas a 3D detector (tracklets seen well: >= {args.min_frames} frames, box >= "
          f"{args.min_box_height:.0f} px, <= {args.max_distance:.0f} m, occlusion <= 1)")
    print(f"{'class':<11} {'objects':>7} {'TP':>4} {'FP':>4} {'precision':>9}  {'tracklets':>9} "
          f"{'found':>5} {'recall':>6} {'2D recall':>9}  {'position err (median, p90)':>26}")
    summary = []
    for cls in sorted(set(SCORED_AS.values())):
        mine = [r for r in ground if SCORED_AS[COCO[int(r["class_id"])]] == cls]
        tp = sum(1 for r in mine if r["object_id"] in matched)
        fp = len(mine) - tp
        want = {g for g in visible if gt_class[g] == cls}
        found = len(want & by_ground)
        found_2d = len(want & by_track)
        if not mine and not want:
            continue
        prec = f"{100 * tp / len(mine):.0f} %" if mine else "-"
        rec = f"{100 * found / len(want):.0f} %" if want else "-"
        rec2 = f"{100 * found_2d / len(want):.0f} %" if want else "-"
        pos = position.get(cls, [])
        ptext = (f"{statistics.median(pos):.2f} m, {np.quantile(pos, 0.9):.2f} m (n = {len(pos)})"
                 if pos else "-")
        print(f"{cls:<11} {len(mine):>7} {tp:>4} {fp:>4} {prec:>9}  {len(want):>9} {found:>5} {rec:>6} "
              f"{rec2:>9}  {ptext:>26}")
        summary.append((cls, len(mine), tp, fp, len(want), found, found_2d, pos))
    if args.summary:
        new = not args.summary.exists()
        with open(args.summary, "a") as f:
            if new:
                f.write("label,class,objects,tp,fp,tracklets,found,found_2d,position_errors\n")
            for cls, n, tp, fp, want, found, found_2d, pos in summary:
                errs = " ".join(f"{e:.3f}" for e in pos)
                f.write(f"{args.label},{cls},{n},{tp},{fp},{want},{found},{found_2d},{errs}\n")


def ground_boxes(args, ground, matched, gt_rows, gt_class, feet, run, gt) -> None:
    """The fitted boxes of the objects on the ground against the tracklets."""
    rows = []
    for r in ground:
        if r["object_id"] not in matched or not r.get("box_x"):
            continue
        gt_id, times = matched[r["object_id"]]
        m = local_alignment(run, gt, min(times), max(times), int(args.align_margin * 1e9))
        if m is None:
            continue
        t_box = int(r["box_timestamp_ns"])
        t_gt = min(gt_rows[gt_id], key=lambda t: abs(t - t_box))
        g = gt_rows[gt_id][t_gt]
        c = m @ np.array([float(r["box_x"]), float(r["box_y"]), float(r["box_z"]), 1.0])
        rot = m[:3, :3]
        v = rot[:2, :2] @ np.array([float(r["box_vx"]), float(r["box_vy"])])
        yaw = float(r["box_yaw"]) + np.arctan2(m[1, 0], m[0, 0])
        size = [float(r["box_length"]), float(r["box_width"]), float(r["box_height"])]
        center = c[:2] + v * (t_gt - t_box) * 1e-9
        ours = footprint(center[0], center[1], yaw, size[0], size[1])
        gl, gw = max(float(g["l"]), float(g["w"])), min(float(g["l"]), float(g["w"]))
        theirs = footprint(float(g["x"]), float(g["y"]), float(g["yaw"]), float(g["l"]), float(g["w"]))
        d = (yaw - float(g["yaw"])) % np.pi
        # The near edge, frame by frame, as for the contact points.
        near = []
        for f in feet.get(r["object_id"], []):
            gf = gt_rows[gt_id].get(int(f["timestamp_ns"]))
            if gf is None:
                continue
            cam = m @ np.array([float(f["camera_x"]), float(f["camera_y"]), float(f["camera_z"]), 1.0])
            ct = c[:2] + v * (int(f["timestamp_ns"]) - t_box) * 1e-9
            fp_ours = footprint(ct[0], ct[1], yaw, size[0], size[1])
            fp_gt = footprint(float(gf["x"]), float(gf["y"]), float(gf["yaw"]), float(gf["l"]), float(gf["w"]))
            near.append(float(np.linalg.norm(nearest_point(fp_ours, cam[:2]) - nearest_point(fp_gt, cam[:2]))))
        rows.append({
            "class": gt_class[gt_id], "iou": bev_iou(ours, theirs),
            "center": float(np.linalg.norm(center - [float(g["x"]), float(g["y"])])),
            "length": size[0] / gl - 1, "width": size[1] / gw - 1, "height": size[2] / float(g["h"]) - 1,
            "heading": float(np.degrees(min(d, np.pi - d))),
            "near": statistics.median(near) if near else float("nan"),
            "distance": float(g["near_distance"]),
        })
    if args.summary and rows:
        path = args.summary.with_name(args.summary.stem + "_groundbox.csv")
        new = not path.exists()
        with open(path, "a") as f:
            keys = list(rows[0].keys())
            if new:
                f.write("label," + ",".join(keys) + "\n")
            for x in rows:
                f.write(args.label + "," + ",".join(str(x[k]) if k == "class" else f"{x[k]:.4f}" for k in keys) + "\n")
    for cls in sorted({x["class"] for x in rows}):
        xs = [x for x in rows if x["class"] == cls]
        med = lambda k, f=abs: statistics.median(f(x[k]) for x in xs)  # noqa: E731
        print(f"ground boxes, {cls}: n = {len(xs)}, BEV IoU median {med('iou', float):.2f}, centre "
              f"{med('center'):.2f} m, |length| {100 * med('length'):.0f} %, |width| {100 * med('width'):.0f} %, "
              f"|height| {100 * med('height'):.0f} %, heading {med('heading'):.0f} deg, near edge "
              f"{med('near', float):.2f} m")


def static_boxes(args, gt_rows, matched) -> None:
    """Bird's-eye-view IoU and heading error of the triangulated boxes."""
    run, gt = read_tum(args.trajectory), read_tum(args.gt_trajectory)
    ious, yaws = [], []
    for r in csv.DictReader(open(args.static)):
        if r["object_id"] not in matched:
            continue
        gt_id, times = matched[r["object_id"]]
        m = local_alignment(run, gt, min(times), max(times), int(args.align_margin * 1e9))
        if m is None:
            continue
        c = m @ np.array([float(r["center_x"]), float(r["center_y"]), float(r["center_z"]), 1.0])
        yaw = float(r["yaw"]) + np.arctan2(m[1, 0], m[0, 0])
        g = gt_rows[gt_id][sorted(times)[len(times) // 2]]
        ours = footprint(c[0], c[1], yaw, float(r["length"]), float(r["width"]))
        theirs = footprint(float(g["x"]), float(g["y"]), float(g["yaw"]), float(g["l"]), float(g["w"]))
        ious.append(bev_iou(ours, theirs))
        d = (yaw - float(g["yaw"])) % np.pi
        yaws.append(np.degrees(min(d, np.pi - d)))
    if args.summary and ious:
        path = args.summary.with_name(args.summary.stem + "_static.csv")
        new = not path.exists()
        with open(path, "a") as f:
            if new:
                f.write("label,bev_iou,heading_error_deg\n")
            for i, y in zip(ious, yaws):
                f.write(f"{args.label},{i:.3f},{y:.1f}\n")
    if ious:
        print(f"static boxes: BEV IoU median {statistics.median(ious):.2f} (>= 0.5: "
              f"{sum(i >= 0.5 for i in ious)} of {len(ious)}), heading error median {statistics.median(yaws):.0f} deg")


if __name__ == "__main__":
    raise SystemExit(main())
