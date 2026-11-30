#!/usr/bin/env python3
"""Score people placed on the ground in the map frame against RNE's walkers.

`objects_metric_offline` (run with the map-frame trajectory of
`basalt_euroc_localize_demo`) writes each tracked person's foot per frame
(`ground_tracks.csv`, map frame, z up). The map frame is put in the ground
truth's through the map's SLAM run (as in make_crowd_localization_gif.py),
and each foot is matched to the nearest walker of RNE's `people.csv` at that
time (x, z). Visible walkers are those with a camera-0 box
(`scripts/rne/rne_walker_boxes.py`) at least `--min-box-px` tall whose
bottom is in the image: ground contact needs the feet in view. The walkers'
boxes ignore occlusion, so `recall_unoccluded` also counts only those of them
at most half covered by nearer walkers' boxes, not cut by the image's sides,
and (with `--obstacle`) not behind an obstacle seen from the camera
(`gt_s.tum`).

Identity: each foot within `--match-m` is the nearest walker's; per walker
and image the nearest foot's track counts. `id_switches` is how often a
walker's track changes from one image to the next it is found in,
`ids_per_person` how many tracks a walker had, `id_purity` the share of
matched feet whose track is on its most frequent walker, and `duplicates`
the matched feet that were not the nearest for their walker.

    python3 scripts/evaluate_people_tracking.py --tracks RES/ground_tracks.csv \\
        --query RUN --map-slam MAP_SLAM/trajectory_online.tum --map-gt MAP/gt_s.tum
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def align(map_slam, map_gt):
    mg = np.loadtxt(map_gt)
    sl = np.loadtxt(map_slam)
    i = np.clip(np.searchsorted(mg[:, 0], sl[:, 0]), 0, len(mg) - 1)
    q, sp = mg[i, 1:4], sl[:, 1:4]
    mp, mq = sp.mean(0), q.mean(0)
    u, _, vt = np.linalg.svd((q - mq).T @ (sp - mp))
    d = np.eye(3)
    d[2, 2] = np.sign(np.linalg.det(u @ vt))
    rot = u @ d @ vt
    return lambda p: (rot @ (np.asarray(p) - mp).T).T + mq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", type=Path, required=True)
    ap.add_argument("--query", type=Path, required=True, help="RNE run (people.csv, boxes.csv)")
    ap.add_argument("--map-slam", type=Path, required=True)
    ap.add_argument("--map-gt", type=Path, required=True)
    ap.add_argument("--match-m", type=float, default=0.5)
    ap.add_argument("--min-box-px", type=float, default=120.0)
    ap.add_argument("--image-height", type=float, default=480.0,
                    help="a walker counts as visible only with its feet in view (box bottom above this - 3 px)")
    ap.add_argument("--obstacle", action="append", default=[],
                    help="x0,z0,x1,z1 (RNE world): walkers behind it are not counted in recall_unoccluded")
    ap.add_argument("--image-width", type=float, default=640.0)
    ap.add_argument("--out-json", type=Path)
    ap.add_argument("--out-feet", type=Path, help="feet in the ground-truth frame (CSV) for drawing")
    args = ap.parse_args()
    to_gt = align(args.map_slam, args.map_gt)

    people = defaultdict(dict)
    with (args.query / "people.csv").open() as f:
        for r in csv.DictReader(f):
            people[int(r["timestamp_ns"])][int(r["walker"])] = (float(r["x"]), float(r["z"]))
    stamps = np.array(sorted(people))
    visible = defaultdict(set)
    boxes = defaultdict(dict)
    with (args.query / "boxes.csv").open() as f:
        for r in csv.DictReader(f):
            t, w = int(r["timestamp_ns"]), int(r["object_id"])
            boxes[t][w] = [float(r[k]) for k in ("x_min", "y_min", "x_max", "y_max")]
            if (float(r["y_max"]) - float(r["y_min"]) >= args.min_box_px
                    and float(r["y_max"]) < args.image_height - 3):
                visible[t].add(w)
    robot = np.loadtxt(args.query / "gt_s.tum")
    obstacles = [tuple(map(float, o.split(","))) for o in args.obstacle]

    def unoccluded(k, w):
        box = boxes[k][w]
        if box[0] <= 2 or box[2] >= args.image_width - 2:
            return False
        i = np.clip(np.searchsorted(robot[:, 0], k * 1e-9), 0, len(robot) - 1)
        cam = robot[i, [1, 3]]
        truth = people[k]
        dist = {o: np.hypot(*(np.array(truth[o]) - cam)) for o in boxes[k] if o in truth}
        target = np.array(truth[w])
        for x0, z0, x1, z1 in obstacles:
            ray = cam + np.linspace(0, 1, 50)[:, None] * (target - cam)
            if np.any((ray[:, 0] > x0) & (ray[:, 0] < x1) & (ray[:, 1] > z0) & (ray[:, 1] < z1)):
                return False
        xs, ys = np.meshgrid(np.linspace(box[0], box[2], 12), np.linspace(box[1], box[3], 24))
        free = np.ones_like(xs, bool)
        for o, b in boxes[k].items():
            if o != w and o in dist and dist[o] < dist[w]:
                free &= ~((xs > b[0]) & (xs < b[2]) & (ys > b[1]) & (ys < b[3]))
        return free.mean() >= 0.5

    feet = defaultdict(list)
    rows = []
    with args.tracks.open() as f:
        for r in csv.DictReader(f):
            if r["class_id"] != "0":
                continue
            t = int(r["timestamp_ns"])
            p = to_gt([float(r["x"]), float(r["y"]), float(r["z"])])
            feet[t].append((int(r["object_id"]), p[0], p[2]))
            rows.append((t, int(r["object_id"]), p[0], p[2]))

    errors, matched_ids, true_pos, est = [], defaultdict(set), 0, 0
    track_walkers = defaultdict(lambda: defaultdict(int))
    nearest = {}
    found, seen, found_clear, seen_clear = 0, 0, 0, 0
    for t, fs in feet.items():
        k = stamps[np.clip(np.searchsorted(stamps, t), 0, len(stamps) - 1)]
        truth = people[k]
        for oid, x, z in fs:
            est += 1
            w, d = min(((w, np.hypot(x - px, z - pz)) for w, (px, pz) in truth.items()), key=lambda a: a[1])
            if d < args.match_m:
                true_pos += 1
                errors.append(d)
                matched_ids[oid].add(w)
                track_walkers[oid][w] += 1
                if (t, w) not in nearest or d < nearest[(t, w)][0]:
                    nearest[(t, w)] = (d, oid)
        for w in visible.get(k, ()):
            if w not in truth:
                continue
            seen += 1
            px, pz = truth[w]
            hit = any(np.hypot(x - px, z - pz) < args.match_m for _, x, z in fs)
            found += hit
            if unoccluded(k, w):
                seen_clear += 1
                found_clear += hit
    frames_with_visible = sum(1 for t in feet if visible.get(t))
    walker_tracks = defaultdict(list)
    for (t, w), (_, oid) in nearest.items():
        walker_tracks[w].append((t, oid))
    switches = 0
    for found_in in walker_tracks.values():
        found_in.sort()
        switches += sum(1 for a, b in zip(found_in, found_in[1:]) if a[1] != b[1])
    result = {
        "feet": est,
        "precision": true_pos / max(est, 1),
        "recall_visible": found / max(seen, 1),
        "visible_person_frames": seen,
        "recall_unoccluded": found_clear / max(seen_clear, 1),
        "unoccluded_person_frames": seen_clear,
        "error_m": {"median": float(np.median(errors)) if errors else None,
                    "p90": float(np.percentile(errors, 90)) if errors else None},
        "tracks": len({oid for fs in feet.values() for oid, _, _ in fs}),
        "tracks_on_one_person": sum(1 for s in matched_ids.values() if len(s) == 1) / max(len(matched_ids), 1),
        "id_switches": switches,
        "ids_per_person": float(np.mean([len({o for _, o in v}) for v in walker_tracks.values()]))
        if walker_tracks else None,
        "id_purity": sum(max(c.values()) for c in track_walkers.values()) / max(true_pos, 1),
        "duplicates": true_pos - len(nearest),
        "frames_with_feet": len(feet),
        "frames_with_feet_and_visible_people": frames_with_visible,
    }
    print(json.dumps(result, indent=1))
    if args.out_json:
        args.out_json.write_text(json.dumps(result, indent=1))
    if args.out_feet:
        with args.out_feet.open("w") as f:
            f.write("timestamp_ns,track,x,z\n")
            for t, oid, x, z in rows:
                f.write(f"{t},{oid},{x:.4f},{z:.4f}\n")


if __name__ == "__main__":
    main()
