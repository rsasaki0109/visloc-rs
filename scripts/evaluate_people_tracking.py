#!/usr/bin/env python3
"""Score people placed on the ground in the map frame against RNE's walkers.

`objects_metric_offline` (run with the map-frame trajectory of
`basalt_euroc_localize_demo`) writes each tracked person's foot per frame
(`ground_tracks.csv`, map frame, z up). The map frame is put in the ground
truth's through the map's SLAM run (as in make_crowd_localization_gif.py),
and each foot is matched to the nearest walker of RNE's `people.csv` at that
time (x, z). Visible walkers are those with a camera-0 box
(`scripts/rne/rne_walker_boxes.py`) at least `--min-box-px` tall whose
bottom is in the image: ground contact needs the feet in view.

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
    with (args.query / "boxes.csv").open() as f:
        for r in csv.DictReader(f):
            if (float(r["y_max"]) - float(r["y_min"]) >= args.min_box_px
                    and float(r["y_max"]) < args.image_height - 3):
                visible[int(r["timestamp_ns"])].add(int(r["object_id"]))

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
    found, seen = 0, 0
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
        for w in visible.get(k, ()):
            if w not in truth:
                continue
            seen += 1
            px, pz = truth[w]
            if any(np.hypot(x - px, z - pz) < args.match_m for _, x, z in fs):
                found += 1
    frames_with_visible = sum(1 for t in feet if visible.get(t))
    result = {
        "feet": est,
        "precision": true_pos / max(est, 1),
        "recall_visible": found / max(seen, 1),
        "visible_person_frames": seen,
        "error_m": {"median": float(np.median(errors)) if errors else None,
                    "p90": float(np.percentile(errors, 90)) if errors else None},
        "tracks": len({oid for fs in feet.values() for oid, _, _ in fs}),
        "tracks_on_one_person": sum(1 for s in matched_ids.values() if len(s) == 1) / max(len(matched_ids), 1),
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
