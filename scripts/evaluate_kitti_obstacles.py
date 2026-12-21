#!/usr/bin/env python3
"""Score detector-free object candidates (obstacles_offline) against KITTI tracklets.

Frame by frame, a candidate matches a tracklet when either footprint's
centre lies within the other footprint grown by --margin metres. Matching
is one to one, nearest first. Tracklets count when they are in the image,
within --max-distance (near edge) and occluded at most 1. Candidates count
when within --max-distance too.

    evaluate_kitti_obstacles.py --gt gt_objects.csv --obstacles obstacles.csv \\
        [--summary summary.csv --label DRIVE] [--candidates out.csv]

The trajectory obstacles_offline used must be gt_imu.tum (the tracklets'
world). --candidates writes every candidate with the type and gt_id it matched (empty
for none): the labels of a verifier.
"""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def footprint(x, y, yaw, length, width):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[x + c * a - s * b, y + s * a + c * b]
                     for a, b in ((length / 2, width / 2), (length / 2, -width / 2),
                                  (-length / 2, -width / 2), (-length / 2, width / 2))])


def inside(point, x, y, yaw, length, width, margin):
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = point[0] - x, point[1] - y
    a, b = c * dx + s * dy, -s * dx + c * dy
    return abs(a) <= length / 2 + margin and abs(b) <= width / 2 + margin


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--gt", required=True, type=Path)
    parser.add_argument("--obstacles", required=True, type=Path)
    parser.add_argument("--max-distance", type=float, default=25.0)
    parser.add_argument("--margin", type=float, default=0.5)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--label", default="")
    parser.add_argument("--candidates", type=Path)
    args = parser.parse_args()

    gt = defaultdict(list)
    for r in csv.DictReader(open(args.gt)):
        r["type"] = r["type"].replace("(", "").replace(")", "")
        if r["u_min"] and float(r["near_distance"]) <= args.max_distance and int(r["occlusion"]) <= 1:
            gt[int(r["timestamp_ns"])].append(r)
    obstacles = defaultdict(list)
    for r in csv.DictReader(open(args.obstacles)):
        cam = (float(r["camera_x"]), float(r["camera_y"]))
        if math.dist((float(r["x"]), float(r["y"])), cam) <= args.max_distance:
            obstacles[int(r["timestamp_ns"])].append(r)

    found, total = defaultdict(int), defaultdict(int)
    matched_candidates = n_candidates = 0
    labelled = []
    for t, cands in obstacles.items():
        tracklets = gt.get(t, [])
        pairs = []
        for i, c in enumerate(cands):
            cp = (float(c["x"]), float(c["y"]))
            for j, g in enumerate(tracklets):
                gx, gy, gyaw = float(g["x"]), float(g["y"]), float(g["yaw"])
                gl, gw = float(g["l"]), float(g["w"])
                hit = inside(cp, gx, gy, gyaw, gl, gw, args.margin) or inside(
                    (gx, gy), cp[0], cp[1], float(c["yaw"]), float(c["length"]), float(c["width"]),
                    args.margin)
                if hit:
                    pairs.append((math.dist(cp, (gx, gy)), i, j))
        pairs.sort()
        used_c, used_g = {}, set()
        for _, i, j in pairs:
            if i not in used_c and j not in used_g:
                used_c[i] = (tracklets[j]["type"], tracklets[j]["gt_id"])
                used_g.add(j)
        for j, g in enumerate(tracklets):
            total[g["type"]] += 1
            found[g["type"]] += j in used_g
        n_candidates += len(cands)
        matched_candidates += len(used_c)
        for i, c in enumerate(cands):
            kind, gt_id = used_c.get(i, ("", ""))
            labelled.append({"drive": args.label, "type": kind, "gt_id": gt_id, **c})

    frames = len(obstacles)
    print(f"{frames} frames, {n_candidates / max(frames, 1):.1f} candidates per frame, "
          f"{100 * matched_candidates / max(n_candidates, 1):.0f} % on a tracklet")
    print(f"{'type':<16} {'tracklets':>9} {'found':>6} {'recall':>7}")
    for k in sorted(total):
        print(f"{k:<16} {total[k]:>9} {found[k]:>6} {100 * found[k] / total[k]:>6.0f} %")
    if args.summary:
        new = not args.summary.exists()
        with open(args.summary, "a") as f:
            if new:
                f.write("label,type,tracklets,found,frames,candidates,on_tracklet\n")
            for k in sorted(total):
                f.write(f"{args.label},{k},{total[k]},{found[k]},{frames},{n_candidates},{matched_candidates}\n")
    if args.candidates and labelled:
        new = not args.candidates.exists()
        with open(args.candidates, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(labelled[0].keys()))
            if new:
                w.writeheader()
            w.writerows(labelled)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
