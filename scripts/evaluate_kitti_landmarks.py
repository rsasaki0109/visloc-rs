#!/usr/bin/env python3
"""Score detector-free candidates (obstacles_offline) against the trees, poles
and signs of `semantic_kitti_landmarks.py`.

    python3 scripts/evaluate_kitti_landmarks.py --landmarks landmarks.csv \
        --obstacles obstacles.csv --trajectory gt_imu.tum \
        [--summary summary.csv --label SEQ] [--candidates out.csv]

- **Seen:** in each frame of `obstacles.csv`, a landmark 3 to `--max-distance`
  m from the camera and within `--half-fov` degrees of the vehicle's heading
  (the OXTS x axis of `--trajectory`) should be found.
- **Found:** a candidate's footprint, grown by `--margin` m, holds the
  landmark's position. Recall is over landmark-frames; a landmark counts as
  found when it is found in at least half the frames it is seen.
- **Candidates:** a candidate holding a landmark takes its kind (the nearest,
  if several). `--candidates` appends every candidate with `drive` (the
  `--label`), `type` (tree, pole, sign or empty), `landmark` (its row in
  `--landmarks`, counted from 0, or empty) and its own columns: the labels
  of a verifier.

The trajectory must be the one obstacles_offline used, and the landmarks
must be in its frame (`gt_imu.tum`).
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from semantic_kitti_landmarks import read_tum

KINDS = ("tree", "pole", "sign")


def holds(p, o, margin: float) -> bool:
    dx, dy = p[0] - float(o["x"]), p[1] - float(o["y"])
    c, s = math.cos(float(o["yaw"])), math.sin(float(o["yaw"]))
    u, v = c * dx + s * dy, -s * dx + c * dy
    return abs(u) <= float(o["length"]) / 2 + margin and abs(v) <= float(o["width"]) / 2 + margin


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--landmarks", required=True, type=Path)
    parser.add_argument("--obstacles", required=True, type=Path)
    parser.add_argument("--trajectory", required=True, type=Path)
    parser.add_argument("--margin", type=float, default=0.5)
    parser.add_argument("--max-distance", type=float, default=25.0)
    parser.add_argument("--half-fov", type=float, default=38.0)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--label", default="")
    parser.add_argument("--candidates", type=Path)
    args = parser.parse_args()

    landmarks = list(csv.DictReader(open(args.landmarks)))
    where = np.array([[float(r["x"]), float(r["y"])] for r in landmarks]).reshape(-1, 2)
    poses = read_tum(args.trajectory)
    frames = defaultdict(list)
    for r in csv.DictReader(open(args.obstacles)):
        frames[int(r["timestamp_ns"])].append(r)

    seen, found = Counter(), Counter()
    per_landmark = defaultdict(list)
    labelled = []
    on_landmark = 0
    for t, cands in sorted(frames.items()):
        pose = poses.get(t)
        if pose is None:
            continue
        heading = pose[:2, 0] / np.linalg.norm(pose[:2, 0])
        offset = where - pose[:2, 3]
        dist = np.linalg.norm(offset, axis=1)
        cos = (offset @ heading) / np.maximum(dist, 1e-9)
        visible = (dist >= 3) & (dist <= args.max_distance) & (cos >= math.cos(math.radians(args.half_fov)))
        kind_of = [""] * len(cands)
        which = [""] * len(cands)
        for i, c in enumerate(cands):
            near = [(math.dist(where[j], (float(c["x"]), float(c["y"]))), j)
                    for j in range(len(landmarks)) if holds(where[j], c, args.margin)]
            if near:
                kind_of[i] = landmarks[min(near)[1]]["kind"]
                which[i] = str(min(near)[1])
        for j in np.flatnonzero(visible):
            kind = landmarks[j]["kind"]
            hit = any(holds(where[j], c, args.margin) for c in cands)
            seen[kind] += 1
            found[kind] += hit
            per_landmark[j].append(hit)
        on_landmark += sum(1 for k in kind_of if k)
        for c, k, j in zip(cands, kind_of, which):
            labelled.append({"drive": args.label, "type": k, "landmark": j, **c})

    n = len(labelled)
    print(f"{len(frames)} frames, {n / max(len(frames), 1):.1f} candidates per frame, "
          f"{100 * on_landmark / max(n, 1):.0f} % on a landmark")
    print(f"{'kind':<6} {'frames':>7} {'found':>6} {'landmarks':>9} {'found':>6}")
    rows = []
    for k in KINDS:
        ids = [j for j in per_landmark if landmarks[j]["kind"] == k]
        whole = sum(1 for j in ids if np.mean(per_landmark[j]) >= 0.5)
        if seen[k]:
            print(f"{k:<6} {seen[k]:>7} {100 * found[k] / seen[k]:>5.0f}% {len(ids):>9} {whole:>6}")
        rows.append(f"{args.label},{k},{seen[k]},{found[k]},{len(ids)},{whole},{len(frames)},{n},{on_landmark}")
    if args.summary:
        new = not args.summary.exists()
        with open(args.summary, "a") as f:
            if new:
                f.write("label,kind,landmark_frames,found_frames,landmarks,found,frames,candidates,on_landmark\n")
            f.write("\n".join(rows) + "\n")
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
