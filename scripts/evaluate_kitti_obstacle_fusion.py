#!/usr/bin/env python3
"""Estimate what the detector-free obstacle tracks add to the YOLOX object
pipeline on KITTI (docs/object_pipeline_plan.md, Phase 2).

    python3 scripts/evaluate_kitti_obstacle_fusion.py --work WORK \
        --candidates obst_candidates.csv --predictions obst_pred.csv \
        [--run gt] [--duplicate 3.0] [--min-frames 2]

- `--candidates` is `evaluate_kitti_obstacles.py --candidates` over the
  drives (with `gt_id`), `--predictions` the matching
  `objects_verifier_eval --obstacles --predictions` output (same rows, same
  order).
- An obstacle track is added when the verifier accepts at least half its
  frames, it has `--min-frames` frames or more, and it is not within
  `--duplicate` m of a foot of the pipeline's own objects
  (`WORK/<drive>/objects_<run>/ground_tracks.csv`) in half its frames.
- Its class is the detector class it overlaps most (a person whose
  footprint is 1.2 m long or more is a cyclist), else a size rule.
- An added track is a true positive when it lies on a tracklet of a
  compatible type in half its frames. Recall counts the tracklets seen
  well (`evaluate_kitti_objects.py`'s definition) that the pipeline
  (`matches.csv`) or an added true positive found; the pipeline's own
  precision comes from `WORK/summary_<run>.csv`.
"""

from __future__ import annotations

import argparse
import collections
import csv
import math
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_kitti_objects as ev

OK = {"car": {"Car", "Van"}, "pedestrian": {"Pedestrian", "Person_sitting"},
      "cyclist": {"Cyclist"}, "truck": {"Truck", "Van"}}


def median(v):
    return sorted(v)[len(v) // 2]


def klass(v) -> str:
    long_side = median([max(float(r["length"]), float(r["width"])) for r in v])
    short_side = median([min(float(r["length"]), float(r["width"])) for r in v])
    c = collections.Counter(int(r["detector_class"]) for r in v if float(r["detector_iou"]) > 0.1)
    if c:
        k = ev.COCO.get(c.most_common(1)[0][0])
        if k in ev.SCORED_AS:
            k = ev.SCORED_AS[k]
            return "cyclist" if k == "pedestrian" and long_side >= 1.2 else k
    if long_side < 1.2:
        return "pedestrian"
    if long_side < 2.5 and short_side < 1.0:
        return "cyclist"
    return "car"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--run", default="gt")
    parser.add_argument("--duplicate", type=float, default=3.0)
    parser.add_argument("--min-frames", type=int, default=2)
    a = parser.parse_args()
    W = a.work
    R = list(csv.DictReader(open(a.candidates)))
    P = list(csv.DictReader(open(a.predictions)))
    if len(R) != len(P):
        raise SystemExit("candidates and predictions differ in length")
    T = collections.defaultdict(list)
    for r, p in zip(R, P):
        r["acc"] = p["accepted"] == "1"
        T[(r["drive"], r["track_id"])].append(r)
    summ = {(r["label"], r["class"]): r for r in csv.DictReader(open(W / f"summary_{a.run}.csv"))}
    args = types.SimpleNamespace(min_frames=5, min_box_height=25.0, max_distance=40.0)
    S = collections.defaultdict(collections.Counter)
    for drive in sorted({r["drive"] for r in R}):
        gt_rows = collections.defaultdict(dict)
        for r in csv.DictReader(open(W / drive / "euroc" / "gt_objects.csv")):
            r["type"] = r["type"].replace("(", "").replace(")", "")
            gt_rows[r["gt_id"]][int(r["timestamp_ns"])] = r
        gcls = {g: ev.KITTI_CLASSES.get(next(iter(v.values()))["type"]) for g, v in gt_rows.items()}
        gtype = {g: next(iter(v.values()))["type"] for g, v in gt_rows.items()}
        vis = {g for g, v in gt_rows.items() if gcls[g] and ev.seen_well(list(v.values()), args)}
        objects = W / drive / f"objects_{a.run}"
        found = {r["gt_id"] for r in csv.DictReader(open(objects / "matches.csv"))}
        feet = collections.defaultdict(list)
        for r in csv.DictReader(open(objects / "ground_tracks.csv")):
            feet[int(r["timestamp_ns"])].append((float(r["x"]), float(r["y"])))
        added = set()
        for (d, _), v in T.items():
            if d != drive or len(v) < a.min_frames or sum(r["acc"] for r in v) < 0.5 * len(v):
                continue
            dup = sum(any(math.dist((float(r["x"]), float(r["y"])), f) < a.duplicate
                          for f in feet.get(int(r["timestamp_ns"]), [])) for r in v)
            if dup >= 0.5 * len(v):
                continue
            k = klass(v)
            S[k]["added"] += 1
            g, n = collections.Counter(r["gt_id"] for r in v).most_common(1)[0]
            if g and n >= 0.5 * len(v) and gtype[g] in OK[k]:
                S[k]["tp"] += 1
                added.add(g)
            else:
                S[k]["fp"] += 1
        for c in OK:
            s = summ.get((drive, c))
            if s:
                S[c]["objects"] += int(s["objects"])
                S[c]["ytp"] += int(s["tp"])
        for g in vis:
            c = gcls[g]
            S[c]["want"] += 1
            S[c]["yfound"] += g in found
            S[c]["ffound"] += g in found or g in added
    print(f"duplicate radius {a.duplicate} m, tracks of {a.min_frames} frames or more\n")
    print("| Class | Tracklets | Pipeline: P / R | Added (TP) | Fused: P / R |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for c in OK:
        s = S[c]
        o, w = max(s["objects"], 1), max(s["want"], 1)
        print(f"| {c} | {s['want']} | {100 * s['ytp'] / o:.0f} % / {100 * s['yfound'] / w:.0f} % | "
              f"{s['added']} ({s['tp']}) | {100 * (s['ytp'] + s['tp']) / max(s['objects'] + s['added'], 1):.0f} % / "
              f"{100 * s['ffound'] / w:.0f} % |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
