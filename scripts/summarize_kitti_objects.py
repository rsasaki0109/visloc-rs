#!/usr/bin/env python3
"""Total `evaluate_kitti_objects.py --summary` files over drives: per class,
precision, recall and the position error, one row per run.

    python3 scripts/summarize_kitti_objects.py WORK/summary_stereo.csv WORK/summary_gt.csv
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("summaries", nargs="+", type=Path)
    args = parser.parse_args()
    print("| Run | Class | Drives | Objects | Precision | Tracklets seen well | Recall | 2D recall | "
          "Position error: median / p90 |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for path in args.summaries:
        run = path.stem.removeprefix("summary_")
        totals = defaultdict(lambda: {"drives": set(), "objects": 0, "tp": 0, "tracklets": 0,
                                      "found": 0, "found_2d": 0, "pos": []})
        for r in csv.DictReader(open(path)):
            t = totals[r["class"]]
            t["drives"].add(r["label"])
            for k in ("objects", "tp", "tracklets", "found", "found_2d"):
                t[k] += int(r[k])
            t["pos"] += [float(x) for x in r["position_errors"].split()]
        for cls, t in sorted(totals.items()):
            pct = lambda a, b: f"{100 * a / b:.0f} %" if b else "-"  # noqa: E731
            pos = (f"{np.median(t['pos']):.2f} / {np.quantile(t['pos'], 0.9):.2f} m"
                   if t["pos"] else "-")
            print(f"| {run} | {cls} | {len(t['drives'])} | {t['objects']} | {pct(t['tp'], t['objects'])} | "
                  f"{t['tracklets']} | {pct(t['found'], t['tracklets'])} | {pct(t['found_2d'], t['tracklets'])} | "
                  f"{pos} |")
    print()
    print("| Run | Class | Ground boxes | BEV IoU: median | IoU >= 0.5 | Centre error | Length / width / height error | "
          "Heading error | Near-edge error |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for path in args.summaries:
        boxes = path.with_name(path.stem + "_groundbox.csv")
        if not boxes.exists():
            continue
        rows = list(csv.DictReader(open(boxes)))
        for cls in sorted({r["class"] for r in rows}):
            xs = [r for r in rows if r["class"] == cls]
            med = lambda k, f=abs: float(np.median([f(float(r[k])) for r in xs]))  # noqa: E731
            near = [float(r["near"]) for r in xs if r["near"] != "nan"]
            print(f"| {path.stem.removeprefix('summary_')} | {cls} | {len(xs)} | {med('iou', float):.2f} | "
                  f"{sum(float(r['iou']) >= 0.5 for r in xs)} | {med('center'):.2f} m | "
                  f"{100 * med('length'):.0f} / {100 * med('width'):.0f} / {100 * med('height'):.0f} % | "
                  f"{med('heading'):.0f} deg | {np.median(near) if near else float('nan'):.2f} m |")
    print()
    print("| Run | Static boxes | BEV IoU: median | IoU >= 0.5 | Heading error: median |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for path in args.summaries:
        static = path.with_name(path.stem + "_static.csv")
        if not static.exists():
            continue
        rows = list(csv.DictReader(open(static)))
        ious = [float(r["bev_iou"]) for r in rows]
        yaws = [float(r["heading_error_deg"]) for r in rows]
        print(f"| {path.stem.removeprefix('summary_')} | {len(rows)} | {np.median(ious):.2f} | "
              f"{sum(i >= 0.5 for i in ious)} | {np.median(yaws):.0f} deg |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
