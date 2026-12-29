#!/usr/bin/env python3
"""Markdown report of ``scripts/benchmark_smallcity_gpu.sh``'s runs.

    report_smallcity_gpu.py WORK

Reads every ``WORK/runs/<mapper>.<n>``. The time is the mapper's own: for
visloc-rs the whole process, reading its inputs included; for COLMAP the mapper
call, which reads the verified database. Building that database is not in it.
A COLMAP run whose log says that a GPU solver fell back to the CPU is marked
``UNFAIR``: do not quote it as COLMAP's GPU time.
"""
from __future__ import annotations

import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FALLBACK = re.compile(r"Falling back to CPU|retrying with CPU")


def wall_seconds(time_v):
    """Wall time from GNU ``time -v``'s ``h:mm:ss`` or ``m:ss.ss``."""
    m = re.search(r"Elapsed \(wall clock\) time.*\): ([\d:.]+)", time_v)
    seconds = 0.0
    for part in m[1].split(":"):
        seconds = 60 * seconds + float(part)
    return seconds


def read(path):
    if not os.path.exists(path):
        return ""
    with open(path, errors="replace") as f:
        return f.read()


def images_txt(run, visloc):
    """The largest model's ``images.txt``."""
    if visloc:
        root = os.path.join(run, "model", "model")
        paths = [os.path.join(root, m, "images.txt") for m in sorted(os.listdir(root))]
        return max(paths, key=os.path.getsize)
    colmap = os.path.join(run, "colmap")
    return next(p for p in (os.path.join(colmap, d, "images.txt")
                            for d in ("glomap_txt", "incremental_txt")) if os.path.exists(p))


def read_run(run):
    """One run as a dict; ``status`` is ok, stopped or failed."""
    name = os.path.basename(run).rsplit(".", 1)[0]
    code = int(read(os.path.join(run, "exit")) or -1)
    time_v = read(os.path.join(run, "time.txt"))
    out = {"name": name, "status": {0: "ok", 124: "stopped"}.get(code, "failed"),
           "seconds": wall_seconds(time_v) if time_v else 0.0,
           "gib": int((re.search(r"Maximum resident set size \(kbytes\): (\d+)", time_v)
                       or [0, 0])[1]) / 2 ** 20,
           "fallback": bool(FALLBACK.search(read(os.path.join(run, "log.txt"))))}
    if out["status"] != "ok":
        return out
    if name != "visloc":
        stages = [json.loads(s) for s in read(os.path.join(run, "out.txt")).splitlines()
                  if s.startswith("{")]
        out["seconds"] = next(s["seconds"] for s in stages if s["stage"].endswith("_mapping"))
    out["model"] = images_txt(run, name == "visloc")
    return out


def reference_names(estimated, reference):
    """Estimated image name -> reference name. ``gsplat_photos`` numbers the
    photos ``frame_00000.png``... in name order; other names are kept."""
    in_order = sorted(reference)
    return {n: in_order[int(n[6:].split(".")[0])] if n.startswith("frame_") else n
            for n in estimated}


def row(run, accuracy):
    """``accuracy``: images.txt -> (registered, median m, p90 m)."""
    note = "UNFAIR: fell back to the CPU" if run["fallback"] else ""
    if run["status"] != "ok":
        cells = [f"{run['status']} after {run['seconds'] / 60:.1f} min", f"{run['gib']:.1f} GiB", "—", "—"]
    else:
        n, median, p90 = accuracy(run["model"])
        cells = [f"{run['seconds'] / 60:.1f} min", f"{run['gib']:.1f} GiB", str(n),
                 f"{median:.2f} m / {p90:.2f} m"]
    return "| " + " | ".join([run["name"], *cells, note]) + " |"


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    import numpy as np
    from score_smallcity_reference import centres, sim3_errors

    work = sys.argv[1]
    ref = centres(os.path.join(work, "ref_images.txt"))

    def accuracy(path):
        est = centres(path)
        names = reference_names(est, ref)
        pairs = [(ref[names[n]], c) for n, c in est.items()]
        err, _ = sim3_errors(np.array([a for a, _ in pairs]), np.array([b for _, b in pairs]))
        return len(est), float(np.median(err)), float(np.percentile(err, 90))

    print("# SmallCity, 5,822 photos: mapper only, same keypoints and matches\n")
    print(read(os.path.join(work, "machine.txt")))
    print("| Mapper | Time | Peak memory | Registered | Centre error, median / p90 | |")
    print("|---|---|---|---|---|---|")
    root = os.path.join(work, "runs")
    for d in sorted(os.listdir(root)):
        if os.path.exists(os.path.join(root, d, "exit")):
            print(row(read_run(os.path.join(root, d)), accuracy))
    print("\nThe error is against the release's own COLMAP model, a reference and not"
          "\nground truth. Features and matching are not in the times.")


if __name__ == "__main__":
    main()
