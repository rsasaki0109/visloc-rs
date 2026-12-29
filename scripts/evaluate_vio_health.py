#!/usr/bin/env python3
"""Flag VIO faults from `basalt_euroc_localize_demo --vio-health` logs.

Two signals of the VIO's own health, each a rolling median over `--window-s`:

- `clock`: how far the window optimization turned the newest frame's
  IMU-propagated attitude (`correction_deg`). A camera-IMU clock offset makes
  the IMU and the images disagree on every turn, so the optimizer keeps
  pulling the prediction.
- `bias`: the norm of the accelerometer bias estimate (`accel_bias_m_s2`). A
  wrong camera-IMU rotation tilts the visual gravity against the IMU's; the
  estimator absorbs it into the accelerometer bias.

Thresholds are `--factor` times the largest rolling median seen on the
`--healthy` logs (after `--warmup-s`), so calibrate on flights known to be
healthy, on the same platform; `--limits CLOCK_DEG,BIAS` applies fixed
bounds instead (another platform's, or the node's deployed ones). Each `--test` log reports the share of frames
flagged by each signal and when the first flag came; `--onset-ns` (one per
test log, or `-` for none) reports flags before the onset and the delay after
it.

    python3 scripts/evaluate_vio_health.py \\
        --healthy runs/mh02.health.csv runs/mh03.health.csv \\
        --test runs/mh04.health.csv runs/mh03_clock_mid.health.csv \\
        --onset-ns - 1403637198015819008 --window-s 30 --factor 1.5
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

SIGNALS = {"clock": "correction_deg", "bias": "accel_bias_m_s2"}


def load(path):
    with open(path, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    stamps = np.array([int(row["timestamp_ns"]) for row in rows], dtype=np.int64)
    columns = {
        name: np.array([float(row[column]) for row in rows])
        for name, column in SIGNALS.items()
    }
    return stamps, columns


def rolling_median(values, frames):
    """Median of the last `frames` values (NaN until there are that many)."""
    out = np.full(len(values), np.nan)
    if frames < 1 or len(values) < frames:
        return out
    windows = np.lib.stride_tricks.sliding_window_view(values, frames)
    out[frames - 1 :] = np.median(windows, axis=1)
    return out


def frames_per_window(stamps, window_s):
    if len(stamps) < 2:
        return 1
    period = float(np.median(np.diff(stamps))) * 1e-9
    return max(1, round(window_s / period))


def smoothed(path, window_s):
    stamps, columns = load(path)
    frames = frames_per_window(stamps, window_s)
    return stamps, {name: rolling_median(values, frames) for name, values in columns.items()}


def thresholds(healthy, window_s, warmup_s, factor):
    peaks = {name: 0.0 for name in SIGNALS}
    for path in healthy:
        stamps, signals = smoothed(path, window_s)
        settled = stamps >= stamps[0] + warmup_s * 1e9
        for name, values in signals.items():
            values = values[settled & np.isfinite(values)]
            if len(values):
                peaks[name] = max(peaks[name], float(values.max()))
    return {name: factor * peak for name, peak in peaks.items()}


def score(path, limits, window_s, warmup_s, onset_ns=None):
    stamps, signals = smoothed(path, window_s)
    settled = stamps >= stamps[0] + warmup_s * 1e9
    report = {"log": str(path)}
    for name, values in signals.items():
        flagged = settled & np.isfinite(values) & (values > limits[name])
        entry = {"flagged_share": float(flagged.mean())}
        if onset_ns is None:
            first = stamps[flagged]
            entry["first_flag_s"] = (
                float((first[0] - stamps[0]) * 1e-9) if len(first) else None
            )
        else:
            before = stamps < onset_ns
            entry["flagged_before_onset"] = int(flagged[before].sum())
            after = stamps[flagged & ~before]
            entry["delay_after_onset_s"] = (
                float((after[0] - onset_ns) * 1e-9) if len(after) else None
            )
        report[name] = entry
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    bounds = parser.add_mutually_exclusive_group(required=True)
    bounds.add_argument("--healthy", nargs="+", type=Path)
    bounds.add_argument("--limits", help="CLOCK_DEG,BIAS_M_S2: fixed bounds on the medians")
    parser.add_argument("--test", nargs="+", type=Path, required=True)
    parser.add_argument("--onset-ns", nargs="+", help="per --test log, or - for none")
    parser.add_argument("--window-s", type=float, default=30.0)
    parser.add_argument("--warmup-s", type=float, default=30.0)
    parser.add_argument("--factor", type=float, default=1.5)
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args()
    if args.onset_ns is not None and len(args.onset_ns) != len(args.test):
        parser.error("--onset-ns needs one value per --test log")
    if not (args.window_s > 0 and args.warmup_s >= 0 and args.factor > 0):
        parser.error("--window-s and --factor must be positive, --warmup-s non-negative")
    if args.limits is not None:
        try:
            clock, bias = (float(value) for value in args.limits.split(","))
        except ValueError:
            parser.error("--limits needs CLOCK_DEG,BIAS_M_S2")
        limits = {"clock": clock, "bias": bias}
    else:
        limits = thresholds(args.healthy, args.window_s, args.warmup_s, args.factor)
    onsets = args.onset_ns or ["-"] * len(args.test)
    reports = [
        score(path, limits, args.window_s, args.warmup_s, None if onset == "-" else int(onset))
        for path, onset in zip(args.test, onsets)
    ]
    result = {
        "window_s": args.window_s,
        "warmup_s": args.warmup_s,
        "factor": args.factor,
        "thresholds": limits,
        "tests": reports,
    }
    text = json.dumps(result, indent=2)
    if args.out_json:
        args.out_json.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
