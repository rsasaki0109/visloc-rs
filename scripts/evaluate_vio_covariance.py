#!/usr/bin/env python3
"""Is the VIO's own covariance honest? Score it against ground truth.

    python scripts/evaluate_vio_covariance.py EUROC_DIR COVARIANCE.csv [--from S --to S]

COVARIANCE.csv is `basalt_euroc_vio_demo --covariance`. Each row holds the
newest frame's position in the axes of the window's oldest frame, and the
covariance the estimator gives it. The same motion is read from the ground
truth (EuRoC layout, mocap0 or state_groundtruth_estimate0), so nothing is
aligned. For error e and covariance P it reports the NEES, eᵀP⁻¹e: 3 on
average for an honest covariance, and `sigma_scale`, the factor that would
make the median NEES the chi-square's 2.366. Neighbouring frames share most
of their window, so the rows are far from independent.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

MEDIAN_CHI2_3 = 2.365974
MAX_GT_GAP_NS = 300_000_000


def read_ground_truth(euroc_dir):
    for name in ("mocap0", "state_groundtruth_estimate0"):
        path = Path(euroc_dir) / "mav0" / name / "data.csv"
        if path.exists():
            data = np.loadtxt(path, delimiter=",", comments="#")
            stamps = np.loadtxt(path, delimiter=",", comments="#", usecols=0, dtype=np.int64)
            quaternion = data[:, 4:8] / np.linalg.norm(data[:, 4:8], axis=1, keepdims=True)
            return stamps, data[:, 1:4], quaternion
    raise FileNotFoundError(f"no ground truth under {euroc_dir}/mav0")


def rotation_matrices(q):
    w, x, y, z = q.T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def interpolate(ground_truth, stamps):
    """Poses at `stamps`: (valid, positions, rotation matrices)."""
    times, positions, quaternions = ground_truth
    after = np.clip(np.searchsorted(times, stamps), 1, len(times) - 1)
    before = after - 1
    valid = (stamps >= times[0]) & (stamps <= times[-1])
    valid &= times[after] - times[before] <= MAX_GT_GAP_NS
    weight = ((stamps - times[before]) / (times[after] - times[before]))[:, None]
    a, b = quaternions[before], quaternions[after]
    b = np.where(np.sum(a * b, axis=1, keepdims=True) < 0, -b, b)
    q = a * (1 - weight) + b * weight
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return valid, positions[before] * (1 - weight) + positions[after] * weight, rotation_matrices(q)


def read_covariances(path):
    with open(path, newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["reference_timestamp_ns"]]
    stamps = np.array([int(r["timestamp_ns"]) for r in rows], dtype=np.int64)
    references = np.array([int(r["reference_timestamp_ns"]) for r in rows], dtype=np.int64)
    motion = np.array([[float(r[f"motion_{a}"]) for a in "xyz"] for r in rows]).reshape(-1, 3)
    index = [("xx", 0, 0), ("xy", 0, 1), ("xz", 0, 2), ("yy", 1, 1), ("yz", 1, 2), ("zz", 2, 2)]
    covariance = np.zeros((len(rows), 3, 3))
    for name, i, j in index:
        covariance[:, i, j] = covariance[:, j, i] = [float(r[f"motion_{name}"]) for r in rows]
    return stamps, references, motion, covariance


def score(ground_truth, covariances):
    """Per scored row: stamp, reference age (s), error (m), one-sigma (m), NEES."""
    stamps, references, motion, covariance = covariances
    ok_new, p_new, _ = interpolate(ground_truth, stamps)
    ok_ref, p_ref, r_ref = interpolate(ground_truth, references)
    ok = ok_new & ok_ref
    truth = np.einsum("nji,nj->ni", r_ref, p_new - p_ref)
    error = (motion - truth)[ok]
    covariance = covariance[ok]
    nees = np.einsum("ni,ni->n", error, np.linalg.solve(covariance, error[..., None])[..., 0])
    return {
        "stamps": stamps[ok],
        "age_s": (stamps - references)[ok] * 1e-9,
        "error_m": np.linalg.norm(error, axis=1),
        # The error's own expected size: the RMS of |e| under P.
        "sigma_m": np.sqrt(np.trace(covariance, axis1=1, axis2=2)),
        "nees": nees,
    }


def ranks(values):
    order = np.argsort(values, kind="stable")
    result = np.empty(len(values))
    result[order] = np.arange(len(values))
    return result


def summary(rows):
    if len(rows["nees"]) == 0:
        return {"frames": 0}
    ratio = rows["error_m"] / rows["sigma_m"]
    return {
        "frames": len(rows["nees"]),
        "median_age_s": float(np.median(rows["age_s"])),
        "median_error_m": float(np.median(rows["error_m"])),
        "median_sigma_m": float(np.median(rows["sigma_m"])),
        "max_sigma_m": float(np.max(rows["sigma_m"])),
        "median_nees": float(np.median(rows["nees"])),
        "sigma_scale": float(np.sqrt(np.median(rows["nees"]) / MEDIAN_CHI2_3)),
        "within_2_sigma": float(np.mean(ratio < 2.0)),
        "rank_correlation": float(np.corrcoef(ranks(rows["sigma_m"]), ranks(rows["error_m"]))[0, 1])
        if len(ratio) > 2 else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("euroc_dir")
    parser.add_argument("covariance")
    parser.add_argument("--from", dest="start", type=float, default=None, help="seconds since the first row")
    parser.add_argument("--to", dest="end", type=float, default=None)
    args = parser.parse_args()
    covariances = read_covariances(args.covariance)
    rows = score(read_ground_truth(args.euroc_dir), covariances)
    since = (rows["stamps"] - covariances[0][0]) * 1e-9
    keep = np.ones(len(since), dtype=bool)
    if args.start is not None:
        keep &= since >= args.start
    if args.end is not None:
        keep &= since < args.end
    print(json.dumps(summary({k: v[keep] for k, v in rows.items()}), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
