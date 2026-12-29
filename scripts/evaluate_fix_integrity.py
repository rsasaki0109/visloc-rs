#!/usr/bin/env python3
"""Score localization integrity (`map_fix_integrity_eval`) against ground truth.

Each row of the integrity CSV is one accepted localization: its IMU position
in the map frame, the position covariance, residual statistic and horizontal
protection level from `visloc_localization::pose_integrity` at
`pixel_sigma = 1`. Ground truth is brought into the map frame through the
map->GT transform fitted once on the SLAM run that built the map
(`--align-estimate`, as `evaluate_map_localization.py --mode fixed`), so
nothing is fitted to the scored poses.

For each keypoint sigma in `--sigmas` it reports:

- `variance_factor_median`: median of `chi2 / dof` (1 when sigma matches the
  residuals); `sigma_from_residuals` is the sigma that makes it 1.
- `residual_test_pass`: share of fixes passing the chi-square test at P_fa.
- `nees_*`: the 3-D normalized estimation error squared of each fix against
  ground truth, and the share inside the chi2(3) 68% / 95% / 99% quantiles
  (a calibrated covariance covers 68 / 95 / 99%). Ground truth here carries
  the map's own error (its SLAM ATE), which the fix covariance does not
  model; `--map-sigma-m` adds that as isotropic variance.
- `pl_exceeded`: share of fixes whose horizontal error exceeds the
  protection level (should be ~P_md or less).
- for `--bad-m`: how a position-stddev gate separates fixes more than that
  far off from the rest (`gate_*`).

    python3 scripts/evaluate_fix_integrity.py --integrity integrity.csv \\
      --ground-truth MH_02/mav0/state_groundtruth_estimate0/data.csv \\
      --align-estimate runs/mh01_map/trajectory_full.tum \\
      --align-ground-truth MH_01/mav0/state_groundtruth_estimate0/data.csv
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_map_localization import (  # noqa: E402
    associate,
    fit_to_ground_truth,
    load_euroc_ground_truth,
    load_tum_seconds,
)

# chi2 quantiles: 3 dof at 0.68 / 0.95 / 0.99.
CHI2_3 = {0.68: 3.5059, 0.95: 7.8147, 0.99: 11.3449}


def chi2_quantile(p, dof):
    """Wilson-Hilferty; dof here is large (2n - 6, n >= 30)."""
    from statistics import NormalDist

    z = NormalDist().inv_cdf(p)
    h = 2.0 / (9.0 * dof)
    return dof * (1.0 - h + z * np.sqrt(h)) ** 3


def load_integrity(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"{path}: no rows")
    out = {}
    for row in rows:
        c = [float(row[k]) for k in ("cxx", "cxy", "cxz", "cyy", "cyz", "czz")]
        out[int(row["timestamp_ns"])] = {
            "dof": int(row["dof"]),
            "inliers": int(row["inliers"]),
            "p": np.array([float(row[k]) for k in ("x", "y", "z")]),
            "cov": np.array([[c[0], c[1], c[2]], [c[1], c[3], c[4]], [c[2], c[4], c[5]]]),
            "chi2": float(row["residual_chi2"]),
            "pl_h": float(row["pl_h"]),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--integrity", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--align-estimate", type=Path, required=True)
    parser.add_argument("--align-ground-truth", type=Path, required=True)
    parser.add_argument("--sigmas", default="0.5,0.75,1,1.5,2,3")
    parser.add_argument("--false-alarm", type=float, default=1e-3)
    parser.add_argument("--map-sigma-m", type=float, default=0.0)
    parser.add_argument("--bad-m", type=float, default=0.05)
    parser.add_argument("--max-diff-ns", type=int, default=10_000_000)
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args()

    fixes = load_integrity(args.integrity)
    rotation, translation = fit_to_ground_truth(
        load_tum_seconds(args.align_estimate),
        load_euroc_ground_truth(args.align_ground_truth),
        args.max_diff_ns,
    )
    ground_truth = load_euroc_ground_truth(args.ground_truth)
    pairs = associate(fixes, ground_truth, args.max_diff_ns)
    errors, rows = [], []
    for a, b in pairs:
        # Ground truth in the map frame.
        truth = rotation.T @ (ground_truth[b][0] - translation)
        errors.append(fixes[a]["p"] - truth)
        rows.append(fixes[a])
    errors = np.asarray(errors)
    norm = np.linalg.norm(errors, axis=1)
    horizontal = np.linalg.norm(errors[:, :2], axis=1)
    report = {
        "fixes": len(fixes),
        "scored": len(rows),
        "error_m": {
            "rmse": float(np.sqrt(np.mean(norm**2))),
            "median": float(np.median(norm)),
            "p95": float(np.percentile(norm, 95)),
            "max": float(norm.max()),
        },
        "sigma_from_residuals": float(np.sqrt(np.median([r["chi2"] / r["dof"] for r in rows]))),
        "per_sigma": {},
    }
    map_var = args.map_sigma_m**2 * np.eye(3)
    for sigma in (float(s) for s in args.sigmas.split(",")):
        nees, passed, pl_exceeded, stddev = [], 0, 0, []
        for error, h_error, row in zip(errors, horizontal, rows):
            cov = row["cov"] * sigma**2 + map_var
            nees.append(float(error @ np.linalg.solve(cov, error)))
            if row["chi2"] / sigma**2 <= chi2_quantile(1.0 - args.false_alarm, row["dof"]):
                passed += 1
            if h_error > row["pl_h"] * sigma:
                pl_exceeded += 1
            stddev.append(float(np.sqrt(np.linalg.eigvalsh(row["cov"]).max()) * sigma))
        nees = np.asarray(nees)
        report["per_sigma"][str(sigma)] = {
            "variance_factor_median": float(np.median([r["chi2"] / r["dof"] for r in rows]) / sigma**2),
            "residual_test_pass": passed / len(rows),
            "nees_mean": float(nees.mean()),
            "nees_within": {str(p): float(np.mean(nees <= q)) for p, q in CHI2_3.items()},
            "pl_exceeded": pl_exceeded / len(rows),
            "stddev_median_m": float(np.median(stddev)),
        }
    # Does the predicted stddev rank the bad fixes? (sigma-free: a ranking.)
    stddev = np.array([np.sqrt(np.linalg.eigvalsh(r["cov"]).max()) for r in rows])
    inliers = np.array([r["inliers"] for r in rows])
    bad = norm > args.bad_m
    order = np.argsort(stddev)
    gate = []
    for keep in (1.0, 0.95, 0.9, 0.8):
        kept = order[: int(round(keep * len(rows)))]
        mask = np.zeros(len(rows), bool)
        mask[kept] = True
        gate.append(
            {
                "kept_share": keep,
                "bad_kept": int(np.sum(bad & mask)),
                "bad_total": int(bad.sum()),
                "rmse_kept_m": float(np.sqrt(np.mean(norm[mask] ** 2))),
            }
        )
    # The same by inlier count, the existing quality signal.
    order_inliers = np.argsort(-inliers)
    gate_inliers = []
    for keep in (1.0, 0.95, 0.9, 0.8):
        kept = order_inliers[: int(round(keep * len(rows)))]
        mask = np.zeros(len(rows), bool)
        mask[kept] = True
        gate_inliers.append(
            {
                "kept_share": keep,
                "bad_kept": int(np.sum(bad & mask)),
                "rmse_kept_m": float(np.sqrt(np.mean(norm[mask] ** 2))),
            }
        )
    from statistics import correlation

    def ranks(values):
        return np.argsort(np.argsort(values)).astype(float)

    report["stddev_vs_error_spearman"] = float(correlation(list(ranks(stddev)), list(ranks(norm))))
    report["inliers_vs_error_spearman"] = float(
        correlation(list(ranks(-inliers)), list(ranks(norm)))
    )
    report["gate_by_stddev"] = gate
    report["gate_by_inliers"] = gate_inliers
    text = json.dumps(report, indent=2)
    print(text)
    if args.out_json:
        args.out_json.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
