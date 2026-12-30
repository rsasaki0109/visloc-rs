import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate_vio_covariance as evaluate  # noqa: E402

SIGMAS = np.array([0.01, 0.02, 0.05])


def write_case(root, believed_scale=1.0, count=4000):
    """A yawing walk whose motion errors have the one-sigmas SIGMAS."""
    rng = np.random.default_rng(3)
    stamps = np.arange(count + 20, dtype=np.int64) * 50_000_000 + 1_500_000_000_000_000_000
    t = (stamps - stamps[0]) * 1e-9
    positions = np.stack([np.cos(0.3 * t), 0.5 * t, 0.1 * np.sin(t)], axis=1)
    yaw = 0.4 * t
    quaternions = np.stack([np.cos(yaw / 2), 0 * t, 0 * t, np.sin(yaw / 2)], axis=1)
    mocap = Path(root) / "mav0" / "mocap0"
    mocap.mkdir(parents=True)
    with open(mocap / "data.csv", "w") as stream:
        stream.write("#timestamp,px,py,pz,qw,qx,qy,qz\n")
        for s, p, q in zip(stamps, positions, quaternions):
            stream.write(",".join([str(s)] + [repr(float(v)) for v in (*p, *q)]) + "\n")
    rotations = evaluate.rotation_matrices(quaternions)
    path = Path(root) / "covariance.csv"
    names = ["timestamp_ns", "reference_timestamp_ns", "motion_x", "motion_y", "motion_z",
             "motion_xx", "motion_xy", "motion_xz", "motion_yy", "motion_yz", "motion_zz"]
    with open(path, "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(names)
        writer.writerow([stamps[0]] + [""] * 10)
        for i in range(count):
            truth = rotations[i].T @ (positions[i + 20] - positions[i])
            motion = truth + rng.normal(size=3) * SIGMAS
            v = (SIGMAS * believed_scale) ** 2
            writer.writerow([stamps[i + 20], stamps[i], *motion, v[0], 0, 0, v[1], 0, v[2]])
    return path


class EvaluateVioCovarianceTest(unittest.TestCase):
    def run_case(self, scale):
        with tempfile.TemporaryDirectory() as root:
            path = write_case(root, scale)
            return evaluate.summary(evaluate.score(
                evaluate.read_ground_truth(root), evaluate.read_covariances(path)))

    def test_an_honest_covariance_scores_one(self):
        result = self.run_case(1.0)
        self.assertEqual(result["frames"], 4000)
        self.assertAlmostEqual(result["median_age_s"], 1.0)
        self.assertAlmostEqual(result["sigma_scale"], 1.0, delta=0.04)

    def test_an_overconfident_covariance_is_measured(self):
        self.assertAlmostEqual(self.run_case(0.25)["sigma_scale"], 4.0, delta=0.16)


if __name__ == "__main__":
    unittest.main()
