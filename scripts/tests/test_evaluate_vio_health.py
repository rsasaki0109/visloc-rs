import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate_vio_health import rolling_median, score, thresholds

HEADER = (
    "timestamp_ns,connected,unconnected,landmarks,keyframe,correction_m,"
    "correction_deg,correction_m_s,gyro_bias_rad_s,accel_bias_m_s2\n"
)


def write_log(path, rotation, bias):
    # 20 Hz.
    rows = (
        f"{index * 50_000_000},100,50,150,0,0.001,{r},0.005,0.001,{b}\n"
        for index, (r, b) in enumerate(zip(rotation, bias))
    )
    Path(path).write_text(HEADER + "".join(rows), encoding="utf-8")


class EvaluateVioHealthTest(unittest.TestCase):
    def test_rolling_median_waits_for_a_full_window(self):
        out = rolling_median(np.array([1.0, 5.0, 2.0, 8.0]), 3)
        self.assertTrue(np.isnan(out[:2]).all())
        self.assertEqual(list(out[2:]), [2.0, 5.0])

    def test_flags_a_fault_after_its_onset_and_not_on_healthy_logs(self):
        rng = np.random.default_rng(0)
        frames = 2000  # 100 s
        with tempfile.TemporaryDirectory() as tmp:
            healthy = Path(tmp) / "healthy.csv"
            other = Path(tmp) / "other_healthy.csv"
            faulty = Path(tmp) / "faulty.csv"
            write_log(healthy, rng.gamma(2.0, 0.005, frames), np.full(frames, 0.03))
            write_log(other, rng.gamma(2.0, 0.005, frames), np.full(frames, 0.03))
            rotation = rng.gamma(2.0, 0.005, frames)
            rotation[1000:] *= 5  # a clock fault from 50 s on
            write_log(faulty, rotation, np.full(frames, 0.03))
            limits = thresholds([healthy], 5.0, 10.0, 2.0)
            self.assertGreater(limits["clock"], 0.0)
            clean = score(other, limits, 5.0, 10.0)
            self.assertEqual(clean["clock"]["flagged_share"], 0.0)
            self.assertIsNone(clean["clock"]["first_flag_s"])
            report = score(faulty, limits, 5.0, 10.0, onset_ns=1000 * 50_000_000)
        self.assertEqual(report["clock"]["flagged_before_onset"], 0)
        # The 5 s median crosses once half its window is faulty.
        self.assertLess(report["clock"]["delay_after_onset_s"], 5.0)
        self.assertEqual(report["bias"]["flagged_share"], 0.0)

    def test_fixed_limits_from_the_command_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "log.csv"
            write_log(log, np.full(400, 0.01), np.full(400, 0.05))
            script = Path(__file__).resolve().parents[1] / "evaluate_vio_health.py"
            out = subprocess.run(
                [sys.executable, str(script), "--limits", "0.02,0.04", "--test", str(log),
                 "--window-s", "5", "--warmup-s", "0"],
                check=True, capture_output=True, text=True,
            ).stdout
        result = json.loads(out)
        self.assertEqual(result["thresholds"], {"clock": 0.02, "bias": 0.04})
        self.assertEqual(result["tests"][0]["clock"]["flagged_share"], 0.0)
        # Flagged from the first full 5 s window (100 of 400 frames) on.
        self.assertAlmostEqual(result["tests"][0]["bias"]["flagged_share"], 301 / 400)


if __name__ == "__main__":
    unittest.main()
