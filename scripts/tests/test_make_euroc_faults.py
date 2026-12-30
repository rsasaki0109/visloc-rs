import io
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from make_euroc_faults import drop_imu, quaternion_multiply, rotate_extrinsic, shift_imu


def rotate(q, v):
    inverse = [-q[0], -q[1], -q[2], q[3]]
    return quaternion_multiply(quaternion_multiply(q, [*v, 0.0]), inverse)[:3]


def relative_pose(a, b):
    """cam_a <- cam_b: rotation (quaternion) and translation."""
    qa = [a["qx"], a["qy"], a["qz"], a["qw"]]
    qb = [b["qx"], b["qy"], b["qz"], b["qw"]]
    inverse_a = [-qa[0], -qa[1], -qa[2], qa[3]]
    d = [b[k] - a[k] for k in ("px", "py", "pz")]
    return quaternion_multiply(inverse_a, qb), rotate(inverse_a, d)


class MakeEurocFaultsTest(unittest.TestCase):
    def test_imu_shift_moves_only_the_samples_after_the_onset(self):
        with tempfile.TemporaryDirectory() as tmp:
            sequence = Path(tmp) / "seq" / "mav0"
            (sequence / "imu0").mkdir(parents=True)
            (sequence / "cam0").mkdir()
            (sequence / "imu0" / "data.csv").write_text(
                "#timestamp [ns],w\n" + "".join(f"{t},0.{t}\n" for t in range(0, 1000, 100)),
                encoding="utf-8",
            )
            out = Path(tmp) / "out"
            printed = io.StringIO()
            with redirect_stdout(printed):
                shift_imu(Path(tmp) / "seq", out, shift_ms=0.00005, from_fraction=0.5)
            self.assertEqual(printed.getvalue().strip(), "onset_ns 450")
            lines = (out / "mav0" / "imu0" / "data.csv").read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines[0], "#timestamp [ns],w")
            stamps = [int(line.split(",")[0]) for line in lines[1:]]
            self.assertEqual(stamps, [0, 100, 200, 300, 400, 550, 650, 750, 850, 950])
            self.assertEqual(lines[6], "550,0.500")
            self.assertTrue((out / "mav0" / "cam0").is_symlink())

    def test_imu_drop_removes_the_spans(self):
        with tempfile.TemporaryDirectory() as tmp:
            sequence = Path(tmp) / "seq" / "mav0"
            (sequence / "imu0").mkdir(parents=True)
            (sequence / "cam0").mkdir()
            (sequence / "imu0" / "data.csv").write_text(
                "#timestamp [ns],w\n"
                + "".join(f"{1000 + t * 100_000_000},{t}\n" for t in range(20)),
                encoding="utf-8",
            )
            out = Path(tmp) / "out"
            printed = io.StringIO()
            with redirect_stdout(printed):
                drop_imu(Path(tmp) / "seq", out, [0.3, 1.2], 0.25)
            lines = (out / "mav0" / "imu0" / "data.csv").read_text(encoding="utf-8").splitlines()
            kept = [int(line.split(",")[1]) for line in lines[1:]]
            self.assertEqual(kept, [0, 1, 2, 6, 7, 8, 9, 10, 11, 15, 16, 17, 18, 19])
            self.assertIn("gap_ns 300001000 550001000", printed.getvalue())
            self.assertIn("dropped 6", printed.getvalue())
            self.assertTrue((out / "mav0" / "cam0").is_symlink())

    def test_imu_drop_with_cameras_drops_their_frames_too(self):
        with tempfile.TemporaryDirectory() as tmp:
            sequence = Path(tmp) / "seq" / "mav0"
            (sequence / "imu0").mkdir(parents=True)
            (sequence / "cam0" / "data").mkdir(parents=True)
            stamps = [1000 + t * 100_000_000 for t in range(20)]
            (sequence / "imu0" / "data.csv").write_text(
                "#timestamp [ns],w\n" + "".join(f"{t},0\n" for t in stamps), encoding="utf-8"
            )
            (sequence / "cam0" / "data.csv").write_text(
                "#timestamp [ns],filename\n" + "".join(f"{t},{t}.png\n" for t in stamps[::2]),
                encoding="utf-8",
            )
            out = Path(tmp) / "out"
            with redirect_stdout(io.StringIO()):
                drop_imu(Path(tmp) / "seq", out, [0.3], 0.25, with_cameras=True)
            lines = (out / "mav0" / "cam0" / "data.csv").read_text(encoding="utf-8").splitlines()
            frames = [int(line.split(",")[0]) for line in lines[1:]]
            # Frames at 0.0, 0.2, 0.4, ...: the one at 0.4 s falls in [0.3, 0.55).
            self.assertNotIn(stamps[4], frames)
            self.assertEqual(len(frames), 9)
            self.assertTrue((out / "mav0" / "cam0" / "data").is_symlink())

    def test_extrinsic_rotates_the_rig_and_keeps_the_stereo_pair(self):
        calibration = Path(__file__).resolve().parents[2] / (
            "configs/basalt/variants/official_euroc_ds/euroc_ds_calib.json"
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "rotated.json"
            rotate_extrinsic(calibration, out, 3.0)
            before = json.loads(calibration.read_text(encoding="utf-8"))["value0"]["T_imu_cam"]
            after = json.loads(out.read_text(encoding="utf-8"))["value0"]["T_imu_cam"]
        # The stereo pair's relative pose is unchanged.
        (q0, t0), (q1, t1) = relative_pose(*before), relative_pose(*after)
        dot = abs(sum(a * b for a, b in zip(q0, q1)))
        self.assertAlmostEqual(dot, 1.0, places=12)
        for a, b in zip(t0, t1):
            self.assertAlmostEqual(a, b, places=12)
        # Each camera is rotated by 3 degrees.
        for a, b in zip(before, after):
            qa = [a["qx"], a["qy"], a["qz"], a["qw"]]
            qb = [b["qx"], b["qy"], b["qz"], b["qw"]]
            angle = 2 * math.acos(min(1.0, abs(sum(x * y for x, y in zip(qa, qb)))))
            self.assertAlmostEqual(math.degrees(angle), 3.0, places=6)


if __name__ == "__main__":
    unittest.main()
