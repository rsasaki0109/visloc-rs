import io
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import newer_college_to_euroc as nc
import rosbag_stream
from test_tumvi_imu_temperature import chunk, connection, record


def header(stamp_ns, frame=b"f"):
    sec, nsec = divmod(stamp_ns, 1_000_000_000)
    return struct.pack("<IIII", 0, sec, nsec, len(frame)) + frame


def msg(conn, body):
    return record({b"op": b"\x02", b"conn": struct.pack("<I", conn)}, body)


def imu_body(stamp_ns, gyro, accel):
    return header(stamp_ns) + struct.pack("<4d9d", *([0.0] * 13)) + struct.pack("<3d9d", *gyro, *([0.0] * 9)) + struct.pack(
        "<3d9d", *accel, *([0.0] * 9)
    )


def image_body(stamp_ns, value):
    from PIL import Image

    buf = io.BytesIO()
    Image.new("L", (8, 6), value).save(buf, format="JPEG")
    data = buf.getvalue()
    return header(stamp_ns) + struct.pack("<I", 4) + b"jpeg" + struct.pack("<I", len(data)) + data


def make_bag():
    inner = connection(0, nc.CAM_TOPICS[0].encode()) + connection(1, nc.CAM_TOPICS[1].encode())
    inner += connection(2, nc.IMU_TOPIC.encode()) + connection(3, b"/os_node/lidar_packets")
    inner += msg(2, imu_body(1_000_000_000, (0.1, 0.2, 0.3), (0.0, 0.0, 9.8)))
    inner += msg(3, b"\0" * 1000)
    inner += msg(0, image_body(1_010_000_000, 100)) + msg(1, image_body(1_010_000_000, 120))
    inner += msg(0, image_body(1_043_000_000, 100))  # no cam1 partner
    inner += msg(2, imu_body(1_005_000_000, (0.1, 0.2, 0.3), (0.0, 0.0, 9.8)))
    return rosbag_stream.MAGIC + record({b"op": b"\x03"}, b" " * 16) + chunk(inner, b"bz2")


class NewerCollegeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "a.bag").write_bytes(make_bag())

    def tearDown(self):
        self.tmp.cleanup()

    def test_converts_the_stereo_pairs_imu_and_ground_truth(self):
        gt = [(1, 0, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0)]
        out = self.root / "seq"
        pairs, imu = nc.convert_bags([str(self.root / "a.bag")], out, gt, 2_000, log=lambda m: None)
        self.assertEqual((pairs, imu), (1, 2))
        mav0 = out / "mav0"
        self.assertEqual(sorted(p.name for p in (mav0 / "cam0" / "data").iterdir()), ["1010002000.png"])
        self.assertEqual((mav0 / "cam1" / "data.csv").read_text().splitlines()[1], "1010002000,1010002000.png")
        imu_rows = (mav0 / "imu0" / "data.csv").read_text().splitlines()
        self.assertTrue(imu_rows[1].startswith("1000000000,0.1000000000,0.2000000000,0.3000000000,0.0"))
        gt_row = [float(v) for v in (mav0 / "mocap0" / "data.csv").read_text().splitlines()[1].split(",")]
        # identity base orientation: the IMU sits at base + BASE_T_IMU, rolled by pi
        np.testing.assert_allclose(gt_row[1:4], np.array([1.0, 2.0, 3.0]) + nc.BASE_T_IMU, atol=1e-9)
        np.testing.assert_allclose(np.abs(gt_row[4:]), [0, 1, 0, 0], atol=1e-9)

    def test_quaternion_round_trip(self):
        q = np.array([0.7, 0.1, -0.5, 0.3])
        q /= np.linalg.norm(q)
        np.testing.assert_allclose(nc.matrix_to_quat_wxyz(nc.quat_wxyz_to_matrix(*q)), q, atol=1e-12)

    def test_double_sphere_fit_reproduces_a_fisheye(self):
        ds, rms = nc.fit_double_sphere([352.8, 354.6, 359.0, 260.5], [-0.042, -0.004, 0.0018, -0.0006], [720, 540], step=40)
        self.assertLess(rms, 0.1)
        self.assertAlmostEqual(ds["cx"], 359.0, delta=1.0)

    def test_calibration_inverts_the_kalibr_extrinsics(self):
        t_cam_imu = np.eye(4)
        t_cam_imu[:3, :3] = nc.quat_wxyz_to_matrix(*(np.array([1.0, 1.0, 0.0, 0.0]) / np.sqrt(2)))
        t_cam_imu[:3, 3] = [0.1, 0.0, 0.0]
        cam = {
            "camera_model": "pinhole",
            "distortion_model": "equidistant",
            "T_cam_imu": t_cam_imu.tolist(),
            "intrinsics": [350.0, 350.0, 360.0, 270.0],
            "distortion_coeffs": [0.0, 0.0, 0.0, 0.0],
            "resolution": [720, 540],
        }
        calib, _ = nc.basalt_calibration({"cam0": cam, "cam1": cam})
        t = calib["value0"]["T_imu_cam"][0]
        inv = np.linalg.inv(t_cam_imu)
        np.testing.assert_allclose([t["px"], t["py"], t["pz"]], inv[:3, 3], atol=1e-12)
        self.assertEqual(calib["value0"]["intrinsics"][0]["camera_type"], "ds")


if __name__ == "__main__":
    unittest.main()
