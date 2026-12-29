"""Writes the small bags that tests/bags.rs reads.

pip install rosbags==0.11.11 mcap==1.7.0 numpy pillow
python make_bags.py

The same messages in each: 8 images of 64x48 per camera, 60 gyroscope and 60
accelerometer samples on topics of their own, and other topics around them.
"""

import io
import shutil
from pathlib import Path

import mcap.writer
import numpy as np
from PIL import Image
from rosbags.rosbag2 import StoragePlugin, Writer
from rosbags.typesys import Stores, get_typestore

HERE = Path(__file__).parent
STORE = get_typestore(Stores.ROS2_HUMBLE)
T = STORE.types
START = 1_700_000_000_000_000_000
ZEROS = np.zeros(9)


def header(time, frame):
    stamp = T["builtin_interfaces/msg/Time"](sec=time // 10**9, nanosec=time % 10**9)
    return T["std_msgs/msg/Header"](stamp=stamp, frame_id=frame)


def imu(time, gyro, accel):
    vector = T["geometry_msgs/msg/Vector3"]
    return T["sensor_msgs/msg/Imu"](
        header=header(time, "imu"),
        orientation=T["geometry_msgs/msg/Quaternion"](0.0, 0.0, 0.0, 1.0),
        orientation_covariance=ZEROS,
        angular_velocity=vector(*gyro),
        angular_velocity_covariance=ZEROS,
        linear_acceleration=vector(*accel),
        linear_acceleration_covariance=ZEROS,
    )


def messages():
    rows = []

    def add(time, topic, kind, message):
        rows.append((time, topic, kind, bytes(STORE.serialize_cdr(message, kind))))

    for i in range(60):
        time = START + i * 5_000_000
        add(time, "/imu/gyro/sample", "sensor_msgs/msg/Imu", imu(time, (0.01 * i, -1.0, 2.0), (0.0, 0.0, 0.0)))
        time += 2_500_000
        add(time, "/imu/accel/sample", "sensor_msgs/msg/Imu", imu(time, (0.0, 0.0, 0.0), (0.1 * i, 0.0, 9.81)))
        add(time, "/note", "std_msgs/msg/String", T["std_msgs/msg/String"](data=f"note {i}"))
    for i in range(8):
        time = START + 20_000_000 + i * 33_000_000
        y, x = np.mgrid[0:48, 0:64]
        gray = (x + 2 * y + i).astype(np.uint8)
        # Rows padded to 72 bytes.
        padded = np.full((48, 72), 255, np.uint8)
        padded[:, :64] = gray
        add(
            time,
            "/left/image_raw",
            "sensor_msgs/msg/Image",
            T["sensor_msgs/msg/Image"](
                header=header(time, "left"), height=48, width=64, encoding="mono8",
                is_bigendian=0, step=72, data=padded.reshape(-1),
            ),
        )
        png = io.BytesIO()
        Image.fromarray(gray).save(png, "png")
        add(
            time,
            "/right/image_raw/compressed",
            "sensor_msgs/msg/CompressedImage",
            T["sensor_msgs/msg/CompressedImage"](
                header=header(time, "right"), format="mono8; png compressed",
                data=np.frombuffer(png.getvalue(), np.uint8),
            ),
        )
        for side in ("left", "right"):
            k = np.array([50.0, 0, 32, 0, 51, 24, 0, 0, 1])
            add(
                time,
                f"/{side}/camera_info",
                "sensor_msgs/msg/CameraInfo",
                T["sensor_msgs/msg/CameraInfo"](
                    header=header(time, side), height=48, width=64, distortion_model="plumb_bob",
                    d=np.array([0.1, 0.01, 0.001, 0.002, 0.0]), k=k, r=np.eye(3).reshape(-1),
                    p=np.zeros(12), binning_x=0, binning_y=0,
                    roi=T["sensor_msgs/msg/RegionOfInterest"](0, 0, 0, 0, False),
                ),
            )
    return sorted(rows, key=lambda row: row[0])


def main():
    rows = messages()
    directory = HERE / "tmp"
    with Writer(directory, version=9, storage_plugin=StoragePlugin.SQLITE3) as bag:
        connections = {}
        for time, topic, kind, data in rows:
            if topic not in connections:
                connections[topic] = bag.add_connection(topic, kind, typestore=STORE)
            bag.write(connections[topic], time, data)
    shutil.move(next(directory.glob("*.db3")), HERE / "small.db3")
    shutil.rmtree(directory)
    for compression in mcap.writer.CompressionType:
        name = f"small_{compression.name.lower()}.mcap"
        with open(HERE / name, "wb") as file:
            writer = mcap.writer.Writer(file, compression=compression, chunk_size=20_000)
            writer.start("ros2", "make_bags.py")
            channels = {}
            for time, topic, kind, data in rows:
                if topic not in channels:
                    schema = writer.register_schema(kind, "ros2msg", b"")
                    channels[topic] = writer.register_channel(topic, "cdr", schema)
                writer.add_message(channels[topic], time, data, time)
            writer.finish()


if __name__ == "__main__":
    main()
