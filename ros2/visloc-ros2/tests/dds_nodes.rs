//! Over-the-wire tests: the real node binaries talking RTPS/DDS to a
//! `ros2-client` test node on a private ROS domain id.
//!
//! These need working UDP multicast (SPDP discovery) on loopback. They do
//! not need a ROS 2 installation: both sides are RustDDS.

mod common;

use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use common::*;
use visloc_ros2::dds::{output_qos, publish_logged, sensor_qos, spawn_receiver, RosNode};
use visloc_ros2::image::mono8_image;
use visloc_ros2::msgs::{
    DiagnosticArray, DiagnosticStatus, Header, Image, Imu, Int32, Odometry, PointCloud2,
    PoseStamped, PoseWithCovariance, PoseWithCovarianceStamped, TfMessage, Time, Twist,
};

/// A per-process, per-test domain id in RustDDS's usable range.
fn domain_id(offset: u16) -> u16 {
    100 + (std::process::id() % 40) as u16 * 3 + offset
}

/// Kills the node process when the test ends (pass or panic).
struct NodeProcess(Child);

impl Drop for NodeProcess {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

impl NodeProcess {
    fn assert_running(&mut self) {
        if let Ok(Some(status)) = self.0.try_wait() {
            panic!("node exited early with {status}");
        }
    }
}

fn spawn_node(binary: &str, args: &[String]) -> NodeProcess {
    let child = Command::new(binary)
        .args(args)
        .env_remove("ROS_DOMAIN_ID")
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("spawn node binary");
    NodeProcess(child)
}

#[test]
fn dds_loopback_pub_sub_between_two_participants() {
    let domain = domain_id(0);
    let mut publisher_node = RosNode::new(domain, "/", "loopback_pub").unwrap();
    let mut subscriber_node = RosNode::new(domain, "/", "loopback_sub").unwrap();
    let publisher = publisher_node
        .publisher::<Int32>("loopback", output_qos(10))
        .unwrap();
    let subscription = subscriber_node
        .subscription::<Int32>("loopback", sensor_qos(10))
        .unwrap();
    let (tx, rx) = mpsc::channel();
    spawn_receiver("loopback-rx", subscription, move |msg: Int32| {
        let _ = tx.send(msg.data);
    })
    .unwrap();
    let deadline = Instant::now() + Duration::from_secs(20);
    let mut value = 0;
    while Instant::now() < deadline {
        value += 1;
        publish_logged(&publisher, Int32 { data: value }, "loopback");
        if let Ok(received) = rx.recv_timeout(Duration::from_millis(200)) {
            assert!(received >= 1 && received <= value);
            return;
        }
    }
    panic!("no DDS sample received over loopback within 20 s (multicast discovery blocked?)");
}

#[test]
fn vio_node_publishes_odometry_for_synthetic_stereo_imu() {
    let domain = domain_id(1);
    let mut node = spawn_node(
        env!("CARGO_BIN_EXE_visloc_vio_node"),
        &[
            "--calibration".into(),
            euroc_calibration_path().display().to_string(),
            "--config".into(),
            euroc_config_path().display().to_string(),
            "--domain-id".into(),
            domain.to_string(),
            // Exercise remapping on one input.
            "--remap".into(),
            "imu=/imu0".into(),
        ],
    );

    let mut test_node = RosNode::new(domain, "/", "vio_test_driver").unwrap();
    let left_pub = test_node
        .publisher::<Image>("left/image_raw", output_qos(5))
        .unwrap();
    let right_pub = test_node
        .publisher::<Image>("right/image_raw", output_qos(5))
        .unwrap();
    let imu_pub = test_node.publisher::<Imu>("/imu0", output_qos(50)).unwrap();
    let odom_sub = test_node
        .subscription::<Odometry>("odom", sensor_qos(50))
        .unwrap();
    let pose_sub = test_node
        .subscription::<PoseStamped>("pose", sensor_qos(50))
        .unwrap();
    let (odom_tx, odom_rx) = mpsc::channel();
    spawn_receiver("odom-rx", odom_sub, move |msg: Odometry| {
        let _ = odom_tx.send(msg);
    })
    .unwrap();
    let (pose_tx, pose_rx) = mpsc::channel();
    spawn_receiver("pose-rx", pose_sub, move |msg: PoseStamped| {
        let _ = pose_tx.send(msg);
    })
    .unwrap();

    let stereo = SyntheticStereo::euroc_sized();
    let mut odometry = Vec::new();
    let mut poses = Vec::new();
    let mut imu_ns = START_NS - 20 * IMU_PERIOD_NS;
    let started = Instant::now();
    let mut frame = 0i64;
    while started.elapsed() < Duration::from_secs(60) && (odometry.len() < 10 || poses.len() < 10) {
        node.assert_running();
        let stamp = START_NS + frame * CAMERA_PERIOD_NS;
        // IMU slightly ahead of the camera, as real drivers deliver it.
        while imu_ns <= stamp + 2 * IMU_PERIOD_NS {
            publish_logged(&imu_pub, stationary_imu_msg(imu_ns), "imu");
            imu_ns += IMU_PERIOD_NS;
        }
        publish_logged(&left_pub, stereo.image_msg(false, stamp), "left");
        publish_logged(&right_pub, stereo.image_msg(true, stamp), "right");
        frame += 1;
        std::thread::sleep(Duration::from_millis(50));
        odometry.extend(odom_rx.try_iter());
        poses.extend(pose_rx.try_iter());
    }
    assert!(
        odometry.len() >= 10 && poses.len() >= 10,
        "received {} odometry / {} pose messages after {frame} frames",
        odometry.len(),
        poses.len()
    );
    let mut last_stamp = Time::default();
    for msg in &odometry {
        assert_eq!(msg.header.frame_id, "odom");
        assert_eq!(msg.child_frame_id, "imu_link");
        assert!(msg.header.stamp > last_stamp, "stamps must increase");
        last_stamp = msg.header.stamp;
        // Output stamps are the input image stamps.
        let offset = msg.header.stamp.to_nanos() - START_NS;
        assert_eq!(offset % CAMERA_PERIOD_NS, 0);
        // The synthetic "right = shifted left" pair is not geometrically
        // consistent with the real EuRoC extrinsics, so only boundedness is
        // checked here; the tight static-drift bound lives in the
        // deterministic `core_pipeline` test, which processes a fixed,
        // drop-free frame sequence. This test is about the transport.
        let p = msg.pose.pose.position;
        let drift = (p.x * p.x + p.y * p.y + p.z * p.z).sqrt();
        assert!(
            drift.is_finite() && drift < 5.0,
            "static rig drifted {drift} m"
        );
    }
    // PoseStamped and Odometry carry the same estimate for the same stamp.
    let pose = poses.last().unwrap();
    assert_eq!(pose.header.frame_id, "odom");
    if let Some(odom) = odometry
        .iter()
        .find(|o| o.header.stamp == pose.header.stamp)
    {
        assert_eq!(odom.pose.pose.position, pose.pose.position);
        assert_eq!(odom.pose.pose.orientation, pose.pose.orientation);
    }
}

#[test]
fn localize_node_publishes_pose_for_rendered_query() {
    let domain = domain_id(2);
    let dir = std::env::temp_dir().join(format!("visloc_ros2_dds_map_{}", std::process::id()));
    let descriptors = write_synthetic_map(&dir);
    let mut node = spawn_node(
        env!("CARGO_BIN_EXE_visloc_localize_node"),
        &[
            "--ros-args".into(),
            "-p".into(),
            format!("map:={}", dir.display()),
            "-p".into(),
            format!("descriptors:={}", descriptors.display()),
            "-p".into(),
            format!("domain_id:={domain}"),
            "-r".into(),
            "image:=/camera/image_raw".into(),
        ],
    );

    let mut test_node = RosNode::new(domain, "/", "localize_test_driver").unwrap();
    let image_pub = test_node
        .publisher::<Image>("/camera/image_raw", output_qos(2))
        .unwrap();
    let pose_sub = test_node
        .subscription::<PoseWithCovarianceStamped>("pose", sensor_qos(10))
        .unwrap();
    let inlier_sub = test_node
        .subscription::<Int32>("inlier_count", sensor_qos(10))
        .unwrap();
    let diagnostics_sub = test_node
        .subscription::<DiagnosticArray>("/diagnostics", sensor_qos(10))
        .unwrap();
    let (pose_tx, pose_rx) = mpsc::channel();
    spawn_receiver(
        "pose-rx",
        pose_sub,
        move |msg: PoseWithCovarianceStamped| {
            let _ = pose_tx.send(msg);
        },
    )
    .unwrap();
    let (inlier_tx, inlier_rx) = mpsc::channel();
    spawn_receiver("inlier-rx", inlier_sub, move |msg: Int32| {
        let _ = inlier_tx.send(msg.data);
    })
    .unwrap();
    let (diag_tx, diag_rx) = mpsc::channel();
    spawn_receiver("diag-rx", diagnostics_sub, move |msg: DiagnosticArray| {
        let _ = diag_tx.send(msg);
    })
    .unwrap();

    let query = loc_query_image();
    let started = Instant::now();
    let mut pose = None;
    let mut inliers = Vec::new();
    let mut diagnostics = Vec::new();
    let mut sent = 0i64;
    while started.elapsed() < Duration::from_secs(60)
        && (pose.is_none() || inliers.is_empty() || diagnostics.is_empty())
    {
        node.assert_running();
        let stamp = START_NS + sent * CAMERA_PERIOD_NS;
        let msg = mono8_image(
            Header::new(Time::from_nanos(stamp), "camera"),
            LOC_WIDTH as u32,
            LOC_HEIGHT as u32,
            query.clone(),
        );
        publish_logged(&image_pub, msg, "image");
        sent += 1;
        std::thread::sleep(Duration::from_millis(250));
        if let Some(msg) = pose_rx.try_iter().last() {
            pose = Some(msg);
        }
        inliers.extend(inlier_rx.try_iter());
        diagnostics.extend(diag_rx.try_iter());
    }
    let _ = std::fs::remove_dir_all(&dir);
    let pose = pose.unwrap_or_else(|| panic!("no pose after sending {sent} images"));
    assert_eq!(pose.header.frame_id, "map");
    let p = pose.pose.pose.position;
    assert!(
        (p.x - expected_query_center_x()).abs() < 0.02 && p.y.abs() < 0.02 && p.z.abs() < 0.02,
        "pose {p:?}"
    );
    assert!(pose.pose.covariance.0[0] > 0.0);
    assert!(inliers.iter().any(|&n| n >= 30), "inliers {inliers:?}");
    let status = &diagnostics.last().unwrap().status[0];
    assert!(status.values.iter().any(|kv| kv.key == "inliers"));
}

#[test]
fn map_localize_node_publishes_map_to_odom_for_a_stationary_robot() {
    use nalgebra::{UnitQuaternion, Vector3};
    use visloc_core::geometry::SE3;

    let domain = domain_id(3);
    let dir =
        std::env::temp_dir().join(format!("visloc_ros2_dds_basalt_map_{}", std::process::id()));
    write_basalt_map(&dir);
    let mut node = spawn_node(
        env!("CARGO_BIN_EXE_visloc_map_localize_node"),
        &[
            "--map".into(),
            dir.display().to_string(),
            "--domain-id".into(),
            domain.to_string(),
            "--localize-every".into(),
            "1".into(),
            "--remap".into(),
            "image=/camera/image_raw".into(),
        ],
    );

    let mut test_node = RosNode::new(domain, "/", "map_localize_test_driver").unwrap();
    let image_pub = test_node
        .publisher::<Image>("/camera/image_raw", output_qos(2))
        .unwrap();
    let odom_pub = test_node
        .publisher::<Odometry>("odom", output_qos(10))
        .unwrap();
    let tf_sub = test_node
        .subscription::<TfMessage>("/tf", sensor_qos(10))
        .unwrap();
    let pose_sub = test_node
        .subscription::<PoseWithCovarianceStamped>("map_pose", sensor_qos(10))
        .unwrap();
    let (tf_tx, tf_rx) = mpsc::channel();
    spawn_receiver("tf-rx", tf_sub, move |msg: TfMessage| {
        let _ = tf_tx.send(msg);
    })
    .unwrap();
    // Subscribed after the node published its map cloud: transient-local
    // durability still delivers it.
    std::thread::sleep(Duration::from_secs(2));
    let cloud_sub = test_node
        .subscription::<PointCloud2>(
            "map_cloud",
            ros2_client::QosProfile::subscription_default()
                .reliability_reliable(ros2_client::qos::WhenFull::Wait(Duration::from_millis(20)))
                .durability(ros2_client::qos::Durability::TransientLocal)
                .history(ros2_client::qos::History::KeepLast { depth: 1 }),
        )
        .unwrap();
    let (cloud_tx, cloud_rx) = mpsc::channel();
    spawn_receiver("map-cloud-rx", cloud_sub, move |msg: PointCloud2| {
        let _ = cloud_tx.send(msg);
    })
    .unwrap();
    let (pose_tx, pose_rx) = mpsc::channel();
    spawn_receiver(
        "map-pose-rx",
        pose_sub,
        move |msg: PoseWithCovarianceStamped| {
            let _ = pose_tx.send(msg);
        },
    )
    .unwrap();

    // The robot stands still at this odometry pose while its camera sees the
    // map image, i.e. the body is at the map origin: map -> odom is the
    // inverse of the odometry pose.
    let odom_from_body = SE3::new(
        UnitQuaternion::from_euler_angles(0.0, 0.0, 0.3),
        Vector3::new(1.0, 2.0, 0.0),
    );
    let expected = odom_from_body.inverse();
    let image = basalt_map_image();
    let started = Instant::now();
    let (mut tf, mut pose) = (None, None);
    let mut sent = 0i64;
    while started.elapsed() < Duration::from_secs(60) && (tf.is_none() || pose.is_none()) {
        node.assert_running();
        let stamp = Time::from_nanos(START_NS + sent * CAMERA_PERIOD_NS);
        publish_logged(
            &odom_pub,
            Odometry {
                header: Header::new(stamp, "odom"),
                child_frame_id: "imu_link".into(),
                pose: PoseWithCovariance {
                    pose: visloc_ros2::vio::ros_pose(&odom_from_body),
                    ..PoseWithCovariance::default()
                },
                ..Odometry::default()
            },
            "odom",
        );
        publish_logged(
            &image_pub,
            mono8_image(
                Header::new(stamp, "camera"),
                BASALT_MAP_WIDTH as u32,
                BASALT_MAP_HEIGHT as u32,
                image.clone(),
            ),
            "image",
        );
        sent += 1;
        std::thread::sleep(Duration::from_millis(250));
        if let Some(msg) = tf_rx.try_iter().last() {
            tf = Some(msg);
        }
        if let Some(msg) = pose_rx.try_iter().last() {
            pose = Some(msg);
        }
    }
    let _ = std::fs::remove_dir_all(&dir);

    let cloud = cloud_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("map_cloud reaches a late transient-local subscriber");
    assert_eq!(cloud.header.frame_id, "map");
    assert!(cloud.width > 200, "{} points", cloud.width);
    assert_eq!(cloud.data.len(), 12 * cloud.width as usize);

    let tf = tf.unwrap_or_else(|| panic!("no /tf after sending {sent} frames"));
    let transform = &tf.transforms[0];
    assert_eq!(transform.header.frame_id, "map");
    assert_eq!(transform.child_frame_id, "odom");
    let t = transform.transform.translation;
    assert!(
        (Vector3::new(t.x, t.y, t.z) - expected.translation).norm() < 0.01,
        "map -> odom {t:?}, expected {:?}",
        expected.translation
    );
    let q = transform.transform.rotation;
    let rotation = UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(q.w, q.x, q.y, q.z));
    assert!(rotation.angle_to(&expected.rotation) < 0.01, "{rotation:?}");

    let pose = pose.unwrap_or_else(|| panic!("no map_pose after sending {sent} frames"));
    assert_eq!(pose.header.frame_id, "map");
    let p = pose.pose.pose.position;
    assert!(
        p.x.abs() < 0.01 && p.y.abs() < 0.01 && p.z.abs() < 0.01,
        "map pose {p:?}"
    );
    assert!(pose.pose.covariance.0[0] > 0.0);
}

#[test]
fn map_localize_node_takes_the_camera_extrinsics_from_tf_static() {
    use nalgebra::{UnitQuaternion, Vector3};
    use ros2_client::qos::{Durability, History, WhenFull};
    use ros2_client::QosProfile;
    use visloc_core::geometry::SE3;
    use visloc_ros2::msgs::{Quaternion, Transform, TransformStamped, Vector3 as RosVector3};

    let domain = domain_id(4);
    let dir = std::env::temp_dir().join(format!(
        "visloc_ros2_dds_basalt_map_tf_{}",
        std::process::id()
    ));
    write_basalt_map(&dir);
    let mut node = spawn_node(
        env!("CARGO_BIN_EXE_visloc_map_localize_node"),
        &[
            "--map".into(),
            dir.display().to_string(),
            "--domain-id".into(),
            domain.to_string(),
            "--localize-every".into(),
            "1".into(),
            "--extrinsics".into(),
            "tf".into(),
            "--remap".into(),
            "image=/camera/image_raw".into(),
        ],
    );

    let mut test_node = RosNode::new(domain, "/", "map_localize_tf_test_driver").unwrap();
    // Latched like static_transform_publisher: sent once, before the node
    // has been discovered.
    let tf_static_pub = test_node
        .publisher::<TfMessage>(
            "/tf_static",
            QosProfile::publisher_default()
                .reliability_reliable(WhenFull::Wait(Duration::from_millis(20)))
                .durability(Durability::TransientLocal)
                .history(History::KeepLast { depth: 1 }),
        )
        .unwrap();
    let image_pub = test_node
        .publisher::<Image>("/camera/image_raw", output_qos(2))
        .unwrap();
    let odom_pub = test_node
        .publisher::<Odometry>("odom", output_qos(10))
        .unwrap();
    let tf_sub = test_node
        .subscription::<TfMessage>("/tf", sensor_qos(10))
        .unwrap();
    let pose_sub = test_node
        .subscription::<PoseWithCovarianceStamped>("map_pose", sensor_qos(10))
        .unwrap();
    let (tf_tx, tf_rx) = mpsc::channel();
    spawn_receiver("tf-rx", tf_sub, move |msg: TfMessage| {
        let _ = tf_tx.send(msg);
    })
    .unwrap();
    let (pose_tx, pose_rx) = mpsc::channel();
    spawn_receiver(
        "map-pose-rx",
        pose_sub,
        move |msg: PoseWithCovarianceStamped| {
            let _ = pose_tx.send(msg);
        },
    )
    .unwrap();

    // The camera sits on the robot's base_link, ahead, to the side and above
    // it, yawed. The map image puts the camera at the map origin, so the
    // base is at the inverse of that offset.
    let base_from_camera = SE3::new(
        UnitQuaternion::from_euler_angles(0.0, 0.0, 0.5),
        Vector3::new(0.3, -0.1, 0.5),
    );
    let (t, q) = (base_from_camera.translation, base_from_camera.rotation);
    publish_logged(
        &tf_static_pub,
        TfMessage {
            transforms: vec![TransformStamped {
                header: Header::new(Time::from_nanos(0), "base_link"),
                child_frame_id: "camera".into(),
                transform: Transform {
                    translation: RosVector3 {
                        x: t.x,
                        y: t.y,
                        z: t.z,
                    },
                    rotation: Quaternion {
                        x: q.i,
                        y: q.j,
                        z: q.k,
                        w: q.w,
                    },
                },
            }],
        },
        "tf_static",
    );
    let map_from_base = base_from_camera.inverse();
    let odom_from_base = SE3::new(
        UnitQuaternion::from_euler_angles(0.0, 0.0, 0.3),
        Vector3::new(1.0, 2.0, 0.0),
    );
    let expected_map_from_odom = map_from_base.compose(&odom_from_base.inverse());

    let image = basalt_map_image();
    let started = Instant::now();
    let (mut tf, mut pose) = (None, None);
    let mut sent = 0i64;
    while started.elapsed() < Duration::from_secs(60) && (tf.is_none() || pose.is_none()) {
        node.assert_running();
        let stamp = Time::from_nanos(START_NS + sent * CAMERA_PERIOD_NS);
        publish_logged(
            &odom_pub,
            Odometry {
                header: Header::new(stamp, "odom"),
                child_frame_id: "base_link".into(),
                pose: PoseWithCovariance {
                    pose: visloc_ros2::vio::ros_pose(&odom_from_base),
                    ..PoseWithCovariance::default()
                },
                ..Odometry::default()
            },
            "odom",
        );
        publish_logged(
            &image_pub,
            mono8_image(
                Header::new(stamp, "camera"),
                BASALT_MAP_WIDTH as u32,
                BASALT_MAP_HEIGHT as u32,
                image.clone(),
            ),
            "image",
        );
        sent += 1;
        std::thread::sleep(Duration::from_millis(250));
        if let Some(msg) = tf_rx.try_iter().last() {
            tf = Some(msg);
        }
        if let Some(msg) = pose_rx.try_iter().last() {
            pose = Some(msg);
        }
    }
    let _ = std::fs::remove_dir_all(&dir);

    let tf = tf.unwrap_or_else(|| panic!("no /tf after sending {sent} frames"));
    let transform = &tf.transforms[0];
    assert_eq!(
        (
            transform.header.frame_id.as_str(),
            transform.child_frame_id.as_str()
        ),
        ("map", "odom")
    );
    let t = transform.transform.translation;
    assert!(
        (Vector3::new(t.x, t.y, t.z) - expected_map_from_odom.translation).norm() < 0.01,
        "map -> odom {t:?}, expected {:?}",
        expected_map_from_odom.translation
    );
    let q = transform.transform.rotation;
    let rotation = UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(q.w, q.x, q.y, q.z));
    assert!(
        rotation.angle_to(&expected_map_from_odom.rotation) < 0.01,
        "{rotation:?}"
    );

    let pose = pose.unwrap_or_else(|| panic!("no map_pose after sending {sent} frames"));
    let p = pose.pose.pose.position;
    assert!(
        (Vector3::new(p.x, p.y, p.z) - map_from_base.translation).norm() < 0.01,
        "map pose {p:?}, expected {:?}",
        map_from_base.translation
    );
}

/// `mapper:=true`: the node publishes `map -> odom` next to `odom ->
/// imu_link` and `map_pose`, and on SIGINT runs the final mapper
/// optimization and writes the corrected trajectory.
#[cfg(unix)]
#[test]
fn vio_node_with_mapper_publishes_map_to_odom_and_writes_the_trajectory() {
    let domain = domain_id(5);
    let dir =
        std::env::temp_dir().join(format!("visloc_ros2_dds_vio_mapper_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // A keyframe on every frame, so the static rig feeds the mapper.
    let config = dir.join("config.json");
    std::fs::write(&config, keyframe_every_frame_config_json()).unwrap();
    let trajectory = dir.join("trajectory_map.tum");
    let mut node = spawn_node(
        env!("CARGO_BIN_EXE_visloc_vio_node"),
        &[
            "--ros-args".into(),
            "-p".into(),
            format!("calibration:={}", euroc_calibration_path().display()),
            "-p".into(),
            format!("config:={}", config.display()),
            "-p".into(),
            format!("domain_id:={domain}"),
            "-p".into(),
            "mapper:=true".into(),
            "-p".into(),
            format!("mapper_trajectory_out:={}", trajectory.display()),
        ],
    );

    let mut test_node = RosNode::new(domain, "/", "vio_mapper_test_driver").unwrap();
    let left_pub = test_node
        .publisher::<Image>("left/image_raw", output_qos(5))
        .unwrap();
    let right_pub = test_node
        .publisher::<Image>("right/image_raw", output_qos(5))
        .unwrap();
    let imu_pub = test_node.publisher::<Imu>("imu", output_qos(50)).unwrap();
    let map_pose_sub = test_node
        .subscription::<PoseStamped>("map_pose", sensor_qos(50))
        .unwrap();
    let tf_sub = test_node
        .subscription::<TfMessage>("/tf", sensor_qos(50))
        .unwrap();
    let (map_pose_tx, map_pose_rx) = mpsc::channel();
    spawn_receiver("map-pose-rx", map_pose_sub, move |msg: PoseStamped| {
        let _ = map_pose_tx.send(msg);
    })
    .unwrap();
    let (tf_tx, tf_rx) = mpsc::channel();
    spawn_receiver("tf-rx", tf_sub, move |msg: TfMessage| {
        let _ = tf_tx.send(msg);
    })
    .unwrap();

    let stereo = SyntheticStereo::euroc_sized();
    let mut map_poses = Vec::new();
    let mut map_to_odom = Vec::new();
    let mut imu_ns = START_NS - 20 * IMU_PERIOD_NS;
    let started = Instant::now();
    let mut frame = 0i64;
    // Enough frames for keyframes to be marginalized into mapper packets.
    while started.elapsed() < Duration::from_secs(90)
        && (frame < 80 || map_poses.len() < 10 || map_to_odom.is_empty())
    {
        node.assert_running();
        let stamp = START_NS + frame * CAMERA_PERIOD_NS;
        while imu_ns <= stamp + 2 * IMU_PERIOD_NS {
            publish_logged(&imu_pub, stationary_imu_msg(imu_ns), "imu");
            imu_ns += IMU_PERIOD_NS;
        }
        publish_logged(&left_pub, stereo.image_msg(false, stamp), "left");
        publish_logged(&right_pub, stereo.image_msg(true, stamp), "right");
        frame += 1;
        std::thread::sleep(Duration::from_millis(50));
        map_poses.extend(map_pose_rx.try_iter());
        for tf in tf_rx.try_iter() {
            assert_eq!(tf.transforms[0].header.frame_id, "odom");
            assert_eq!(tf.transforms[0].child_frame_id, "imu_link");
            map_to_odom.extend(
                tf.transforms
                    .into_iter()
                    .filter(|transform| transform.header.frame_id == "map"),
            );
        }
    }
    assert!(
        map_poses.len() >= 10 && !map_to_odom.is_empty(),
        "received {} map_pose / {} map -> odom after {frame} frames",
        map_poses.len(),
        map_to_odom.len()
    );
    for pose in &map_poses {
        assert_eq!(pose.header.frame_id, "map");
        let p = pose.pose.position;
        assert!((p.x * p.x + p.y * p.y + p.z * p.z).sqrt() < 5.0, "{p:?}");
    }
    for transform in &map_to_odom {
        assert_eq!(transform.child_frame_id, "odom");
        let t = transform.transform.translation;
        assert!(t.x.is_finite() && t.y.is_finite() && t.z.is_finite());
    }

    // Ctrl-C: the node finalizes the mapper, writes the trajectory, exits 0.
    let status = Command::new("kill")
        .args(["-INT", &node.0.id().to_string()])
        .status()
        .expect("run kill");
    assert!(status.success());
    let deadline = Instant::now() + Duration::from_secs(180);
    let exit = loop {
        if let Some(exit) = node.0.try_wait().unwrap() {
            break exit;
        }
        assert!(
            Instant::now() < deadline,
            "node did not exit after SIGINT within 180 s"
        );
        std::thread::sleep(Duration::from_millis(100));
    };
    assert!(exit.success(), "node exited with {exit}");
    let tum = std::fs::read_to_string(&trajectory).unwrap();
    let rows = tum.lines().filter(|line| !line.starts_with('#')).count();
    assert!(
        rows >= map_poses.len(),
        "{rows} trajectory rows for {} map poses",
        map_poses.len()
    );
    for line in tum.lines().skip(1) {
        let values = line
            .split_whitespace()
            .map(|value| value.parse::<f64>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(values.len(), 8, "{line}");
        assert!(values.iter().all(|value| value.is_finite()), "{line}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn stop_gate_passes_commands_only_while_the_diagnostics_are_well() {
    let domain = domain_id(6);
    let mut node = spawn_node(
        env!("CARGO_BIN_EXE_visloc_stop_gate_node"),
        &[
            "--domain_id".into(),
            domain.to_string(),
            "--resume_after_s".into(),
            "0.2".into(),
        ],
    );
    let mut driver = RosNode::new(domain, "/", "stop_gate_test_driver").unwrap();
    let diagnostics_pub = driver
        .publisher::<DiagnosticArray>("/diagnostics", output_qos(10))
        .unwrap();
    let cmd_pub = driver.publisher::<Twist>("cmd_vel", output_qos(1)).unwrap();
    let gated_sub = driver
        .subscription::<Twist>("cmd_vel_gated", sensor_qos(10))
        .unwrap();
    let (tx, rx) = mpsc::channel();
    spawn_receiver("gated-rx", gated_sub, move |msg: Twist| {
        let _ = tx.send(msg.linear.x);
    })
    .unwrap();
    let mut command = Twist::default();
    command.linear.x = 0.4;
    let started = Instant::now();
    // Publishes at `level` (none: silence) until the gate's output is
    // `expected` ten times in a row.
    let mut expect = |level: Option<u8>, expected: f64| {
        let deadline = Instant::now() + Duration::from_secs(40);
        let mut run = 0;
        while run < 10 {
            assert!(
                Instant::now() < deadline,
                "never got {expected} at level {level:?}"
            );
            node.assert_running();
            if let Some(level) = level {
                let stamp = Time::from_nanos(START_NS + started.elapsed().as_nanos() as i64);
                let status = ["VIO degeneracy", "VIO uncertainty"].map(|name| DiagnosticStatus {
                    level,
                    name: format!("visloc_vio: {name}"),
                    ..DiagnosticStatus::default()
                });
                let msg = DiagnosticArray {
                    header: Header::new(stamp, ""),
                    status: status.to_vec(),
                };
                publish_logged(&diagnostics_pub, msg, "diagnostics");
            }
            publish_logged(&cmd_pub, command, "cmd_vel");
            std::thread::sleep(Duration::from_millis(30));
            for speed in rx.try_iter() {
                run = if (speed - expected).abs() < 1e-9 {
                    run + 1
                } else {
                    0
                };
            }
        }
    };
    expect(Some(DiagnosticStatus::OK), 0.4);
    expect(Some(DiagnosticStatus::WARN), 0.2);
    expect(Some(DiagnosticStatus::ERROR), 0.0);
    expect(Some(DiagnosticStatus::OK), 0.4);
    expect(None, 0.0);
}
