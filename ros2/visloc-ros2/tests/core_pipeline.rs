//! End-to-end tests of the transport-agnostic node cores (no DDS): the same
//! message -> core -> message path the node binaries run, driven
//! synchronously.

mod common;

use common::*;
use visloc_ros2::image::decode_luma;
use visloc_ros2::localize::{diagnostics_msg, LocalizeCore, LocalizeOptions, LocalizeRos};
use visloc_ros2::msgs::{Header, Time};
use visloc_ros2::sync::VioInputs;
use visloc_ros2::vio::{imu_sample_from_msg, odometry_msg, VioCore, VioFrames, VioOptions};
use visloc_ros2::vio_mapper::{new_online_mapper, MapperParams, MapperSession};

fn vio_core() -> VioCore {
    let calibration = std::fs::read_to_string(euroc_calibration_path()).unwrap();
    let config = std::fs::read_to_string(euroc_config_path()).unwrap();
    VioCore::from_json(&calibration, &config, &VioOptions::default()).unwrap()
}

#[test]
fn vio_core_tracks_a_static_synthetic_stereo_rig() {
    let mut core = vio_core();
    let stereo = SyntheticStereo::euroc_sized();
    let mut inputs = VioInputs::new(1_000_000, 8, 4, 4000, core.cam_time_offset_ns());
    let frames = VioFrames {
        odom_frame: "odom".into(),
        body_frame: "imu_link".into(),
    };
    let frame_count = 30;
    let mut estimates = Vec::new();
    let mut imu_ns = START_NS - 100 * IMU_PERIOD_NS;
    for frame in 0..frame_count {
        let stamp = START_NS + frame * CAMERA_PERIOD_NS;
        // Sensor messages exactly as a driver would publish them.
        while imu_ns <= stamp {
            let sample = imu_sample_from_msg(&stationary_imu_msg(imu_ns)).unwrap();
            assert!(inputs.push_imu(sample));
            imu_ns += IMU_PERIOD_NS;
        }
        for right in [true, false] {
            let luma = decode_luma(&stereo.image_msg(right, stamp)).unwrap();
            let image = luma.to_basalt().unwrap();
            if right {
                inputs.push_right(stamp, image);
            } else {
                inputs.push_left(stamp, image);
            }
        }
        while let Some(packet) = inputs.pop_ready() {
            let estimate = core.process(packet).expect("VIO step");
            estimates.push(estimate);
        }
    }
    assert_eq!(estimates.len(), frame_count as usize);
    for (index, estimate) in estimates.iter().enumerate() {
        assert_eq!(estimate.frame_id, index as u64);
        let t = estimate.imu_to_world.translation;
        assert!(t.iter().all(|v| v.is_finite()));
        // A static rig must not drift far in 1.5 s.
        assert!(t.norm() < 0.5, "frame {index}: drift {t:?}");
        let odom = odometry_msg(estimate, &frames);
        assert_eq!(
            odom.header.stamp,
            Time::from_nanos(estimate.header_stamp_ns)
        );
    }
    assert!(estimates.iter().any(|e| e.observation_count > 20));
    // Gravity alignment from the IMU: body +x (measured specific force)
    // maps to world +z.
    let up = estimates.last().unwrap().imu_to_world.rotation * nalgebra::Vector3::x();
    assert!(up.z > 0.99, "body x should point up, got {up:?}");
}

#[test]
fn mono_vio_core_tracks_the_left_camera_alone() {
    let calibration = std::fs::read_to_string(euroc_calibration_path()).unwrap();
    let config = std::fs::read_to_string(euroc_config_path()).unwrap();
    let options = VioOptions {
        mono_camera: Some(0),
        ..VioOptions::default()
    };
    let mut core = VioCore::from_json(&calibration, &config, &options).unwrap();
    assert_eq!(core.calibration().cameras.len(), 1);
    assert_eq!(core.expected_resolution(1), None);
    let stereo = SyntheticStereo::euroc_sized();
    let mut inputs = VioInputs::new_mono(4, 4000, core.cam_time_offset_ns());
    let mut imu_ns = START_NS - 100 * IMU_PERIOD_NS;
    let mut estimates = Vec::new();
    for frame in 0..30 {
        let stamp = START_NS + frame * CAMERA_PERIOD_NS;
        while imu_ns <= stamp {
            inputs.push_imu(imu_sample_from_msg(&stationary_imu_msg(imu_ns)).unwrap());
            imu_ns += IMU_PERIOD_NS;
        }
        let image = decode_luma(&stereo.image_msg(false, stamp))
            .unwrap()
            .to_basalt()
            .unwrap();
        inputs.push_left(stamp, image);
        while let Some(packet) = inputs.pop_ready() {
            assert!(packet.right.is_none());
            estimates.push(core.process(packet).expect("mono VIO step"));
        }
    }
    assert_eq!(estimates.len(), 30);
    assert!(estimates.iter().any(|e| e.observation_count > 20));
    for estimate in &estimates {
        let t = estimate.imu_to_world.translation;
        assert!(t.iter().all(|v| v.is_finite()));
        assert!(t.norm() < 0.5, "static mono rig drifted to {t:?}");
    }
    // A stereo calibration is still required without `mono_camera`, and an
    // out-of-range camera is rejected.
    let bad = VioOptions {
        mono_camera: Some(2),
        ..VioOptions::default()
    };
    assert!(VioCore::from_json(&calibration, &config, &bad).is_err());
}

/// The synthetic rig's sensor packets for `frame_count` frames.
fn synthetic_packets(
    frame_count: i64,
) -> Vec<visloc_ros2::sync::SensorPacket<visloc_basalt::RawU16Image>> {
    let stereo = SyntheticStereo::euroc_sized();
    let mut inputs = VioInputs::new(1_000_000, 8, 64, 4000, vio_core().cam_time_offset_ns());
    let mut packets = Vec::new();
    let mut imu_ns = START_NS - 100 * IMU_PERIOD_NS;
    for frame in 0..frame_count {
        let stamp = START_NS + frame * CAMERA_PERIOD_NS;
        while imu_ns <= stamp {
            inputs.push_imu(imu_sample_from_msg(&stationary_imu_msg(imu_ns)).unwrap());
            imu_ns += IMU_PERIOD_NS;
        }
        for right in [false, true] {
            let image = decode_luma(&stereo.image_msg(right, stamp))
                .unwrap()
                .to_basalt()
                .unwrap();
            if right {
                inputs.push_right(stamp, image);
            } else {
                inputs.push_left(stamp, image);
            }
        }
        packets.extend(std::iter::from_fn(|| inputs.pop_ready()));
    }
    packets
}

#[test]
fn vio_stages_on_two_threads_match_the_serial_core() {
    for imu_seed_klt in [false, true] {
        let options = VioOptions {
            imu_seed_klt,
            ..VioOptions::default()
        };
        let build = || {
            let calibration = std::fs::read_to_string(euroc_calibration_path()).unwrap();
            let config = std::fs::read_to_string(euroc_config_path()).unwrap();
            VioCore::from_json(&calibration, &config, &options).unwrap()
        };
        let packets = synthetic_packets(30);
        assert_eq!(packets.len(), 30);

        let mut serial = build();
        let expected = packets
            .clone()
            .into_iter()
            .map(|packet| serial.process(packet).unwrap())
            .collect::<Vec<_>>();

        // The node's arrangement: tracking on one thread, the estimator on
        // another, the frontend seeded with the latest gyro bias. Waiting
        // for each estimate before tracking the next frame makes that bias
        // the previous frame's, as on the serial path.
        let (frontend, mut backend) = build().into_stages();
        let (packet_tx, packet_rx) = std::sync::mpsc::channel();
        let (tracked_tx, tracked_rx) = std::sync::mpsc::sync_channel(1);
        let tracker = std::thread::spawn(move || {
            let mut frontend = frontend;
            for (packet, gyro_bias) in packet_rx {
                tracked_tx
                    .send(frontend.track(packet, gyro_bias).unwrap())
                    .unwrap();
            }
        });
        let mut gyro_bias = nalgebra::Vector3::zeros();
        let mut actual = Vec::new();
        for packet in packets {
            packet_tx.send((packet, gyro_bias)).unwrap();
            let tracked = tracked_rx.recv().unwrap();
            assert_eq!(tracked.frame_id(), actual.len() as u64);
            let estimate = backend.estimate(tracked).unwrap();
            gyro_bias = estimate.gyro_bias;
            actual.push(estimate);
        }
        drop(packet_tx);
        tracker.join().unwrap();
        assert_eq!(actual, expected, "imu_seed_klt={imu_seed_klt}");
    }
}

#[test]
fn the_velocity_uncertainty_is_reported_without_changing_the_estimate() {
    let run = |uncertainty| {
        let options = VioOptions {
            uncertainty,
            ..VioOptions::default()
        };
        let calibration = std::fs::read_to_string(euroc_calibration_path()).unwrap();
        let config = std::fs::read_to_string(euroc_config_path()).unwrap();
        let mut core = VioCore::from_json(&calibration, &config, &options).unwrap();
        synthetic_packets(20)
            .into_iter()
            .map(|packet| core.process(packet).unwrap())
            .collect::<Vec<_>>()
    };
    let plain = run(false);
    let mut watched = run(true);
    let last = watched.last().unwrap().velocity_stddev_m_s;
    assert!(last.is_some_and(|v| v.is_finite() && v > 0.0), "{last:?}");
    for estimate in &mut watched {
        estimate.velocity_stddev_m_s = None;
    }
    assert_eq!(plain, watched);
}

#[test]
fn vio_stages_ignore_the_bias_without_imu_seeding() {
    // Without `imu_seed_klt` the frontend may run ahead of the estimator
    // (the node's real-time arrangement) and still match the serial core.
    let packets = synthetic_packets(20);
    let mut serial = vio_core();
    let expected = packets
        .clone()
        .into_iter()
        .map(|packet| serial.process(packet).unwrap())
        .collect::<Vec<_>>();
    let (mut frontend, mut backend) = vio_core().into_stages();
    let tracked = packets
        .into_iter()
        .map(|packet| {
            frontend
                .track(packet, nalgebra::Vector3::new(0.3, -0.2, 0.1))
                .unwrap()
        })
        .collect::<Vec<_>>();
    let actual = tracked
        .into_iter()
        .map(|frame| backend.estimate(frame).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(actual, expected);
}

#[test]
fn vio_core_rejects_wrong_resolution() {
    let mut core = vio_core();
    let mut inputs = VioInputs::new(0, 4, 4, 100, 0);
    for k in 0..4 {
        inputs.push_imu(stationary_imu_sample(START_NS + k * IMU_PERIOD_NS));
    }
    let small = visloc_basalt::RawU16Image::new(64, 48, vec![0; 64 * 48]).unwrap();
    inputs.push_left(START_NS, small.clone());
    inputs.push_right(START_NS, small);
    let error = core.process(inputs.pop_ready().unwrap()).unwrap_err();
    assert!(!error.needs_reset);
    assert!(error.message.contains("752x480"), "{}", error.message);
}

#[test]
fn localize_core_recovers_a_rendered_query_pose() {
    let core = synthetic_localize_core();
    let msg = visloc_ros2::image::mono8_image(
        Header::new(Time::from_nanos(START_NS), "camera"),
        LOC_WIDTH as u32,
        LOC_HEIGHT as u32,
        loc_query_image(),
    );
    let luma = decode_luma(&msg).unwrap();
    let outcome = core.localize(&luma, None);
    assert!(outcome.success, "{outcome:?}");
    assert!(outcome.inlier_count >= 30, "{outcome:?}");
    let pose = outcome.camera_to_map.as_ref().unwrap();
    let expected_x = expected_query_center_x();
    assert!(
        (pose.translation.x - expected_x).abs() < 0.02
            && pose.translation.y.abs() < 0.02
            && pose.translation.z.abs() < 0.02,
        "camera center {:?}, expected ({expected_x}, 0, 0)",
        pose.translation
    );
    assert!(pose.rotation.angle() < 0.01);
    let pose_msg = core.pose_msg(&outcome, msg.header.stamp, "map").unwrap();
    assert_eq!(pose_msg.header.frame_id, "map");
    assert!((pose_msg.pose.pose.position.x - expected_x).abs() < 0.02);
    let diagnostics = diagnostics_msg(&outcome, msg.header.stamp, "visloc_localize");
    let inliers = diagnostics.status[0]
        .values
        .iter()
        .find(|kv| kv.key == "inliers")
        .unwrap();
    assert_eq!(inliers.value, outcome.inlier_count.to_string());
}

#[test]
fn localize_core_loads_colmap_text_map_from_disk() {
    let options = LocalizeOptions::default();
    let (map, store) = synthetic_map(&options);
    let dir = std::env::temp_dir().join(format!("visloc_ros2_map_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    visloc_io::colmap::write_colmap_text_model(&map, &dir).unwrap();
    let descriptors = write_descriptor_store(&store, &dir.join("landmark_descriptors.txt"));
    let core = LocalizeCore::load(&dir, Some(&descriptors), None, options).unwrap();
    assert_eq!(core.map().landmarks.len(), map.landmarks.len());
    assert_eq!(core.descriptor_count(), store.len());
    let msg = visloc_ros2::image::mono8_image(
        Header::default(),
        LOC_WIDTH as u32,
        LOC_HEIGHT as u32,
        loc_query_image(),
    );
    let outcome = core.localize(&decode_luma(&msg).unwrap(), None);
    assert!(outcome.success, "{outcome:?}");
    // A wrong-size image is reported, not mislocalized.
    let small = visloc_ros2::image::mono8_image(Header::default(), 32, 32, vec![0; 32 * 32]);
    let outcome = core.localize(&decode_luma(&small).unwrap(), None);
    assert!(!outcome.success);
    assert!(outcome.failure.unwrap().contains("320x240"));
    let _ = std::fs::remove_dir_all(&dir);
}

fn keyframe_heavy_core(retain_marg_data: bool) -> VioCore {
    let calibration = std::fs::read_to_string(euroc_calibration_path()).unwrap();
    let options = VioOptions {
        retain_marg_data,
        ..VioOptions::default()
    };
    VioCore::from_json(&calibration, &keyframe_every_frame_config_json(), &options).unwrap()
}

#[test]
fn retaining_marg_data_keeps_the_trajectory_and_emits_mapper_packets() {
    let packets = synthetic_packets(40);
    let mut lean = keyframe_heavy_core(false);
    let expected = packets
        .clone()
        .into_iter()
        .map(|packet| lean.process(packet).unwrap())
        .collect::<Vec<_>>();
    for retain in [false, true] {
        let (mut frontend, mut backend) = keyframe_heavy_core(retain).into_stages();
        let mut actual = Vec::new();
        let mut mapper_packets = Vec::new();
        for packet in packets.clone() {
            let tracked = frontend.track(packet, nalgebra::Vector3::zeros()).unwrap();
            let (estimate, marg_data) = backend.estimate_with_marg_data(tracked).unwrap();
            actual.push(estimate);
            mapper_packets.extend(marg_data);
        }
        assert_eq!(actual, expected, "retain_marg_data={retain}");
        if retain {
            assert!(!mapper_packets.is_empty(), "no keyframe was marginalized");
            assert!(mapper_packets
                .iter()
                .all(|packet| packet.is_mapper_packet()));
            assert!(mapper_packets
                .iter()
                .any(|packet| !packet.of_images.is_empty()));
        } else {
            assert!(mapper_packets.is_empty());
        }
    }
}

#[test]
fn mapper_session_corrects_every_frame_at_shutdown() {
    let core = keyframe_heavy_core(true);
    let params = MapperParams {
        map_frame: "map".into(),
        queue_capacity: 64,
        optimize_every_k: 5,
        trajectory_out: None,
    };
    let online_mapper = new_online_mapper(core.calibration(), core.config(), &params).unwrap();
    let mut session = MapperSession::spawn(online_mapper, params.queue_capacity).unwrap();
    let (mut frontend, mut backend) = core.into_stages();
    let packets = synthetic_packets(40);
    let stamps = packets
        .iter()
        .map(|packet| packet.header_stamp_ns)
        .collect::<Vec<_>>();
    for packet in packets {
        let tracked = frontend.track(packet, nalgebra::Vector3::zeros()).unwrap();
        let (estimate, marg_data) = backend.estimate_with_marg_data(tracked).unwrap();
        session.record_vio_pose(
            estimate.frame_id,
            estimate.header_stamp_ns,
            &estimate.imu_to_world,
        );
        if let Some(packet) = marg_data {
            assert!(session.offer(packet), "the queue is far from full");
        }
    }
    let status = session.status();
    assert!(status.packets_sent > 0, "{}", status.summary());
    assert_eq!(status.packets_dropped, 0);
    let finished = session.finish().unwrap();
    assert!(finished.keyframe_count > 0);
    assert_eq!(
        finished
            .trajectory
            .iter()
            .map(|(stamp, _)| *stamp)
            .collect::<Vec<_>>(),
        stamps
    );
    for (_, pose) in &finished.trajectory {
        let t = pose.translation;
        assert!(t.iter().all(|v| v.is_finite()));
        // The rig is static; the correction must not throw it away.
        assert!(t.norm() < 0.5, "corrected pose drifted to {t:?}");
    }
}
