//! `WheelCalibrationTask`: the wheel odometry calibrated against the VIO
//! and map localization's localizations, on a synthetic drive.

use nalgebra::{UnitQuaternion, Vector2, Vector3};
use visloc_copper::msgs::{MapFix, VioFeedback, VioPose, WheelOdometry};
use visloc_copper::tasks::{WheelCalibrationTask, WheelCalibrationTaskConfig};
use visloc_core::geometry::SE3;
use visloc_localization::CalibrationSource;

const MS: i64 = 1_000_000;

fn rz(angle: f64) -> UnitQuaternion<f64> {
    UnitQuaternion::from_axis_angle(&Vector3::z_axis(), angle)
}

/// `T_imu_wheel`: an IMU mounted on its side, 0.9 m from the body.
fn imu_from_wheel() -> SE3 {
    SE3::new(
        UnitQuaternion::from_euler_angles(-1.55, 0.02, -1.6),
        Vector3::new(0.03, -0.89, -0.25),
    )
}

fn arrays(pose: &SE3) -> ([f64; 3], [f64; 4]) {
    let q = pose.rotation.quaternion();
    (pose.translation.into(), [q.i, q.j, q.k, q.w])
}

fn config() -> WheelCalibrationTaskConfig {
    let (translation, rotation) = arrays(&imu_from_wheel());
    WheelCalibrationTaskConfig {
        min_pairs: 50,
        min_fixes: 10,
        refine_s: 0.5,
        gyro_heading: false,
        imu_from_wheel_translation: translation,
        imu_from_wheel_rotation_xyzw: rotation,
        ..WheelCalibrationTaskConfig::default()
    }
}

/// One cycle of the drive: the raw wheel reading, the VIO pose and the
/// feedback that arrives with it.
struct Cycle {
    wheel: WheelOdometry,
    vio: VioPose,
    feedback: Option<VioFeedback>,
}

/// The wheels drive 1 m, turn in place, then drive 1 m back. The body sits
/// 5 cm ahead of the point they measure. The VIO is 2% long, the map 1%,
/// and every 4th image is localized in the map; its localization comes
/// back one cycle later (the feedback loop).
fn drive() -> Vec<Cycle> {
    let world = SE3::new(rz(0.3), Vector3::new(1.0, -2.0, 0.4));
    let map_frame = SE3::new(rz(-0.8), Vector3::new(3.0, 1.0, 0.0));
    let mut steps = Vec::new();
    for i in 0..50 {
        steps.push((i as f64 * 0.02, 0.0));
    }
    for i in 0..=60 {
        steps.push((1.0, i as f64 * std::f64::consts::PI / 60.0));
    }
    for i in 1..=50 {
        steps.push((1.0 - i as f64 * 0.02, std::f64::consts::PI));
    }
    let body = |wheel: &SE3, scale: f64| {
        SE3::new(
            wheel.rotation,
            scale * (wheel.translation + wheel.rotation * Vector3::new(0.05, 0.0, 0.0)),
        )
    };
    let mut cycles = Vec::new();
    let mut pending: Option<MapFix> = None;
    for (index, (x, yaw)) in steps.into_iter().enumerate() {
        let stamp_ns = 1_700_000_000_000_000_000 + index as i64 * 50 * MS;
        let wheel_pose = SE3::new(rz(yaw), Vector3::new(x, 0.0, 0.0));
        let (translation, rotation_xyzw) = arrays(&wheel_pose);
        let wheel = WheelOdometry {
            stamp_ns,
            translation,
            rotation_xyzw,
            ..WheelOdometry::default()
        };
        let world_from_imu = world
            .compose(&body(&wheel_pose, 1.02))
            .compose(&imu_from_wheel().inverse());
        let (translation, rotation_xyzw) = arrays(&world_from_imu);
        let vio = VioPose {
            frame_id: index as u64,
            stamp_ns,
            camera_stamp_ns: stamp_ns,
            translation,
            rotation_xyzw,
            ..VioPose::default()
        };
        let feedback = pending.take().map(|fix| VioFeedback {
            map_fixes: vec![fix],
            ..VioFeedback::default()
        });
        if index % 4 == 0 {
            let map_from_imu = map_frame
                .compose(&body(&wheel_pose, 1.01))
                .compose(&imu_from_wheel().inverse());
            let (translation, rotation_xyzw) = arrays(&map_from_imu);
            pending = Some(MapFix {
                stamp_ns,
                translation,
                rotation_xyzw,
                inliers: 100,
            });
        }
        cycles.push(Cycle {
            wheel,
            vio,
            feedback,
        });
    }
    cycles
}

fn run(task: &mut WheelCalibrationTask, cycles: &[Cycle]) -> Vec<WheelOdometry> {
    cycles
        .iter()
        .map(|cycle| {
            task.feed(
                Some(&cycle.wheel),
                None,
                Some(&cycle.vio),
                cycle.feedback.as_ref(),
            )
            .expect("passed through until calibrated")
        })
        .collect()
}

#[test]
fn the_vio_gives_the_offset_and_the_map_its_scale() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("wheel.json");
    let cycles = drive();
    let mut task = WheelCalibrationTask::open(&WheelCalibrationTaskConfig {
        calibration_file: Some(file.clone()),
        ..config()
    })
    .unwrap();
    let outputs = run(&mut task, &cycles);

    let estimate = task.estimate().expect("calibrated").clone();
    assert!(
        (estimate.offset - Vector2::new(0.05, 0.0)).norm() < 1e-3,
        "{estimate:?}"
    );
    assert_eq!(estimate.offset_from, CalibrationSource::Vio);
    assert!((estimate.scale - 1.01).abs() < 1e-3, "{estimate:?}");
    assert_eq!(estimate.scale_from, CalibrationSource::Map);
    let counters = task.counters().clone();
    assert_eq!(counters.vio_poses, cycles.len() as u64);
    assert!(counters.map_fixes >= 40, "{counters:?}");
    assert!(counters.estimates >= 1, "{counters:?}");
    assert_eq!(counters.save_failures, 0);

    // Passed through, then calibrated without a jump where the estimate
    // takes over: the output moves by the wheels' own step there.
    let first = outputs.len() - counters.calibrated as usize;
    assert_eq!(
        outputs[..first],
        cycles[..first]
            .iter()
            .map(|c| c.wheel.clone())
            .collect::<Vec<_>>()
    );
    let step =
        Vector3::from(outputs[first].translation) - Vector3::from(outputs[first - 1].translation);
    let wheel_step = Vector3::from(cycles[first].wheel.translation)
        - Vector3::from(cycles[first - 1].wheel.translation);
    assert!(
        (step.norm() - wheel_step.norm()).abs() < 1e-3,
        "{step:?} against the wheels' {wheel_step:?}"
    );
    // The drive back is 1 m of wheels, 1.01 m in the map's scale.
    let back = Vector3::from(outputs[outputs.len() - 1].translation)
        - Vector3::from(outputs[outputs.len() - 51].translation);
    assert!((back.norm() - 1.01).abs() < 1e-3, "{}", back.norm());

    // The estimate was saved; a new task applies it from the first pose.
    assert!(file.exists());
    let mut again = WheelCalibrationTask::open(&WheelCalibrationTaskConfig {
        calibration_file: Some(file),
        ..config()
    })
    .unwrap();
    let saved = again.estimate().expect("the saved calibration").clone();
    assert_eq!(saved.scale_from, CalibrationSource::Prior);
    assert!((saved.scale - estimate.scale).abs() < 1e-9);
    let calibrated = again
        .feed(Some(&cycles[0].wheel), None, None, None)
        .unwrap();
    assert_ne!(calibrated, cycles[0].wheel);
    assert_eq!(again.counters().calibrated, 1);
}

#[test]
fn bridged_vio_poses_are_left_out_and_uncalibrated_output_can_be_held() {
    let cycles = drive();
    let mut task = WheelCalibrationTask::open(&WheelCalibrationTaskConfig {
        publish_uncalibrated: false,
        ..config()
    })
    .unwrap();
    let bridged = VioPose {
        on_wheels: true,
        ..cycles[0].vio.clone()
    };
    assert_eq!(
        task.feed(Some(&cycles[0].wheel), None, Some(&bridged), None),
        None
    );
    assert_eq!(task.counters().vio_poses, 0);
    assert_eq!(task.counters().wheel_poses, 1);
}

#[test]
fn config_validates() {
    assert!(config().calibration().is_ok());
    let bad = WheelCalibrationTaskConfig {
        window_s: -1.0,
        ..config()
    };
    assert!(bad.calibration().unwrap_err().contains("window_s"));
}
