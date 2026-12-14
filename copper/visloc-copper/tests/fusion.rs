//! The fusion tasks: `BasaltVioFusionTask` (wheel velocity, static hold,
//! the lost-tracking monitor and the wheel bridge, map priors and recovery
//! requests) and `MapLocalizeFusionTask` (feedback for the VIO), driven
//! directly and, closed into a loop through the feedback channel, in a real
//! Copper graph (`tests/fusion_graph.ron`).

mod common;

use std::sync::Mutex;

use common::*;
use cu29::prelude::*;
use nalgebra::Vector3;
use visloc_copper::feedback;
use visloc_copper::msgs::{
    CameraFrame, GrayImage16, ImuBatch, MapPose, OdomFix, VioFeedback, VioPose, WheelOdometry,
};
use visloc_copper::tasks::{
    BasaltVioConfig, BasaltVioFusionTask, BasaltVioTask, MapLocalizeConfig,
    MapLocalizeFusionConfig, MapLocalizeFusionTask, VioFusionConfig,
};

fn vio_config() -> BasaltVioConfig {
    BasaltVioConfig {
        calibration: Some(euroc_calibration_path()),
        config: Some(euroc_config_path()),
        ..BasaltVioConfig::default()
    }
}

/// A wheel reading at `stamp_ns`: the body at `x` on the odometry's x axis,
/// moving along it at `speed`.
fn wheel(stamp_ns: i64, x: f64, speed: f64) -> WheelOdometry {
    WheelOdometry {
        stamp_ns,
        translation: [x, 0.0, 0.0],
        rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
        linear_velocity_m_s: [speed, 0.0, 0.0],
        angular_velocity_rad_s: [0.0; 3],
    }
}

fn blank(frame: &CameraFrame) -> CameraFrame {
    let empty = |image: &GrayImage16| GrayImage16 {
        pixels: vec![0; image.pixels.len()],
        ..image.clone()
    };
    CameraFrame {
        stamp_ns: frame.stamp_ns,
        left: empty(&frame.left),
        right: frame.right.as_ref().map(empty),
    }
}

#[test]
fn with_every_feature_off_the_poses_are_the_plain_tasks() {
    let mut plain = {
        let mut config = ComponentConfig::new();
        config.set(
            "calibration",
            euroc_calibration_path().display().to_string(),
        );
        config.set("config", euroc_config_path().display().to_string());
        <BasaltVioTask as CuTask>::new(Some(&config), ()).unwrap()
    };
    let mut fusion = BasaltVioFusionTask::open(&vio_config(), &VioFusionConfig::default()).unwrap();
    let mut rig = SyntheticStereo::new();
    let (mut expected, mut actual) = (Vec::new(), Vec::new());
    let frames = 30;
    for index in 0..frames {
        let (batch, frame) = rig.frame(index);
        let wheel = wheel(frame.stamp_ns, 0.1 * index as f64, 2.0);
        expected.extend(plain.feed(Some(&batch), Some(&frame)));
        actual.extend(fusion.feed(Some(&batch), Some(&frame), Some(&wheel), None));
    }
    assert_eq!(expected.len(), frames as usize);
    assert_eq!(actual, expected);
}

#[test]
fn wheel_velocity_and_static_hold_go_into_the_estimator() {
    let fusion = VioFusionConfig {
        wheel_velocity: true,
        static_hold: true,
        ..VioFusionConfig::default()
    };
    let mut task = BasaltVioFusionTask::open(&vio_config(), &fusion).unwrap();
    let mut rig = SyntheticStereo::new();
    let mut poses = Vec::new();
    let frames = 30;
    for index in 0..frames {
        let (batch, frame) = rig.frame(index);
        let wheel = wheel(frame.stamp_ns, 0.0, 0.0);
        poses.extend(task.feed(Some(&batch), Some(&frame), Some(&wheel), None));
    }
    assert_eq!(poses.len(), frames as usize);
    let counters = task.counters();
    // Every frame after the first has a wheel twist within 0.1 s; the IMU
    // never moves, so every frame is held still.
    assert!(
        counters.fusion.velocities_used >= frames as u64 - 1,
        "{counters:?}"
    );
    assert_eq!(counters.fusion.static_holds, frames as u64, "{counters:?}");
    for pose in &poses {
        assert!(Vector3::from(pose.translation).norm() < 0.05, "{pose:?}");
        assert!(Vector3::from(pose.velocity_world_m_s).norm() < 0.05);
        assert!(!pose.on_wheels);
    }
}

#[test]
fn lost_tracking_is_bridged_on_wheel_odometry() {
    let fusion = VioFusionConfig {
        wheel_bridge: true,
        lost_min_observations: 20,
        lost_after_s: 0.3,
        recover_after_s: 0.5,
        ..VioFusionConfig::default()
    };
    let mut task = BasaltVioFusionTask::open(&vio_config(), &fusion).unwrap();
    let mut rig = SyntheticStereo::new();
    // Good frames, then the cameras see nothing for 2 s while the wheels
    // drive 1 m along x, then good frames again with the wheels stopped.
    let (good, dark) = (20i64, 40i64);
    let mut poses = Vec::new();
    for index in 0..good + dark + 30 {
        let (batch, frame) = rig.frame(index);
        let t = ((index - good).clamp(0, dark) as f64) * CAMERA_PERIOD_NS as f64 * 1e-9;
        let moving = (good..good + dark).contains(&index);
        let wheel = wheel(frame.stamp_ns, 0.5 * t, if moving { 0.5 } else { 0.0 });
        let frame = if moving { blank(&frame) } else { frame };
        poses.extend(task.feed(Some(&batch), Some(&frame), Some(&wheel), None));
    }
    let counters = task.counters();
    assert_eq!(counters.fusion.outages, 1, "{counters:?}");
    assert!(counters.fusion.lost >= 1, "{counters:?}");
    assert!(counters.fusion.wheel_poses > 10, "{counters:?}");
    // The output frame never changes.
    assert!(poses.iter().all(|pose| pose.reset_count == 0));
    let bridged: Vec<&VioPose> = poses.iter().filter(|pose| pose.on_wheels).collect();
    assert!(!bridged.is_empty());
    // On the wheels the outputs drive on; once tracking holds again the VIO
    // continues from where the wheels left the robot (it stands still).
    let last_bridged = bridged.last().unwrap();
    let after: Vec<&VioPose> = poses
        .iter()
        .filter(|pose| !pose.on_wheels && pose.stamp_ns > last_bridged.stamp_ns)
        .collect();
    assert!(
        after.len() > 5,
        "{} VIO poses after the outage",
        after.len()
    );
    let driven = Vector3::from(last_bridged.translation) - Vector3::from(bridged[0].translation);
    assert!(driven.norm() > 0.5, "drove {driven:?} on the wheels");
    // No jump where the VIO takes over. (Over seconds the synthetic rig's
    // VIO drifts on its own, outage or not, so only the hand-over is
    // checked.)
    let gap = Vector3::from(after[0].translation) - Vector3::from(last_bridged.translation);
    assert!(gap.norm() < 0.02, "VIO jumped {gap:?} after the outage");
}

#[test]
fn map_fixes_become_priors_and_a_recovery_resets_the_vio() {
    let fusion = VioFusionConfig {
        map_prior: true,
        map_recover: true,
        ..VioFusionConfig::default()
    };
    let mut task = BasaltVioFusionTask::open(&vio_config(), &fusion).unwrap();
    let mut rig = SyntheticStereo::new();
    let mut poses: Vec<VioPose> = Vec::new();
    for index in 0..40 {
        let (batch, frame) = rig.frame(index);
        // From frame 10 on, each previous pose comes back as a fix (the map
        // agrees with the VIO); frame 20 also brings one at an unknown stamp.
        let feedback = (index >= 10).then(|| {
            let last = poses.last().unwrap();
            let mut fixes = vec![OdomFix {
                stamp_ns: last.camera_stamp_ns,
                translation: last.translation,
                rotation_xyzw: last.rotation_xyzw,
            }];
            if index == 20 {
                fixes.push(OdomFix {
                    stamp_ns: 42,
                    ..fixes[0].clone()
                });
            }
            VioFeedback {
                fixes,
                recover_requests: if index >= 30 { 1 } else { 0 },
            }
        });
        poses.extend(task.feed(Some(&batch), Some(&frame), None, feedback.as_ref()));
    }
    let counters = task.counters();
    assert!(counters.fusion.priors_used >= 18, "{counters:?}");
    assert!(counters.fusion.priors_missed >= 1, "{counters:?}");
    // The request (counted once, though repeated) reset the estimator into
    // a new output frame.
    assert_eq!(counters.fusion.recoveries, 1, "{counters:?}");
    assert_eq!(counters.vio.resets, 1, "{counters:?}");
    assert!(poses.iter().any(|pose| pose.reset_count == 1));
    for pose in poses.iter().filter(|pose| pose.reset_count == 0) {
        assert!(Vector3::from(pose.translation).norm() < 0.5, "{pose:?}");
    }
}

#[test]
fn fusion_config_keys_split_and_validate() {
    use visloc_copper::tasks::{split_map_fusion_config, split_vio_fusion_config};
    let mut config = ComponentConfig::new();
    config.set("calibration", "c.json".to_string());
    config.set("wheel_bridge", 1);
    config.set("lost_min_observations", 15);
    let (vio, fusion) = split_vio_fusion_config(Some(&config)).unwrap();
    assert_eq!(vio.calibration, Some("c.json".into()));
    assert!(fusion.wheel_bridge);
    assert_eq!(fusion.lost_min_observations, 15);
    let options = fusion.options(false).unwrap();
    assert!(options.tracking.enabled());
    // (Array keys such as `imu_from_wheel_translation` come from RON; see
    // `tests/fusion_graph.ron`.)
    assert_eq!(fusion.imu_from_wheel_rotation_xyzw, [0.0, 0.0, 0.0, 1.0]);
    let mut bad = config.clone();
    bad.set("bogus", 1);
    assert!(split_vio_fusion_config(Some(&bad)).is_err());

    let mut config = ComponentConfig::new();
    config.set("map", "m".to_string());
    config.set("recover_after", 3);
    config.set("wheel_fusion", 1);
    config.set("fusion_seed_s", 3.0);
    let (localize, fusion) = split_map_fusion_config(Some(&config)).unwrap();
    assert_eq!(localize.map, Some("m".into()));
    let options = fusion.options().unwrap();
    assert_eq!(options.recover_after, 3);
    assert_eq!(options.fusion.unwrap().seed_s, 3.0);
    let bad = MapLocalizeFusionConfig {
        wheel_fusion: true,
        fusion_seed_s: Some(-1.0),
        ..MapLocalizeFusionConfig::default()
    };
    assert!(bad.options().is_err());
}

/// A stereo rig whose left camera sees the synthetic map's image, so that
/// map localization finds it at the map origin.
struct MapStereo {
    left: GrayImage16,
    right: GrayImage16,
    next_imu_ns: i64,
}

impl MapStereo {
    fn new() -> Self {
        let left = map_image();
        let right = shift_horizontally(&left, MAP_WIDTH, MAP_HEIGHT, 12);
        Self {
            left: GrayImage16::from_mono8(MAP_WIDTH as u32, MAP_HEIGHT as u32, &left),
            right: GrayImage16::from_mono8(MAP_WIDTH as u32, MAP_HEIGHT as u32, &right),
            next_imu_ns: START_NS - 100 * IMU_PERIOD_NS,
        }
    }

    fn frame(&mut self, index: i64) -> (ImuBatch, CameraFrame, WheelOdometry) {
        let stamp_ns = START_NS + index * CAMERA_PERIOD_NS;
        let mut samples = Vec::new();
        while self.next_imu_ns <= stamp_ns {
            samples.push(visloc_copper::msgs::ImuMeasurement::new(
                self.next_imu_ns,
                [0.0; 3],
                [9.81, 0.0, 0.0],
            ));
            self.next_imu_ns += IMU_PERIOD_NS;
        }
        let frame = CameraFrame {
            stamp_ns,
            left: self.left.clone(),
            right: Some(self.right.clone()),
        };
        (ImuBatch { samples }, frame, wheel(stamp_ns, 0.0, 0.0))
    }
}

#[test]
fn map_localization_sends_its_fixes_back_to_the_vio() {
    let dir = tempfile::tempdir().unwrap();
    let map_dir = dir.path().join("map");
    write_basalt_map(&map_dir);
    let fusion = VioFusionConfig {
        map_prior: true,
        wheel_velocity: true,
        ..VioFusionConfig::default()
    };
    let mut vio = BasaltVioFusionTask::open(&vio_config(), &fusion).unwrap();
    let mut localize = MapLocalizeFusionTask::open(
        &MapLocalizeConfig {
            map: Some(map_dir),
            ..MapLocalizeConfig::default()
        },
        &MapLocalizeFusionConfig {
            wheel_fusion: true,
            ..MapLocalizeFusionConfig::default()
        },
    )
    .unwrap();
    let mut rig = MapStereo::new();
    let channel = "fusion-test-direct";
    let mut map_poses = Vec::new();
    let mut fixes_sent = 0;
    for index in 0..40 {
        let (batch, frame, wheel) = rig.frame(index);
        let feedback = feedback::receive(channel);
        let pose = vio.feed(Some(&batch), Some(&frame), Some(&wheel), feedback.as_ref());
        let (map_pose, feedback) = localize.feed(Some(&frame), pose.as_ref(), Some(&wheel));
        map_poses.extend(map_pose);
        if let Some(feedback) = feedback {
            fixes_sent += feedback.fixes.len();
            feedback::send(channel, feedback);
        }
    }
    assert!(fixes_sent >= 5, "{fixes_sent} fixes sent back");
    let counters = vio.counters();
    assert!(counters.fusion.priors_used >= 5, "{counters:?}");
    assert!(!map_poses.is_empty());
    // The camera stands at the map origin.
    for pose in &map_poses {
        assert!(Vector3::from(pose.translation).norm() < 0.05, "{pose:?}");
    }
}

/// One cycle at the collector: the VIO pose, the map pose, the feedback.
type CycleOutputs = (Option<VioPose>, Option<MapPose>, Option<VioFeedback>);

static OUTPUTS: Mutex<Vec<CycleOutputs>> = Mutex::new(Vec::new());

#[derive(Reflect)]
#[reflect(from_reflect = false)]
pub struct MapStereoRig {
    #[reflect(ignore)]
    rig: MapStereo,
    next: i64,
}

impl Freezable for MapStereoRig {}

impl CuSrcTask for MapStereoRig {
    type Resources<'r> = ();
    type Output<'m> = output_msg!(ImuBatch, CameraFrame, WheelOdometry);

    fn new(_config: Option<&ComponentConfig>, _resources: ()) -> CuResult<Self> {
        Ok(Self {
            rig: MapStereo::new(),
            next: 0,
        })
    }

    fn process(&mut self, _ctx: &CuContext, output: &mut Self::Output<'_>) -> CuResult<()> {
        let (imu, camera, wheel) = output;
        let (batch, frame, odometry) = self.rig.frame(self.next);
        self.next += 1;
        imu.set_payload(batch);
        camera.set_payload(frame);
        wheel.set_payload(odometry);
        Ok(())
    }
}

#[derive(Reflect)]
pub struct Collector;

impl Freezable for Collector {}

impl CuSinkTask for Collector {
    type Resources<'r> = ();
    type Input<'m> = input_msg!('m, VioPose, MapPose, VioFeedback);

    fn new(_config: Option<&ComponentConfig>, _resources: ()) -> CuResult<Self> {
        Ok(Self)
    }

    fn process(&mut self, _ctx: &CuContext, input: &Self::Input<'_>) -> CuResult<()> {
        let (vio, map, feedback) = *input;
        OUTPUTS.lock().unwrap().push((
            vio.payload().cloned(),
            map.payload().cloned(),
            feedback.payload().cloned(),
        ));
        Ok(())
    }
}

#[copper_runtime(config = "tests/fusion_graph.ron")]
struct FusionApp {}

#[test]
fn copper_graph_closes_the_map_feedback_loop() {
    let dir = tempfile::tempdir().unwrap();
    let map_dir = dir.path().join("map");
    write_basalt_map(&map_dir);
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fusion_graph.ron");
    let mut config = read_configuration(path).unwrap();
    {
        let graph = config.get_graph_mut(None).unwrap();
        let vio = graph.get_node_id_by_name("vio").unwrap();
        let node = graph.get_node_mut(vio).unwrap();
        node.set_param(
            "calibration",
            euroc_calibration_path().display().to_string(),
        );
        node.set_param("config", euroc_config_path().display().to_string());
        let localize = graph.get_node_id_by_name("localize").unwrap();
        graph
            .get_node_mut(localize)
            .unwrap()
            .set_param("map", map_dir.display().to_string());
    }
    let mut app = FusionApp::builder()
        .with_config(config)
        .with_log_path(dir.path().join("fusion.copper"), Some(32 * 1024 * 1024))
        .unwrap()
        .build()
        .unwrap()
        .start()
        .unwrap();
    let cycles = 40;
    for _ in 0..cycles {
        app.run_one_iteration().unwrap();
    }
    drop(app.stop().unwrap());
    let outputs = OUTPUTS.lock().unwrap().clone();
    assert_eq!(outputs.len(), cycles);
    // The VIO received the fixes through the loop, a cycle after map
    // localization sent them.
    let fed_back: usize = outputs
        .iter()
        .filter_map(|(_, _, feedback)| feedback.as_ref())
        .map(|feedback| feedback.fixes.len())
        .sum();
    assert!(fed_back >= 3, "{fed_back} fixes fed back");
    for (vio, map, _) in &outputs {
        let vio = vio.as_ref().unwrap();
        assert_eq!(vio.reset_count, 0);
        if let Some(map) = map {
            assert!(Vector3::from(map.translation).norm() < 0.05, "{map:?}");
        }
    }
}
