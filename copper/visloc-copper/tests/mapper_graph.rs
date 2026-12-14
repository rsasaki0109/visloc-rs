//! The VIO + online mapper task: inside a real Copper runtime (synthetic
//! static stereo rig -> `BasaltVioMapperTask` -> a collecting sink, from
//! `tests/mapper_graph.ron`), and against the plain VIO task.

mod common;

use std::sync::Mutex;

use common::*;
use cu29::prelude::*;
use visloc_copper::msgs::{CameraFrame, ImuBatch, MapPose, VioPose};
use visloc_copper::tasks::{BasaltVioConfig, BasaltVioMapperTask, BasaltVioTask, MapperConfig};

static OUTPUTS: Mutex<Vec<(Option<VioPose>, Option<MapPose>)>> = Mutex::new(Vec::new());

#[derive(Reflect)]
#[reflect(from_reflect = false)]
pub struct SyntheticRig {
    #[reflect(ignore)]
    rig: SyntheticStereo,
    next: i64,
}

impl Freezable for SyntheticRig {}

impl CuSrcTask for SyntheticRig {
    type Resources<'r> = ();
    type Output<'m> = output_msg!(ImuBatch, CameraFrame);

    fn new(_config: Option<&ComponentConfig>, _resources: ()) -> CuResult<Self> {
        Ok(Self {
            rig: SyntheticStereo::new(),
            next: 0,
        })
    }

    fn process(&mut self, _ctx: &CuContext, output: &mut Self::Output<'_>) -> CuResult<()> {
        let (imu, camera) = output;
        let (batch, frame) = self.rig.frame(self.next);
        self.next += 1;
        imu.set_payload(batch);
        camera.set_payload(frame);
        Ok(())
    }
}

#[derive(Reflect)]
pub struct PoseCollector;

impl Freezable for PoseCollector {}

impl CuSinkTask for PoseCollector {
    type Resources<'r> = ();
    type Input<'m> = input_msg!('m, VioPose, MapPose);

    fn new(_config: Option<&ComponentConfig>, _resources: ()) -> CuResult<Self> {
        Ok(Self)
    }

    fn process(&mut self, _ctx: &CuContext, input: &Self::Input<'_>) -> CuResult<()> {
        let (vio, map) = *input;
        OUTPUTS
            .lock()
            .unwrap()
            .push((vio.payload().cloned(), map.payload().cloned()));
        Ok(())
    }
}

#[copper_runtime(config = "tests/mapper_graph.ron")]
struct MapperApp {}

fn keyframe_heavy_config(dir: &std::path::Path) -> std::path::PathBuf {
    let path = dir.join("config.json");
    std::fs::write(&path, keyframe_every_frame_config_json()).unwrap();
    path
}

#[test]
fn copper_graph_runs_vio_with_the_online_mapper() {
    let dir = tempfile::tempdir().unwrap();
    let trajectory = dir.path().join("trajectory_map.tum");
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/mapper_graph.ron");
    let mut config = read_configuration(path).unwrap();
    {
        let graph = config.get_graph_mut(None).unwrap();
        let slam = graph.get_node_id_by_name("slam").unwrap();
        let node = graph.get_node_mut(slam).unwrap();
        node.set_param(
            "calibration",
            euroc_calibration_path().display().to_string(),
        );
        node.set_param(
            "config",
            keyframe_heavy_config(dir.path()).display().to_string(),
        );
        node.set_param("mapper_optimize_every_k", 10);
        node.set_param("mapper_trajectory_out", trajectory.display().to_string());
    }
    let mut app = MapperApp::builder()
        .with_config(config)
        .with_log_path(dir.path().join("mapper.copper"), Some(32 * 1024 * 1024))
        .unwrap()
        .build()
        .unwrap()
        .start()
        .unwrap();
    let cycles = 60;
    for _ in 0..cycles {
        app.run_one_iteration().unwrap();
    }
    // Stopping runs the final optimization and writes the trajectory.
    drop(app.stop().unwrap());

    let outputs = OUTPUTS.lock().unwrap().clone();
    assert_eq!(outputs.len(), cycles);
    for (index, (vio, map)) in outputs.iter().enumerate() {
        let (vio, map) = (vio.as_ref().unwrap(), map.as_ref().unwrap());
        assert_eq!(vio.frame_id, index as u64);
        assert_eq!(map.stamp_ns, vio.camera_stamp_ns);
        assert!(map.translation.iter().all(|v| v.is_finite()));
        // A static rig stays near the origin in the map frame too.
        // The keyframe-every-frame config drifts (as in the ROS 2 node's
        // test), but stays bounded.
        assert!(nalgebra::Vector3::from(map.translation).norm() < 5.0);
        if map.seconds_since_fix.is_infinite() {
            // No correction yet: the map frame is the odometry frame.
            assert_eq!(map.translation, vio.translation);
        }
    }
    // The mapper optimized keyframes during the run.
    let corrected = outputs
        .iter()
        .filter(|(_, map)| map.as_ref().unwrap().seconds_since_fix.is_finite())
        .count();
    assert!(
        corrected > 0,
        "no map -> odom correction in {cycles} frames"
    );
    let lines = std::fs::read_to_string(&trajectory).unwrap();
    let lines: Vec<&str> = lines.lines().filter(|l| !l.starts_with('#')).collect();
    assert_eq!(lines.len(), cycles, "one corrected pose per VIO frame");
    let first: Vec<f64> = lines[0]
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect();
    assert_eq!(first.len(), 8);
    assert!((first[0] - START_NS as f64 * 1e-9).abs() < 1e-6);
}

#[test]
fn mapper_task_keeps_the_vio_trajectory_and_feeds_the_mapper() {
    let dir = tempfile::tempdir().unwrap();
    let vio_config = BasaltVioConfig {
        calibration: Some(euroc_calibration_path()),
        config: Some(keyframe_heavy_config(dir.path())),
        ..BasaltVioConfig::default()
    };
    let frames = 50;
    let mut plain_task = {
        let mut config = ComponentConfig::new();
        config.set(
            "calibration",
            euroc_calibration_path().display().to_string(),
        );
        config.set(
            "config",
            vio_config.config.as_ref().unwrap().display().to_string(),
        );
        <BasaltVioTask as CuTask>::new(Some(&config), ()).unwrap()
    };
    let mut mapper_task = BasaltVioMapperTask::open(&vio_config, &MapperConfig::default()).unwrap();
    let mut rig = SyntheticStereo::new();
    let mut expected = Vec::new();
    let mut actual = Vec::new();
    for index in 0..frames {
        let (batch, frame) = rig.frame(index);
        expected.extend(plain_task.feed(Some(&batch), Some(&frame)));
        actual.extend(mapper_task.feed(Some(&batch), Some(&frame)).unwrap());
    }
    assert_eq!(expected.len(), frames as usize);
    // Retaining MargData leaves the VIO trajectory unchanged.
    let vio: Vec<VioPose> = actual.iter().map(|(vio, _)| vio.clone()).collect();
    assert_eq!(vio, expected);
    let finished = mapper_task.finish().unwrap().unwrap();
    let counters = mapper_task.counters();
    assert!(counters.vio.poses == frames as u64, "{counters:?}");
    assert_eq!(finished.trajectory.len(), frames as usize);
    assert!(finished.keyframe_count > 0);
    // Finishing twice is a no-op.
    assert!(mapper_task.finish().is_none());
}

#[test]
fn mapper_config_splits_vio_and_mapper_keys() {
    use visloc_copper::tasks::split_mapper_config;
    let mut config = ComponentConfig::new();
    config.set("calibration", "c.json".to_string());
    config.set("threaded", 1);
    config.set("mapper_queue", 8);
    config.set("mapper_trajectory_out", "t.tum".to_string());
    let (vio, mapper) = split_mapper_config(Some(&config)).unwrap();
    assert_eq!(vio.calibration, Some("c.json".into()));
    assert!(vio.threaded);
    assert_eq!(mapper.options().queue_capacity, 8);
    assert_eq!(mapper.mapper_trajectory_out, Some("t.tum".into()));
    // Unknown keys are still rejected, on either side.
    for key in ["bogus", "mapper_bogus"] {
        let mut bad = config.clone();
        bad.set(key, 1);
        assert!(split_mapper_config(Some(&bad)).is_err(), "{key}");
    }
}
