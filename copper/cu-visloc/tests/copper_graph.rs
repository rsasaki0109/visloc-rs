//! The Basalt VIO task inside a real Copper runtime: a synthetic static
//! stereo rig -> `BasaltVioTask` -> a collecting sink, built by
//! `#[copper_runtime]` from `tests/vio_graph.ron`.

mod common;

use std::sync::Mutex;

use common::*;
use cu29::prelude::*;
use cu_visloc::msgs::{CameraFrame, ImuBatch, VioPose};
use cu_visloc::pipeline::{Overload, ThreadedVio, VioEvent};
use cu_visloc::tasks::{BasaltVioConfig, BasaltVioTask};

static POSES: Mutex<Vec<VioPose>> = Mutex::new(Vec::new());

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
    type Input<'m> = input_msg!(VioPose);

    fn new(_config: Option<&ComponentConfig>, _resources: ()) -> CuResult<Self> {
        Ok(Self)
    }

    fn process(&mut self, _ctx: &CuContext, input: &Self::Input<'_>) -> CuResult<()> {
        if let Some(pose) = input.payload() {
            POSES.lock().unwrap().push(pose.clone());
        }
        Ok(())
    }
}

#[copper_runtime(config = "tests/vio_graph.ron")]
struct VioApp {}

fn graph_config() -> CuConfig {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/vio_graph.ron");
    let mut config = read_configuration(path).unwrap();
    let graph = config.get_graph_mut(None).unwrap();
    let vio = graph.get_node_id_by_name("vio").unwrap();
    let node = graph.get_node_mut(vio).unwrap();
    node.set_param(
        "calibration",
        euroc_calibration_path().display().to_string(),
    );
    node.set_param("config", euroc_config_path().display().to_string());
    config
}

fn assert_static_rig_trajectory(poses: &[VioPose]) {
    for (index, pose) in poses.iter().enumerate() {
        assert_eq!(pose.frame_id, index as u64);
        assert_eq!(
            pose.camera_stamp_ns,
            START_NS + index as i64 * CAMERA_PERIOD_NS
        );
        let t = nalgebra::Vector3::from(pose.translation);
        assert!(t.iter().all(|v| v.is_finite()));
        // A static rig must not drift far in 1.5 s.
        assert!(t.norm() < 0.5, "frame {index}: drift {t:?}");
        assert_eq!(pose.reset_count, 0);
    }
    assert!(poses.iter().any(|pose| pose.observation_count > 20));
    // Gravity alignment from the IMU: body +x (measured specific force)
    // maps to world +z.
    let up = poses.last().unwrap().rotation() * nalgebra::Vector3::x();
    assert!(up.z > 0.99, "body x should point up, got {up:?}");
}

#[test]
fn copper_graph_runs_basalt_vio_on_a_static_synthetic_rig() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = VioApp::builder()
        .with_config(graph_config())
        .with_log_path(dir.path().join("vio.copper"), Some(32 * 1024 * 1024))
        .unwrap()
        .build()
        .unwrap()
        .start()
        .unwrap();
    let cycles = 30;
    for _ in 0..cycles {
        app.run_one_iteration().unwrap();
    }
    drop(app.stop().unwrap());
    let poses = POSES.lock().unwrap().clone();
    // Each cycle's IMU batch reaches the frame stamp, so every frame is
    // estimated in the cycle it arrives.
    assert_eq!(poses.len(), cycles);
    assert_static_rig_trajectory(&poses);
}

#[test]
fn a_lossless_threaded_estimator_matches_inline() {
    let config = BasaltVioConfig {
        calibration: Some(euroc_calibration_path()),
        config: Some(euroc_config_path()),
        // The pushes wait while the worker catches up.
        lossless: true,
        ..BasaltVioConfig::default()
    };
    let frames = 20;
    let poses = |events: Vec<VioEvent>| -> Vec<VioPose> {
        events
            .into_iter()
            .map(|event| match event {
                VioEvent::Pose(pose) => pose,
                other => panic!("unexpected {other:?}"),
            })
            .collect()
    };
    let mut rig = SyntheticStereo::new();
    let mut inline = config.build_pipeline().unwrap();
    let mut inline_events = Vec::new();
    for index in 0..frames {
        let (batch, frame) = rig.frame(index);
        for sample in &batch.samples {
            inline.push_imu(sample.to_basalt().unwrap());
        }
        inline.push_frame(
            frame.stamp_ns,
            frame.left.to_basalt().unwrap(),
            frame.right.map(|right| right.to_basalt().unwrap()),
        );
        inline_events.extend(inline.step());
    }
    let mut rig = SyntheticStereo::new();
    let mut threaded =
        ThreadedVio::spawn(config.build_pipeline().unwrap(), config.overload()).unwrap();
    let mut threaded_events = Vec::new();
    for index in 0..frames {
        let (batch, frame) = rig.frame(index);
        threaded.push_imu(
            batch
                .samples
                .iter()
                .map(|s| s.to_basalt().unwrap())
                .collect(),
        );
        threaded.push_frame(
            frame.stamp_ns,
            frame.left.to_basalt().unwrap(),
            frame.right.map(|right| right.to_basalt().unwrap()),
        );
        threaded_events.extend(threaded.drain());
    }
    threaded_events.extend(threaded.finish());
    let inline = poses(inline_events);
    assert_eq!(inline.len(), frames as usize);
    assert_static_rig_trajectory(&inline);
    assert_eq!(poses(threaded_events), inline);
}

fn threaded_task(lossless: bool) -> BasaltVioTask {
    let mut config = ComponentConfig::new();
    config.set(
        "calibration",
        euroc_calibration_path().display().to_string(),
    );
    config.set("config", euroc_config_path().display().to_string());
    config.set("threaded", 1);
    config.set("lossless", u8::from(lossless));
    <BasaltVioTask as CuTask>::new(Some(&config), ()).unwrap()
}

/// Frames fed faster than the estimator runs: a live task skips to the
/// newest ones, a lossless one waits and estimates them all.
#[test]
fn an_overloaded_task_skips_frames_only_when_live() {
    let frames = 40;
    for lossless in [false, true] {
        let mut task = threaded_task(lossless);
        let mut rig = SyntheticStereo::new();
        let mut poses = Vec::new();
        let mut last_ns = 0;
        for index in 0..frames {
            let (batch, frame) = rig.frame(index);
            last_ns = frame.stamp_ns;
            poses.extend(task.feed(Some(&batch), Some(&frame)));
            // Ten frames ahead of the estimator, however slow it is here. A
            // lossless task sees to that itself.
            while !lossless
                && index >= 10
                && poses.last().map_or(0, |p: &VioPose| p.camera_stamp_ns)
                    < last_ns - 10 * CAMERA_PERIOD_NS
            {
                std::thread::sleep(std::time::Duration::from_millis(1));
                poses.extend(task.feed(None, None));
            }
        }
        poses.extend(task.flush());
        let counters = task.counters();
        assert_eq!(counters.poses, poses.len() as u64);
        assert_eq!(
            counters.poses + counters.frames_dropped,
            frames as u64,
            "lossless {lossless}: {counters:?}"
        );
        assert_eq!((counters.poses_dropped, counters.resets), (0, 0));
        assert!(poses.windows(2).all(|w| w[0].stamp_ns < w[1].stamp_ns));
        // Either way it ends at the newest frame.
        assert_eq!(poses.last().unwrap().camera_stamp_ns, last_ns);
        if lossless {
            // The feeding waited, rather than frames piling up: at most four
            // are queued, taken by the worker and finished but not output.
            assert!(
                counters.max_pose_age_ns <= 16 * CAMERA_PERIOD_NS,
                "{counters:?}"
            );
            assert_static_rig_trajectory(&poses);
            assert_eq!(counters.frames_dropped, 0);
        } else {
            assert!(counters.frames_dropped > 0);
        }
        // Feeding a stopped task is harmless.
        let (batch, frame) = rig.frame(frames);
        assert!(task.feed(Some(&batch), Some(&frame)).is_none());
    }
}

/// Several frames released together by a late IMU batch are all estimated
/// when the worker was idle: there was time for them.
#[test]
fn a_late_imu_batch_does_not_drop_frames_of_an_idle_estimator() {
    let config = BasaltVioConfig {
        calibration: Some(euroc_calibration_path()),
        config: Some(euroc_config_path()),
        ..BasaltVioConfig::default()
    };
    assert!(matches!(config.overload(), Overload::SkipToNewest { .. }));
    let mut vio = ThreadedVio::spawn(config.build_pipeline().unwrap(), config.overload()).unwrap();
    let mut rig = SyntheticStereo::new();
    let mut late = Vec::new();
    for index in 0..3 {
        let (batch, frame) = rig.frame(index);
        late.extend(batch.samples.iter().map(|s| s.to_basalt().unwrap()));
        vio.push_frame(
            frame.stamp_ns,
            frame.left.to_basalt().unwrap(),
            frame.right.map(|right| right.to_basalt().unwrap()),
        );
    }
    vio.push_imu(late);
    let events = vio.finish();
    assert_eq!(events.len(), 3, "{events:?}");
    assert_eq!(vio.stats().frames_dropped, 0);
}
