//! The Basalt VIO task inside a real Copper runtime: a synthetic static
//! stereo rig -> `BasaltVioTask` -> a collecting sink, built by
//! `#[copper_runtime]` from `sim.ron`.

mod rig;

use std::sync::Mutex;

use cu29::prelude::*;
use cu_visloc::msgs::{CameraFrame, ImuBatch, VioPose};
use rig::*;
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

#[copper_runtime(config = "sim.ron")]
struct VioApp {}

fn graph_config() -> CuConfig {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/sim.ron");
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

fn simulate(cycles: usize) -> Vec<VioPose> {
    let dir = tempfile::tempdir().unwrap();
    let mut app = VioApp::builder()
        .with_config(graph_config())
        .with_log_path(dir.path().join("vio.copper"), Some(32 * 1024 * 1024))
        .unwrap()
        .build()
        .unwrap()
        .start()
        .unwrap();

    for _ in 0..cycles {
        app.run_one_iteration().unwrap();
    }
    drop(app.stop().unwrap());
    std::mem::take(&mut *POSES.lock().unwrap())
}

fn main() {
    println!("Simulating a stationary stereo rig at 20 Hz with a 200 Hz IMU");
    let poses = simulate(30);
    assert_eq!(poses.len(), 30, "expected one pose per stereo frame");
    for pose in poses {
        println!(
            "Frame {:02} | {:3} observations | position (m) {:.5?}",
            pose.frame_id, pose.observation_count, pose.translation
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cu_visloc::pipeline::{ThreadedVio, VioEvent};
    use cu_visloc::tasks::BasaltVioConfig;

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
        let cycles = 30;
        let poses = simulate(cycles);
        // Each cycle's IMU batch reaches the frame stamp, so every frame is
        // estimated in the cycle it arrives.
        assert_eq!(poses.len(), cycles);
        assert_static_rig_trajectory(&poses);
    }

    #[test]
    fn threaded_estimator_matches_inline() {
        let config = BasaltVioConfig {
            calibration: Some(euroc_calibration_path()),
            config: Some(euroc_config_path()),
            // No frame may be dropped while the worker catches up.
            max_queued_frames: 64,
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
        let mut threaded = ThreadedVio::spawn(config.build_pipeline().unwrap()).unwrap();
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
}
