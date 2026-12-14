//! The map-feedback rig shared by the fusion tests: a stereo rig whose left
//! camera sees the synthetic map's image, its Copper source, a collecting
//! sink and `tests/fusion_graph.ron` with its paths filled in.

use std::sync::Mutex;

use cu29::prelude::*;
use visloc_copper::msgs::{
    CameraFrame, GrayImage16, ImuBatch, MapPose, VioFeedback, VioPose, WheelOdometry,
};

use super::*;

/// A wheel reading at `stamp_ns`: the body at `x` on the odometry's x axis,
/// moving along it at `speed`.
pub fn wheel(stamp_ns: i64, x: f64, speed: f64) -> WheelOdometry {
    WheelOdometry {
        stamp_ns,
        translation: [x, 0.0, 0.0],
        rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
        linear_velocity_m_s: [speed, 0.0, 0.0],
        angular_velocity_rad_s: [0.0; 3],
    }
}

/// A stereo rig whose left camera sees the synthetic map's image, so that
/// map localization finds it at the map origin.
pub struct MapStereo {
    left: GrayImage16,
    right: GrayImage16,
    next_imu_ns: i64,
}

impl MapStereo {
    pub fn new() -> Self {
        let left = map_image();
        let right = shift_horizontally(&left, MAP_WIDTH, MAP_HEIGHT, 12);
        Self {
            left: GrayImage16::from_mono8(MAP_WIDTH as u32, MAP_HEIGHT as u32, &left),
            right: GrayImage16::from_mono8(MAP_WIDTH as u32, MAP_HEIGHT as u32, &right),
            next_imu_ns: START_NS - 100 * IMU_PERIOD_NS,
        }
    }

    pub fn frame(&mut self, index: i64) -> (ImuBatch, CameraFrame, WheelOdometry) {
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

/// One cycle at the collector: the VIO pose, the map pose, the feedback.
pub type CycleOutputs = (Option<VioPose>, Option<MapPose>, Option<VioFeedback>);

pub static OUTPUTS: Mutex<Vec<CycleOutputs>> = Mutex::new(Vec::new());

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

/// `tests/fusion_graph.ron` with the calibration, the VIO config and the
/// map filled in.
pub fn fusion_graph_config(map_dir: &std::path::Path) -> CuConfig {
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
    config
}
