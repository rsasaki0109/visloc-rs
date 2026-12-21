//! Copper-independent Basalt VIO core of [`crate::tasks::BasaltVioTask`].
//!
//! Builds [`BasaltVioEstimatorAdapter`] exactly as `ros2/visloc-ros2`'s
//! `VioCore` (and `examples/basalt_euroc_online_slam_demo.rs`) does: the same
//! calibration / config JSON contracts and the same urgent-keyframe defaults,
//! and it runs the lean path (`process_without_marg_data_no_trace`), which
//! the adapter documents as numerically identical to the MargData-retaining
//! path for the trajectory. With [`VioOptions::retain_marg_data`] (the
//! online mapper's input) it runs the retaining path with lean MargData
//! instead, as the online SLAM demo does, and returns each frame's mapper
//! packet.

use nalgebra::Vector3;
use serde_json::json;
use visloc_basalt::{
    config::BasaltConfig, vio::MargData, BasaltAdapterOutput, BasaltCalibration,
    BasaltVioEstimatorAdapter, EurocSensorFrame,
};

use crate::msgs::VioPose;
use crate::sync::SensorPacket;

/// Options layered on top of the Basalt JSON config.
#[derive(Clone, Debug)]
pub struct VioOptions {
    /// Keep the online demo's default urgent-keyframe spacing (config values
    /// win).
    pub urgent_keyframes: bool,
    /// Seed KLT with the IMU rotation (`config.optical_flow_imu_seed_rotation`).
    pub imu_seed_klt: bool,
    /// Overrides `config.vio_max_iterations` (LM iterations per frame).
    pub max_iterations: Option<u32>,
    /// Monocular-inertial VIO on one camera of the calibration; `None` is
    /// stereo.
    pub mono_camera: Option<usize>,
    /// Keep the marginalized keyframes' MargData and return it as mapper
    /// packets ([`VioCore::process`]); needed by the online mapper.
    pub retain_marg_data: bool,
}

impl Default for VioOptions {
    fn default() -> Self {
        Self {
            urgent_keyframes: true,
            imu_seed_klt: false,
            max_iterations: None,
            mono_camera: None,
            retain_marg_data: false,
        }
    }
}

/// The calibration and config, parsed once; [`VioCore`]s are built from it.
#[derive(Clone, Debug)]
pub struct VioSetup {
    pub calibration: BasaltCalibration,
    pub config: BasaltConfig,
    pub mono: bool,
    /// See [`VioOptions::retain_marg_data`].
    pub retain_marg_data: bool,
}

impl VioSetup {
    /// From the contents of Basalt's calibration JSON (`{"value0": {...}}`)
    /// and VIO config JSON.
    pub fn from_json(
        calibration_json: &str,
        config_json: &str,
        options: &VioOptions,
    ) -> Result<Self, String> {
        let calibration = BasaltCalibration::from_json_str(calibration_json)
            .map_err(|error| format!("calibration JSON: {error}"))?;
        let calibration = match options.mono_camera {
            Some(index) => calibration
                .select_camera(index)
                .map_err(|error| format!("mono_camera {index}: {error}"))?,
            None => calibration,
        };
        if options.mono_camera.is_none()
            && (calibration.cameras.len() < 2 || calibration.resolutions.len() < 2)
        {
            return Err(format!(
                "stereo VIO needs two cameras in the calibration, found {}",
                calibration.cameras.len()
            ));
        }
        let mut config = BasaltConfig::from_json(config_json)
            .map_err(|error| format!("config JSON: {error:?}"))?;
        if options.imu_seed_klt {
            config.values.insert(
                "config.optical_flow_imu_seed_rotation".to_string(),
                json!(true),
            );
        }
        if let Some(iterations) = options.max_iterations {
            config
                .values
                .insert("config.vio_max_iterations".to_string(), json!(iterations));
        }
        if options.urgent_keyframes {
            for (key, value) in [
                ("config.vio_urgent_kf_keypoints_thresh", json!(0.5)),
                ("config.vio_urgent_min_frames_after_kf", json!(2)),
            ] {
                config.values.entry(key.to_string()).or_insert(value);
            }
        }
        Ok(Self {
            calibration,
            config,
            mono: options.mono_camera.is_some(),
            retain_marg_data: options.retain_marg_data,
        })
    }

    /// From the two JSON files on disk.
    pub fn from_files(
        calibration_path: &std::path::Path,
        config_path: &std::path::Path,
        options: &VioOptions,
    ) -> Result<Self, String> {
        let read = |path: &std::path::Path| {
            std::fs::read_to_string(path)
                .map_err(|error| format!("reading {}: {error}", path.display()))
        };
        Self::from_json(&read(calibration_path)?, &read(config_path)?, options)
    }

    pub const fn cam_time_offset_ns(&self) -> i64 {
        self.calibration.cam_time_offset_ns
    }

    /// Builds the estimator; with `retain_marg_data` its MargData path uses
    /// the compact LM variant (`set_lean_marg_data(true)`), the online
    /// demo's default.
    fn build_adapter(&self) -> Result<BasaltVioEstimatorAdapter, String> {
        let mut adapter = BasaltVioEstimatorAdapter::from_config(&self.calibration, &self.config)
            .map_err(|error| error.to_string())?;
        if self.retain_marg_data {
            adapter.estimator.set_lean_marg_data(true);
        }
        Ok(adapter)
    }
}

/// Error from one VIO step. With `needs_reset` the estimator must be
/// rebuilt ([`VioCore::reset`]); otherwise the frame was skipped.
#[derive(Debug, Clone)]
pub struct VioError {
    pub message: String,
    pub needs_reset: bool,
}

impl std::fmt::Display for VioError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for VioError {}

/// The estimator itself.
pub struct VioCore {
    setup: VioSetup,
    adapter: BasaltVioEstimatorAdapter,
    next_frame_id: u64,
    reset_count: u32,
}

impl VioCore {
    pub fn new(setup: VioSetup) -> Result<Self, String> {
        let adapter = setup
            .build_adapter()
            .map_err(|error| format!("estimator setup: {error}"))?;
        Ok(Self {
            setup,
            adapter,
            next_frame_id: 0,
            reset_count: 0,
        })
    }

    pub const fn setup(&self) -> &VioSetup {
        &self.setup
    }

    /// Drops all estimator state; the next frame re-initializes from IMU.
    pub fn reset(&mut self) -> Result<(), String> {
        self.adapter = self
            .setup
            .build_adapter()
            .map_err(|error| format!("estimator reset: {error}"))?;
        self.next_frame_id = 0;
        self.reset_count += 1;
        Ok(())
    }

    /// Runs one frame through frontend + estimator. The second value is the
    /// frame's mapper packet (the MargData of the keyframes it
    /// marginalized), only with [`VioOptions::retain_marg_data`].
    pub fn process(
        &mut self,
        packet: SensorPacket,
    ) -> Result<(VioPose, Option<MargData>), VioError> {
        self.check_frame(&packet)?;
        let frame_id = self.next_frame_id;
        let camera_stamp_ns = packet.camera_stamp_ns;
        let frame = EurocSensorFrame {
            frame_id,
            timestamp_ns: packet.stamp_ns,
            cam0: packet.left,
            cam1: if self.setup.mono { None } else { packet.right },
            cam0_path: Default::default(),
            cam1_path: None,
            imu: packet.imu,
            initialization_imu: packet.initialization_imu,
        };
        let stamp_ns = frame.timestamp_ns;
        let output = if self.setup.retain_marg_data {
            self.adapter.process(frame)
        } else {
            self.adapter.process_without_marg_data_no_trace(frame)
        }
        .map_err(|error| VioError {
            message: format!("Basalt VIO: {error}"),
            needs_reset: true,
        })?;
        self.next_frame_id += 1;
        let pose = pose_from_output(
            frame_id,
            stamp_ns,
            camera_stamp_ns,
            self.reset_count,
            &output,
        );
        let marg_data = output.estimator.marg_data;
        Ok((pose, marg_data.is_mapper_packet().then_some(marg_data)))
    }

    /// Queues a factor from outside the VIO (a map prior, a wheel
    /// velocity) on an estimate's frame ([`VioPose::frame_id`]); it enters
    /// the solves while that frame is in the window.
    pub fn add_external_factor(&mut self, factor: visloc_basalt::vio::ExternalFactor) {
        self.adapter.estimator.add_external_factor(factor);
    }

    fn check_frame(&self, packet: &SensorPacket) -> Result<(), VioError> {
        if !self.setup.mono && packet.right.is_none() {
            return Err(VioError {
                message: "stereo VIO got a frame without a right image".into(),
                needs_reset: false,
            });
        }
        let images = std::iter::once(&packet.left).chain(if self.setup.mono {
            None
        } else {
            packet.right.as_ref()
        });
        for (index, image) in images.enumerate() {
            if let Some((width, height)) = self.setup.calibration.resolutions.get(index) {
                let expected = (*width as usize, *height as usize);
                let actual = (image.width(), image.height());
                if actual != expected {
                    return Err(VioError {
                        message: format!(
                            "cam{index} image is {}x{}, calibration expects {}x{}",
                            actual.0, actual.1, expected.0, expected.1
                        ),
                        needs_reset: false,
                    });
                }
            }
        }
        Ok(())
    }
}

fn pose_from_output(
    frame_id: u64,
    stamp_ns: i64,
    camera_stamp_ns: i64,
    reset_count: u32,
    output: &BasaltAdapterOutput,
) -> VioPose {
    let state = &output.estimator.state;
    let rotation = state.imu_to_world.rotation.quaternion();
    let array = |v: &Vector3<f64>| [v.x, v.y, v.z];
    VioPose {
        frame_id,
        stamp_ns,
        camera_stamp_ns,
        translation: array(&state.imu_to_world.translation),
        rotation_xyzw: [rotation.i, rotation.j, rotation.k, rotation.w],
        velocity_world_m_s: array(&state.velocity_world_m_s),
        gyro_bias_rad_s: array(&state.gyro_bias_rad_s),
        accel_bias_m_s2: array(&state.accel_bias_m_s2),
        is_keyframe: output.estimator.is_keyframe,
        observation_count: output.tracks.observations.len() as u32,
        reset_count,
        on_wheels: false,
    }
}
