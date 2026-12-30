//! Transport-agnostic Basalt VIO core of `visloc_vio_node`.
//!
//! Wraps [`BasaltVioEstimatorAdapter`] exactly as
//! `examples/basalt_euroc_online_slam_demo.rs` builds it (same calibration /
//! config JSON contracts, same urgent-keyframe defaults), but is fed from
//! ROS messages instead of the EuRoC reader. By default the node runs the
//! lean VIO path (`process_without_marg_data_no_trace`), which the adapter
//! documents as numerically identical to the MargData-retaining path for the
//! trajectory. With [`VioOptions::retain_marg_data`] the stages run the
//! retaining path instead and [`VioBackend::estimate_with_marg_data`] hands
//! out the mapper packets for the opt-in online mapper
//! ([`crate::vio_mapper`]).
//!
//! [`VioCore::into_stages`] splits the core into a [`VioFrontend`] (KLT
//! tracking) and a [`VioBackend`] (the estimator step) so the node can run
//! them on two threads, tracking frame `N+1` while the estimator solves
//! frame `N`, with the same results as [`VioCore::process`].

use std::collections::VecDeque;

use nalgebra::{UnitQuaternion, Vector3};
use serde_json::json;
use visloc_basalt::{
    config::BasaltConfig, vio::MargData, BasaltAdapterOutput, BasaltCalibration,
    BasaltFrontendPacket, BasaltVioEstimatorAdapter, BasaltVioEstimatorStage,
    BasaltVioFrontendStage, EurocSensorFrame, ImuSample, RawU16Image,
};
use visloc_core::geometry::SE3;
use visloc_localization::{vio_degeneracy, CameraInBody, VioDegeneracy, VioDegeneracyConfig};

use crate::msgs::{
    Covariance6, Header, Imu, Odometry, Path, Point, Pose, PoseStamped, PoseWithCovariance,
    Quaternion, TfMessage, Time, Transform, TransformStamped, Twist, TwistWithCovariance,
    Vector3 as RosVector3,
};
use crate::sync::SensorPacket;

/// Options layered on top of the Basalt JSON config (mirrors the demo).
#[derive(Clone, Debug)]
pub struct VioOptions {
    /// Keep the demo's default urgent-keyframe spacing (config values win).
    pub urgent_keyframes: bool,
    /// Seed KLT with the IMU rotation (`config.optical_flow_imu_seed_rotation`).
    pub imu_seed_klt: bool,
    /// Overrides `config.vio_max_iterations` (LM iterations per frame).
    pub max_iterations: Option<u32>,
    /// Run the MargData-retaining estimator path (compact LM variant, as the
    /// online demo does) so the backend can feed an online mapper. The
    /// trajectory is the same as without it; it costs the keyframe images
    /// the estimator keeps and the packets it builds.
    pub retain_marg_data: bool,
    /// Monocular-inertial VIO on one camera of the calibration (index
    /// `Some(i)`; `None` is stereo). Frames carry no right image. As in
    /// `basalt_euroc_vio_demo --mono` (docs/mono_inertial_vio.md).
    pub mono_camera: Option<usize>,
    /// Compute [`VioEstimate::degeneracy`] for every frame
    /// (`visloc_localization::vio_degeneracy`). Read-only: the trajectory is
    /// the same either way.
    pub degeneracy: bool,
    /// Compute [`VioEstimate::velocity_stddev_m_s`] for every frame. Read-only
    /// too.
    pub uncertainty: bool,
}

impl Default for VioOptions {
    fn default() -> Self {
        Self {
            urgent_keyframes: true,
            imu_seed_klt: false,
            max_iterations: None,
            retain_marg_data: false,
            mono_camera: None,
            degeneracy: false,
            uncertainty: false,
        }
    }
}

/// One VIO estimate, in Basalt's conventions: world frame gravity-aligned
/// (z up), body frame = IMU.
#[derive(Clone, Debug, PartialEq)]
pub struct VioEstimate {
    pub frame_id: u64,
    /// Frame time in the IMU clock.
    pub stamp_ns: i64,
    /// Original left-image header stamp.
    pub header_stamp_ns: i64,
    pub imu_to_world: SE3,
    pub velocity_world: Vector3<f64>,
    pub gyro_bias: Vector3<f64>,
    pub accel_bias: Vector3<f64>,
    /// Latest bias-corrected gyro reading of the frame's interval (body).
    pub angular_velocity_body: Option<Vector3<f64>>,
    pub is_keyframe: bool,
    pub observation_count: usize,
    /// How far the window optimization turned this frame's IMU-propagated
    /// attitude (degrees; 0 when not known): a health signal
    /// (`visloc_localization::VioHealthMonitor`).
    pub rotation_correction_deg: f64,
    /// How well this frame's view of the window's landmarks determines its
    /// pose, axes in the IMU frame (also after [`rebase`]); `None` without
    /// [`VioOptions::degeneracy`] or with fewer than four such observations.
    pub degeneracy: Option<VioDegeneracy>,
    /// The largest one-sigma of the IMU's velocity in the estimator's own
    /// covariance (m/s; `BasaltVioEstimator::state_covariance`); `None`
    /// without [`VioOptions::uncertainty`] or when it has none.
    pub velocity_stddev_m_s: Option<f64>,
}

/// Error from the VIO core. `recoverable` errors leave the estimator
/// usable; others require [`VioCore::reset`].
#[derive(Debug)]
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

/// Parses the two Basalt JSON inputs and builds the estimator.
pub struct VioCore {
    calibration: BasaltCalibration,
    config: BasaltConfig,
    adapter: BasaltVioEstimatorAdapter,
    retain_marg_data: bool,
    next_frame_id: u64,
    degeneracy: Option<DegeneracyModel>,
    uncertainty: bool,
}

/// The rig and bearing noise [`VioEstimate::degeneracy`] is computed with.
#[derive(Clone, Debug)]
struct DegeneracyModel {
    cameras: Vec<CameraInBody>,
    config: VioDegeneracyConfig,
}

impl DegeneracyModel {
    fn new(calibration: &BasaltCalibration) -> Self {
        let cameras = calibration
            .t_imu_cam
            .iter()
            .map(|t_imu_cam| CameraInBody {
                rotation: t_imu_cam.rotation.to_rotation_matrix().into_inner(),
                translation: t_imu_cam.translation,
            })
            .collect();
        // One pixel over the double sphere's focal length at the image
        // centre, `fx / (alpha + (1 - alpha)(1 + xi))`.
        let focal = calibration.cameras.first().map_or(350.0, |camera| {
            camera.fx / (camera.alpha + (1.0 - camera.alpha) * (1.0 + camera.xi))
        });
        Self {
            cameras,
            config: VioDegeneracyConfig {
                bearing_sigma_rad: focal.recip(),
                ..VioDegeneracyConfig::default()
            },
        }
    }

    /// The newest frame's observations of the window's landmarks, against
    /// its estimated pose.
    fn compute(
        &self,
        output: &BasaltAdapterOutput,
        estimator: &visloc_basalt::vio::BasaltVioEstimator,
    ) -> Option<VioDegeneracy> {
        if output.estimator.active_state_count == 0 {
            return None;
        }
        let observations: Vec<(usize, Vector3<f64>)> = output
            .tracks
            .observations
            .iter()
            .filter_map(|observation| {
                let point = estimator.landmark_position_world(observation.track_id)?;
                Some((usize::from(observation.camera_id), point))
            })
            .collect();
        let pose = &output.estimator.state.imu_to_world;
        vio_degeneracy(
            &pose.rotation.to_rotation_matrix().into_inner(),
            &pose.translation,
            &self.cameras,
            &observations,
            &self.config,
        )
    }
}

/// Builds the estimator; with `retain_marg_data` its MargData path uses the
/// compact LM variant (`set_lean_marg_data(true)`), the online demo's
/// default.
fn build_adapter(
    calibration: &BasaltCalibration,
    config: &BasaltConfig,
    retain_marg_data: bool,
) -> Result<BasaltVioEstimatorAdapter, String> {
    let mut adapter = BasaltVioEstimatorAdapter::from_config(calibration, config)
        .map_err(|error| error.to_string())?;
    if retain_marg_data {
        adapter.estimator.set_lean_marg_data(true);
    }
    Ok(adapter)
}

/// [`build_adapter`], split into stages for the node's two threads.
fn build_stages(
    calibration: &BasaltCalibration,
    config: &BasaltConfig,
    retain_marg_data: bool,
) -> Result<(BasaltVioFrontendStage, BasaltVioEstimatorStage), String> {
    let (mut frontend, backend) =
        build_adapter(calibration, config, retain_marg_data)?.into_stages();
    frontend.set_retain_marg_data(retain_marg_data);
    Ok((frontend, backend))
}

impl VioCore {
    /// Builds the core from the contents of Basalt's calibration JSON
    /// (`{"value0": {...}}`) and VIO config JSON.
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
            // Same defaults as `basalt_euroc_online_slam_demo` (config wins).
            for (key, value) in [
                ("config.vio_urgent_kf_keypoints_thresh", json!(0.5)),
                ("config.vio_urgent_min_frames_after_kf", json!(2)),
            ] {
                config.values.entry(key.to_string()).or_insert(value);
            }
        }
        let adapter = build_adapter(&calibration, &config, options.retain_marg_data)
            .map_err(|error| format!("estimator setup: {error}"))?;
        let degeneracy = options
            .degeneracy
            .then(|| DegeneracyModel::new(&calibration));
        Ok(Self {
            calibration,
            config,
            adapter,
            retain_marg_data: options.retain_marg_data,
            next_frame_id: 0,
            degeneracy,
            uncertainty: options.uncertainty,
        })
    }

    pub const fn calibration(&self) -> &BasaltCalibration {
        &self.calibration
    }

    /// The Basalt config with the [`VioOptions`] applied (the mapper's
    /// settings are read from it too).
    pub const fn config(&self) -> &BasaltConfig {
        &self.config
    }

    /// `(width, height)` the calibration expects for camera `index`.
    pub fn expected_resolution(&self, index: usize) -> Option<(usize, usize)> {
        self.calibration
            .resolutions
            .get(index)
            .map(|(w, h)| (*w as usize, *h as usize))
    }

    /// `cam_time_offset_ns` from the calibration (camera -> IMU clock).
    pub const fn cam_time_offset_ns(&self) -> i64 {
        self.calibration.cam_time_offset_ns
    }

    /// Drops all estimator state; the next frame re-initializes from IMU.
    pub fn reset(&mut self) -> Result<(), String> {
        self.adapter = build_adapter(&self.calibration, &self.config, self.retain_marg_data)
            .map_err(|error| format!("estimator reset: {error}"))?;
        Ok(())
    }

    /// Runs one stereo frame through frontend + estimator. With
    /// [`VioOptions::retain_marg_data`] it runs the adapter's retaining
    /// path (with its diagnostic trace) and drops the MargData; the node
    /// uses [`Self::into_stages`] instead.
    pub fn process(&mut self, packet: SensorPacket<RawU16Image>) -> Result<VioEstimate, VioError> {
        check_resolution(&self.calibration, &packet)?;
        let header = FrameHeader::new(self.next_frame_id, &packet);
        let frame = euroc_frame(header.frame_id, packet);
        let output = if self.retain_marg_data {
            self.adapter.process(frame)
        } else {
            self.adapter.process_without_marg_data_no_trace(frame)
        }
        .map_err(basalt_error)?;
        self.next_frame_id += 1;
        let mut estimate = header.estimate(&output);
        estimate.degeneracy = self
            .degeneracy
            .as_ref()
            .and_then(|model| model.compute(&output, &self.adapter.estimator));
        estimate.velocity_stddev_m_s = self
            .uncertainty
            .then(|| self.adapter.estimator.state_covariance())
            .flatten()
            .map(|covariance| covariance.velocity_stddev_m_s());
        Ok(estimate)
    }

    /// Splits the core into its frontend and estimator halves, for running
    /// them on two threads. Feeding every [`VioFrontend::track`] result in
    /// order to [`VioBackend::estimate`] gives the estimates
    /// [`VioCore::process`] would, provided `track` gets the gyro bias of the
    /// previous estimate (only `imu_seed_klt` reads it).
    pub fn into_stages(self) -> (VioFrontend, VioBackend) {
        let (mut frontend, backend) = self.adapter.into_stages();
        frontend.set_retain_marg_data(self.retain_marg_data);
        (
            VioFrontend {
                calibration: self.calibration.clone(),
                config: self.config.clone(),
                stage: frontend,
                retain_marg_data: self.retain_marg_data,
                next_frame_id: self.next_frame_id,
            },
            VioBackend {
                calibration: self.calibration,
                config: self.config,
                stage: backend,
                retain_marg_data: self.retain_marg_data,
                degeneracy: self.degeneracy,
                uncertainty: self.uncertainty,
            },
        )
    }
}

/// The KLT frontend half of [`VioCore::into_stages`].
pub struct VioFrontend {
    calibration: BasaltCalibration,
    config: BasaltConfig,
    stage: BasaltVioFrontendStage,
    retain_marg_data: bool,
    next_frame_id: u64,
}

impl VioFrontend {
    /// Tracks one stereo frame. `gyro_bias` is the latest estimate from the
    /// backend (zero before the first); it only bias-corrects the
    /// `imu_seed_klt` rotation seed. A `needs_reset` error means both halves
    /// must be reset.
    pub fn track(
        &mut self,
        packet: SensorPacket<RawU16Image>,
        gyro_bias: Vector3<f64>,
    ) -> Result<TrackedFrame, VioError> {
        check_resolution(&self.calibration, &packet)?;
        let header = FrameHeader::new(self.next_frame_id, &packet);
        let tracks = self
            .stage
            .process(euroc_frame(header.frame_id, packet), gyro_bias)
            .map_err(basalt_error)?;
        self.next_frame_id += 1;
        Ok(TrackedFrame { header, tracks })
    }

    /// Drops all tracks; the next frame starts a new stream.
    pub fn reset(&mut self) -> Result<(), String> {
        self.stage = build_stages(&self.calibration, &self.config, self.retain_marg_data)
            .map_err(|error| format!("frontend reset: {error}"))?
            .0;
        Ok(())
    }
}

/// The estimator half of [`VioCore::into_stages`].
pub struct VioBackend {
    calibration: BasaltCalibration,
    config: BasaltConfig,
    stage: BasaltVioEstimatorStage,
    retain_marg_data: bool,
    degeneracy: Option<DegeneracyModel>,
    uncertainty: bool,
}

impl VioBackend {
    /// Runs the estimator step of one tracked frame; frames must arrive in
    /// the order [`VioFrontend::track`] produced them.
    pub fn estimate(&mut self, frame: TrackedFrame) -> Result<VioEstimate, VioError> {
        self.estimate_with_marg_data(frame)
            .map(|(estimate, _)| estimate)
    }

    /// [`Self::estimate`], plus the frame's mapper packet: the MargData of
    /// the keyframes it marginalized (`MargData::is_mapper_packet`). Always
    /// `None` without [`VioOptions::retain_marg_data`].
    pub fn estimate_with_marg_data(
        &mut self,
        frame: TrackedFrame,
    ) -> Result<(VioEstimate, Option<MargData>), VioError> {
        let output = self.stage.process(frame.tracks).map_err(basalt_error)?;
        let mut estimate = frame.header.estimate(&output);
        estimate.degeneracy = self
            .degeneracy
            .as_ref()
            .and_then(|model| model.compute(&output, self.stage.estimator()));
        estimate.velocity_stddev_m_s = self
            .uncertainty
            .then(|| self.stage.estimator().state_covariance())
            .flatten()
            .map(|covariance| covariance.velocity_stddev_m_s());
        let marg_data = output.estimator.marg_data;
        Ok((estimate, marg_data.is_mapper_packet().then_some(marg_data)))
    }

    /// Drops all estimator state; the next frame re-initializes from IMU.
    pub fn reset(&mut self) -> Result<(), String> {
        self.stage = build_stages(&self.calibration, &self.config, self.retain_marg_data)
            .map_err(|error| format!("estimator reset: {error}"))?
            .1;
        Ok(())
    }

    /// Queues a factor from outside the VIO (a map fix's pose prior, a
    /// wheel odometry's body velocity) on frame `factor.frame_id`, an
    /// estimate's [`VioEstimate::frame_id`]. It enters the solves while that
    /// frame is in the estimator's window and is dropped after.
    pub fn add_external_factor(&mut self, factor: visloc_basalt::vio::ExternalFactor) {
        self.stage.add_external_factor(factor);
    }
}

/// One frame tracked by [`VioFrontend`], bound for [`VioBackend`].
pub struct TrackedFrame {
    header: FrameHeader,
    tracks: BasaltFrontendPacket,
}

impl TrackedFrame {
    pub const fn frame_id(&self) -> u64 {
        self.header.frame_id
    }
}

/// The per-frame values a [`VioEstimate`] carries besides the estimator
/// state.
struct FrameHeader {
    frame_id: u64,
    stamp_ns: i64,
    header_stamp_ns: i64,
    angular_velocity: Option<Vector3<f64>>,
}

impl FrameHeader {
    fn new(frame_id: u64, packet: &SensorPacket<RawU16Image>) -> Self {
        Self {
            frame_id,
            stamp_ns: packet.stamp_ns,
            header_stamp_ns: packet.header_stamp_ns,
            angular_velocity: packet.imu.last().map(|sample| sample.gyro_rad_s),
        }
    }

    fn estimate(&self, output: &BasaltAdapterOutput) -> VioEstimate {
        let state = &output.estimator.state;
        VioEstimate {
            frame_id: self.frame_id,
            stamp_ns: self.stamp_ns,
            header_stamp_ns: self.header_stamp_ns,
            imu_to_world: state.imu_to_world.clone(),
            velocity_world: state.velocity_world_m_s,
            gyro_bias: state.gyro_bias_rad_s,
            accel_bias: state.accel_bias_m_s2,
            angular_velocity_body: self
                .angular_velocity
                .map(|gyro| gyro - state.gyro_bias_rad_s),
            is_keyframe: output.estimator.is_keyframe,
            observation_count: output.tracks.observations.len(),
            rotation_correction_deg: output
                .estimator
                .state_trace
                .predicted_state
                .imu_to_world
                .rotation
                .angle_to(
                    &output
                        .estimator
                        .state_trace
                        .post_opt_state
                        .imu_to_world
                        .rotation,
                )
                .to_degrees(),
            degeneracy: None,
            velocity_stddev_m_s: None,
        }
    }
}

fn check_resolution(
    calibration: &BasaltCalibration,
    packet: &SensorPacket<RawU16Image>,
) -> Result<(), VioError> {
    let images = std::iter::once(&packet.left).chain(packet.right.as_ref());
    for (index, image) in images.enumerate() {
        if let Some((width, height)) = calibration.resolutions.get(index) {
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

fn euroc_frame(frame_id: u64, packet: SensorPacket<RawU16Image>) -> EurocSensorFrame {
    EurocSensorFrame {
        frame_id,
        timestamp_ns: packet.stamp_ns,
        cam0: packet.left,
        cam1: packet.right,
        cam0_path: Default::default(),
        cam1_path: None,
        imu: packet.imu,
        initialization_imu: packet.initialization_imu,
    }
}

fn basalt_error(error: impl std::fmt::Display) -> VioError {
    VioError {
        message: format!("Basalt VIO: {error}"),
        needs_reset: true,
    }
}

/// Converts a `sensor_msgs/Imu` into Basalt's sample (stamp in ns).
pub fn imu_sample_from_msg(msg: &Imu) -> Option<ImuSample> {
    let gyro = Vector3::new(
        msg.angular_velocity.x,
        msg.angular_velocity.y,
        msg.angular_velocity.z,
    );
    let accel = Vector3::new(
        msg.linear_acceleration.x,
        msg.linear_acceleration.y,
        msg.linear_acceleration.z,
    );
    if !gyro
        .iter()
        .chain(accel.iter())
        .all(|value| value.is_finite())
    {
        return None;
    }
    Some(ImuSample::new(msg.header.stamp.to_nanos(), gyro, accel))
}

/// ROS frame names used on the VIO outputs.
#[derive(Clone, Debug)]
pub struct VioFrames {
    /// Fixed odometry frame (`header.frame_id`), e.g. `odom`.
    pub odom_frame: String,
    /// Body frame (`child_frame_id`), Basalt's IMU frame, e.g. `imu_link`.
    pub body_frame: String,
}

pub fn ros_pose(pose: &SE3) -> Pose {
    let q: &UnitQuaternion<f64> = &pose.rotation;
    Pose {
        position: Point {
            x: pose.translation.x,
            y: pose.translation.y,
            z: pose.translation.z,
        },
        orientation: Quaternion {
            x: q.i,
            y: q.j,
            z: q.k,
            w: q.w,
        },
    }
}

fn ros_vector(v: &Vector3<f64>) -> RosVector3 {
    RosVector3 {
        x: v.x,
        y: v.y,
        z: v.z,
    }
}

/// The estimate of a frame rigidly attached to the IMU, `imu_from_base`
/// away (e.g. a robot's `base_link`): `imu_to_world` becomes that frame's
/// pose, `velocity_world` its origin's velocity and `angular_velocity_body`
/// is expressed in it. Without an angular velocity the lever arm's
/// contribution to the velocity is left out.
pub fn rebase(estimate: &VioEstimate, imu_from_base: &SE3) -> VioEstimate {
    let world_from_imu = estimate.imu_to_world.rotation;
    let lever_world = world_from_imu * imu_from_base.translation;
    let velocity_world = estimate.velocity_world
        + estimate
            .angular_velocity_body
            .map_or_else(Vector3::zeros, |omega| {
                (world_from_imu * omega).cross(&lever_world)
            });
    VioEstimate {
        imu_to_world: estimate.imu_to_world.compose(imu_from_base),
        velocity_world,
        angular_velocity_body: estimate
            .angular_velocity_body
            .map(|omega| imu_from_base.rotation.inverse() * omega),
        ..estimate.clone()
    }
}

/// Builds the node's outputs for one estimate.
pub fn odometry_msg(estimate: &VioEstimate, frames: &VioFrames) -> Odometry {
    let header = Header::new(
        Time::from_nanos(estimate.header_stamp_ns),
        frames.odom_frame.clone(),
    );
    // nav_msgs/Odometry's twist is expressed in the child (body) frame.
    let rotation_world_from_body = estimate.imu_to_world.rotation;
    let velocity_body = rotation_world_from_body.inverse() * estimate.velocity_world;
    Odometry {
        header,
        child_frame_id: frames.body_frame.clone(),
        pose: PoseWithCovariance {
            pose: ros_pose(&estimate.imu_to_world),
            // Basalt's marginalized window does not expose a calibrated
            // per-frame pose covariance; publish zeros ("unknown") rather
            // than a made-up value.
            covariance: Covariance6::default(),
        },
        twist: TwistWithCovariance {
            twist: Twist {
                linear: ros_vector(&velocity_body),
                angular: estimate
                    .angular_velocity_body
                    .as_ref()
                    .map(ros_vector)
                    .unwrap_or_default(),
            },
            covariance: Covariance6::default(),
        },
    }
}

pub fn pose_stamped_msg(estimate: &VioEstimate, frames: &VioFrames) -> PoseStamped {
    PoseStamped {
        header: Header::new(
            Time::from_nanos(estimate.header_stamp_ns),
            frames.odom_frame.clone(),
        ),
        pose: ros_pose(&estimate.imu_to_world),
    }
}

pub fn tf_msg(estimate: &VioEstimate, frames: &VioFrames) -> TfMessage {
    let pose = ros_pose(&estimate.imu_to_world);
    TfMessage {
        transforms: vec![TransformStamped {
            header: Header::new(
                Time::from_nanos(estimate.header_stamp_ns),
                frames.odom_frame.clone(),
            ),
            child_frame_id: frames.body_frame.clone(),
            transform: Transform {
                translation: RosVector3 {
                    x: pose.position.x,
                    y: pose.position.y,
                    z: pose.position.z,
                },
                rotation: pose.orientation,
            },
        }],
    }
}

/// A bounded trajectory for `nav_msgs/Path` (drop-oldest beyond `max_len`).
#[derive(Debug)]
pub struct PathAccumulator {
    poses: VecDeque<PoseStamped>,
    max_len: usize,
}

impl PathAccumulator {
    pub fn new(max_len: usize) -> Self {
        Self {
            poses: VecDeque::new(),
            max_len: max_len.max(1),
        }
    }

    pub fn push(&mut self, pose: PoseStamped) {
        self.poses.push_back(pose);
        while self.poses.len() > self.max_len {
            self.poses.pop_front();
        }
    }

    pub fn len(&self) -> usize {
        self.poses.len()
    }

    pub fn is_empty(&self) -> bool {
        self.poses.is_empty()
    }

    pub fn clear(&mut self) {
        self.poses.clear();
    }

    pub fn msg(&self, frame_id: &str) -> Path {
        let stamp = self
            .poses
            .back()
            .map(|pose| pose.header.stamp)
            .unwrap_or_default();
        Path {
            header: Header::new(stamp, frame_id),
            poses: self.poses.iter().cloned().collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_layer_onto_the_config() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let read = |name: &str| {
            std::fs::read_to_string(
                root.join("configs/basalt/variants/official_euroc_ds")
                    .join(name),
            )
            .unwrap()
        };
        let (calibration, config) = (read("euroc_ds_calib.json"), read("euroc_config.json"));
        let value = |core: &VioCore, key: &str| core.config.values.get(key).cloned();

        let core = VioCore::from_json(&calibration, &config, &VioOptions::default()).unwrap();
        assert_eq!(value(&core, "config.vio_max_iterations"), Some(json!(5)));
        assert_eq!(
            value(&core, "config.vio_urgent_min_frames_after_kf"),
            Some(json!(2))
        );

        let options = VioOptions {
            urgent_keyframes: false,
            max_iterations: Some(3),
            ..VioOptions::default()
        };
        let core = VioCore::from_json(&calibration, &config, &options).unwrap();
        assert_eq!(value(&core, "config.vio_max_iterations"), Some(json!(3)));
        assert_eq!(value(&core, "config.vio_urgent_min_frames_after_kf"), None);
    }

    fn estimate() -> VioEstimate {
        VioEstimate {
            frame_id: 3,
            stamp_ns: 2_000_000_007,
            header_stamp_ns: 2_000_000_000,
            imu_to_world: SE3 {
                rotation: UnitQuaternion::from_euler_angles(0.0, 0.0, std::f64::consts::FRAC_PI_2),
                translation: Vector3::new(1.0, 2.0, 3.0),
            },
            velocity_world: Vector3::new(0.0, 1.0, 0.0),
            gyro_bias: Vector3::zeros(),
            accel_bias: Vector3::zeros(),
            angular_velocity_body: Some(Vector3::new(0.0, 0.0, 0.5)),
            is_keyframe: true,
            observation_count: 10,
            rotation_correction_deg: 0.01,
            degeneracy: None,
            velocity_stddev_m_s: None,
        }
    }

    fn frames() -> VioFrames {
        VioFrames {
            odom_frame: "odom".into(),
            body_frame: "imu_link".into(),
        }
    }

    #[test]
    fn odometry_twist_is_in_body_frame() {
        let odom = odometry_msg(&estimate(), &frames());
        assert_eq!(odom.header.frame_id, "odom");
        assert_eq!(odom.child_frame_id, "imu_link");
        assert_eq!(odom.header.stamp, Time { sec: 2, nanosec: 0 });
        assert!((odom.pose.pose.position.y - 2.0).abs() < 1e-12);
        // Body is yawed +90 deg: world +y velocity is body +x.
        assert!((odom.twist.twist.linear.x - 1.0).abs() < 1e-12);
        assert!(odom.twist.twist.linear.y.abs() < 1e-12);
        assert!((odom.twist.twist.angular.z - 0.5).abs() < 1e-12);
        let q = odom.pose.pose.orientation;
        assert!((q.z - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12);
        assert!((q.w - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12);
    }

    #[test]
    fn a_rebased_estimate_describes_the_attached_frame() {
        // A base frame 1 m ahead of the IMU (world +y), yawed -90 deg from it.
        let imu_from_base = SE3::new(
            UnitQuaternion::from_euler_angles(0.0, 0.0, -std::f64::consts::FRAC_PI_2),
            Vector3::new(1.0, 0.0, 0.0),
        );
        let base = rebase(&estimate(), &imu_from_base);
        assert!((base.imu_to_world.translation - Vector3::new(1.0, 3.0, 3.0)).norm() < 1e-12);
        assert!(base.imu_to_world.rotation.angle() < 1e-12);
        // Turning at 0.5 rad/s about z swings that point towards -x.
        assert!((base.velocity_world - Vector3::new(-0.5, 1.0, 0.0)).norm() < 1e-12);
        let frames = VioFrames {
            odom_frame: "odom".into(),
            body_frame: "base_link".into(),
        };
        let odom = odometry_msg(&base, &frames);
        assert_eq!(odom.child_frame_id, "base_link");
        assert!((odom.twist.twist.linear.x + 0.5).abs() < 1e-12);
        assert!((odom.twist.twist.linear.y - 1.0).abs() < 1e-12);
        assert!((odom.twist.twist.angular.z - 0.5).abs() < 1e-12);
    }

    #[test]
    fn path_is_bounded() {
        let mut path = PathAccumulator::new(2);
        for _ in 0..5 {
            path.push(pose_stamped_msg(&estimate(), &frames()));
        }
        assert_eq!(path.len(), 2);
        assert_eq!(path.msg("odom").poses.len(), 2);
        let tf = tf_msg(&estimate(), &frames());
        assert_eq!(tf.transforms[0].child_frame_id, "imu_link");
    }

    #[test]
    fn imu_conversion_rejects_non_finite() {
        let mut msg = Imu::default();
        msg.header.stamp = Time { sec: 1, nanosec: 5 };
        msg.linear_acceleration.z = 9.81;
        let sample = imu_sample_from_msg(&msg).unwrap();
        assert_eq!(sample.timestamp_ns, 1_000_000_005);
        msg.angular_velocity.x = f64::NAN;
        assert!(imu_sample_from_msg(&msg).is_none());
    }
}
