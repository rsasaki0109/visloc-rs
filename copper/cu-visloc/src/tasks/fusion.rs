//! The fusion tasks: the VIO with wheel odometry, map feedback and the
//! lost-tracking monitor ([`BasaltVioFusionTask`]), map localization fusing
//! a second odometry and sending feedback ([`MapLocalizeFusionTask`]), and
//! [`NoWheelOdometry`] for graphs without wheels.

use std::collections::VecDeque;

use cu29::prelude::*;
use serde::Deserialize;
use visloc_basalt::vio_live::external::ExternalNoise;
use visloc_basalt::vio_live::tracking::TrackingConfig;

use super::{
    bool_or_int, config_error, split_config, BasaltVioConfig, MapLocalizeConfig, VioCounters,
    VioDriver,
};
use crate::fusion::{FusionCounters, FusionOptions, VioFusion};
use crate::map_localize::{MapLocalizeCounters, MapLocalizeSession};
use crate::msgs::{
    se3_from_arrays, CameraFrame, ImuBatch, MapPose, VioFeedback, VioPose, WheelOdometry,
};

/// [`BasaltVioFusionTask`]'s own keys, next to every [`BasaltVioConfig`]
/// key. Named as `visloc_vio_node`'s parameters.
#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VioFusionConfig {
    /// Feed the wheel odometry's twist into the estimator on every frame.
    /// Also accepts 0/1.
    #[serde(deserialize_with = "bool_or_int")]
    pub wheel_velocity: bool,
    /// 1-sigma of that velocity (m/s), plus 2% of the speed.
    pub wheel_velocity_stddev: f64,
    /// Through lost tracking, carry the outputs on with the wheel odometry.
    /// Also accepts 0/1.
    #[serde(deserialize_with = "bool_or_int")]
    pub wheel_bridge: bool,
    /// `T_imu_wheel`: the wheel odometry's body in the IMU frame.
    pub imu_from_wheel_translation: [f64; 3],
    pub imu_from_wheel_rotation_xyzw: [f64; 4],
    /// Lost tracking: fewer tracked observations per frame than this for
    /// `lost_after_s` resets the estimator and holds the outputs until
    /// tracking holds for `recover_after_s` (0: off).
    pub lost_min_observations: usize,
    pub lost_after_s: f64,
    pub recover_after_s: f64,
    /// Lost tracking: an estimated speed above this (m/s; 0: off).
    pub lost_max_speed: f64,
    /// Feed the map fixes ([`VioFeedback::fixes`]) into the estimator as pose
    /// priors. Also accepts 0/1.
    #[serde(deserialize_with = "bool_or_int")]
    pub map_prior: bool,
    pub map_prior_stddev_m: f64,
    pub map_prior_stddev_deg: f64,
    /// 1-sigma roll/pitch of a prior (deg; 0: none). Unset: 1, or 0 for a
    /// monocular VIO without `wheel_velocity`.
    pub map_prior_tilt_stddev_deg: Option<f64>,
    /// Reset the estimator when map localization asks
    /// ([`VioFeedback::recover_requests`]). Also accepts 0/1.
    #[serde(deserialize_with = "bool_or_int")]
    pub map_recover: bool,
    /// From a static start, a zero velocity on every frame until the IMU
    /// first shows motion. Also accepts 0/1.
    #[serde(deserialize_with = "bool_or_int")]
    pub static_hold: bool,
}

impl Default for VioFusionConfig {
    fn default() -> Self {
        let tracking = TrackingConfig::default();
        let noise = ExternalNoise::default();
        Self {
            wheel_velocity: false,
            wheel_velocity_stddev: noise.velocity_m_s,
            wheel_bridge: false,
            imu_from_wheel_translation: [0.0; 3],
            imu_from_wheel_rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
            lost_min_observations: tracking.min_observations,
            lost_after_s: tracking.lost_after_s,
            recover_after_s: tracking.recover_after_s,
            lost_max_speed: tracking.max_speed_m_s,
            map_prior: false,
            map_prior_stddev_m: noise.fix_position_m,
            map_prior_stddev_deg: noise.fix_orientation_rad.to_degrees(),
            map_prior_tilt_stddev_deg: None,
            map_recover: false,
            static_hold: false,
        }
    }
}

/// The keys [`VioFusionConfig`] reads.
const VIO_FUSION_KEYS: &[&str] = &[
    "wheel_velocity",
    "wheel_velocity_stddev",
    "wheel_bridge",
    "imu_from_wheel_translation",
    "imu_from_wheel_rotation_xyzw",
    "lost_min_observations",
    "lost_after_s",
    "recover_after_s",
    "lost_max_speed",
    "map_prior",
    "map_prior_stddev_m",
    "map_prior_stddev_deg",
    "map_prior_tilt_stddev_deg",
    "map_recover",
    "static_hold",
];

fn positive(name: &str, value: f64) -> Result<f64, String> {
    if value > 0.0 && value.is_finite() {
        Ok(value)
    } else {
        Err(format!("`{name}` must be a positive number, got {value}"))
    }
}

impl VioFusionConfig {
    /// The options; `mono` is whether the VIO is monocular.
    pub fn options(&self, mono: bool) -> Result<FusionOptions, String> {
        let tilt_deg = self
            .map_prior_tilt_stddev_deg
            .unwrap_or(if mono && !self.wheel_velocity {
                0.0
            } else {
                1.0
            });
        if !(tilt_deg >= 0.0 && tilt_deg.is_finite()) {
            return Err("`map_prior_tilt_stddev_deg` must be a non-negative number".into());
        }
        let tracking = TrackingConfig {
            min_observations: self.lost_min_observations,
            lost_after_s: positive("lost_after_s", self.lost_after_s)?,
            recover_after_s: positive("recover_after_s", self.recover_after_s)?,
            max_speed_m_s: self.lost_max_speed.max(0.0),
        };
        Ok(FusionOptions {
            wheel_velocity: self.wheel_velocity,
            wheel_bridge: self.wheel_bridge,
            imu_from_wheel: se3_from_arrays(
                self.imu_from_wheel_translation,
                self.imu_from_wheel_rotation_xyzw,
            ),
            map_prior: self.map_prior,
            map_recover: self.map_recover,
            static_hold: self.static_hold,
            tracking,
            noise: ExternalNoise {
                fix_position_m: positive("map_prior_stddev_m", self.map_prior_stddev_m)?,
                fix_orientation_rad: positive("map_prior_stddev_deg", self.map_prior_stddev_deg)?
                    .to_radians(),
                fix_tilt_rad: tilt_deg.to_radians(),
                velocity_m_s: positive("wheel_velocity_stddev", self.wheel_velocity_stddev)?,
                ..ExternalNoise::default()
            },
        })
    }
}

/// Splits a [`BasaltVioFusionTask`] config into its VIO and fusion keys.
pub fn split_vio_fusion_config(
    config: Option<&ComponentConfig>,
) -> CuResult<(BasaltVioConfig, VioFusionConfig)> {
    split_config("BasaltVioFusionTask", config, |key| {
        VIO_FUSION_KEYS.contains(&key)
    })
}

/// Diagnostics of a [`BasaltVioFusionTask`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VioFusionCounters {
    pub vio: VioCounters,
    pub fusion: FusionCounters,
}

/// [`super::BasaltVioTask`] with what `visloc_vio_node` adds around its
/// estimator: wheel odometry (its twist as a body-velocity factor,
/// `wheel_velocity`; carrying the outputs through lost tracking,
/// `wheel_bridge`), map localization's feedback (its fixes as pose priors,
/// `map_prior`; its recovery requests, `map_recover`), the static hold and
/// the lost-tracking monitor. See [`crate::fusion`].
///
/// Inputs, in connection order: [`ImuBatch`], [`CameraFrame`],
/// [`WheelOdometry`] (from a [`NoWheelOdometry`] without wheels) and
/// [`VioFeedback`] (from a [`crate::feedback::VioFeedbackLoopSource`], or
/// a source that never sends any). Output: [`VioPose`], in the output
/// odometry frame: VIO estimates, and while tracking is lost and bridged,
/// poses carried on the wheels ([`VioPose::on_wheels`]).
///
/// Configuration: every [`BasaltVioConfig`] key plus [`VioFusionConfig`]'s.
#[derive(Reflect)]
#[reflect(from_reflect = false)]
pub struct BasaltVioFusionTask {
    #[reflect(ignore)]
    driver: VioDriver,
    #[reflect(ignore)]
    fusion_counters: std::sync::Arc<std::sync::Mutex<FusionCounters>>,
    #[reflect(ignore)]
    queued: VecDeque<VioPose>,
}

impl Freezable for BasaltVioFusionTask {}

impl BasaltVioFusionTask {
    /// Builds the task outside a Copper runtime.
    pub fn open(vio: &BasaltVioConfig, fusion: &VioFusionConfig) -> Result<Self, String> {
        let pipeline = vio.build_pipeline()?;
        let options = fusion.options(pipeline.setup().mono)?;
        let fusion = VioFusion::new(options, pipeline.setup().cam_time_offset_ns());
        let fusion_counters = fusion.counters_handle();
        let pipeline = pipeline.with_fusion(fusion);
        let driver = VioDriver::new(vio, pipeline, "BasaltVioFusionTask")
            .map_err(|error| error.to_string())?;
        Ok(Self {
            driver,
            fusion_counters,
            queued: VecDeque::new(),
        })
    }

    pub fn counters(&self) -> VioFusionCounters {
        VioFusionCounters {
            vio: self.driver.counters,
            fusion: *self
                .fusion_counters
                .lock()
                .unwrap_or_else(|e| e.into_inner()),
        }
    }

    /// Feeds one cycle's inputs; returns the oldest pose not yet returned.
    pub fn feed(
        &mut self,
        imu: Option<&ImuBatch>,
        frame: Option<&CameraFrame>,
        wheel: Option<&WheelOdometry>,
        feedback: Option<&VioFeedback>,
    ) -> Option<VioPose> {
        self.driver.push_aux(wheel, feedback);
        let events = self.driver.feed(imu, frame);
        self.absorb(events);
        let pose = self.queued.pop_front()?;
        self.driver.output(&pose);
        Some(pose)
    }

    /// Stops a threaded estimator after it has processed every input fed so
    /// far, returning every pose not yet output, oldest first.
    pub fn flush(&mut self) -> Vec<VioPose> {
        let events = self.driver.finish();
        self.absorb(events);
        self.queued.drain(..).collect()
    }

    fn absorb(&mut self, events: Vec<crate::pipeline::VioEvent>) {
        for event in events {
            if let crate::pipeline::VioEvent::Pose(pose) = event {
                self.driver.queue_pose(&mut self.queued, pose);
            }
        }
    }
}

impl CuTask for BasaltVioFusionTask {
    type Resources<'r> = ();
    type Input<'m> = input_msg!('m, ImuBatch, CameraFrame, WheelOdometry, VioFeedback);
    type Output<'m> = output_msg!(VioPose);

    fn new(config: Option<&ComponentConfig>, _resources: ()) -> CuResult<Self> {
        let (vio, fusion) = split_vio_fusion_config(config)?;
        Self::open(&vio, &fusion).map_err(|error| config_error("BasaltVioFusionTask", error))
    }

    fn process(
        &mut self,
        _ctx: &CuContext,
        input: &Self::Input<'_>,
        output: &mut Self::Output<'_>,
    ) -> CuResult<()> {
        let (imu, frame, wheel, feedback) = *input;
        match self.feed(
            imu.payload(),
            frame.payload(),
            wheel.payload(),
            feedback.payload(),
        ) {
            Some(pose) => output.set_payload(pose),
            None => output.clear_payload(),
        }
        Ok(())
    }

    fn stop(&mut self, _ctx: &CuContext) -> CuResult<()> {
        self.driver.report("BasaltVioFusionTask");
        Ok(())
    }
}

/// A [`WheelOdometry`] source that never outputs one: the wheel input of
/// the fusion tasks on a robot without wheels.
#[derive(Reflect)]
pub struct NoWheelOdometry;

impl Freezable for NoWheelOdometry {}

impl CuSrcTask for NoWheelOdometry {
    type Resources<'r> = ();
    type Output<'m> = output_msg!(WheelOdometry);

    fn new(_config: Option<&ComponentConfig>, _resources: ()) -> CuResult<Self> {
        Ok(Self)
    }

    fn process(&mut self, _ctx: &CuContext, output: &mut Self::Output<'_>) -> CuResult<()> {
        output.clear_payload();
        Ok(())
    }
}

/// [`MapLocalizeFusionTask`]'s own keys, next to every
/// [`MapLocalizeConfig`] key. Named as `visloc_map_localize_node`'s
/// parameters.
#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MapLocalizeFusionConfig {
    /// After this many full fixes in a row are rejected, ask the VIO to
    /// reset ([`VioFeedback::recover_requests`]; 0: off).
    pub recover_after: usize,
    /// Once there is a map pose, this many consecutive weak or rejected
    /// fixes reset the correction (unset: the default).
    pub weak_reset_after: Option<usize>,
    /// Widening of the fix gate per metre right after the map pose is set
    /// (unset: the default).
    pub settle_gate_per_m: Option<f64>,
    /// Fuse the wheel odometry input with the VIO and the fixes in a
    /// sliding-window pose graph (`visloc_map_localize_node`'s `fusion`).
    /// Also accepts 0/1.
    #[serde(deserialize_with = "bool_or_int")]
    pub wheel_fusion: bool,
    /// `T_imu_wheel`: the wheel odometry's body in the IMU (VIO body)
    /// frame.
    pub imu_from_wheel_translation: [f64; 3],
    pub imu_from_wheel_rotation_xyzw: [f64; 4],
    /// Fusion tunables (`visloc_map_localize::FusionOptions`; unset keeps
    /// the defaults, all off).
    pub fusion_source_check_s: Option<f64>,
    pub fusion_seed_s: Option<f64>,
    pub fusion_max_speed_m_s: Option<f64>,
    pub fusion_adaptive_noise_s: Option<f64>,
    pub fusion_drop_vio_after_gap_s: Option<f64>,
    pub fusion_drop_vio_max_s: Option<f64>,
}

impl Default for MapLocalizeFusionConfig {
    fn default() -> Self {
        Self {
            recover_after: 0,
            weak_reset_after: None,
            settle_gate_per_m: None,
            wheel_fusion: false,
            imu_from_wheel_translation: [0.0; 3],
            imu_from_wheel_rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
            fusion_source_check_s: None,
            fusion_seed_s: None,
            fusion_max_speed_m_s: None,
            fusion_adaptive_noise_s: None,
            fusion_drop_vio_after_gap_s: None,
            fusion_drop_vio_max_s: None,
        }
    }
}

const MAP_FUSION_KEYS: &[&str] = &[
    "recover_after",
    "weak_reset_after",
    "settle_gate_per_m",
    "wheel_fusion",
    "imu_from_wheel_translation",
    "imu_from_wheel_rotation_xyzw",
    "fusion_source_check_s",
    "fusion_seed_s",
    "fusion_max_speed_m_s",
    "fusion_adaptive_noise_s",
    "fusion_drop_vio_after_gap_s",
    "fusion_drop_vio_max_s",
];

impl MapLocalizeFusionConfig {
    /// The localization options with these keys applied.
    pub fn options(&self) -> Result<visloc_map_localize::MapLocalizeOptions, String> {
        let mut options = visloc_map_localize::MapLocalizeOptions {
            recover_after: self.recover_after,
            ..Default::default()
        };
        if let Some(value) = self.weak_reset_after {
            options.correction.weak_reset_after = value;
        }
        if let Some(value) = self.settle_gate_per_m {
            if !(value >= 0.0 && value.is_finite()) {
                return Err("`settle_gate_per_m` must be a non-negative number".into());
            }
            options.correction.settle_gate_per_m = value;
        }
        if self.wheel_fusion {
            let mut fusion = visloc_map_localize::FusionOptions {
                body_from_second_body: se3_from_arrays(
                    self.imu_from_wheel_translation,
                    self.imu_from_wheel_rotation_xyzw,
                ),
                ..Default::default()
            };
            let non_negative = |name: &str, value: Option<f64>, default: f64| match value {
                Some(value) if !(value >= 0.0 && value.is_finite()) => {
                    Err(format!("`{name}` must be a non-negative number"))
                }
                Some(value) => Ok(value),
                None => Ok(default),
            };
            fusion.source_check_window_s = non_negative(
                "fusion_source_check_s",
                self.fusion_source_check_s,
                fusion.source_check_window_s,
            )?;
            fusion.seed_s = non_negative("fusion_seed_s", self.fusion_seed_s, fusion.seed_s)?;
            fusion.max_speed_m_s = non_negative(
                "fusion_max_speed_m_s",
                self.fusion_max_speed_m_s,
                fusion.max_speed_m_s,
            )?;
            fusion.adaptive_noise_window_s = non_negative(
                "fusion_adaptive_noise_s",
                self.fusion_adaptive_noise_s,
                fusion.adaptive_noise_window_s,
            )?;
            fusion.drop_first_after_gap_s = non_negative(
                "fusion_drop_vio_after_gap_s",
                self.fusion_drop_vio_after_gap_s,
                fusion.drop_first_after_gap_s,
            )?;
            if let Some(value) = self.fusion_drop_vio_max_s {
                fusion.drop_first_max_s = positive("fusion_drop_vio_max_s", value)?;
            }
            if fusion.drop_first_after_gap_s + fusion.drop_first_max_s
                > visloc_localization::MAX_HOLD_S
            {
                return Err(format!(
                    "`fusion_drop_vio_after_gap_s` + `fusion_drop_vio_max_s` must be at most {} s",
                    visloc_localization::MAX_HOLD_S
                ));
            }
            options.fusion = Some(fusion);
        }
        Ok(options)
    }
}

/// Splits a [`MapLocalizeFusionTask`] config into its map localization and
/// fusion keys.
pub fn split_map_fusion_config(
    config: Option<&ComponentConfig>,
) -> CuResult<(MapLocalizeConfig, MapLocalizeFusionConfig)> {
    split_config("MapLocalizeFusionTask", config, |key| {
        MAP_FUSION_KEYS.contains(&key)
    })
}

/// [`super::MapLocalizeTask`] with what `visloc_map_localize_node` adds: a
/// second odometry (wheels) fused with the VIO and the fixes
/// (`wheel_fusion`), and the feedback for the VIO: the fixes the correction
/// used (`odom_fix`) and recovery requests (`vio_recover`, with
/// `recover_after`).
///
/// Inputs, in connection order: [`CameraFrame`], [`VioPose`],
/// [`WheelOdometry`] (from a [`NoWheelOdometry`] without wheels). Outputs:
/// [`MapPose`], then [`VioFeedback`] (no payload when nothing changed; to a
/// [`crate::feedback::VioFeedbackLoopSink`], or `"__nc__"` if unused).
///
/// Configuration: every [`MapLocalizeConfig`] key plus
/// [`MapLocalizeFusionConfig`]'s.
#[derive(Reflect)]
#[reflect(from_reflect = false)]
pub struct MapLocalizeFusionTask {
    #[reflect(ignore)]
    session: MapLocalizeSession,
}

impl Freezable for MapLocalizeFusionTask {}

impl MapLocalizeFusionTask {
    /// Builds the task outside a Copper runtime.
    pub fn open(
        localize: &MapLocalizeConfig,
        fusion: &MapLocalizeFusionConfig,
    ) -> Result<Self, String> {
        Ok(Self {
            session: localize.open_session_with(fusion.options()?)?,
        })
    }

    pub const fn counters(&self) -> MapLocalizeCounters {
        self.session.counters()
    }

    /// Feeds one cycle's inputs; returns the VIO pose in the map frame and
    /// the feedback for the VIO.
    pub fn feed(
        &mut self,
        frame: Option<&CameraFrame>,
        vio: Option<&VioPose>,
        wheel: Option<&WheelOdometry>,
    ) -> (Option<MapPose>, Option<VioFeedback>) {
        if let Some(wheel) = wheel {
            self.session.add_second_odometry(wheel);
        }
        let map_pose = super::feed_session(&mut self.session, frame, vio);
        (map_pose, self.session.take_feedback())
    }

    /// Waits for a localization in flight (end of a recording; tests).
    pub fn finish(&mut self) -> Option<VioFeedback> {
        self.session.finish();
        self.session.take_feedback()
    }
}

impl CuTask for MapLocalizeFusionTask {
    type Resources<'r> = ();
    type Input<'m> = input_msg!('m, CameraFrame, VioPose, WheelOdometry);
    type Output<'m> = output_msg!(MapPose, VioFeedback);

    fn new(config: Option<&ComponentConfig>, _resources: ()) -> CuResult<Self> {
        let (localize, fusion) = split_map_fusion_config(config)?;
        Self::open(&localize, &fusion).map_err(|error| config_error("MapLocalizeFusionTask", error))
    }

    fn process(
        &mut self,
        _ctx: &CuContext,
        input: &Self::Input<'_>,
        output: &mut Self::Output<'_>,
    ) -> CuResult<()> {
        let (frame, vio, wheel) = *input;
        let (map_out, feedback_out) = output;
        let (map_pose, feedback) = self.feed(frame.payload(), vio.payload(), wheel.payload());
        match map_pose {
            Some(pose) => map_out.set_payload(pose),
            None => map_out.clear_payload(),
        }
        match feedback {
            Some(feedback) => feedback_out.set_payload(feedback),
            None => feedback_out.clear_payload(),
        }
        Ok(())
    }
}
