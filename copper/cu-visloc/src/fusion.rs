//! Copper-independent fusion half of [`crate::tasks::BasaltVioFusionTask`]:
//! what `visloc_vio_node` does around its estimator with
//! `wheel_odom_topic`, `wheel_velocity`, `map_prior`, `map_recover`,
//! `static_hold` and the lost-tracking monitor, shared through
//! [`visloc_basalt::vio_live`].
//!
//! [`VioFusion`] sits between the estimator and the outputs of a
//! [`crate::pipeline::VioPipeline`]. After each frame's estimate it queues
//! that frame's external factors on the estimator (they enter the following
//! solves while the frame is in the window):
//!
//! - **static hold**: a zero velocity while the IMU has shown no motion
//!   since the start;
//! - **wheel velocity**: the newest wheel odometry's twist, when it is within
//!   0.1 s of the frame;
//! - **map priors**: each map fix the map localization used
//!   ([`VioFeedback::fixes`]) on the frame it was paired with.
//!
//! It also decides what is output. The lost-tracking monitor holds the
//! estimates back while tracking is weak and resets the estimator when it is
//! lost. A map localization's recovery request
//! ([`VioFeedback::recover_requests`]) resets it too. With the wheel bridge,
//! the outputs follow the wheel odometry through the outage and the VIO
//! continues from where the wheels took the robot, so the output frame
//! never jumps ([`VioPose::reset_count`] stays).

use std::sync::{Arc, Mutex};

use nalgebra::Vector3;
use visloc_basalt::vio::StaticHold;
use visloc_basalt::vio_live::external::{
    map_prior_factor, wheel_velocity_factor, ExternalNoise, FrameStamps,
};
use visloc_basalt::vio_live::odom_bridge::{BridgeState, OdomBridge};
use visloc_basalt::vio_live::tracking::{TrackingConfig, TrackingMonitor, TrackingVerdict};
use visloc_basalt::ImuSample;
use visloc_core::geometry::SE3;

use crate::msgs::{se3_arrays, OdomFix, VioFeedback, VioPose, WheelOdometry};
use crate::vio::VioCore;

/// A wheel twist describes a frame only this close to it (ns).
const WHEEL_VELOCITY_MAX_GAP_NS: i64 = 100_000_000;
/// A map fix belongs to the frame stamped within this of it (ns).
const FIX_FRAME_TOLERANCE_NS: i64 = 1_000_000;

/// What [`VioFusion`] does. Everything is off by default: the VIO behaves
/// as [`crate::tasks::BasaltVioTask`].
#[derive(Clone, Debug, PartialEq)]
pub struct FusionOptions {
    /// Feed the wheel odometry's twist into the estimator on every frame
    /// (wheel-inertial odometry).
    pub wheel_velocity: bool,
    /// Through lost tracking, carry the outputs on with the wheel odometry
    /// (needs the lost-tracking monitor or failures of the estimator).
    pub wheel_bridge: bool,
    /// The wheel odometry's body in the IMU frame (`T_imu_wheel`).
    pub imu_from_wheel: SE3,
    /// Feed the map fixes the map localization used into the estimator as
    /// pose priors.
    pub map_prior: bool,
    /// Reset the estimator when the map localization asks for it.
    pub map_recover: bool,
    /// A zero velocity on every frame until the IMU first shows motion.
    pub static_hold: bool,
    pub tracking: TrackingConfig,
    pub noise: ExternalNoise,
}

impl Default for FusionOptions {
    fn default() -> Self {
        Self {
            wheel_velocity: false,
            wheel_bridge: false,
            imu_from_wheel: SE3::identity(),
            map_prior: false,
            map_recover: false,
            static_hold: false,
            tracking: TrackingConfig::default(),
            noise: ExternalNoise::default(),
        }
    }
}

/// Diagnostics of a [`VioFusion`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FusionCounters {
    /// Map fixes queued as pose priors, and those whose frame was unknown
    /// (too old, or from before a reset).
    pub priors_used: u64,
    pub priors_missed: u64,
    /// Frames given a wheel velocity, and a static-hold zero velocity.
    pub velocities_used: u64,
    pub static_holds: u64,
    /// Estimates held back by the lost-tracking monitor.
    pub held: u64,
    /// Estimator resets: lost tracking, and map localization's requests.
    pub lost: u64,
    pub recoveries: u64,
    /// Outages bridged on wheel odometry, and the poses output from it.
    pub outages: u64,
    pub wheel_poses: u64,
}

/// What to do with an estimate.
pub enum Verdict {
    /// Output it (moved into the output frame).
    Output(VioPose),
    /// Hold it back: tracking is not trusted yet.
    Hold,
    /// Reset the estimator, for this reason.
    Reset(String),
}

/// See the module docs.
pub struct VioFusion {
    options: FusionOptions,
    monitor: TrackingMonitor,
    bridge: OdomBridge,
    frame_stamps: FrameStamps,
    static_hold: Option<StaticHold>,
    latest_wheel: Option<WheelOdometry>,
    /// Wheel readings since the last [`Self::bridged_poses`].
    new_wheels: Vec<WheelOdometry>,
    pending_fixes: Vec<OdomFix>,
    recover_seen: u64,
    recover_pending: bool,
    /// Output frame resets (not bridged), for [`VioPose::reset_count`].
    output_resets: u32,
    last_frame_id: u64,
    cam_time_offset_ns: i64,
    counters: Arc<Mutex<FusionCounters>>,
}

impl VioFusion {
    pub fn new(options: FusionOptions, cam_time_offset_ns: i64) -> Self {
        Self {
            monitor: TrackingMonitor::new(options.tracking),
            static_hold: options.static_hold.then(StaticHold::default),
            options,
            bridge: OdomBridge::new(),
            frame_stamps: FrameStamps::new(64),
            latest_wheel: None,
            new_wheels: Vec::new(),
            pending_fixes: Vec::new(),
            recover_seen: 0,
            recover_pending: false,
            output_resets: 0,
            last_frame_id: 0,
            cam_time_offset_ns,
            counters: Arc::new(Mutex::new(FusionCounters::default())),
        }
    }

    /// The counters, shared (readable while the fusion runs on a worker
    /// thread).
    pub fn counters_handle(&self) -> Arc<Mutex<FusionCounters>> {
        Arc::clone(&self.counters)
    }

    fn count(&self, update: impl FnOnce(&mut FusionCounters)) {
        update(&mut self.counters.lock().unwrap_or_else(|e| e.into_inner()));
    }

    pub fn add_wheel(&mut self, wheel: WheelOdometry) {
        if self.options.wheel_bridge {
            self.new_wheels.push(wheel.clone());
        }
        self.latest_wheel = Some(wheel);
    }

    pub fn add_feedback(&mut self, feedback: VioFeedback) {
        if self.options.map_prior {
            self.pending_fixes.extend(feedback.fixes);
        }
        if self.options.map_recover && feedback.recover_requests > self.recover_seen {
            self.recover_pending = true;
        }
        self.recover_seen = self.recover_seen.max(feedback.recover_requests);
    }

    /// A recovery the map localization asked for since the last call.
    pub fn take_recovery(&mut self) -> Option<String> {
        if !std::mem::take(&mut self.recover_pending) {
            return None;
        }
        self.count(|c| c.recoveries += 1);
        Some("map localization: the map's fixes show the VIO left the map".into())
    }

    /// Before a frame is estimated: its IMU samples, for the static hold.
    /// Returns whether the frame is still held.
    pub fn observe_imu(&mut self, samples: &[ImuSample]) -> bool {
        self.static_hold
            .as_mut()
            .is_some_and(|hold| hold.observe(samples))
    }

    /// After a frame is estimated: queues its factors on `core` and decides
    /// the output. `still` is [`Self::observe_imu`]'s answer for the frame,
    /// `gyro` its last raw gyro sample.
    pub fn estimated(
        &mut self,
        core: &mut VioCore,
        mut pose: VioPose,
        still: bool,
        gyro: Option<Vector3<f64>>,
    ) -> Verdict {
        let speed = Vector3::from(pose.velocity_world_m_s).norm();
        match self
            .monitor
            .update(pose.camera_stamp_ns, pose.observation_count as usize, speed)
        {
            TrackingVerdict::Publish => {}
            TrackingVerdict::Hold => {
                self.count(|c| c.held += 1);
                return Verdict::Hold;
            }
            TrackingVerdict::Lost(reason) => {
                self.count(|c| c.lost += 1);
                return Verdict::Reset(format!("tracking lost ({reason})"));
            }
        }
        let frame_id = pose.frame_id;
        self.last_frame_id = frame_id;
        self.frame_stamps.record(pose.camera_stamp_ns, frame_id);
        if still {
            if let Some(hold) = &self.static_hold {
                core.add_external_factor(hold.factor(frame_id));
                self.count(|c| c.static_holds += 1);
            }
        }
        if self.options.wheel_velocity {
            let angular = gyro.map(|gyro| gyro - Vector3::from(pose.gyro_bias_rad_s));
            if let (Some(wheel), Some(angular)) = (&self.latest_wheel, angular) {
                if (wheel.stamp_ns - pose.camera_stamp_ns).abs() <= WHEEL_VELOCITY_MAX_GAP_NS {
                    core.add_external_factor(wheel_velocity_factor(
                        frame_id,
                        self.options.imu_from_wheel.clone(),
                        angular,
                        Vector3::from(wheel.linear_velocity_m_s),
                        &self.options.noise,
                    ));
                    self.count(|c| c.velocities_used += 1);
                }
            }
        }
        if self.options.map_prior {
            let odom_from_vio = self.bridge.offset().clone();
            for fix in std::mem::take(&mut self.pending_fixes) {
                match self
                    .frame_stamps
                    .frame_at(fix.stamp_ns, FIX_FRAME_TOLERANCE_NS)
                {
                    Some(fix_frame) => {
                        core.add_external_factor(map_prior_factor(
                            fix_frame,
                            &fix.se3(),
                            &SE3::identity(),
                            &odom_from_vio,
                            &self.options.noise,
                        ));
                        self.count(|c| c.priors_used += 1);
                    }
                    None => self.count(|c| c.priors_missed += 1),
                }
            }
        }
        if self.options.wheel_bridge {
            let out = self.bridge.vio(&pose.se3());
            let velocity = self.bridge.offset().rotation * Vector3::from(pose.velocity_world_m_s);
            let (translation, rotation_xyzw) = se3_arrays(&out);
            pose.translation = translation;
            pose.rotation_xyzw = rotation_xyzw;
            pose.velocity_world_m_s = velocity.into();
        }
        pose.reset_count = self.output_resets;
        pose.on_wheels = false;
        Verdict::Output(pose)
    }

    /// After the estimator was reset: forgets its frames, and with the
    /// wheel bridge starts (or keeps) carrying the outputs on the wheels.
    pub fn reset(&mut self) {
        self.frame_stamps.clear();
        let missed = std::mem::take(&mut self.pending_fixes).len() as u64;
        self.count(|c| c.priors_missed += missed);
        self.monitor.restart();
        let new_outage = self.bridge.state() == BridgeState::Vio;
        let bridged = self.options.wheel_bridge
            && match &self.latest_wheel {
                Some(wheel) => {
                    let pose = self.wheel_in_imu(wheel);
                    self.bridge.lost(&pose)
                }
                None => false,
            };
        if bridged {
            if new_outage {
                self.count(|c| c.outages += 1);
            }
            // Readings before the loss are behind the bridge's start.
            self.new_wheels.clear();
        } else {
            self.output_resets += 1;
        }
    }

    /// Whether the outputs currently come from the wheels.
    pub fn on_wheels(&self) -> bool {
        self.bridge.state() == BridgeState::Wheels
    }

    /// While tracking is lost and bridged: one pose per wheel reading since
    /// the last call, carried on from the last VIO pose.
    pub fn bridged_poses(&mut self) -> Vec<VioPose> {
        let wheels = std::mem::take(&mut self.new_wheels);
        if !self.on_wheels() {
            return Vec::new();
        }
        let mut poses = Vec::new();
        for wheel in wheels {
            let in_imu = self.wheel_in_imu(&wheel);
            let Some(pose) = self.bridge.wheels(&in_imu) else {
                continue;
            };
            let imu_from_wheel_rotation = self.options.imu_from_wheel.rotation;
            let velocity = pose.rotation
                * (imu_from_wheel_rotation * Vector3::from(wheel.linear_velocity_m_s));
            let (translation, rotation_xyzw) = se3_arrays(&pose);
            poses.push(VioPose {
                frame_id: self.last_frame_id,
                stamp_ns: wheel.stamp_ns + self.cam_time_offset_ns,
                camera_stamp_ns: wheel.stamp_ns,
                translation,
                rotation_xyzw,
                velocity_world_m_s: velocity.into(),
                reset_count: self.output_resets,
                on_wheels: true,
                ..VioPose::default()
            });
        }
        let bridged = poses.len() as u64;
        self.count(|c| c.wheel_poses += bridged);
        poses
    }

    /// The IMU's pose in the wheel odometry's frame at a wheel reading.
    fn wheel_in_imu(&self, wheel: &WheelOdometry) -> SE3 {
        wheel.se3().compose(&self.options.imu_from_wheel.inverse())
    }
}
