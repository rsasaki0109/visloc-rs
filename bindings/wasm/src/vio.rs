//! A live monocular-inertial VIO session: IMU samples and camera frames go
//! in as they arrive, a pose per frame comes out.
//!
//! The estimator is the Basalt port's (`BasaltVioEstimatorAdapter`: direct
//! KLT frontend, sliding-window VIO), built from a one-camera calibration as
//! `basalt_euroc_vio_demo --mono` builds it. A phone camera is an ideal
//! pinhole here (Double Sphere with `xi = alpha = 0`): its pipeline delivers
//! undistorted frames.
//!
//! Each frame is handed the IMU samples since the previous frame, as the
//! EuRoC reader slices them (strictly after the previous frame, through this
//! one), so frames the caller drops simply lengthen the next interval. A
//! frame is only ready once an IMU sample at or after its timestamp has
//! arrived: that sample both closes the interval and, for the first frame,
//! aligns the initial pose with gravity.
//!
//! Monocular VIO on phone data occasionally diverges for good (on ADVIO's
//! iPhone recordings: a near-static, low-parallax start or a stretch with
//! few landmarks, after which a runaway gyro / accelerometer bias absorbs
//! the visual residuals and the speed grows without bound). A [`Watchdog`]
//! notices the implausible state, restarts the estimator, and anchors the
//! new estimate to the last good position and heading, so the trajectory
//! the caller sees continues in one world frame.

use std::collections::VecDeque;

use nalgebra::{Matrix3, Rotation3, UnitQuaternion, Vector2, Vector3, Vector6};
use visloc_basalt::config::BasaltConfig;
use visloc_basalt::vio::{ExternalFactor, ExternalMeasurement, OutlierFilter};
use visloc_basalt::{
    BasaltAdapterOutput, BasaltCalibration, BasaltFrame, BasaltNavState, BasaltVioEstimatorAdapter,
    DoubleSphereCamera, ImuSample, RawU16Image, StereoFrame, TrackFrameOutput,
};
use visloc_core::geometry::SE3;

use crate::gpu_flow::{GpuContext, GpuFlow};
use crate::loops::{LoopCloser, LoopConfig, Pinhole};
use crate::moving_start::{self, ClockedStart, MovingStart, StartFrame};
use crate::sync::{SyncEstimate, TimeSync};

/// The pinned EuRoC configuration the phone settings start from.
const EUROC_CONFIG: &str = include_str!("../../../configs/basalt/euroc_config.json");

/// Feature-grid cells across the frame's short side. The frontend keeps at
/// most one new point per cell: the EuRoC file's 50 px suits its 752 x 480
/// frames, but caps a phone's 360 px frames at about 60 points (median 13
/// landmarks on an iPhone). On 90 s of ADVIO's advio-02 and advio-13, 13
/// cells across (28 px at 360 px) cut the trajectory error by a third and
/// the scale error from 5-8 % to 0.4-2 %, for about 45 % more time per frame.
const GRID_CELLS_ACROSS: f64 = 13.0;

/// Least distance (m) between two observations of a track for a new
/// landmark (`vio_min_triangulation_dist`; the EuRoC file's 5 cm suits a
/// stereo rig on a drone). A hand-held phone that mostly turns rarely moves
/// 5 cm between keyframes: on an iPhone recording, 1 cm raised the median of
/// landmarks in view from 31 to 84 and the frames tracking from 85 % to 95 %;
/// on ADVIO's four walks it left the trajectory error unchanged within the
/// runs' spread and had the fewest resets (3 against 8), for about 40 % more
/// time per frame.
const MIN_TRIANGULATION_M: f64 = 0.01;
/// Observations this far (px) from where the solved window puts their
/// landmark are dropped, and the window solved again (`vio_filter_outliers`,
/// `vio_outlier_threshold`; off in the EuRoC file). Where a near edge crosses
/// a far line (a tree trunk before a roof) the crossing looks like a corner
/// and tracks well, but is no point of the scene. In the simulator's street
/// 5 % of such observations made the estimate 12 % too fast. On ADVIO (seven
/// walks, 21 stretches of 40 s) 2 px took the mean trajectory error from
/// 1.27 m to 1.12 m and the resets from 5 to 3. Many crossings stay under
/// 2 px. 1 px with a tighter robust loss ([`HUBER`]) took the simulator's
/// street from 7 % to 4 % too fast, and ADVIO's mean from 1.03 m to 0.96 m
/// (as measured since; resets 1 to 0). Points under 1 px off still stretched
/// the street, by a third where a near trunk hid much of the view: 0.7 px,
/// with the loss tightened alike, took the median error of 28 swaying walks
/// there from 0.61 m to 0.32 m, and ADVIO's mean (42 stretches of 40 s) from
/// 0.91 m to 0.87 m. 0.5 px did better in the street (0.17 m), but dropped
/// good points on ADVIO (0.93 m, one stretch from 0.39 m to 1.64 m).
const OUTLIER_PX: f64 = 0.7;
/// The robust loss' threshold, in standard deviations (0.5 px) of an
/// observation (`vio_obs_huber_thresh`; 1 in the EuRoC file), against what
/// stays under [`OUTLIER_PX`].
const HUBER: f64 = 0.35;
/// While a frame sees fewer landmarks than this, [`LOOSE_OUTLIER_PX`]
/// applies (`vio_outlier_sparse_landmarks`): on ADVIO's advio-16, with the
/// clock 10 ms off, 1 px throughout dropped good points in a stretch with
/// 5-20 in view and lost track. 40 kept all six starts tried there, 60 went
/// 2.6 m off from one.
const SPARSE_LANDMARKS: usize = 40;
/// At a keyframe that still sees this many landmarks, the new ones enter the
/// solve only once the outlier filter has tested them
/// (`vio_screen_new_landmarks`). Before, bad new points moved the pose by up
/// to 10 cm at a keyframe and back in the next frame: in the simulator's
/// crowded street the path came out 16 % too long, now 4 %. Without the
/// limit, two stretches of ADVIO with some 20 landmarks at keyframes ran off
/// (1.4 to 4.7 m, 0.5 to 1.9 m); 70 does as well as 40.
const SCREEN_NEW_LANDMARKS: usize = 40;
/// The outlier threshold and robust loss for a state that may itself be
/// off: with few landmarks (the threshold only), and for
/// [`LOOSE_AFTER_HOLD_S`] after a still hold.
const LOOSE_OUTLIER_PX: f64 = 2.0;
const LOOSE_HUBER: f64 = 1.0;
/// A hold ends some time after the phone starts to move, at an estimated
/// speed of zero. Until the estimate caught up, good points miss by more
/// than [`OUTLIER_PX`], and dropping them slows it further: in the
/// simulator's walk after a stop, the speed was still 20 % low 2 s later.
/// 2, 4 and 6 s did about the same there. The rest before the first move
/// ([`StillHold::start_max_flow_px`]) ends at the first motion: loosening after it
/// too lost what 1 px gains on the simulator's orbits.
const LOOSE_AFTER_HOLD_S: f64 = 4.0;
/// The still-start gate judges motion over at least this long (every other
/// frame at 60 Hz), so its threshold means the same at either rate.
const MIN_GATE_INTERVAL_NS: i64 = 25_000_000;
/// How long samples are kept for a (re)start: over [`StillStart::max_wait_s`].
const RECENT_IMU_NS: i64 = 3_000_000_000;
/// The frames kept for a start in motion: the last so many ns, this far apart.
const START_WINDOW_NS: i64 = 2_050_000_000;
const START_FRAME_INTERVAL_NS: i64 = 95_000_000;
/// Between two tries to solve for such a start.
const SOLVE_INTERVAL_NS: i64 = 480_000_000;
/// After landmarks were seen, frames without one for this long report
/// coasting (two frames at 30 Hz, three at 60).
const COAST_AFTER_S: f64 = 0.025;

/// The gyroscope's noise ([`PhoneRig::gyro_noise`]) is far above the
/// sensor's: it covers what a small timing error makes of a shaking phone's
/// rotation, which grows with the angular acceleration. Below this RMS of it
/// (rad/s²) over [`GYRO_JITTER_WINDOW_NS`] the noise shrinks with its
/// [`GYRO_JITTER_POWER`].
/// On ADVIO, walking has a median of 4-15 and a smooth turn 1-2. In such a
/// turn, blurred and with people crossing (advio-01), a few bad points
/// outweighed the gyroscope and tilted the estimate by degrees, and 12 of 35
/// starts there ran away; with the noise in proportion to it, 1. A third of the noise throughout
/// raised the mean error of 16 other stretches from 0.98 m to 1.02 m, a tenth
/// lost track; this left it at 0.99 m.
const GYRO_JITTER_RAD_S2: f64 = 4.0;
/// A hand's sway in the simulator (1.5 rad/s²) is no walk either: in
/// proportion, the noise stayed at 0.4 of the rig's, and points slightly off
/// in the crowded street tilted the estimate. Mean errors with powers of 1, 2
/// and 3: 0.45, 0.24 and 0.19 m on six walks there, 0.877, 0.877 and 0.875 m
/// on 42 stretches of ADVIO, and 0.81, 1.01 and 0.90 m on 14 with the clock
/// 30 ms off, where a slow walk has more error than it is told.
const GYRO_JITTER_POWER: i32 = 3;
const GYRO_JITTER_WINDOW_NS: i64 = 300_000_000;
/// It is taken between the means of stretches at least this long (one sample
/// at a browser's 60 Hz): from sample to sample, a 240 Hz sensor's white noise
/// alone reads as 2-3 rad/s².
const GYRO_JITTER_STEP_NS: i64 = 15_000_000;
/// The noise density (rad/s/√Hz) it does not go below (a rig's own, if that is
/// lower, stays as it is).
const GYRO_NOISE_FLOOR: f64 = 7.2e-4;

/// Least frames after a keyframe before the next (`vio_min_frames_after_kf`;
/// 5 in the EuRoC file) and the non-keyframe states kept in the window
/// (`vio_max_states`; 3). A monocular window gets new landmarks only at
/// keyframes, and a phone that turns loses most of its tracks within the
/// EuRoC file's five frames. Together, 2 and 2 raised the median of
/// landmarks in view on three iPhone recordings from 85 to 93, the frames
/// tracking from 90 % to 94 %, and on ADVIO's four walks cut the trajectory
/// error from 3.8 m to 2.6 m and the scale error from 13 % to 4 %.
///
/// With what the VIO has gained since, a short spacing no longer pays: over
/// so little motion, errors of 0.16 px in the tracks turn into scale. Mean errors with 2, 5 and 8: the
/// simulator's crowded street 0.16, 0.11 and 0.09 m, its realistic phone high
/// in a warehouse 0.97, 0.76 and 0.48 m and driving 4.20, 4.05 and 3.71 m; 42
/// ADVIO stretches 0.88, 0.84 and 0.87 m. A keyframe before the spacing is up
/// when under half of the points are landmarks undid most of the gain
/// (warehouse and drive).
const MIN_FRAMES_AFTER_KF: u64 = 8;
const MAX_STATES: u64 = 2;

/// Seconds of motion samples before the first frame whose specific force is
/// averaged for its attitude. Basalt takes roll and pitch from the one
/// sample after the first frame, which suits a still drone at 200 Hz; a
/// hand-held phone that is being moved side to side to start accelerates by
/// 0.5-1 m/s², a tilt error of 3-6° that leaks gravity into the velocity.
/// After a still start the whole still stretch is averaged instead.
const GRAVITY_WINDOW_S: f64 = 0.5;

/// Samples before the first frame kept for it (the estimator only needs the
/// one at or after the frame to initialize).
const MAX_SAMPLES_BEFORE_FIRST_FRAME: usize = 32;

/// A phone's camera and IMU as the estimator sees them.
#[derive(Debug, Clone)]
pub struct PhoneRig {
    /// Size of the frames, pixels.
    pub width: u32,
    pub height: u32,
    /// Pinhole intrinsics at that size.
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    /// Radial-tangential distortion `[k1, k2, p1, p2]` of the frames (all
    /// zero: already undistorted). Frames are remapped to the pinhole
    /// camera before tracking.
    pub distortion: [f64; 4],
    /// `T_imu_cam`: camera axes and origin in the IMU (device) frame.
    pub imu_from_camera: SE3,
    /// Nominal IMU rate, Hz (Basalt discretizes the noise densities with it).
    pub imu_rate_hz: f64,
    /// Continuous-time white-noise densities: m/s²/√Hz and rad/s/√Hz.
    pub accel_noise: f64,
    pub gyro_noise: f64,
    /// Bias random walks: m/s³/√Hz and rad/s²/√Hz.
    pub accel_bias_walk: f64,
    pub gyro_bias_walk: f64,
    /// Frames tracked per second (30 or 60), as the page sets it and the
    /// recordings keep it. The session's own timings are in seconds, so no
    /// setting depends on it.
    pub frame_rate_hz: f64,
}

impl PhoneRig {
    /// The rear camera of a phone held upright in portrait, `offset` (m)
    /// from the IMU in the device frame. The device frame is the W3C one
    /// (and CoreMotion's / Android's): x right, y up the screen, z out of
    /// the screen. The camera looks out of the back (-z), with image x
    /// along device x and image y down the screen (-y).
    pub fn rear_portrait_camera_to_imu(offset: Vector3<f64>) -> SE3 {
        let columns = Matrix3::from_columns(&[
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(0.0, -1.0, 0.0),
            Vector3::new(0.0, 0.0, -1.0),
        ]);
        SE3::new(
            UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(columns)),
            offset,
        )
    }

    fn calibration(&self) -> Result<BasaltCalibration, String> {
        let camera = DoubleSphereCamera::new(
            self.fx,
            self.fy,
            self.cx,
            self.cy,
            0.0,
            0.0,
            self.width,
            self.height,
        )
        .map_err(|e| format!("camera: {e}"))?;
        Ok(BasaltCalibration {
            t_imu_cam: vec![self.imu_from_camera.clone()],
            cameras: vec![camera],
            resolutions: vec![(self.width, self.height)],
            calib_accel_bias: vec![0.0; 9],
            calib_gyro_bias: vec![0.0; 12],
            imu_update_rate_hz: self.imu_rate_hz,
            accel_noise_std: Vector3::repeat(self.accel_noise),
            gyro_noise_std: Vector3::repeat(self.gyro_noise),
            accel_bias_std: Vector3::repeat(self.accel_bias_walk),
            gyro_bias_std: Vector3::repeat(self.gyro_bias_walk),
            t_mocap_world: SE3::identity(),
            t_imu_marker: SE3::identity(),
            mocap_time_offset_ns: 0,
            mocap_to_imu_offset_ns: 0,
            cam_time_offset_ns: 0,
        })
    }
}

/// The estimator configuration: the pinned EuRoC file with `overrides`
/// (`"config.*"` keys) replacing its values.
pub fn config_with(overrides: &[(String, serde_json::Value)]) -> Result<BasaltConfig, String> {
    let mut json: serde_json::Value =
        serde_json::from_str(EUROC_CONFIG).map_err(|e| format!("config: {e}"))?;
    let values = json
        .get_mut("value0")
        .and_then(|v| v.as_object_mut())
        .ok_or("config: no value0 object")?;
    for (key, value) in overrides {
        values.insert(key.clone(), value.clone());
    }
    BasaltConfig::from_json(&json.to_string()).map_err(|e| format!("config: {e}"))
}

/// Least time between two starts from a carried state, seconds
/// ([`Watchdog::carry_over`]).
const CARRY_AGAIN_S: f64 = 5.0;

/// When the estimate of a hand-held phone is considered lost.
#[derive(Debug, Clone)]
pub struct Watchdog {
    pub enabled: bool,
    pub max_speed_m_s: f64,
    pub max_gyro_bias_rad_s: f64,
    pub max_accel_bias_m_s2: f64,
    /// Seconds in a row that track at least `min_tracks` points yet have no
    /// landmark connected (the estimator is then integrating the IMU only).
    pub max_unconnected_s: f64,
    pub min_tracks: usize,
    /// The same however few points are tracked, once some landmark was: a
    /// camera held to a plain wall or a curtain tracks none, and the estimate
    /// then goes wherever the IMU drifts, metres within seconds. Infinite by
    /// default: a walk goes on through a dark stretch, and is better guessed
    /// than stopped. Finite, for somebody who stays in a room, together with
    /// `carry_over` off.
    pub max_blind_s: f64,
    /// On a reset, the new estimate is anchored to the pose this long
    /// before the reset (a divergence builds up over about a second before
    /// it is noticed).
    pub anchor_back_s: f64,
    /// After losing the landmarks (a dark or covered camera), start the new
    /// estimate at the speed and attitude of that older pose, carried to the
    /// next frame by the IMU, rather than waiting for stillness: at a steady
    /// speed neither the still start nor the start in motion can tell the
    /// speed. The other resets follow a divergence, which is under way for
    /// longer than `anchor_back_s`: on nine of them on ADVIO, carrying over
    /// raised the mean trajectory error from 2.6 m to 3.0 m. Nor when the
    /// last carried start is under 5 s old.
    pub carry_over: bool,
}

impl Default for Watchdog {
    fn default() -> Self {
        Self {
            enabled: true,
            max_speed_m_s: 3.0,
            max_gyro_bias_rad_s: 0.1,
            max_accel_bias_m_s2: 1.0,
            max_unconnected_s: 2.0,
            min_tracks: 20,
            max_blind_s: f64::INFINITY,
            anchor_back_s: 1.0,
            carry_over: true,
        }
    }
}

/// When a (re)started estimator may begin. Basalt starts a window at rest:
/// zero velocity, and roll and pitch from the specific force. A phone that is
/// moving then (the page used to ask for side-to-side motion to start) gets
/// no landmarks for the first second or so, integrates the wrong velocity,
/// triangulates its first landmarks against the drifted poses, and the window
/// diverges: on 60 three-second starts across four iPhone recordings, 27 %
/// reset: by the whole recording's estimate of the speed at the start, one
/// in eight under 0.2 m/s and five in seven above 0.5 m/s. The
/// motion sensors cannot tell a steady pan from rest, so the camera decides,
/// from the tracked points' motion left after the gyroscope's rotation (only
/// moving through space shifts points against the rotation: on two iPhone
/// recordings its median was 0.5-0.7 px a frame below 0.05 m/s, 1 px at
/// 0.1-0.2 m/s and 2.5 px at 0.3-0.5 m/s). The motion is measured over at
/// least 25 ms (every other frame at 60 Hz, which halves it per frame). While
/// the phone moves, each judgement starts a new estimator; after `still_s`
/// of stillness the estimator restarts once more with its attitude from the
/// still stretch alone.
///
/// The phone may set off before that. The first tenths of a second of it pass
/// for stillness frame by frame, and an estimator started then believes in
/// zero velocity at up to 0.3 m/s. So from `early_still_s` of stillness on,
/// each judgement starts an estimator from the still stretch so far, until the
/// points have moved `max_drift_rad` since it began: the last estimator then
/// goes on, as it started at rest. In the simulator, with 0.6 and 0.3 s of
/// rest left when the wait began, this took the mean trajectory error from
/// 0.11 and 0.18 m to 0.08 m.
#[derive(Debug, Clone)]
pub struct StillStart {
    pub enabled: bool,
    /// Median motion of the tracked points over the judged interval (one
    /// frame at 30 Hz) after the gyroscope's rotation, pixels.
    pub max_flow_px: f64,
    /// Largest angular rate in the interval, rad/s (above it, timing errors
    /// make the rotation's prediction unreliable).
    pub max_gyro_rad_s: f64,
    /// Points in both frames needed to judge.
    pub min_points: usize,
    /// Seconds of stillness before the estimator starts, over which its
    /// attitude is averaged. Over 0.18 s a hand's slow sway left the tilt
    /// 0.7-1.5° off in the simulator, over 1 s 0.24°.
    pub still_s: f64,
    /// Seconds of stillness after which a phone that sets off keeps the
    /// estimator started in it; 0 always waits for `still_s`. After 0.25 s
    /// the simulator's swaying hand made the estimate run away again, and
    /// 0.6 s came too late with 0.3 s of rest left before a slow first move.
    pub early_still_s: f64,
    /// Median motion of the tracked points since the still stretch began,
    /// radians (pixels over the focal length), after the gyroscope's rotation
    /// or in all, whichever is less, above which the phone has set off. In
    /// the simulator a camera at rest stayed under 0.0006.
    pub max_drift_rad: f64,
    /// Standard deviation of the first roll and pitch, degrees; 0 leaves
    /// them to the motion samples. The estimator otherwise turns its first
    /// attitude freely to explain the hand's acceleration, and the gravity
    /// that leaks runs the speed up; far points do not contradict it. The
    /// accelerometer's bias alone tilts gravity by 0.6° per 0.1 m/s².
    pub tilt_sigma_deg: f64,
    /// Seconds to wait for stillness before starting anyway.
    pub max_wait_s: f64,
    /// RMS of the specific force about its mean, m/s², over the last
    /// `accel_window_s` seconds, above which the phone is being carried:
    /// far points hardly move in the image of someone walking. On iPhone
    /// recordings 95 % of standing still was under 0.8, 95 % of walking over
    /// 0.9.
    pub max_accel_rms_m_s2: f64,
    pub accel_window_s: f64,
}

/// Starting the estimator in motion, when the phone was never still
/// ([`StillStart::max_wait_s`]): from the velocity and gravity that the frames
/// of the wait give ([`crate::moving_start`]), if they fit.
#[derive(Debug, Clone, PartialEq)]
pub struct MovingStartGate {
    pub enabled: bool,
    /// The share of the tracks that must fit.
    pub min_inliers: f64,
    /// Speeds taken as true, m/s.
    pub max_speed_m_s: f64,
    /// Seconds to try again, with the newest frames, when they do not fit.
    pub retry_s: f64,
    /// Standard deviation of the solved velocity, m/s, as a prior on the
    /// first frame's.
    pub velocity_sigma_m_s: f64,
    /// When they do not fit, try the frames' clock up to 60 ms off the
    /// IMU's, and keep the offset at which they do. With the clocks 30 ms
    /// apart, one first start in 16 fitted on ADVIO, and the others began at
    /// zero speed, some of them to run away later.
    pub find_clock_offset: bool,
}

impl Default for MovingStartGate {
    fn default() -> Self {
        Self {
            enabled: true,
            min_inliers: 0.6,
            max_speed_m_s: 2.5,
            retry_s: 1.5,
            velocity_sigma_m_s: 0.2,
            find_clock_offset: true,
        }
    }
}

impl Default for StillStart {
    fn default() -> Self {
        Self {
            enabled: true,
            max_flow_px: 1.2,
            max_gyro_rad_s: 1.0,
            min_points: 20,
            still_s: 1.0,
            early_still_s: 0.4,
            max_drift_rad: 0.001,
            tilt_sigma_deg: 2.0,
            max_wait_s: 2.0,
            max_accel_rms_m_s2: 0.8,
            accel_window_s: 0.5,
        }
    }
}

/// Zero velocity while the phone is held still, once tracking runs.
///
/// A monocular-inertial window barely observes its velocity when the phone
/// does not move: the accelerometer then measures gravity alone and the
/// landmarks give no parallax. Tracks on things that move in the scene
/// (people walking past) then pull the window, and the displayed position
/// creeps although the phone stays put. While the phone is judged still,
/// each frame gets a zero-velocity factor (`velocity_sigma_m_s` per axis),
/// which a few drifting tracks cannot outweigh.
///
/// Still means, over the frames since the last judgement (at least 25 ms,
/// as for [`StillStart`]): the median motion of the tracked points after
/// the gyroscope's rotation is under `max_flow_px` (a median, so the
/// points on people passing through a minority of the view do not count),
/// the angular rate stays under `max_gyro_rad_s`, and the specific force,
/// turned to one frame by the gyroscope, varies by at most
/// `max_accel_rms_m_s2` (RMS about its mean) over the last
/// `accel_window_s`. The camera alone could take a walk past a far wall for
/// stillness; the steps cannot hide from the accelerometer: walking on
/// ADVIO's advio-02 it never went under 0.51 m/s² over 0.3 s (1 % of the
/// windows under 0.67), where its first, slow seconds read 0.18-0.3. The
/// hold starts after `hold_after_s` of stillness and ends at the first
/// judgement that is not. It waits for `settle_s` of tracking: before its
/// first landmarks the window needs the phone's motion to triangulate, and
/// a slow first move past a far wall can look still (on a synthetic scene,
/// holding through such a move right after the first landmarks collapsed
/// the scale).
///
/// Smooth motion past far points passes all three tests: a camera gliding
/// at a constant 1.2 m/s, looking down an aisle at points about 7 m away,
/// moves them under 0.8 px a frame and shows the accelerometer nothing. One
/// to three frames of zero velocity there took the simulator's scale from
/// 1.00 to 0.4-0.7. So a hold does not start while the estimate itself moves
/// faster than `max_speed_m_s`; a phone that really stopped has its speed
/// near zero by the end of `hold_after_s`.
///
/// Slow motion passes too, frame by frame: 0.8 px a frame at 30 Hz is a walk
/// at 0.3 m/s past a wall 3 m away. So the points must also stay within
/// `max_drift_rad` of where they were `hold_after_s` ago, where a walk adds
/// up and a hand's sway mostly does not.
///
/// The rest before the first move is held apart, from the still start's
/// first frame on and without `settle_s`. Unheld, the accelerometer's bias
/// passes for motion there: the estimate drifted up to 9 cm off at 0.3 m/s
/// before the simulator's camera had moved 1 mm, triangulated points from
/// that false baseline at 100 m and more, and kept the wrong scale. That
/// hold compares each frame with the first one, so that a slow move adds up,
/// and ends for good once the points moved `start_max_flow_px`.
///
/// A hand's sway ends it within a few frames, though the phone has not set
/// off: over the next second it moves a centimetre or two, less than the
/// accelerometer's error adds up to. Points triangulated from that false
/// motion lay at 30-100 m instead of 11 m in the simulator's street, too far
/// to hold the velocity, and 13 of 32 starts ran away. So when the points
/// moved more than `sway_rad` while the session waited for stillness, each
/// frame after the hold gets a loose zero velocity
/// (`sway_velocity_sigma_m_s`) until they moved `sway_max_drift_rad`: 2 of 32.
/// A camera at rest gets none: there it only slowed the first move, and took
/// the simulator's mean error from 0.10 m to 0.25 m (at 0.1 m/s).
#[derive(Debug, Clone)]
pub struct StillHold {
    pub enabled: bool,
    /// Median motion of the tracked points after the gyroscope's rotation,
    /// pixels over the judged interval (one frame at 30 Hz). Stricter than
    /// [`StillStart::max_flow_px`]: on iPhone recordings the median was
    /// 0.5-0.7 px below 0.05 m/s and 1 px at 0.1-0.2 m/s.
    pub max_flow_px: f64,
    /// Median motion of the tracked points over the last `hold_after_s`,
    /// radians (pixels over the focal length), after the gyroscope's rotation
    /// or in all, whichever is less. In the simulator a camera that stopped
    /// dead stayed under 0.002 (0.003 just after the stop), a slow walk was
    /// 0.004-0.05; phones held still at the end of ADVIO walks 0.002-0.008.
    pub max_drift_rad: f64,
    /// Largest angular rate, rad/s.
    pub max_gyro_rad_s: f64,
    /// RMS of the specific force about its mean, m/s², over the last
    /// `accel_window_s` seconds.
    pub max_accel_rms_m_s2: f64,
    pub accel_window_s: f64,
    /// Largest speed of the last estimate, m/s, at which a hold may start (a
    /// running hold does not look at it).
    pub max_speed_m_s: f64,
    /// Points in both frames needed to judge.
    pub min_points: usize,
    /// Seconds of stillness before the hold starts.
    pub hold_after_s: f64,
    /// Seconds of tracking (since the window's first landmarks) before any
    /// hold: a young window's scale rests on little motion, and holding it
    /// through a slow first move collapses it.
    pub settle_s: f64,
    /// Median motion of the tracked points since the still start's first
    /// frame, pixels, that ends the hold there: just above a still camera's
    /// noise (up to 0.13 px in the simulator), as every pixel held through is
    /// motion lost. 0 holds nothing there.
    pub start_max_flow_px: f64,
    /// 1-sigma of the zero velocity, m/s per axis: loose enough for a hand's
    /// sway of a few cm/s.
    pub velocity_sigma_m_s: f64,
    /// Median motion of the tracked points during the still start's wait,
    /// radians (pixels over the focal length), above which a hand sways the
    /// phone. In the simulator a camera at rest stayed under 0.001, a
    /// swaying one was over 0.007.
    pub sway_rad: f64,
    /// Median motion of the tracked points since the still start's first
    /// frame, radians, that ends the loose hold. The sway alone moved them
    /// by 0.007-0.009 in a second: at 0.008 too many holds ended before the
    /// phone set off, and more starts ran away.
    pub sway_max_drift_rad: f64,
    /// 1-sigma of the loose hold's zero velocity, m/s per axis; 0 holds
    /// nothing. 0.1 stopped every runaway but slowed the first steps: the
    /// mean error of a swaying phone's walks in a room, a corridor and a
    /// warehouse went from 0.09 m to 0.15 m, and stayed with 0.2.
    pub sway_velocity_sigma_m_s: f64,
}

impl Default for StillHold {
    fn default() -> Self {
        Self {
            enabled: true,
            max_flow_px: 0.8,
            max_drift_rad: 0.005,
            max_gyro_rad_s: 0.3,
            max_accel_rms_m_s2: 0.4,
            accel_window_s: 0.3,
            max_speed_m_s: 0.3,
            min_points: 20,
            hold_after_s: 0.5,
            settle_s: 1.0,
            start_max_flow_px: 0.25,
            velocity_sigma_m_s: 0.02,
            sway_rad: 0.003,
            sway_max_drift_rad: 0.016,
            sway_velocity_sigma_m_s: 0.2,
        }
    }
}

/// A frame the [`StillHold`] judgement looks back to.
struct TrailFrame {
    timestamp_ns: i64,
    tracks: std::collections::HashMap<u64, (f32, f32)>,
    /// Rotation from this frame to the next judged one.
    turn: UnitQuaternion<f64>,
}

/// The [`StillHold`] judgement's running state.
#[derive(Default)]
struct HoldState {
    /// The reference frame's tracks and time.
    tracks: std::collections::HashMap<u64, (f32, f32)>,
    tracks_ns: Option<i64>,
    /// The judged frames of the last [`StillHold::hold_after_s`] before the
    /// reference frame, oldest first.
    trail: std::collections::VecDeque<TrailFrame>,
    /// Rotation and largest angular rate since the reference frame.
    turn: UnitQuaternion<f64>,
    max_gyro: f64,
    /// Since when the phone has been judged still.
    still_since_ns: Option<i64>,
    /// The last judgement held.
    holding: bool,
    /// The last frame held.
    held_ns: Option<i64>,
}

/// The first frame of a rest, to tell when it ends: its tracks and the
/// rotation since.
struct RestFrame {
    tracks: std::collections::HashMap<u64, (f32, f32)>,
    turn: UnitQuaternion<f64>,
}

impl RestFrame {
    /// Median motion of the points to `tracks`, pixels: beyond the
    /// gyroscope's rotation, or all of it if that is less (over a second its
    /// bias alone turns the points by a pixel). None with fewer than
    /// `min_points` in both frames.
    fn moved_px(
        &self,
        rig: &PhoneRig,
        tracks: &[(u64, f32, f32)],
        min_points: usize,
    ) -> Option<f64> {
        [self.turn, UnitQuaternion::identity()]
            .iter()
            .filter_map(|turn| {
                let flow = residual_flow(rig, &self.tracks, tracks, turn);
                (flow.len() >= min_points).then(|| median(flow)).flatten()
            })
            .min_by(f64::total_cmp)
    }
}

/// Where the session stands after a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// Waiting for the phone to be held still before starting
    /// ([`StillStart`]).
    Waiting,
    /// No landmark in the window yet since the (re)start.
    Initializing,
    Tracking,
    /// No landmark seen in this frame or the one before, after some were:
    /// the pose comes from the IMU alone (fast motion blurs the frames or
    /// moves the points too far for the tracker) until the camera's points
    /// connect again or the watchdog gives up.
    Coasting,
    /// The watchdog restarted the estimator after this frame.
    Reset(ResetReason),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResetReason {
    Speed,
    GyroBias,
    AccelBias,
    NoLandmarks,
    NonFinite,
}

impl ResetReason {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Speed => "speed",
            Self::GyroBias => "gyro-bias",
            Self::AccelBias => "accel-bias",
            Self::NoLandmarks => "no-landmarks",
            Self::NonFinite => "non-finite",
        }
    }
}

/// How far each point of `reference` moved to its place in `tracks`
/// (pixels), beyond what `turn` (IMU at the newer frame in IMU at the
/// reference frame) explains: only moving through space, or a point that
/// moves itself, leaves any.
fn residual_flow(
    rig: &PhoneRig,
    reference: &std::collections::HashMap<u64, (f32, f32)>,
    tracks: &[(u64, f32, f32)],
    turn: &UnitQuaternion<f64>,
) -> Vec<f32> {
    // Where each point of the reference frame would be after the rotation
    // alone (points at infinity), against where it was tracked.
    let imu_from_camera = rig.imu_from_camera.rotation;
    let this_from_last = (imu_from_camera.inverse() * turn * imu_from_camera).inverse();
    tracks
        .iter()
        .filter_map(|(id, x, y)| {
            let &(px, py) = reference.get(id)?;
            let bearing = Vector3::new(
                (f64::from(px) - rig.cx) / rig.fx,
                (f64::from(py) - rig.cy) / rig.fy,
                1.0,
            );
            let b = this_from_last * bearing;
            if b.z <= 0.0 {
                return None;
            }
            let (qx, qy) = (rig.fx * b.x / b.z + rig.cx, rig.fy * b.y / b.z + rig.cy);
            Some((f64::from(*x) - qx).hypot(f64::from(*y) - qy) as f32)
        })
        .collect()
}

/// The attitude (IMU in a gravity-aligned world) that this gravity in IMU
/// axes gives.
fn gravity_aligned(gravity: &Vector3<f64>) -> UnitQuaternion<f64> {
    let down = Vector3::new(0.0, 0.0, -1.0);
    UnitQuaternion::rotation_between(gravity, &down).unwrap_or_else(|| {
        UnitQuaternion::from_axis_angle(&Vector3::x_axis(), std::f64::consts::PI)
    })
}

/// `state` at `since`, carried to `until` by the samples between (biases
/// held).
fn integrate<'a>(
    mut state: BasaltNavState,
    mut since: i64,
    imu: impl Iterator<Item = &'a ImuSample>,
    until: i64,
) -> BasaltNavState {
    let gravity = Vector3::new(0.0, 0.0, -9.81);
    let mut step = |gyro: Vector3<f64>, accel: Vector3<f64>, ns: i64| {
        let dt = ns as f64 * 1e-9;
        let rotation = state.imu_to_world.rotation;
        let a = rotation * (accel - state.accel_bias_m_s2) + gravity;
        state.imu_to_world.translation += state.velocity_world_m_s * dt + 0.5 * a * dt * dt;
        state.velocity_world_m_s += a * dt;
        state.imu_to_world.rotation =
            rotation * UnitQuaternion::from_scaled_axis((gyro - state.gyro_bias_rad_s) * dt);
    };
    let mut last = None;
    for sample in imu {
        if since >= until {
            break;
        }
        if sample.timestamp_ns <= since {
            continue;
        }
        let end = sample.timestamp_ns.min(until);
        step(sample.gyro_rad_s, sample.accel_m_s2, end - since);
        since = end;
        last = Some((sample.gyro_rad_s, sample.accel_m_s2));
    }
    if let (Some((gyro, accel)), true) = (last, since < until) {
        step(gyro, accel, until - since);
    }
    state
}

/// The median of `values` (the upper one of an even count).
fn median(mut values: Vec<f32>) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mid = values.len() / 2;
    Some(f64::from(
        *values.select_nth_unstable_by(mid, f32::total_cmp).1,
    ))
}

/// The rotation about +z closest to `r`. Both worlds are gravity-aligned,
/// so a re-anchored estimate only turns about the vertical and keeps its own
/// roll and pitch.
fn yaw_part(r: &UnitQuaternion<f64>) -> UnitQuaternion<f64> {
    let m = r.to_rotation_matrix();
    let m = m.matrix();
    let yaw = (m[(1, 0)] - m[(0, 1)]).atan2(m[(0, 0)] + m[(1, 1)]);
    UnitQuaternion::from_axis_angle(&Vector3::z_axis(), yaw)
}

/// A frame between its IMU bookkeeping and its tracking.
struct Prepared {
    frame_id: u64,
    timestamp_ns: i64,
    imu: Vec<ImuSample>,
    initialization_imu: Option<ImuSample>,
    imu_samples: usize,
    max_gyro: f64,
    turn: UnitQuaternion<f64>,
    held: bool,
}

/// How a wait for stillness ([`StillStart`]) went on, on the frame where it did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StartEvent {
    /// The phone was still: the estimator starts at rest on the next frame.
    Still,
    /// It was not: the estimator started on this frame in this state.
    Moving(MovingStart),
    /// The state in motion was solved for, but did not fit (none: nothing to
    /// solve); it is tried again.
    MovingFailed(Option<MovingStart>),
    /// After a reset: the estimator started on this frame in the state from
    /// before it ([`Watchdog::carry_over`]), whose `inliers` were not judged.
    Carried(MovingStart),
    /// It started at zero velocity, neither still nor solved for.
    GaveUp,
}

/// What one processed frame produced.
#[derive(Debug, Clone)]
pub struct FrameUpdate {
    pub frame_id: u64,
    pub timestamp_ns: i64,
    /// IMU pose, velocity and biases after the frame.
    pub state: BasaltNavState,
    /// `T_w_c` of the frame.
    pub camera_to_world: SE3,
    pub is_keyframe: bool,
    /// Tracked points: track id and pixel position.
    pub tracks: Vec<(u64, f32, f32)>,
    /// Tracks connected to a landmark in the window.
    pub connected: usize,
    /// Why the frontend dropped tracks on this frame, and how many.
    pub track_rejects: Vec<(String, usize)>,
    pub imu_samples: usize,
    pub status: Status,
    /// The frame got a zero-velocity factor ([`StillHold`]).
    pub held: bool,
    /// Watchdog restarts so far.
    pub resets: u32,
    /// The loop closer kept this frame as its keyframe with this id
    /// ([`Session::enable_loops`]); what the frame saw is anchored to it.
    pub loop_keyframe: Option<u64>,
    /// A loop closed on this frame: [`Session::loop_corrections`] changed.
    pub loop_closed: bool,
    /// The start, on the frames where the wait for it moved on.
    pub start: Option<StartEvent>,
    /// [`Session::clock_offset_ns`].
    pub clock_offset_ns: i64,
}

/// Bilinear remap of distorted frames to the rig's pinhole camera: per
/// output pixel, the source pixel's top-left corner index and its 8-bit
/// fractional offsets (`None` where the source falls outside the frame).
struct Undistort {
    width: usize,
    source: Vec<Option<(u32, u8, u8)>>,
}

impl Undistort {
    fn new(rig: &PhoneRig) -> Option<Self> {
        let [k1, k2, p1, p2] = rig.distortion;
        if [k1, k2, p1, p2].iter().all(|&k| k == 0.0) {
            return None;
        }
        let (w, h) = (rig.width as usize, rig.height as usize);
        let source = (0..w * h)
            .map(|i| {
                let x = ((i % w) as f64 - rig.cx) / rig.fx;
                let y = ((i / w) as f64 - rig.cy) / rig.fy;
                let r2 = x * x + y * y;
                let radial = 1.0 + k1 * r2 + k2 * r2 * r2;
                let xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
                let yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
                let (u, v) = (rig.fx * xd + rig.cx, rig.fy * yd + rig.cy);
                if !(u >= 0.0 && v >= 0.0 && u < (w - 1) as f64 && v < (h - 1) as f64) {
                    return None;
                }
                let (u0, v0) = (u.floor(), v.floor());
                Some((
                    (v0 as usize * w + u0 as usize) as u32,
                    ((u - u0) * 256.0).min(255.0) as u8,
                    ((v - v0) * 256.0).min(255.0) as u8,
                ))
            })
            .collect();
        Some(Self { width: w, source })
    }

    /// The frame on the pinhole camera, in the estimator's 8-bit-in-u16
    /// layout; pixels with no source are black.
    fn apply(&self, gray: &[u8], dst: &mut Vec<u16>) {
        let w = self.width;
        dst.extend(self.source.iter().map(|s| {
            let Some((k, fx, fy)) = *s else { return 0 };
            let k = k as usize;
            let (fx, fy) = (u32::from(fx), u32::from(fy));
            let top = u32::from(gray[k]) * (256 - fx) + u32::from(gray[k + 1]) * fx;
            let bottom = u32::from(gray[k + w]) * (256 - fx) + u32::from(gray[k + w + 1]) * fx;
            // 16 fractional bits; round to 8-bit, stored in the high byte.
            let v = (top * (256 - fy) + bottom * fy + (1 << 15)) >> 16;
            (v.min(255) as u16) << 8
        }));
    }
}

/// The first frame's initialization sample: `next` (the first sample after
/// the frame) with its specific force replaced by the mean over the samples
/// from `since_ns` on, or over the last [`GRAVITY_WINDOW_S`] without it,
/// each rotated into `next`'s frame by the gyroscope, so the tilt is that of
/// gravity rather than of one sample's gravity plus the hand's acceleration.
/// `next` itself with fewer than five samples.
fn averaged_gravity<'a>(
    before: impl Iterator<Item = &'a ImuSample>,
    next: ImuSample,
    since_ns: Option<i64>,
) -> ImuSample {
    let start = since_ns.unwrap_or(next.timestamp_ns - (GRAVITY_WINDOW_S * 1e9) as i64);
    let window: Vec<ImuSample> = before
        .filter(|s| s.timestamp_ns >= start && s.timestamp_ns < next.timestamp_ns)
        .copied()
        .chain(std::iter::once(next))
        .collect();
    if window.len() < 5 {
        return next;
    }
    // Attitude of each sample relative to the first (the gyroscope value of a
    // sample covers the interval ending at it, as Basalt integrates it).
    let mut attitude = UnitQuaternion::identity();
    let mut sum = window[0].accel_m_s2;
    for pair in window.windows(2) {
        let dt = (pair[1].timestamp_ns - pair[0].timestamp_ns) as f64 * 1e-9;
        attitude *= UnitQuaternion::from_scaled_axis(pair[1].gyro_rad_s * dt);
        sum += attitude * pair[1].accel_m_s2;
    }
    let mean = sum / window.len() as f64;
    ImuSample::new(
        next.timestamp_ns,
        next.gyro_rad_s,
        attitude.inverse() * mean,
    )
}

/// A running estimator and the IMU samples it has not consumed yet.
pub struct Session {
    rig: PhoneRig,
    undistort: Option<Undistort>,
    pixel_scratch: Vec<u16>,
    overrides: Vec<(String, serde_json::Value)>,
    adapter: BasaltVioEstimatorAdapter,
    imu: VecDeque<ImuSample>,
    /// The last [`RECENT_IMU_NS`] of samples, consumed or not: a (re)started
    /// estimator's first state comes from them.
    recent_imu: VecDeque<ImuSample>,
    last_frame_ns: Option<i64>,
    next_frame_id: u64,
    pub watchdog: Watchdog,
    /// The power of the shaking that the gyroscope's noise shrinks with below
    /// 4 rad/s²: 3. In rooms, with a browser's motion samples and a third of
    /// the noise, 1 was better: 18 real walks were 0.16 m off on average, not
    /// 0.20 m, and one of them no longer ran away.
    pub gyro_jitter_power: i32,
    /// Maps the current estimator's world into the caller's.
    world_from_estimator: SE3,
    /// Recent IMU states in the caller's world with their times, newest
    /// last; the oldest is the newest one `anchor_back_s` old.
    recent: VecDeque<(i64, BasaltNavState)>,
    /// After a reset, the state the next estimator goes on from
    /// ([`Watchdog::carry_over`]), and when that last happened.
    carry: Option<(i64, BasaltNavState)>,
    carried_ns: Option<i64>,
    /// What the frames' timestamps lack to the IMU's clock, as a start in
    /// motion found it ([`MovingStartGate::find_clock_offset`]): taken off
    /// the IMU's, so that all here is on the frames' clock.
    clock_offset_ns: i64,
    /// Pose the next estimator's first frame is anchored to.
    /// It keeps its place, and turns with the phone until then.
    anchor: Option<SE3>,
    /// The time of the anchor's heading, and the gyroscope's bias to turn it by.
    anchor_turned: (i64, Vector3<f64>),
    /// Since when no landmark has been connected.
    unconnected_since_ns: Option<i64>,
    /// Run the estimator on every `estimate_every`th frame (1, the default:
    /// all); the others get the last update carried forward by the IMU. At
    /// 60 Hz, 2 tracks points on every frame and estimates at 30 Hz: on
    /// ADVIO's 60 fps walks 3.1 m against 4.3 m for every frame, but on a
    /// phone's 60 fps recording it reset once in three offsets where every
    /// frame did not, and the carried poses jump at each estimate.
    pub estimate_every: u32,
    /// The CPU frontend's frame number, and frames since the (re)start.
    front_seq: u64,
    front_count: u64,
    /// The last estimated frame's update.
    last_update: Option<FrameUpdate>,
    /// The frontend on the GPU, when attached; the time of the frame on it,
    /// and a frame's tracks waiting for the estimator.
    gpu: Option<GpuFlow>,
    gpu_submitted: Option<i64>,
    gpu_ready: Option<(i64, visloc_basalt::TrackFrameOutput)>,
    gpu_seq: u64,
    /// The current estimator has connected landmarks, since this frame.
    connected_once: bool,
    connected_since_ns: Option<i64>,
    pub still_start: StillStart,
    /// The current estimator passed the still-start gate (or gave up
    /// waiting).
    committed: bool,
    /// Since when the gate has been waiting, and since when the phone has
    /// been still.
    waiting_since_ns: Option<i64>,
    still_since_ns: Option<i64>,
    /// The first frame of that stillness.
    still_from: Option<RestFrame>,
    /// The most the points moved from it, pixels ([`StillHold::sway_rad`]).
    /// Kept across the restart that ends the wait.
    rest_moved_px: f64,
    /// The current estimator started in it
    /// ([`StillStart::early_still_s`]).
    started_early: bool,
    /// The frame before the current estimator's first, when the gate goes on
    /// measuring the rotation across the restart.
    turn_since_ns: Option<i64>,
    /// The rotation (IMU at the newest frame in IMU at the gate's reference
    /// frame) and largest angular rate since the reference frame.
    gate_turn: UnitQuaternion<f64>,
    gate_max_gyro: f64,
    /// The previous frame's tracks, for the gate's point motion.
    last_tracks: std::collections::HashMap<u64, (f32, f32)>,
    last_tracks_ns: i64,
    /// Start of the motion samples the next estimator's attitude averages.
    gravity_since_ns: Option<i64>,
    /// While waiting for stillness: the tracked points of some frames, for a
    /// start in motion ([`crate::moving_start`]).
    gate_frames: VecDeque<StartFrame>,
    next_solve_ns: i64,
    pub moving_start: MovingStartGate,
    /// This frame's [`FrameUpdate::start`].
    start_event: Option<StartEvent>,
    /// Set while the rest before the first move is held.
    start_hold: Option<RestFrame>,
    /// Set while a hand's sway before the first move is held loosely
    /// ([`StillHold::sway_rad`]).
    sway_hold: Option<RestFrame>,
    pub still_hold: StillHold,
    hold: HoldState,
    /// The configured outlier filter and robust loss, for the frames
    /// [`LOOSE_AFTER_HOLD_S`] does not loosen.
    outlier_filter: Option<OutlierFilter>,
    huber: f64,
    resets: u32,
    sync: TimeSync,
    /// Loop closure, when enabled, and the last few frames' pixels for it.
    loops: Option<LoopCloser>,
    loop_frames: VecDeque<(i64, Vec<u16>)>,
    /// What the loop closer tried, one line per keyframe that had
    /// candidates (the last 100); the caller may drain it.
    pub loop_log: Vec<String>,
}

impl Session {
    pub fn new(rig: PhoneRig, overrides: Vec<(String, serde_json::Value)>) -> Result<Self, String> {
        let adapter = Self::adapter(&rig, &overrides)?;
        Ok(Self {
            undistort: Undistort::new(&rig),
            pixel_scratch: Vec::new(),
            sync: TimeSync::new(
                rig.fx,
                rig.fy,
                rig.cx,
                rig.cy,
                &rig.imu_from_camera.rotation,
            ),
            rig,
            overrides,
            imu: VecDeque::new(),
            recent_imu: VecDeque::new(),
            last_frame_ns: None,
            next_frame_id: 0,
            watchdog: Watchdog::default(),
            gyro_jitter_power: GYRO_JITTER_POWER,
            world_from_estimator: SE3::identity(),
            recent: VecDeque::new(),
            carry: None,
            carried_ns: None,
            clock_offset_ns: 0,
            anchor: None,
            anchor_turned: (0, Vector3::zeros()),
            unconnected_since_ns: None,
            estimate_every: 1,
            front_seq: 0,
            front_count: 0,
            last_update: None,
            gpu: None,
            gpu_submitted: None,
            gpu_ready: None,
            gpu_seq: 0,
            connected_once: false,
            connected_since_ns: None,
            still_start: StillStart::default(),
            committed: false,
            waiting_since_ns: None,
            still_since_ns: None,
            still_from: None,
            rest_moved_px: 0.0,
            started_early: false,
            turn_since_ns: None,
            gate_turn: UnitQuaternion::identity(),
            gate_max_gyro: 0.0,
            last_tracks: std::collections::HashMap::new(),
            last_tracks_ns: 0,
            gravity_since_ns: None,
            gate_frames: VecDeque::new(),
            next_solve_ns: i64::MIN,
            moving_start: MovingStartGate::default(),
            start_event: None,
            start_hold: None,
            sway_hold: None,
            still_hold: StillHold::default(),
            hold: HoldState::default(),
            outlier_filter: adapter.estimator.config.outlier_filter,
            huber: adapter.estimator.config.observation_huber,
            resets: 0,
            loops: None,
            loop_frames: VecDeque::new(),
            loop_log: Vec::new(),
            adapter,
        })
    }

    /// The estimator for `rig`: the phone defaults (the feature grid for its
    /// frame size, the triangulation baseline, the keyframe spacing and
    /// window), then the caller's `overrides`.
    fn adapter(
        rig: &PhoneRig,
        overrides: &[(String, serde_json::Value)],
    ) -> Result<BasaltVioEstimatorAdapter, String> {
        BasaltVioEstimatorAdapter::from_config(
            &rig.calibration()?,
            &config_with(&Self::config(rig, overrides))?,
        )
        .map_err(|e| e.to_string())
    }

    /// The camera calibration and frontend settings the estimator for `rig`
    /// uses ([`Self::new`]), for running its frontend elsewhere.
    pub fn frontend_config(
        rig: &PhoneRig,
        overrides: &[(String, serde_json::Value)],
    ) -> Result<(BasaltCalibration, visloc_basalt::DirectKltConfig), String> {
        let config = config_with(&Self::config(rig, overrides))?;
        let frontend = visloc_basalt::direct_klt_config(&config).map_err(|e| e.to_string())?;
        Ok((rig.calibration()?, frontend))
    }

    /// The phone defaults, then the caller's `overrides`.
    fn config(
        rig: &PhoneRig,
        overrides: &[(String, serde_json::Value)],
    ) -> Vec<(String, serde_json::Value)> {
        let cell = (f64::from(rig.width.min(rig.height)) / GRID_CELLS_ACROSS)
            .round()
            .max(8.0) as u64;
        let mut config = vec![
            (
                "config.optical_flow_detection_grid_size".to_string(),
                serde_json::json!(cell),
            ),
            (
                "config.vio_min_triangulation_dist".to_string(),
                serde_json::json!(MIN_TRIANGULATION_M),
            ),
            (
                "config.vio_min_frames_after_kf".to_string(),
                serde_json::json!(MIN_FRAMES_AFTER_KF),
            ),
            (
                "config.vio_max_states".to_string(),
                serde_json::json!(MAX_STATES),
            ),
            (
                "config.vio_filter_outliers".to_string(),
                serde_json::json!(true),
            ),
            (
                "config.vio_outlier_threshold".to_string(),
                serde_json::json!(OUTLIER_PX),
            ),
            (
                "config.vio_outlier_sparse_landmarks".to_string(),
                serde_json::json!(SPARSE_LANDMARKS),
            ),
            (
                "config.vio_outlier_sparse_threshold".to_string(),
                serde_json::json!(LOOSE_OUTLIER_PX),
            ),
            (
                "config.vio_screen_new_landmarks".to_string(),
                serde_json::json!(SCREEN_NEW_LANDMARKS),
            ),
            (
                "config.vio_obs_huber_thresh".to_string(),
                serde_json::json!(HUBER),
            ),
            // A phone's motion events come at about 60 Hz, one or two per
            // frame: the steps at each frame's edges are shorter than a
            // sample period, and the pinned noise model undercounts them
            // (see `EstimatorConfig::imu_noise_per_step`).
            (
                "config.vio_imu_noise_per_step".to_string(),
                serde_json::json!(true),
            ),
        ];
        config.extend_from_slice(overrides);
        config
    }

    pub const fn rig(&self) -> &PhoneRig {
        &self.rig
    }

    /// Starts over from the next frame in a new world (a new estimator;
    /// buffered IMU samples are kept).
    pub fn reset(&mut self) -> Result<(), String> {
        self.restart()?;
        self.waiting_since_ns = None;
        self.anchor = None;
        self.world_from_estimator = SE3::identity();
        self.recent.clear();
        self.carry = None;
        self.carried_ns = None;
        self.shift_imu(-self.clock_offset_ns);
        if let Some(loops) = self.loops.take() {
            self.loops = Some(LoopCloser::new(loops.camera, loops.config));
        }
        self.loop_frames.clear();
        Ok(())
    }

    /// Turns on loop closure ([`crate::loops`]): keyframes are kept and
    /// matched against older ones, and [`Self::loop_corrections`] moves
    /// the path and the map onto the loops.
    pub fn enable_loops(&mut self, config: LoopConfig) {
        let r = &self.rig;
        let camera = Pinhole {
            width: r.width,
            height: r.height,
            fx: r.fx,
            fy: r.fy,
            cx: r.cx,
            cy: r.cy,
        };
        self.loops = Some(LoopCloser::new(camera, config));
    }

    pub fn loops(&self) -> Option<&LoopCloser> {
        self.loops.as_ref()
    }

    /// Every loop keyframe's correction (its id, and `T` taking the VIO
    /// world to the corrected one for what was seen from it); empty with
    /// loop closure off.
    pub fn loop_corrections(&self) -> Vec<(u64, SE3)> {
        self.loops
            .as_ref()
            .map(LoopCloser::corrections)
            .unwrap_or_default()
    }

    /// The correction of whatever comes after the last loop.
    pub fn loop_correction_latest(&self) -> SE3 {
        self.loops
            .as_ref()
            .map(LoopCloser::correction_latest)
            .unwrap_or_else(SE3::identity)
    }

    fn keep_for_loops(&mut self, timestamp_ns: i64, pixels: &[u16]) {
        if self.loops.is_none() {
            return;
        }
        // The GPU pipeline estimates a frame while the next is on the GPU.
        while self.loop_frames.len() >= 3 {
            self.loop_frames.pop_front();
        }
        self.loop_frames.push_back((timestamp_ns, pixels.to_vec()));
    }

    /// Offers a tracking keyframe to the loop closer.
    fn close_loops(&mut self, update: &mut FrameUpdate) {
        if !update.is_keyframe || update.status != Status::Tracking || self.loops.is_none() {
            return;
        }
        let Some(k) = self
            .loop_frames
            .iter()
            .position(|(t, _)| *t == update.timestamp_ns)
        else {
            return;
        };
        let (_, pixels) = self.loop_frames.remove(k).expect("found");
        let (w, h) = (self.rig.width as usize, self.rig.height as usize);
        let Ok(image) = RawU16Image::new(w, h, pixels) else {
            return;
        };
        let world: std::collections::HashMap<u64, Vector3<f64>> = self
            .adapter
            .estimator
            .landmark_positions_world()
            .into_iter()
            .map(|(id, p)| {
                (
                    id,
                    self.world_from_estimator.transform_point(&p.into()).coords,
                )
            })
            .collect();
        let landmarks: Vec<(f32, f32, Vector3<f64>)> = update
            .tracks
            .iter()
            .filter_map(|&(id, x, y)| world.get(&id).map(|p| (x, y, *p)))
            .collect();
        let loops = self.loops.as_mut().expect("checked");
        let outcome = loops.add_keyframe(
            update.timestamp_ns,
            &update.camera_to_world,
            &image,
            &landmarks,
        );
        update.loop_keyframe = outcome.kept;
        update.loop_closed = outcome.closed;
        if !outcome.detail.is_empty() {
            if self.loop_log.len() >= 100 {
                self.loop_log.remove(0);
            }
            self.loop_log.push(outcome.detail);
        }
    }

    /// A new estimator from the next frame; the caller's world is kept.
    fn restart(&mut self) -> Result<(), String> {
        self.adapter = Self::adapter(&self.rig, &self.overrides)?;
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.reset();
        }
        self.gpu_submitted = None;
        self.gpu_ready = None;
        self.front_seq = 0;
        self.front_count = 0;
        self.gate_frames.clear();
        self.next_solve_ns = i64::MIN;
        self.clear_estimate();
        Ok(())
    }

    /// Restarts the estimator alone: the frontend goes on tracking the same
    /// points.
    fn restart_estimator(&mut self) -> Result<(), String> {
        let fresh = Self::adapter(&self.rig, &self.overrides)?;
        let old = std::mem::replace(&mut self.adapter, fresh);
        self.adapter.frontend = old.frontend;
        self.clear_estimate();
        Ok(())
    }

    /// What belongs to the estimator that was just replaced.
    fn clear_estimate(&mut self) {
        self.sync.break_chain();
        self.last_frame_ns = None;
        self.next_frame_id = 0;
        self.unconnected_since_ns = None;
        self.connected_once = false;
        self.connected_since_ns = None;
        self.committed = false;
        self.still_since_ns = None;
        self.still_from = None;
        self.started_early = false;
        self.turn_since_ns = None;
        self.gate_turn = UnitQuaternion::identity();
        self.gate_max_gyro = 0.0;
        self.last_tracks.clear();
        self.gravity_since_ns = None;
        self.start_hold = None;
        self.hold = HoldState::default();
    }

    /// The state for the next estimator to go on from after this reset
    /// ([`Watchdog::carry_over`]), if it can be trusted.
    fn state_to_carry(
        &self,
        reason: ResetReason,
        timestamp_ns: i64,
    ) -> Option<(i64, BasaltNavState)> {
        let seconds_since = |ns: i64| (timestamp_ns - ns) as f64 * 1e-9;
        let first = self
            .carried_ns
            .is_none_or(|carried| seconds_since(carried) >= CARRY_AGAIN_S);
        let trusted = self.watchdog.carry_over && reason == ResetReason::NoLandmarks && first;
        let state = self.recent.front().filter(|_| trusted)?;
        (seconds_since(state.0) >= self.watchdog.anchor_back_s).then(|| state.clone())
    }

    /// Turns the anchor by the gyroscope up to this frame: somebody who looks
    /// around while the estimate starts over is not facing the old way after.
    fn turn_anchor(&mut self, timestamp_ns: i64) {
        let (since, gyro_bias_rad_s) = self.anchor_turned;
        let Some(anchor) = self.anchor.as_mut().filter(|_| since < timestamp_ns) else {
            return;
        };
        let state = BasaltNavState {
            imu_to_world: anchor.clone(),
            gyro_bias_rad_s,
            ..BasaltNavState::default()
        };
        let turned = integrate(state, since, self.recent_imu.iter(), timestamp_ns);
        anchor.rotation = turned.imu_to_world.rotation;
        self.anchor_turned.0 = timestamp_ns;
    }

    /// On the first frame after a reset, the state from before it
    /// ([`Watchdog::carry_over`]) for the estimator to begin in.
    fn carried_start(&mut self, timestamp_ns: i64) -> Option<MovingStart> {
        let (since, state) = self.carry.take()?;
        let state = integrate(state, since, self.recent_imu.iter(), timestamp_ns);
        let speed = state.velocity_world_m_s.norm();
        if !speed.is_finite() || speed > self.watchdog.max_speed_m_s {
            return None;
        }
        let world_to_imu = state.imu_to_world.rotation.inverse();
        self.anchor_turned = (timestamp_ns, state.gyro_bias_rad_s);
        self.anchor = Some(state.imu_to_world);
        self.committed = true;
        self.waiting_since_ns = None;
        self.carried_ns = Some(timestamp_ns);
        let start = MovingStart {
            velocity_m_s: world_to_imu * state.velocity_world_m_s,
            gravity_m_s2: world_to_imu * Vector3::new(0.0, 0.0, -9.81),
            inliers: 1.0,
        };
        self.start_event = Some(StartEvent::Carried(start));
        Some(start)
    }

    /// While waiting for stillness, keeps the frames' points; when the wait
    /// is over, solves for the state at this frame and restarts the
    /// estimator for it to begin here. `None` leaves the start as it was.
    fn start_in_motion(
        &mut self,
        timestamp_ns: i64,
        tracks: &TrackFrameOutput,
    ) -> Result<Option<MovingStart>, String> {
        if !self.moving_start.enabled || !self.still_start.enabled || self.committed {
            return Ok(None);
        }
        let over = self.waiting_since_ns.is_some_and(|since| {
            (timestamp_ns - since) as f64 * 1e-9 >= self.still_start.max_wait_s
        });
        let due = self
            .gate_frames
            .back()
            .is_none_or(|f| timestamp_ns - f.timestamp_ns >= START_FRAME_INTERVAL_NS);
        if !due {
            return Ok(None);
        }
        let points = tracks
            .observations
            .iter()
            .filter(|o| o.camera_id == 0)
            .map(|o| {
                let x = (f64::from(o.pixel.x as f32) - self.rig.cx) / self.rig.fx;
                let y = (f64::from(o.pixel.y as f32) - self.rig.cy) / self.rig.fy;
                (o.track_id, Vector2::new(x, y))
            })
            .collect();
        self.gate_frames.push_back(StartFrame {
            timestamp_ns,
            points,
        });
        while self
            .gate_frames
            .front()
            .is_some_and(|f| timestamp_ns - f.timestamp_ns > START_WINDOW_NS)
        {
            self.gate_frames.pop_front();
        }
        if !over || timestamp_ns < self.next_solve_ns {
            return Ok(None);
        }
        self.next_solve_ns = timestamp_ns + SOLVE_INTERVAL_NS;
        let imu: Vec<ImuSample> = self.recent_imu.iter().copied().collect();
        let start = moving_start::solve(
            self.gate_frames.make_contiguous(),
            &imu,
            &self.rig.imu_from_camera,
            self.rig.fx,
        );
        let gate = self.moving_start.clone();
        let fits = |s: &MovingStart| s.inliers >= gate.min_inliers;
        let slow = |s: &MovingStart| s.velocity_m_s.norm() <= gate.max_speed_m_s;
        let mut solved = start;
        if gate.find_clock_offset && !solved.as_ref().is_some_and(fits) {
            let found = moving_start::solve_with_clock(
                self.gate_frames.make_contiguous(),
                &imu,
                &self.rig.imu_from_camera,
                self.rig.fx,
            );
            if let Some(found) = found.filter(|f| fits(&f.start) && slow(&f.start)) {
                self.shift_imu(found.offset_ns);
                solved = Some(self.start_at(&found, timestamp_ns));
            }
        }
        let start = solved.filter(|s| fits(s) && slow(s));
        if start.is_some() {
            self.restart_estimator()?;
            self.committed = true;
            self.waiting_since_ns = None;
            self.gate_frames.clear();
        }
        self.start_event = Some(match start {
            Some(start) => StartEvent::Moving(start),
            None => StartEvent::MovingFailed(solved),
        });
        Ok(start)
    }

    /// The state `found` carried to the frame at `timestamp_ns` by the IMU,
    /// whose clock has been corrected.
    fn start_at(&self, found: &ClockedStart, timestamp_ns: i64) -> MovingStart {
        let rotation = gravity_aligned(&found.start.gravity_m_s2);
        let state = BasaltNavState {
            imu_to_world: SE3::new(rotation, Vector3::zeros()),
            velocity_world_m_s: rotation * found.start.velocity_m_s,
            ..BasaltNavState::default()
        };
        let since = found.timestamp_ns - found.offset_ns;
        let state = integrate(state, since, self.recent_imu.iter(), timestamp_ns);
        let world_to_imu = state.imu_to_world.rotation.inverse();
        MovingStart {
            velocity_m_s: world_to_imu * state.velocity_world_m_s,
            gravity_m_s2: world_to_imu * Vector3::new(0.0, 0.0, -9.81),
            inliers: found.start.inliers,
        }
    }

    /// Takes `offset_ns` more off the IMU's timestamps
    /// ([`Self::clock_offset_ns`]). Samples that now fall after the last
    /// frame are queued for the next one.
    fn shift_imu(&mut self, offset_ns: i64) {
        if offset_ns == 0 {
            return;
        }
        self.clock_offset_ns += offset_ns;
        for sample in &mut self.recent_imu {
            sample.timestamp_ns -= offset_ns;
        }
        self.imu = self.recent_imu.clone();
        if let Some(last) = self.last_frame_ns {
            self.imu.retain(|s| s.timestamp_ns > last);
        }
    }

    /// What to add to the frames' timestamps for the IMU's clock, beyond
    /// what the caller did, as found by a start in motion
    /// ([`MovingStartGate::find_clock_offset`]); [`Self::reset`] forgets it.
    /// [`Self::time_sync`] still measures from the caller's timestamps, so
    /// it includes this offset.
    pub const fn clock_offset_ns(&self) -> i64 {
        self.clock_offset_ns
    }

    /// Makes the estimator's first frame begin in this state.
    fn apply_moving_start(&mut self, p: &mut Prepared, start: &MovingStart) {
        let gyro = p
            .initialization_imu
            .map_or(Vector3::zeros(), |s| s.gyro_rad_s);
        // The estimator takes its attitude from the first specific force.
        p.initialization_imu = Some(ImuSample::new(p.timestamp_ns, gyro, -start.gravity_m_s2));
        self.adapter
            .estimator
            .set_initial_body_velocity(start.velocity_m_s);
        let sigma = self.moving_start.velocity_sigma_m_s;
        if sigma > 0.0 {
            self.adapter.estimator.add_external_factor(ExternalFactor {
                frame_id: p.frame_id,
                measurement: ExternalMeasurement::BodyVelocity {
                    imu_from_body: SE3::identity(),
                    imu_angular_velocity: Vector3::zeros(),
                    body_velocity: start.velocity_m_s,
                    sqrt_information: Vector3::repeat(1.0 / sigma),
                },
            });
        }
    }

    /// The prior on the first frame's roll and pitch after a still start
    /// ([`StillStart::tilt_sigma_deg`]).
    fn tilt_prior(&self, p: &Prepared) -> Option<ExternalFactor> {
        let sigma = self.still_start.tilt_sigma_deg.to_radians();
        // `gravity_since_ns` is set when stillness started the estimator.
        if p.frame_id != 0 || self.gravity_since_ns.is_none() || sigma <= 0.0 {
            return None;
        }
        let gravity = -p.initialization_imu?.accel_m_s2;
        let weight = 1.0 / sigma;
        Some(ExternalFactor {
            frame_id: p.frame_id,
            measurement: ExternalMeasurement::PosePrior {
                world_from_imu: SE3::new(gravity_aligned(&gravity), Vector3::zeros()),
                // Neither the position nor the yaw.
                sqrt_information: Vector6::new(0.0, 0.0, 0.0, weight, weight, 0.0),
                huber: f64::INFINITY,
            },
        })
    }

    /// The still-start gate ([`StillStart`]) after a frame of an estimator
    /// that has not passed it: whether the session is still waiting. Restarts
    /// the estimator while the phone moves, and once more (with the attitude
    /// from the still stretch) when it has been still long enough.
    fn still_gate(
        &mut self,
        timestamp_ns: i64,
        frame_id: u64,
        tracks: &[(u64, f32, f32)],
        max_gyro: f64,
        turn: &UnitQuaternion<f64>,
    ) -> Result<bool, String> {
        let gate = self.still_start.clone();
        let waiting_since = *self.waiting_since_ns.get_or_insert(timestamp_ns);
        if frame_id == 0 && !self.started_early {
            self.last_tracks = tracks.iter().map(|&(id, x, y)| (id, (x, y))).collect();
            self.last_tracks_ns = timestamp_ns;
            self.gate_turn = UnitQuaternion::identity();
            self.gate_max_gyro = 0.0;
            return Ok(true);
        }
        self.gate_turn *= turn;
        self.gate_max_gyro = self.gate_max_gyro.max(max_gyro);
        if timestamp_ns - self.last_tracks_ns < MIN_GATE_INTERVAL_NS {
            return Ok(true);
        }
        let (turn, max_gyro) = (self.gate_turn, self.gate_max_gyro);
        self.gate_turn = UnitQuaternion::identity();
        self.gate_max_gyro = 0.0;
        let flow = residual_flow(&self.rig, &self.last_tracks, tracks, &turn);
        let previous_ns = self.last_tracks_ns;
        let points = tracks.iter().map(|&(id, x, y)| (id, (x, y))).collect();
        let previous = std::mem::replace(&mut self.last_tracks, points);
        self.last_tracks_ns = timestamp_ns;
        let still = flow.len() >= gate.min_points
            && max_gyro <= gate.max_gyro_rad_s
            && median(flow).is_some_and(|m| m <= gate.max_flow_px)
            && self
                .accel_rms(timestamp_ns, gate.accel_window_s)
                .is_none_or(|rms| rms <= gate.max_accel_rms_m_s2);
        if self.still_from.is_none() {
            self.rest_moved_px = 0.0;
        }
        let rest = self.still_from.get_or_insert_with(|| RestFrame {
            tracks: previous,
            turn: UnitQuaternion::identity(),
        });
        rest.turn *= turn;
        let moved_px = rest.moved_px(&self.rig, tracks, gate.min_points);
        self.rest_moved_px = self.rest_moved_px.max(moved_px.unwrap_or(0.0));
        let set_off = moved_px.is_some_and(|moved| moved / self.rig.fx > gate.max_drift_rad);
        if self.started_early && (set_off || !still) {
            // This estimator began in the rest that just ended.
            self.started_early = false;
            self.committed = true;
            self.start_event = Some(StartEvent::Still);
            self.waiting_since_ns = None;
            return Ok(false);
        }
        if still {
            let since_ns = *self.still_since_ns.get_or_insert(previous_ns);
            let still_s = (timestamp_ns - since_ns) as f64 * 1e-9;
            if still_s >= gate.still_s {
                self.restart()?;
                self.committed = true;
                self.start_event = Some(StartEvent::Still);
                self.gravity_since_ns = Some(since_ns);
                self.waiting_since_ns = None;
            } else if gate.early_still_s > 0.0 && still_s >= gate.early_still_s && !set_off {
                self.start_early(timestamp_ns, since_ns)?;
            }
            return Ok(true);
        }
        if self.watchdog.max_blind_s.is_finite() && tracks.len() < gate.min_points {
            // Nothing to start on: the wait begins when there is.
            self.waiting_since_ns = None;
        }
        let retry_s = if self.moving_start.enabled {
            self.moving_start.retry_s
        } else {
            0.0
        };
        if self.waiting_since_ns.is_some()
            && (timestamp_ns - waiting_since) as f64 * 1e-9 >= gate.max_wait_s + retry_s
        {
            // Never still: keep this estimator, as without the gate.
            self.committed = true;
            self.start_event = Some(StartEvent::GaveUp);
            self.waiting_since_ns = None;
            return Ok(false);
        }
        self.restart_estimator()?;
        Ok(true)
    }

    /// Starts an estimator from the stillness since `since_ns`, which the
    /// gate goes on judging ([`StillStart::early_still_s`]).
    fn start_early(&mut self, timestamp_ns: i64, since_ns: i64) -> Result<(), String> {
        let still_from = self.still_from.take();
        let last_tracks = std::mem::take(&mut self.last_tracks);
        self.restart_estimator()?;
        self.still_from = still_from;
        self.last_tracks = last_tracks;
        self.still_since_ns = Some(since_ns);
        self.gravity_since_ns = Some(since_ns);
        self.turn_since_ns = Some(timestamp_ns);
        self.started_early = true;
        Ok(())
    }

    /// Whether the frame still belongs to the rest a still start began in
    /// ([`StillHold::start_max_flow_px`]), and so gets a zero-velocity
    /// factor.
    fn judge_start_hold(
        &mut self,
        frame_id: u64,
        tracks: &[(u64, f32, f32)],
        max_gyro: f64,
        turn: &UnitQuaternion<f64>,
    ) -> bool {
        let max_flow_px = self.still_hold.start_max_flow_px;
        if frame_id == 0 {
            // `gravity_since_ns` is set when stillness started the estimator.
            let still = (self.committed || self.started_early)
                && self.gravity_since_ns.is_some()
                && max_flow_px > 0.0;
            self.start_hold = still.then(|| RestFrame {
                tracks: tracks.iter().map(|&(id, x, y)| (id, (x, y))).collect(),
                turn: UnitQuaternion::identity(),
            });
            return still;
        }
        let Some(start) = self.start_hold.as_mut() else {
            return false;
        };
        start.turn *= turn;
        let still = max_gyro <= self.still_hold.max_gyro_rad_s
            && start
                .moved_px(&self.rig, tracks, self.still_hold.min_points)
                .is_some_and(|flow| flow <= max_flow_px);
        if !still {
            self.start_hold = None;
        }
        still
    }

    /// Whether a hand still sways the phone about where a still start began
    /// ([`StillHold::sway_rad`]), and the frame so gets a loose zero-velocity
    /// factor.
    fn judge_sway(
        &mut self,
        frame_id: u64,
        tracks: &[(u64, f32, f32)],
        turn: &UnitQuaternion<f64>,
    ) -> bool {
        let hold = &self.still_hold;
        if frame_id == 0 {
            // As for `judge_start_hold`.
            let sways = (self.committed || self.started_early)
                && self.gravity_since_ns.is_some()
                && hold.sway_velocity_sigma_m_s > 0.0
                && self.rest_moved_px / self.rig.fx > hold.sway_rad;
            self.sway_hold = sways.then(|| RestFrame {
                tracks: tracks.iter().map(|&(id, x, y)| (id, (x, y))).collect(),
                turn: UnitQuaternion::identity(),
            });
            return sways;
        }
        let Some(start) = self.sway_hold.as_mut() else {
            return false;
        };
        start.turn *= turn;
        let sways = start
            .moved_px(&self.rig, tracks, hold.min_points)
            .is_some_and(|moved| moved / self.rig.fx <= hold.sway_max_drift_rad);
        if !sways {
            self.sway_hold = None;
        }
        sways
    }

    /// How far the points moved over the last [`StillHold::hold_after_s`]
    /// ([`StillHold::max_drift_rad`]); none when too few lasted that long.
    fn hold_drift_rad(&mut self, timestamp_ns: i64, tracks: &[(u64, f32, f32)]) -> Option<f64> {
        let start = timestamp_ns - (self.still_hold.hold_after_s * 1e9) as i64;
        let trail = &mut self.hold.trail;
        while trail.get(1).is_some_and(|f| f.timestamp_ns <= start) {
            trail.pop_front();
        }
        let turn = trail
            .iter()
            .fold(UnitQuaternion::identity(), |turn, f| turn * f.turn);
        let oldest = trail.front()?;
        [turn, UnitQuaternion::identity()]
            .iter()
            .filter_map(|turn| {
                let flow = residual_flow(&self.rig, &oldest.tracks, tracks, turn);
                (flow.len() >= self.still_hold.min_points)
                    .then(|| median(flow))
                    .flatten()
            })
            .min_by(f64::total_cmp)
            .map(|flow| flow / self.rig.fx)
    }

    /// The still hold ([`StillHold`]) for a frame of a running estimator,
    /// from its tracks before the estimator sees them: whether the frame gets
    /// a zero-velocity factor.
    fn judge_hold(
        &mut self,
        timestamp_ns: i64,
        tracks: &[(u64, f32, f32)],
        max_gyro: f64,
        turn: &UnitQuaternion<f64>,
    ) -> bool {
        let hold = self.still_hold.clone();
        let Some(reference_ns) = self.hold.tracks_ns else {
            self.hold = HoldState {
                tracks: tracks.iter().map(|&(id, x, y)| (id, (x, y))).collect(),
                tracks_ns: Some(timestamp_ns),
                ..HoldState::default()
            };
            return false;
        };
        self.hold.turn *= turn;
        self.hold.max_gyro = self.hold.max_gyro.max(max_gyro);
        if timestamp_ns - reference_ns < MIN_GATE_INTERVAL_NS {
            // Between judgements the last one stands, unless the phone turns.
            self.hold.holding &= self.hold.max_gyro <= hold.max_gyro_rad_s;
            return self.hold.holding;
        }
        let (turn, max_gyro) = (self.hold.turn, self.hold.max_gyro);
        let flow = residual_flow(&self.rig, &self.hold.tracks, tracks, &turn);
        let points = tracks.iter().map(|&(id, x, y)| (id, (x, y))).collect();
        self.hold.trail.push_back(TrailFrame {
            timestamp_ns: reference_ns,
            tracks: std::mem::replace(&mut self.hold.tracks, points),
            turn,
        });
        self.hold.tracks_ns = Some(timestamp_ns);
        self.hold.turn = UnitQuaternion::identity();
        self.hold.max_gyro = 0.0;
        let moving = !self.hold.holding
            && self
                .last_update
                .as_ref()
                .is_some_and(|u| u.state.velocity_world_m_s.norm() > hold.max_speed_m_s);
        let drifted = self
            .hold_drift_rad(timestamp_ns, tracks)
            .is_some_and(|drift| drift > hold.max_drift_rad);
        let still = !moving
            && !drifted
            && flow.len() >= hold.min_points
            && max_gyro <= hold.max_gyro_rad_s
            && median(flow).is_some_and(|m| m <= hold.max_flow_px)
            && self
                .accel_rms(timestamp_ns, hold.accel_window_s)
                .is_some_and(|rms| rms <= hold.max_accel_rms_m_s2);
        if still {
            let since_ns = *self.hold.still_since_ns.get_or_insert(reference_ns);
            self.hold.holding = (timestamp_ns - since_ns) as f64 * 1e-9 >= hold.hold_after_s;
        } else {
            self.hold.still_since_ns = None;
            self.hold.holding = false;
        }
        if self.hold.holding {
            self.hold.held_ns = Some(timestamp_ns);
        }
        self.hold.holding
    }

    /// Sets the estimator's outlier filter and robust loss for the frame:
    /// the configured ones, or looser ones just after a still hold
    /// ([`LOOSE_AFTER_HOLD_S`]).
    fn set_outlier_limits(&mut self, timestamp_ns: i64) {
        let loose = self
            .hold
            .held_ns
            .is_some_and(|held| (timestamp_ns - held) as f64 * 1e-9 < LOOSE_AFTER_HOLD_S);
        let config = &mut self.adapter.estimator.config;
        config.outlier_filter = self.outlier_filter;
        config.observation_huber = self.huber;
        if loose {
            if let Some(filter) = &mut config.outlier_filter {
                filter.threshold_px = filter.threshold_px.max(LOOSE_OUTLIER_PX);
                config.observation_huber = self.huber.max(LOOSE_HUBER);
            }
        }
    }

    /// What the gyroscope's noise is multiplied by for the frame: less than
    /// one while the phone turns smoothly ([`GYRO_JITTER_RAD_S2`]).
    fn gyro_noise_factor(&self, timestamp_ns: i64) -> f64 {
        let floor = GYRO_NOISE_FLOOR / self.rig.gyro_noise;
        if floor.is_nan() || floor >= 1.0 {
            return 1.0;
        }
        let start = timestamp_ns - GYRO_JITTER_WINDOW_NS;
        // The mean rate of each stretch and its mean time, s since `start`.
        let mut means: Vec<(f64, Vector3<f64>)> = Vec::new();
        let (mut since, mut count) = (i64::MIN, 0.0);
        for sample in &self.recent_imu {
            if sample.timestamp_ns < start || sample.timestamp_ns > timestamp_ns {
                continue;
            }
            if means.is_empty() || sample.timestamp_ns - since >= GYRO_JITTER_STEP_NS {
                means.push((0.0, Vector3::zeros()));
                (since, count) = (sample.timestamp_ns, 0.0);
            }
            count += 1.0;
            let (time, rate) = means.last_mut().expect("pushed");
            *time += ((sample.timestamp_ns - start) as f64 * 1e-9 - *time) / count;
            *rate += (sample.gyro_rad_s - *rate) / count;
        }
        if means.len() < 5 {
            return 1.0;
        }
        let sum: f64 = means
            .windows(2)
            .map(|pair| {
                ((pair[1].1 - pair[0].1) / (pair[1].0 - pair[0].0).max(1e-3)).norm_squared()
            })
            .sum();
        let rms = (sum / (means.len() - 1) as f64).sqrt();
        (rms / GYRO_JITTER_RAD_S2)
            .powi(self.gyro_jitter_power)
            .clamp(floor, 1.0)
    }

    /// The RMS (m/s²) of the specific force about its mean over the
    /// `window_s` seconds up to `timestamp_ns`, each sample turned into the
    /// first one's frame by the gyroscope. None with fewer than five
    /// samples.
    fn accel_rms(&self, timestamp_ns: i64, window_s: f64) -> Option<f64> {
        let start = timestamp_ns - (window_s * 1e9) as i64;
        let window: Vec<&ImuSample> = self
            .recent_imu
            .iter()
            .filter(|s| s.timestamp_ns >= start && s.timestamp_ns <= timestamp_ns)
            .collect();
        if window.len() < 5 {
            return None;
        }
        let mut attitude = UnitQuaternion::identity();
        let mut turned = vec![window[0].accel_m_s2];
        for pair in window.windows(2) {
            let dt = (pair[1].timestamp_ns - pair[0].timestamp_ns) as f64 * 1e-9;
            attitude *= UnitQuaternion::from_scaled_axis(pair[1].gyro_rad_s * dt);
            turned.push(attitude * pair[1].accel_m_s2);
        }
        let mean = turned.iter().sum::<Vector3<f64>>() / turned.len() as f64;
        let sum: f64 = turned.iter().map(|a| (a - mean).norm_squared()).sum();
        Some((sum / turned.len() as f64).sqrt())
    }

    /// Seconds without a connected landmark, as of `timestamp_ns`.
    fn unconnected_s(&self, timestamp_ns: i64) -> f64 {
        self.unconnected_since_ns
            .map_or(0.0, |since| (timestamp_ns - since) as f64 * 1e-9)
    }

    /// Why the state after a frame is implausible, if it is.
    fn verdict(
        &self,
        state: &BasaltNavState,
        tracks: usize,
        timestamp_ns: i64,
    ) -> Option<ResetReason> {
        let w = &self.watchdog;
        let finite = state.imu_to_world.translation.iter().all(|v| v.is_finite())
            && state.velocity_world_m_s.iter().all(|v| v.is_finite());
        if !finite {
            return Some(ResetReason::NonFinite);
        }
        if !w.enabled {
            return None;
        }
        if state.velocity_world_m_s.norm() > w.max_speed_m_s {
            Some(ResetReason::Speed)
        } else if state.gyro_bias_rad_s.norm() > w.max_gyro_bias_rad_s {
            Some(ResetReason::GyroBias)
        } else if state.accel_bias_m_s2.norm() > w.max_accel_bias_m_s2 {
            Some(ResetReason::AccelBias)
        } else if (self.unconnected_s(timestamp_ns) > w.max_unconnected_s && tracks >= w.min_tracks)
            || (self.connected_once && self.unconnected_s(timestamp_ns) > w.max_blind_s)
        {
            Some(ResetReason::NoLandmarks)
        } else {
            None
        }
    }

    /// Frames processed since the start or the last reset.
    pub const fn frames(&self) -> u64 {
        self.next_frame_id
    }

    /// Watchdog restarts so far.
    pub const fn resets(&self) -> u32 {
        self.resets
    }

    /// The residual camera-IMU time offset (and focal length error) seen
    /// over the last seconds of motion, once there is enough of it.
    pub fn time_sync(&self) -> Option<SyncEstimate> {
        self.sync.estimate()
    }

    /// Queued IMU samples, and the oldest and newest one's timestamp.
    pub fn imu_queue(&self) -> (usize, Option<i64>, Option<i64>) {
        (
            self.imu.len(),
            self.imu.front().map(|s| s.timestamp_ns),
            self.imu.back().map(|s| s.timestamp_ns),
        )
    }

    /// The last processed frame's timestamp (none since a restart).
    pub const fn last_frame_ns(&self) -> Option<i64> {
        self.last_frame_ns
    }

    /// Queues one IMU sample; samples must come in time order (others are
    /// dropped, returning false).
    pub fn push_imu(&mut self, sample: ImuSample) -> bool {
        let imu_clock_ns = sample.timestamp_ns;
        let sample = ImuSample {
            timestamp_ns: imu_clock_ns - self.clock_offset_ns,
            ..sample
        };
        if self
            .imu
            .back()
            .is_some_and(|last| sample.timestamp_ns <= last.timestamp_ns)
        {
            return false;
        }
        let finite = sample.gyro_rad_s.iter().all(|v| v.is_finite())
            && sample.accel_m_s2.iter().all(|v| v.is_finite());
        if !finite {
            return false;
        }
        self.imu.push_back(sample);
        self.recent_imu.push_back(sample);
        while self
            .recent_imu
            .front()
            .is_some_and(|s| sample.timestamp_ns - s.timestamp_ns > RECENT_IMU_NS)
        {
            self.recent_imu.pop_front();
        }
        self.sync.push_gyro(imu_clock_ns, sample.gyro_rad_s);
        if self.last_frame_ns.is_none() {
            // Before the first frame only the latest few matter.
            while self.imu.len() > 4 * MAX_SAMPLES_BEFORE_FIRST_FRAME {
                self.imu.pop_front();
            }
        }
        true
    }

    /// Whether a frame at `timestamp_ns` can be processed now: it is after
    /// the previous frame and the IMU has reached it.
    pub fn ready(&self, timestamp_ns: i64) -> bool {
        self.last_frame_ns.is_none_or(|last| timestamp_ns > last)
            && self
                .imu
                .back()
                .is_some_and(|last| last.timestamp_ns >= timestamp_ns)
    }

    /// Tracks one frame (8-bit grey, `rig.width x rig.height`, row-major).
    pub fn process(&mut self, timestamp_ns: i64, gray: &[u8]) -> Result<FrameUpdate, String> {
        if !self.ready(timestamp_ns) {
            return Err("frame is not ready (IMU behind or timestamp not increasing)".into());
        }
        let pixels = self.pixels(gray)?;
        self.keep_for_loops(timestamp_ns, &pixels);
        let (w, h) = (self.rig.width as usize, self.rig.height as usize);
        let cam0 = RawU16Image::new(w, h, pixels).map_err(|e| e.to_string())?;
        let (tracks, retired) = self
            .adapter
            .frontend
            .process_frame_recycling(StereoFrame::new(self.front_seq, timestamp_ns, cam0, None))
            .map_err(|e| e.to_string())?;
        self.pixel_scratch = retired;
        self.front_seq += 1;
        self.after_frontend(timestamp_ns, tracks)
    }

    /// A frame's tracks, from either frontend: the estimator's update, or
    /// on a frame [`Self::estimate_every`] skips, the last update carried
    /// to this frame's time by the IMU.
    fn after_frontend(
        &mut self,
        timestamp_ns: i64,
        mut tracks: TrackFrameOutput,
    ) -> Result<FrameUpdate, String> {
        let skip = self.estimate_every > 1
            && !self
                .front_count
                .is_multiple_of(u64::from(self.estimate_every))
            && self.last_update.is_some();
        self.front_count += 1;
        if skip {
            return Ok(self.propagated(timestamp_ns, &tracks));
        }
        let start = match self.carried_start(timestamp_ns) {
            Some(start) => Some(start),
            None => self.start_in_motion(timestamp_ns, &tracks)?,
        };
        let mut p = self.prepare(timestamp_ns)?;
        if let Some(start) = start {
            self.apply_moving_start(&mut p, &start);
        }
        // The frontend numbers every frame; the estimator only its own.
        tracks.frame = BasaltFrame::new(p.frame_id, timestamp_ns, 0);
        for observation in &mut tracks.observations {
            observation.frame_id = p.frame_id;
        }
        // Only once the window has settled ([`StillHold::settle_s`]).
        let running = (self.committed || !self.still_start.enabled)
            && self.connected_since_ns.is_some_and(|since| {
                (timestamp_ns - since) as f64 * 1e-9 >= self.still_hold.settle_s
            });
        if self.still_hold.enabled {
            let points: Vec<(u64, f32, f32)> = tracks
                .observations
                .iter()
                .filter(|o| o.camera_id == 0)
                .map(|o| (o.track_id, o.pixel.x as f32, o.pixel.y as f32))
                .collect();
            p.held = self.judge_start_hold(p.frame_id, &points, p.max_gyro, &p.turn)
                || (running
                    && p.frame_id > 0
                    && self.judge_hold(timestamp_ns, &points, p.max_gyro, &p.turn));
            let sways = self.judge_sway(p.frame_id, &points, &p.turn);
            if p.held || sways {
                let sigma = if p.held {
                    self.still_hold.velocity_sigma_m_s
                } else {
                    self.still_hold.sway_velocity_sigma_m_s
                };
                self.adapter.estimator.add_external_factor(ExternalFactor {
                    frame_id: p.frame_id,
                    measurement: ExternalMeasurement::BodyVelocity {
                        imu_from_body: SE3::identity(),
                        imu_angular_velocity: Vector3::zeros(),
                        body_velocity: Vector3::zeros(),
                        sqrt_information: Vector3::repeat(1.0 / sigma),
                    },
                });
            }
        }
        if let Some(prior) = self.tilt_prior(&p) {
            self.adapter.estimator.add_external_factor(prior);
        }
        self.set_outlier_limits(timestamp_ns);
        let gyro_noise_factor = self.gyro_noise_factor(timestamp_ns);
        self.adapter
            .estimator
            .set_gyro_noise_factor(gyro_noise_factor)?;
        let output = self
            .adapter
            .process_tracks_no_trace(tracks, &p.imu, p.initialization_imu)
            .map_err(|e| e.to_string())?;
        let mut update = self.finish(p, output)?;
        update.start = self.start_event.take();
        self.close_loops(&mut update);
        self.last_update = Some(update.clone());
        Ok(update)
    }

    /// The last update carried to `timestamp_ns` by the IMU samples since
    /// (gravity-aligned world, biases held), with this frame's tracks.
    fn propagated(&self, timestamp_ns: i64, tracks: &TrackFrameOutput) -> FrameUpdate {
        let last = self.last_update.as_ref().expect("checked by the caller");
        let state = integrate(
            last.state.clone(),
            last.timestamp_ns,
            self.imu.iter(),
            timestamp_ns,
        );
        FrameUpdate {
            frame_id: last.frame_id,
            timestamp_ns,
            camera_to_world: state.imu_to_world.compose(&self.rig.imu_from_camera),
            state,
            is_keyframe: false,
            tracks: tracks
                .observations
                .iter()
                .map(|o| (o.track_id, o.pixel.x as f32, o.pixel.y as f32))
                .collect(),
            connected: last.connected,
            track_rejects: tracks
                .reject_counters
                .iter()
                .map(|(reason, &n)| (format!("{reason:?}"), n))
                .collect(),
            imu_samples: 0,
            status: match last.status {
                Status::Reset(_) => Status::Initializing,
                status => status,
            },
            held: last.held,
            resets: self.resets,
            loop_keyframe: None,
            loop_closed: false,
            start: None,
            clock_offset_ns: self.clock_offset_ns,
        }
    }

    /// Tracks on the GPU from now on ([`Self::submit_gpu`]); restarts.
    pub fn attach_gpu(&mut self, ctx: GpuContext) -> Result<(), String> {
        let (_, config) = Self::frontend_config(&self.rig, &self.overrides)?;
        let (w, h) = (self.rig.width as usize, self.rig.height as usize);
        self.gpu = Some(GpuFlow::new(ctx, w, h, config)?);
        self.restart()
    }

    /// The GPU frontend, once attached.
    pub const fn gpu(&self) -> Option<&GpuFlow> {
        self.gpu.as_ref()
    }

    /// [`Self::process`] with the frontend on the GPU, in steps: this sends
    /// a frame to the GPU; once `on_mapped` has run, [`Self::take_gpu`]
    /// collects its tracks and [`Self::estimate_gpu`] runs the estimator on
    /// them. The next frame may be submitted between the two, so the GPU
    /// tracks it while the estimator works: its tracking depends only on the
    /// frame before, not on the estimate. A restart (watchdog, still start,
    /// reset) cancels the frame on the GPU: `on_mapped` then gets an error
    /// and the frame is dropped.
    pub fn submit_gpu<F>(
        &mut self,
        timestamp_ns: i64,
        gray: &[u8],
        on_mapped: F,
    ) -> Result<(), String>
    where
        F: FnOnce(Result<(), wgpu::BufferAsyncError>) + wgpu::WasmNotSend + 'static,
    {
        if self.gpu_submitted.is_some() {
            return Err("a frame is already on the GPU".into());
        }
        let newest = self
            .gpu_ready
            .as_ref()
            .map(|(t, _)| *t)
            .or(self.last_frame_ns);
        if newest.is_some_and(|newest| timestamp_ns <= newest) {
            return Err("frame timestamp is not increasing".into());
        }
        let pixels = self.pixels(gray)?;
        self.keep_for_loops(timestamp_ns, &pixels);
        let seq = self.gpu_seq;
        self.gpu.as_mut().ok_or("no GPU frontend")?.submit(
            seq,
            timestamp_ns,
            &pixels,
            on_mapped,
        )?;
        self.pixel_scratch = pixels;
        self.gpu_seq += 1;
        self.gpu_submitted = Some(timestamp_ns);
        Ok(())
    }

    /// Collects the tracks of the frame on the GPU (after its `on_mapped`);
    /// false if a restart cancelled it. Then [`Self::estimate_gpu`].
    pub fn take_gpu(&mut self) -> Result<bool, String> {
        let Some(timestamp_ns) = self.gpu_submitted.take() else {
            return Ok(false);
        };
        if self.gpu_ready.is_some() {
            return Err("the previous frame's tracks were not estimated".into());
        }
        match self.gpu.as_mut().ok_or("no GPU frontend")?.finish() {
            Ok(tracks) => {
                self.gpu_ready = Some((timestamp_ns, tracks));
                Ok(true)
            }
            Err(e) => {
                // The CPU frontend takes over from the next frame.
                self.gpu = None;
                self.restart()?;
                Err(format!("{e}; tracking on the CPU from now on"))
            }
        }
    }

    /// Runs the estimator on the tracks [`Self::take_gpu`] collected (None
    /// if there are none).
    pub fn estimate_gpu(&mut self) -> Result<Option<FrameUpdate>, String> {
        let Some((timestamp_ns, tracks)) = self.gpu_ready.take() else {
            return Ok(None);
        };
        self.after_frontend(timestamp_ns, tracks).map(Some)
    }

    /// [`Self::take_gpu`] then [`Self::estimate_gpu`], for a frame
    /// submitted alone.
    pub fn finish_gpu(&mut self) -> Result<FrameUpdate, String> {
        if !self.take_gpu()? {
            return Err("the frame was cancelled by a restart".into());
        }
        self.estimate_gpu()?
            .ok_or_else(|| "no tracks to estimate".into())
    }

    /// Natively, the browser worker's GPU pipeline: collects the frame on
    /// the GPU, submits this one, then estimates the collected frame while
    /// the GPU works. Returns the previous frame's update (None for the
    /// first frame, or one a restart cancelled); [`Self::flush_gpu`] gives
    /// the last.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn process_gpu_pipelined(
        &mut self,
        timestamp_ns: i64,
        gray: &[u8],
    ) -> Result<Option<FrameUpdate>, String> {
        if self.gpu_submitted.is_some() {
            self.gpu.as_ref().ok_or("no GPU frontend")?.wait();
            self.take_gpu()?;
        }
        self.submit_gpu(timestamp_ns, gray, |_| {})?;
        self.estimate_gpu()
    }

    /// The last frame of [`Self::process_gpu_pipelined`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn flush_gpu(&mut self) -> Result<Option<FrameUpdate>, String> {
        if self.gpu_submitted.is_some() {
            self.gpu.as_ref().ok_or("no GPU frontend")?.wait();
            self.take_gpu()?;
        }
        self.estimate_gpu()
    }

    /// A frame's pixels as the frontend takes them (undistorted when the
    /// rig has lens distortion).
    fn pixels(&mut self, gray: &[u8]) -> Result<Vec<u16>, String> {
        let (w, h) = (self.rig.width as usize, self.rig.height as usize);
        if gray.len() != w * h {
            return Err(format!("frame is {} bytes, expected {w}x{h}", gray.len()));
        }
        let mut pixels = std::mem::take(&mut self.pixel_scratch);
        pixels.clear();
        match &self.undistort {
            Some(undistort) => undistort.apply(gray, &mut pixels),
            None => pixels.extend(gray.iter().map(|&v| u16::from(v) << 8)),
        }
        Ok(pixels)
    }

    /// A frame's IMU bookkeeping, before the estimator runs on it.
    fn prepare(&mut self, timestamp_ns: i64) -> Result<Prepared, String> {
        // Just after the IMU's clock was corrected it may be behind a frame
        // that was ready before (this one, or the next, on the GPU by then):
        // its last sample then holds to the frame.
        let late = self.last_frame_ns.is_some_and(|last| timestamp_ns <= last);
        if late || (self.clock_offset_ns <= 0 && !self.ready(timestamp_ns)) {
            return Err("frame is not ready (IMU behind or timestamp not increasing)".into());
        }
        let first = self.last_frame_ns.is_none();
        let last_ns = self.last_frame_ns.unwrap_or(i64::MIN);
        while self.imu.front().is_some_and(|s| s.timestamp_ns <= last_ns) {
            self.imu.pop_front();
        }
        let mut imu: Vec<ImuSample> = Vec::new();
        while let Some(sample) = self.imu.front() {
            if sample.timestamp_ns > timestamp_ns {
                break;
            }
            imu.push(*sample);
            self.imu.pop_front();
        }
        if first && imu.len() > MAX_SAMPLES_BEFORE_FIRST_FRAME {
            imu.drain(..imu.len() - MAX_SAMPLES_BEFORE_FIRST_FRAME);
        }
        // Close the interval at the frame with the next sample's values, its
        // time set to the frame's, as upstream Basalt does
        // (sqrt_keypoint_vio.cpp, processing loop). The port otherwise holds
        // the last sample's values to the frame, and an interval with no
        // sample at all (a 60 Hz IMU against 30 fps frames, or the first
        // sample arriving after the second frame) would get no IMU factor,
        // cutting the window in two.
        if !first
            && imu
                .last()
                .is_none_or(|last| last.timestamp_ns < timestamp_ns)
        {
            if let Some(&next) = self.imu.front() {
                imu.push(ImuSample::new(
                    timestamp_ns,
                    next.gyro_rad_s,
                    next.accel_m_s2,
                ));
            }
        }
        let initialization_imu = if first {
            self.imu
                .front()
                .map(|&next| averaged_gravity(self.recent_imu.iter(), next, self.gravity_since_ns))
        } else {
            None
        };
        let frame_id = self.next_frame_id;
        let imu_samples = imu.len();
        let max_gyro = imu.iter().map(|s| s.gyro_rad_s.norm()).fold(0.0, f64::max);
        // The interval's rotation (IMU at this frame in IMU at the last),
        // each sample's rate covering the time since the one before.
        let mut turn = UnitQuaternion::identity();
        let mut since = self
            .last_frame_ns
            .or(self.turn_since_ns)
            .unwrap_or(timestamp_ns);
        for sample in &imu {
            if sample.timestamp_ns > since {
                turn *= UnitQuaternion::from_scaled_axis(
                    sample.gyro_rad_s * ((sample.timestamp_ns - since) as f64 * 1e-9),
                );
                since = sample.timestamp_ns;
            }
        }
        Ok(Prepared {
            frame_id,
            timestamp_ns,
            imu,
            initialization_imu,
            imu_samples,
            max_gyro,
            turn,
            held: false,
        })
    }

    /// The rest of a frame after tracking: the still-start gate, the
    /// watchdog and the update.
    fn finish(&mut self, p: Prepared, output: BasaltAdapterOutput) -> Result<FrameUpdate, String> {
        let Prepared {
            frame_id,
            timestamp_ns,
            imu_samples,
            max_gyro,
            turn,
            held,
            ..
        } = p;
        self.next_frame_id += 1;
        self.last_frame_ns = Some(timestamp_ns);
        let mut state = output.estimator.state;
        let connected = output.estimator.connected_cam0;
        let tracks: Vec<(u64, f32, f32)> = output
            .tracks
            .observations
            .iter()
            .map(|o| (o.track_id, o.pixel.x as f32, o.pixel.y as f32))
            .collect();
        let track_rejects = output
            .tracks
            .reject_counters
            .iter()
            .map(|(reason, &n)| (format!("{reason:?}"), n))
            .collect();
        self.sync.push_frame(timestamp_ns, &tracks);
        self.turn_anchor(timestamp_ns);
        // A restarted estimator's first frame: place its world so this pose
        // has the anchor's position and heading.
        if frame_id == 0 {
            self.world_from_estimator = match &self.anchor {
                Some(anchor) => {
                    let yaw = yaw_part(&(anchor.rotation * state.imu_to_world.rotation.inverse()));
                    let position = anchor.translation - yaw * state.imu_to_world.translation;
                    SE3::new(yaw, position)
                }
                None => SE3::identity(),
            };
        }
        if connected == 0 {
            self.unconnected_since_ns.get_or_insert(timestamp_ns);
        } else {
            self.unconnected_since_ns = None;
        }
        let waiting = self.still_start.enabled
            && !self.committed
            && self.still_gate(timestamp_ns, frame_id, &tracks, max_gyro, &turn)?;
        let verdict = if waiting {
            None
        } else {
            self.verdict(&state, tracks.len(), timestamp_ns)
        };
        state.imu_to_world = self.world_from_estimator.compose(&state.imu_to_world);
        state.velocity_world_m_s = self.world_from_estimator.rotation * state.velocity_world_m_s;
        let status = match verdict {
            None if waiting => Status::Waiting,
            Some(reason) => {
                self.resets += 1;
                if let Some((since, state)) = self.recent.front() {
                    self.anchor = Some(state.imu_to_world.clone());
                    self.anchor_turned = (*since, state.gyro_bias_rad_s);
                    self.turn_anchor(timestamp_ns);
                }
                self.carry = self.state_to_carry(reason, timestamp_ns);
                self.recent.clear();
                self.restart()?;
                Status::Reset(reason)
            }
            None => {
                self.recent.push_back((timestamp_ns, state.clone()));
                let back_ns = (self.watchdog.anchor_back_s * 1e9) as i64;
                while self
                    .recent
                    .get(1)
                    .is_some_and(|(t, _)| *t <= timestamp_ns - back_ns)
                {
                    self.recent.pop_front();
                }
                self.connected_once |= connected > 0;
                if self.connected_once {
                    self.connected_since_ns.get_or_insert(timestamp_ns);
                }
                if connected > 0
                    || (self.connected_once && self.unconnected_s(timestamp_ns) < COAST_AFTER_S)
                {
                    Status::Tracking
                } else if self.connected_once {
                    Status::Coasting
                } else {
                    Status::Initializing
                }
            }
        };
        let camera_to_world = state.imu_to_world.compose(&self.rig.imu_from_camera);
        Ok(FrameUpdate {
            frame_id,
            timestamp_ns,
            camera_to_world,
            is_keyframe: output.estimator.is_keyframe,
            tracks,
            connected,
            track_rejects,
            imu_samples,
            state,
            status,
            held,
            resets: self.resets,
            loop_keyframe: None,
            loop_closed: false,
            start: None,
            clock_offset_ns: self.clock_offset_ns,
        })
    }

    /// World positions of the landmarks in the window.
    pub fn landmarks(&self) -> Vec<[f32; 3]> {
        self.adapter
            .estimator
            .landmark_positions_world()
            .into_iter()
            .map(|(_, p)| {
                let p = self.world_from_estimator.transform_point(&p.into());
                [p.x as f32, p.y as f32, p.z as f32]
            })
            .collect()
    }

    /// The estimator's ids of [`Session::landmarks`], in the same order. A
    /// restarted estimator numbers its landmarks afresh.
    pub fn landmark_ids(&self) -> Vec<u64> {
        self.adapter
            .estimator
            .landmark_positions_world()
            .into_iter()
            .map(|(id, _)| id)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rig() -> PhoneRig {
        PhoneRig {
            width: 360,
            height: 480,
            fx: 330.0,
            fy: 330.0,
            cx: 179.5,
            cy: 239.5,
            distortion: [0.0; 4],
            imu_from_camera: PhoneRig::rear_portrait_camera_to_imu(Vector3::zeros()),
            imu_rate_hz: 60.0,
            accel_noise: 0.0144,
            gyro_noise: 0.0072,
            accel_bias_walk: 2.1e-5,
            gyro_bias_walk: 5.1e-6,
            frame_rate_hz: 30.0,
        }
    }

    /// 40 points on a grid, `shift` px to the right.
    fn grid(shift: f32) -> Vec<(u64, f32, f32)> {
        (0..40u64)
            .map(|k| {
                let (i, j) = (k % 8, k / 8);
                (k, 40.0 + 40.0 * i as f32 + shift, 60.0 + 80.0 * j as f32)
            })
            .collect()
    }

    #[test]
    fn residual_flow_removes_the_rotation() {
        let rig = rig();
        let reference: std::collections::HashMap<u64, (f32, f32)> = grid(0.0)
            .into_iter()
            .map(|(id, x, y)| (id, (x, y)))
            .collect();
        // A turn about the device's y axis (up the screen) moves every point
        // sideways; the same points tracked there leave no residual.
        let turn = UnitQuaternion::from_scaled_axis(Vector3::new(0.0, 0.02, 0.0));
        let this_from_last =
            (rig.imu_from_camera.rotation.inverse() * turn * rig.imu_from_camera.rotation)
                .inverse();
        let turned: Vec<(u64, f32, f32)> = grid(0.0)
            .into_iter()
            .map(|(id, x, y)| {
                let b = this_from_last
                    * Vector3::new(
                        (f64::from(x) - rig.cx) / rig.fx,
                        (f64::from(y) - rig.cy) / rig.fy,
                        1.0,
                    );
                (
                    id,
                    (rig.fx * b.x / b.z + rig.cx) as f32,
                    (rig.fy * b.y / b.z + rig.cy) as f32,
                )
            })
            .collect();
        let flow = residual_flow(&rig, &reference, &turned, &turn);
        assert_eq!(flow.len(), 40);
        assert!(median(flow).unwrap() < 0.01);
        // Without the rotation, the same points moved by several pixels.
        let flow = residual_flow(&rig, &reference, &turned, &UnitQuaternion::identity());
        assert!(median(flow).unwrap() > 5.0);
    }

    #[test]
    fn median_is_robust_to_a_minority() {
        let mut values = vec![0.2f32; 30];
        values.extend([25.0f32; 20]);
        assert_eq!(median(values), Some(f64::from(0.2f32)));
        assert_eq!(median(Vec::new()), None);
    }

    /// 60 Hz samples whose specific force swings by `swing` m/s² at 2 Hz
    /// (gravity along device +y, portrait), fed as they would arrive.
    struct Imu {
        next: i64,
        swing: f64,
    }

    impl Imu {
        /// Pushes the samples up to `t_ns`.
        fn feed(&mut self, session: &mut Session, t_ns: i64) {
            while self.next * 1_000_000_000 / 60 <= t_ns {
                let t = self.next as f64 / 60.0;
                let accel = Vector3::new(
                    self.swing * (2.0 * std::f64::consts::PI * 2.0 * t).sin(),
                    9.81,
                    0.0,
                );
                let t_ns = self.next * 1_000_000_000 / 60;
                assert!(session.push_imu(ImuSample::new(t_ns, Vector3::zeros(), accel)));
                self.next += 1;
            }
        }
    }

    #[test]
    fn retired_pixels_are_reused_only_after_tracking() {
        let mut session = session_with_imu(0.5, 0.0);
        // The still-start gate can deliberately rebuild the frontend.
        session.still_start.enabled = false;
        let gray: Vec<u8> = (0..360 * 480)
            .map(|i| ((i % 360 / 12 + i / 360 / 12) % 2 * 255) as u8)
            .collect();
        let mut pointers = Vec::new();
        for frame in 1..=4 {
            session.process(frame * 33_333_333, &gray).unwrap();
            if frame == 1 {
                assert!(session.pixel_scratch.is_empty());
            } else {
                assert_eq!(session.pixel_scratch.len(), gray.len());
                assert!(session
                    .pixel_scratch
                    .iter()
                    .copied()
                    .eq(gray.iter().map(|&v| u16::from(v) << 8)));
                pointers.push(session.pixel_scratch.as_ptr());
            }
        }
        assert_ne!(pointers[0], pointers[1]);
        assert_eq!(pointers[0], pointers[2]);

        session.reset().unwrap();
        session.process(200_000_000, &gray).unwrap();
        assert!(session.pixel_scratch.is_empty());
    }

    #[test]
    fn remap_overwrites_the_recycled_destination() {
        let mut camera = rig();
        camera.distortion[0] = 0.1;
        let mut session = Session::new(camera, Vec::new()).unwrap();
        let gray = vec![255; 360 * 480];
        session.pixel_scratch = session.pixels(&gray).unwrap();
        assert!(session.pixel_scratch.contains(&(255 << 8)));
        let allocation = session.pixel_scratch.as_ptr();
        let black = session.pixels(&vec![0; gray.len()]).unwrap();
        assert_eq!(allocation, black.as_ptr());
        assert_eq!(black.len(), gray.len());
        assert!(black.iter().all(|&v| v == 0));
    }

    fn session_with_imu(seconds: f64, swing: f64) -> Session {
        let mut session = Session::new(rig(), Vec::new()).expect("session");
        Imu { next: 0, swing }.feed(&mut session, (seconds * 1e9) as i64);
        session
    }

    /// Judges frames at 30 Hz from 0.3 s on, feeding the IMU first; returns
    /// each verdict.
    fn judge(
        session: &mut Session,
        imu: &mut Imu,
        frames: std::ops::Range<i64>,
        tracks: &[(u64, f32, f32)],
        max_gyro: f64,
    ) -> Vec<(i64, bool)> {
        frames
            .map(|k| {
                let t = 300_000_000 + k * 33_333_333;
                imu.feed(session, t);
                let held = session.judge_hold(t, tracks, max_gyro, &UnitQuaternion::identity());
                (t, held)
            })
            .collect()
    }

    #[test]
    fn a_slow_walk_is_not_held() {
        // Points that move `step` px a frame, far under `max_flow_px`: one way
        // as on a slow walk, or to and fro as from a hand's sway.
        let held = |step: f32, sway: bool| {
            let mut session = Session::new(rig(), Vec::new()).expect("session");
            let mut imu = Imu {
                next: 0,
                swing: 0.0,
            };
            (0..60)
                .filter(|&k| {
                    let moved = if sway { k % 2 } else { k };
                    let tracks = grid(moved as f32 * step);
                    judge(&mut session, &mut imu, k..k + 1, &tracks, 0.0)[0].1
                })
                .count()
        };
        assert_eq!(held(0.4, false), 0);
        assert!(held(0.4, true) > 40);
        assert!(held(0.0, false) > 40);
    }

    #[test]
    fn a_smooth_turn_trusts_the_gyroscope_more() {
        // A turn at 1 rad/s whose rate swings by `swing` rad/s at 2 Hz.
        let session = |swing: f64, gyro_noise: f64| {
            let mut rig = rig();
            rig.gyro_noise = gyro_noise;
            let mut session = Session::new(rig, Vec::new()).unwrap();
            for k in 0..60_i64 {
                let t = k as f64 / 60.0;
                let rate = 1.0 + swing * (std::f64::consts::TAU * 2.0 * t).sin();
                session.push_imu(ImuSample::new(
                    k * 16_666_667,
                    Vector3::new(0.0, rate, 0.0),
                    Vector3::new(0.0, 9.81, 0.0),
                ));
            }
            session
        };
        let factor = |swing, noise| session(swing, noise).gyro_noise_factor(983_333_353);
        // The floor for a steady turn and a hand's sway (1.3 rad/s²), in
        // between for a stronger swing (2.7), and the rig's noise for the
        // shaking of a walk.
        assert!((factor(0.0, 7.2e-3) - 0.1).abs() < 1e-9);
        assert!((factor(0.15, 7.2e-3) - 0.1).abs() < 1e-9);
        let swing = factor(0.3, 7.2e-3);
        assert!(swing > 0.2 && swing < 0.4, "{swing}");
        assert_eq!(factor(1.0, 7.2e-3), 1.0);
        // A rig with less noise than the floor keeps its own.
        assert_eq!(factor(0.0, 1.7e-4), 1.0);
        // So does one with too few samples to tell.
        assert_eq!(session(0.0, 7.2e-3).gyro_noise_factor(20_000_000), 1.0);

        // At 240 Hz the sensor's own noise (here ±5 mrad/s, turn about) does
        // not pass for shaking.
        let mut fast = session(0.0, 7.2e-3);
        fast.recent_imu.clear();
        for k in 0..240_i64 {
            let noise = if k % 2 == 0 { 0.005 } else { -0.005 };
            fast.push_imu(ImuSample::new(
                1_000_000_000 + k * 4_166_667,
                Vector3::new(0.0, 1.0 + noise, 0.0),
                Vector3::new(0.0, 9.81, 0.0),
            ));
        }
        assert!((fast.gyro_noise_factor(1_995_000_000) - 0.1).abs() < 1e-9);
    }

    #[test]
    fn accel_rms_tells_a_hand_from_steps() {
        let still = session_with_imu(1.0, 0.0);
        let t = 900_000_000;
        assert!(still.accel_rms(t, 0.3).unwrap() < 1e-9);
        // A walk's 1.5 m/s² swing: RMS about 1.
        let walk = session_with_imu(1.0, 1.5);
        let rms = walk.accel_rms(t, 0.3).unwrap();
        assert!(rms > 0.4 && rms < 1.2, "rms {rms}");
        // Too few samples to judge.
        assert!(still.accel_rms(t, 0.05).is_none());
    }

    #[test]
    fn a_walk_past_a_far_scene_is_not_a_still_start() {
        // Points that do not move in the image, for 1.5 s at 30 Hz.
        let tracks: Vec<(u64, f32, f32)> = (0..40).map(|k| (k, 5.0 * k as f32, 100.0)).collect();
        let commits = |swing: f64| {
            let mut session = session_with_imu(2.5, swing);
            for frame in 0..45i64 {
                let t = 500_000_000 + frame * 33_333_333;
                let id = u64::from(!session.last_tracks.is_empty());
                let turn = UnitQuaternion::identity();
                session.still_gate(t, id, &tracks, 0.0, &turn).unwrap();
                if session.committed {
                    assert_eq!(session.start_event, Some(StartEvent::Still));
                    return true;
                }
            }
            false
        };
        assert!(commits(0.0), "held still");
        // Steps of 2.5 m/s²: RMS about 1.7.
        assert!(!commits(2.5), "walking");
    }

    #[test]
    fn setting_off_keeps_the_estimator_started_at_rest() {
        // Still for `rest` frames at 30 Hz, then off at 0.5 px a frame, which
        // passes for stillness frame by frame. The frame that ends the wait
        // and the start of its still stretch.
        let start = |rest: i64, early_still_s: f64| {
            let mut session = session_with_imu(2.5, 0.0);
            session.still_start.early_still_s = early_still_s;
            for frame in 0..45i64 {
                let t = 500_000_000 + frame * 33_333_333;
                let id = u64::from(!session.last_tracks.is_empty() && !session.started_early);
                let tracks = grid(0.5 * (frame - rest).max(0) as f32);
                let turn = UnitQuaternion::identity();
                session.still_gate(t, id, &tracks, 0.0, &turn).unwrap();
                if session.committed {
                    assert_eq!(session.start_event, Some(StartEvent::Still));
                    let since = session.gravity_since_ns.expect("from the rest");
                    return (frame, (since - 500_000_000) / 33_333_333);
                }
            }
            panic!("never started");
        };
        // 0.6 s of rest: one frame after the phone set off.
        assert_eq!(start(18, 0.4), (19, 0));
        // The full second at rest: as without it.
        assert_eq!(start(45, 0.4), start(45, 0.0));
        // 0.2 s of rest is too short to start from, and so is any without it.
        assert_eq!(start(6, 0.4), start(6, 0.0));
        assert!(start(18, 0.0).0 > 28);
    }

    #[test]
    fn the_first_tilt_averages_the_whole_still_stretch() {
        // A hand's sway of 0.3 m/s² at 1 Hz.
        let samples: Vec<ImuSample> = (0..=60)
            .map(|k| {
                let t = k as f64 / 60.0;
                let sway = 0.3 * (2.0 * std::f64::consts::PI * t).sin();
                ImuSample::new(
                    k * 1_000_000_000 / 60,
                    Vector3::zeros(),
                    Vector3::new(sway, 9.81, 0.0),
                )
            })
            .collect();
        let (&next, before) = samples.split_last().unwrap();
        let tilt = |since_ns| {
            averaged_gravity(before.iter(), next, since_ns)
                .accel_m_s2
                .angle(&Vector3::y())
                .to_degrees()
        };
        assert!(tilt(Some(0)) < 0.05, "still stretch {}", tilt(Some(0)));
        assert!(tilt(None) > 0.8, "last half second {}", tilt(None));
        assert!(tilt(Some(820_000_000)) > 0.8);
    }

    #[test]
    fn a_still_start_pins_the_first_roll_and_pitch() {
        let tilted = Vector3::new(0.5, 9.8, 0.3);
        let prepared = |session: &mut Session, frame_id: u64| {
            session.next_frame_id = frame_id;
            session.recent_imu.clear();
            let t = 1_000_000_000;
            session.imu = [ImuSample::new(t, Vector3::zeros(), tilted)].into();
            session.prepare(t - 1_000_000).unwrap()
        };
        let mut session = Session::new(rig(), Vec::new()).expect("session");
        // Not after a start without stillness.
        let p = prepared(&mut session, 0);
        assert!(session.tilt_prior(&p).is_none());
        session.gravity_since_ns = Some(0);
        let Some(ExternalFactor {
            measurement:
                ExternalMeasurement::PosePrior {
                    world_from_imu,
                    sqrt_information,
                    ..
                },
            ..
        }) = session.tilt_prior(&p)
        else {
            panic!("no prior")
        };
        // The averaged specific force points up in the world.
        let up = world_from_imu.rotation * tilted.normalize();
        assert!((up - Vector3::z()).norm() < 1e-9, "up {up:?}");
        let weight = 1.0 / session.still_start.tilt_sigma_deg.to_radians();
        assert_eq!(
            sqrt_information,
            Vector6::new(0.0, 0.0, 0.0, weight, weight, 0.0)
        );
        // Only the first frame, and only when wanted.
        let later = Prepared { frame_id: 1, ..p };
        assert!(session.tilt_prior(&later).is_none());
        session.still_start.tilt_sigma_deg = 0.0;
        let first = Prepared {
            frame_id: 0,
            ..later
        };
        assert!(session.tilt_prior(&first).is_none());
    }

    #[test]
    fn hold_starts_after_stillness_and_ends_with_motion() {
        let mut session = Session::new(rig(), Vec::new()).expect("session");
        let mut imu = Imu {
            next: 0,
            swing: 0.0,
        };
        let hold = session.still_hold.clone();
        let verdicts = judge(&mut session, &mut imu, 0..40, &grid(0.0), 0.0);
        // The first frame is only a reference; then `hold_after_s` of
        // stillness.
        let held_at = verdicts.iter().find(|v| v.1).expect("held").0;
        let after = (held_at - verdicts[0].0) as f64 * 1e-9;
        assert!(
            after >= hold.hold_after_s && after < hold.hold_after_s + 0.05,
            "held after {after} s"
        );
        assert!(verdicts.iter().skip_while(|v| !v.1).all(|v| v.1));
        // Most points still, a third on someone walking by: still held.
        let mut crowd = grid(0.0);
        for point in crowd.iter_mut().take(13) {
            point.1 += 6.0;
        }
        assert!(judge(&mut session, &mut imu, 40..41, &crowd, 0.0)[0].1);
        // The whole view slides: the phone moves, the hold ends at once.
        let moved: Vec<_> = crowd.iter().map(|&(id, x, y)| (id, x + 2.0, y)).collect();
        assert!(!judge(&mut session, &mut imu, 41..42, &moved, 0.0)[0].1);
        // A fast turn ends it too.
        let mut session = Session::new(rig(), Vec::new()).expect("session");
        let mut imu = Imu {
            next: 0,
            swing: 0.0,
        };
        assert!(judge(&mut session, &mut imu, 0..40, &grid(0.0), 0.0)[39].1);
        assert!(!judge(&mut session, &mut imu, 40..41, &grid(0.0), 1.0)[0].1);
    }

    #[test]
    fn the_phone_defaults_reach_the_estimator() {
        let session = Session::new(rig(), Vec::new()).expect("session");
        let filter = session.adapter.estimator.config.outlier_filter;
        assert_eq!(filter.map(|f| f.threshold_px), Some(OUTLIER_PX));
        let screened = filter.map(|f| f.screen_new_landmarks);
        assert_eq!(screened, Some(SCREEN_NEW_LANDMARKS));
        // The caller's overrides win.
        let off = (
            "config.vio_filter_outliers".to_string(),
            serde_json::json!(false),
        );
        let session = Session::new(rig(), vec![off]).expect("session");
        assert!(session.adapter.estimator.config.outlier_filter.is_none());
    }

    #[test]
    fn a_found_clock_offset_moves_the_imu_to_the_frames_clock() {
        let ms = 1_000_000;
        for offset_ms in [30, -30] {
            let mut session = session_with_imu(2.5, 0.0);
            let last = session.recent_imu.back().unwrap().timestamp_ns;
            session.imu.clear();
            session.last_frame_ns = Some(last - 100 * ms);
            session.shift_imu(offset_ms * ms);
            assert_eq!(session.clock_offset_ns(), offset_ms * ms);
            // Queued again: what the last frame has not seen on its clock.
            let queued = session.imu.front().unwrap().timestamp_ns;
            assert!((last - 100 * ms..last - 80 * ms).contains(&queued));
            let end = session.imu.back().unwrap().timestamp_ns;
            assert_eq!(end, last - offset_ms * ms);
            assert_eq!(session.ready(last), offset_ms < 0);
            // Later samples too; the caller's clock is unchanged.
            let sample = ImuSample::new(last + 40 * ms, Vector3::zeros(), Vector3::y() * 9.81);
            assert!(session.push_imu(sample));
            assert!(session.ready(last + 10 * ms));
            assert!(session.prepare(last + 10 * ms).is_ok());
            session.reset().unwrap();
            assert_eq!(session.clock_offset_ns(), 0);
            let end = session.recent_imu.back().unwrap().timestamp_ns;
            assert_eq!(end, last + 40 * ms);
        }
    }

    #[test]
    fn losing_the_landmarks_carries_the_speed_over() {
        // Portrait (gravity along the device's y), walking at 1.2 m/s.
        let upright = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), 90f64.to_radians());
        let walking = |velocity: f64| BasaltNavState {
            imu_to_world: SE3::new(upright, Vector3::new(5.0, 0.0, 1.5)),
            velocity_world_m_s: Vector3::new(velocity, 0.0, 0.0),
            ..BasaltNavState::default()
        };
        let second = 1_000_000_000;
        let lost = |velocity: f64| {
            let mut session = session_with_imu(2.5, 0.0);
            session.recent.push_back((second, walking(velocity)));
            session
        };
        let mut session = lost(1.2);
        session.carry = session.state_to_carry(ResetReason::NoLandmarks, 2 * second);
        let start = session.carried_start(2 * second).expect("carried");
        assert!((start.velocity_m_s - Vector3::new(1.2, 0.0, 0.0)).norm() < 1e-6);
        assert!((start.gravity_m_s2 - Vector3::new(0.0, -9.81, 0.0)).norm() < 1e-6);
        assert_eq!(session.start_event, Some(StartEvent::Carried(start)));
        assert!(session.committed);
        // The new estimate goes on where the walk got to.
        let anchor = session.anchor.clone().expect("anchor").translation;
        assert!((anchor - Vector3::new(6.2, 0.0, 1.5)).norm() < 1e-6);
        // Once per reset, and not again soon after.
        assert!(session.carried_start(2 * second).is_none());
        session.recent.push_back((2 * second, walking(1.2)));
        session.recent.pop_front();
        let again = |session: &Session, t| session.state_to_carry(ResetReason::NoLandmarks, t);
        assert!(again(&session, 4 * second).is_none());
        assert!(again(&session, 8 * second).is_some());

        // Not after a divergence, from too young a state, when off, or at a
        // speed that would reset at once.
        for reason in [
            ResetReason::NonFinite,
            ResetReason::Speed,
            ResetReason::GyroBias,
            ResetReason::AccelBias,
        ] {
            assert!(lost(1.2).state_to_carry(reason, 2 * second).is_none());
        }
        assert!(again(&lost(1.2), second * 3 / 2).is_none());
        let mut off = lost(1.2);
        off.watchdog.carry_over = false;
        assert!(again(&off, 2 * second).is_none());
        let mut fast = lost(4.0);
        fast.carry = again(&fast, 2 * second);
        assert!(fast.carried_start(2 * second).is_none());
        assert!(!fast.committed);
    }

    #[test]
    fn too_long_without_a_view_starts_over() {
        let second = 1_000_000_000;
        let mut session = Session::new(rig(), Vec::new()).expect("session");
        session.connected_once = true;
        session.unconnected_since_ns = Some(0);
        let verdict = |s: &Session, t| s.verdict(&BasaltNavState::default(), 0, t);
        // No point tracked: by default the IMU carries the estimate on.
        assert_eq!(verdict(&session, 60 * second), None);
        session.watchdog.max_blind_s = 1.0;
        assert_eq!(verdict(&session, second), None);
        let lost = Some(ResetReason::NoLandmarks);
        assert_eq!(verdict(&session, second + 1), lost);
        // Not before the first landmark.
        session.connected_once = false;
        assert_eq!(verdict(&session, 60 * second), None);
    }

    #[test]
    fn the_anchor_turns_with_the_phone() {
        let ms = 1_000_000;
        let mut session = Session::new(rig(), Vec::new()).expect("session");
        // Upright, turning left about the vertical, with a biased gyroscope.
        let upright = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), 90f64.to_radians());
        let bias = Vector3::new(0.0, 0.05, 0.0);
        for k in 0..=100 {
            let gyro = Vector3::new(0.0, 0.8, 0.0) + bias;
            let sample = ImuSample::new(k * 10 * ms, gyro, Vector3::y() * 9.81);
            assert!(session.push_imu(sample));
        }
        let place = Vector3::new(5.0, 0.0, 1.5);
        session.anchor = Some(SE3::new(upright, place));
        session.anchor_turned = (0, bias);
        for t in [300, 300, 1000] {
            session.turn_anchor(t * ms);
        }
        let anchor = session.anchor.clone().expect("anchor");
        assert_eq!(anchor.translation, place);
        let turned = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), 0.8) * upright;
        assert!(anchor.rotation.angle_to(&turned) < 1e-6);
    }

    #[test]
    fn outlier_limits_loosen_after_a_hold() {
        let limits = |session: &mut Session, t: i64| {
            session.set_outlier_limits(t);
            let config = &session.adapter.estimator.config;
            (
                config.outlier_filter.map(|f| f.threshold_px),
                config.observation_huber,
            )
        };
        let after = (LOOSE_AFTER_HOLD_S * 1e9) as i64;
        let strict = (Some(OUTLIER_PX), HUBER);
        let mut session = Session::new(rig(), Vec::new()).expect("session");
        assert_eq!(limits(&mut session, 0), strict);
        let mut imu = Imu {
            next: 0,
            swing: 0.0,
        };
        let still: Vec<(u64, f32, f32)> = (0..40).map(|k| (k, 5.0 * k as f32, 100.0)).collect();
        let (held_ns, held) = judge(&mut session, &mut imu, 0..40, &still, 0.0)[39];
        assert!(held);
        let loose = (Some(LOOSE_OUTLIER_PX), LOOSE_HUBER);
        assert_eq!(limits(&mut session, held_ns), loose);
        assert_eq!(limits(&mut session, held_ns + after - 1), loose);
        assert_eq!(limits(&mut session, held_ns + after), strict);
        // Never stricter than the caller's own settings, nor on when off.
        for (value, expected) in [(3.0, Some(3.0)), (0.0, None)] {
            let set = if value > 0.0 {
                (
                    "config.vio_outlier_threshold".to_string(),
                    serde_json::json!(value),
                )
            } else {
                (
                    "config.vio_filter_outliers".to_string(),
                    serde_json::json!(false),
                )
            };
            let mut session = Session::new(rig(), vec![set]).expect("session");
            session.hold.held_ns = Some(0);
            assert_eq!(limits(&mut session, 1).0, expected);
        }
    }

    #[test]
    fn the_rest_before_the_first_move_is_held() {
        let still = UnitQuaternion::identity();
        let start = |committed_still: bool| {
            let mut session = Session::new(rig(), Vec::new()).expect("session");
            session.committed = true;
            session.gravity_since_ns = committed_still.then_some(0);
            session
        };
        let mut session = start(true);
        assert!(session.judge_start_hold(0, &grid(0.0), 0.0, &still));
        // A gyroscope bias of 0.3 deg/s for 2 s does not end it.
        let bias = UnitQuaternion::from_scaled_axis(Vector3::new(0.0, 0.0052 / 30.0, 0.0));
        for k in 1..60 {
            assert!(session.judge_start_hold(k, &grid(0.1), 0.0, &bias));
        }
        // A move of 0.05 px a frame, under any frame-to-frame test, adds up.
        let held = (1..20)
            .take_while(|&k| session.judge_start_hold(60 + k, &grid(0.05 * k as f32), 0.0, &still))
            .count();
        assert!((4..=5).contains(&held), "held {held} frames");
        // It does not come back.
        assert!(!session.judge_start_hold(90, &grid(0.0), 0.0, &still));
        // Nor does it start when the estimator did not start from stillness.
        let mut session = start(false);
        assert!(!session.judge_start_hold(0, &grid(0.0), 0.0, &still));
        assert!(!session.judge_start_hold(1, &grid(0.0), 0.0, &still));
    }

    #[test]
    fn a_hands_sway_before_the_first_move_is_held_loosely() {
        let still = UnitQuaternion::identity();
        // The points swing by `sway_px` while the session waits; whether the
        // estimator started then holds its first frame loosely.
        let start = |sway_px: f32| {
            let mut session = session_with_imu(2.5, 0.0);
            for frame in 0..45i64 {
                let t = 500_000_000 + frame * 33_333_333;
                let id = u64::from(!session.last_tracks.is_empty() && !session.started_early);
                let phase = std::f32::consts::TAU * frame as f32 / 45.0;
                let tracks = grid(sway_px * phase.sin());
                session.still_gate(t, id, &tracks, 0.0, &still).unwrap();
                if session.committed {
                    break;
                }
            }
            assert!(session.committed);
            let sways = session.judge_sway(0, &grid(0.0), &still);
            (session, sways)
        };
        let fx = rig().fx as f32;
        let (mut session, sways) = start(0.007 * fx);
        assert!(sways);
        // Within the sway it stays; it ends for good when the phone set off.
        assert!(session.judge_sway(1, &grid(0.015 * fx), &still));
        assert!(session.judge_sway(2, &grid(0.0), &still));
        assert!(!session.judge_sway(3, &grid(0.017 * fx), &still));
        assert!(!session.judge_sway(4, &grid(0.0), &still));
        // A camera at rest gets none.
        let (mut session, sways) = start(0.0005 * fx);
        assert!(!sways && !session.judge_sway(1, &grid(0.0), &still));
        // Nor does a start in motion, whatever the points did before.
        let (mut session, _) = start(0.007 * fx);
        session.gravity_since_ns = None;
        assert!(!session.judge_sway(0, &grid(0.0), &still));
    }

    #[test]
    fn a_moving_estimate_blocks_the_hold() {
        let update = |speed: f64| FrameUpdate {
            frame_id: 0,
            timestamp_ns: 0,
            state: BasaltNavState {
                velocity_world_m_s: Vector3::new(speed, 0.0, 0.0),
                ..BasaltNavState::default()
            },
            camera_to_world: SE3::identity(),
            is_keyframe: false,
            tracks: Vec::new(),
            connected: 0,
            track_rejects: Vec::new(),
            imu_samples: 0,
            status: Status::Tracking,
            held: false,
            resets: 0,
            loop_keyframe: None,
            loop_closed: false,
            start: None,
            clock_offset_ns: 0,
        };
        let mut session = Session::new(rig(), Vec::new()).expect("session");
        let mut imu = Imu {
            next: 0,
            swing: 0.0,
        };
        // Gliding at 1.2 m/s past far points: the camera and the
        // accelerometer both read still.
        session.last_update = Some(update(1.2));
        let verdicts = judge(&mut session, &mut imu, 0..40, &grid(0.0), 0.0);
        assert!(verdicts.iter().all(|v| !v.1));
        // Stopped: held after `hold_after_s`, and a speed read during the
        // hold does not end it.
        session.last_update = Some(update(0.05));
        assert!(judge(&mut session, &mut imu, 40..80, &grid(0.0), 0.0)[39].1);
        session.last_update = Some(update(0.5));
        assert!(judge(&mut session, &mut imu, 80..81, &grid(0.0), 0.0)[0].1);
    }

    #[test]
    fn walking_steps_block_the_hold() {
        let mut session = Session::new(rig(), Vec::new()).expect("session");
        let mut imu = Imu {
            next: 0,
            swing: 1.5,
        };
        let verdicts = judge(&mut session, &mut imu, 0..60, &grid(0.0), 0.0);
        assert!(verdicts.iter().all(|v| !v.1));
    }
}
