//! Copper message payloads exchanged by the visloc tasks.
//!
//! Every payload satisfies Copper's `CuMsgPayload` contract (`Default`,
//! `Debug`, `Clone`, bincode `Encode`/`Decode`, serde, `Reflect`), so it is
//! recorded in the Copper log and can be replayed. They are plain data with
//! no visloc types inside, so a driver task needs no visloc dependency to
//! produce them.

use cu29::bincode::{Decode, Encode};
use cu29::prelude::*;
use nalgebra::{UnitQuaternion, Vector3};
use serde::{Deserialize, Serialize};
use visloc_basalt::{ImuSample, RawU16Image};

/// One IMU reading. Units: rad/s and m/s², in the IMU frame of the Basalt
/// calibration; `stamp_ns` in the IMU clock.
#[derive(
    Default, Debug, Clone, Copy, PartialEq, Encode, Decode, Serialize, Deserialize, Reflect,
)]
#[bincode(crate = "cu29::bincode")]
pub struct ImuMeasurement {
    pub stamp_ns: i64,
    pub gyro_rad_s: [f64; 3],
    pub accel_m_s2: [f64; 3],
}

impl ImuMeasurement {
    pub const fn new(stamp_ns: i64, gyro_rad_s: [f64; 3], accel_m_s2: [f64; 3]) -> Self {
        Self {
            stamp_ns,
            gyro_rad_s,
            accel_m_s2,
        }
    }

    /// Basalt's sample, or `None` for a non-finite reading.
    pub fn to_basalt(&self) -> Option<ImuSample> {
        let gyro = Vector3::from(self.gyro_rad_s);
        let accel = Vector3::from(self.accel_m_s2);
        gyro.iter()
            .chain(accel.iter())
            .all(|value| value.is_finite())
            .then(|| ImuSample::new(self.stamp_ns, gyro, accel))
    }
}

impl From<&ImuSample> for ImuMeasurement {
    fn from(sample: &ImuSample) -> Self {
        Self::new(
            sample.timestamp_ns,
            sample.gyro_rad_s.into(),
            sample.accel_m_s2.into(),
        )
    }
}

/// The IMU readings a driver received since its previous output, oldest
/// first. An IMU runs faster than a Copper cycle, so one message carries
/// several readings.
#[derive(Default, Debug, Clone, PartialEq, Encode, Decode, Serialize, Deserialize, Reflect)]
#[bincode(crate = "cu29::bincode")]
pub struct ImuBatch {
    pub samples: Vec<ImuMeasurement>,
}

/// A grayscale image in Basalt's 16-bit convention (8-bit pixels shifted
/// left by 8, as `visloc_basalt::euroc` reads them), row-major, no padding.
#[derive(Default, Debug, Clone, PartialEq, Encode, Decode, Serialize, Deserialize, Reflect)]
#[bincode(crate = "cu29::bincode")]
pub struct GrayImage16 {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u16>,
}

impl GrayImage16 {
    /// From packed 8-bit luma.
    pub fn from_mono8(width: u32, height: u32, luma: &[u8]) -> Self {
        Self {
            width,
            height,
            pixels: luma.iter().map(|&value| u16::from(value) << 8).collect(),
        }
    }

    pub fn from_basalt(image: &RawU16Image) -> Self {
        Self {
            width: image.width() as u32,
            height: image.height() as u32,
            pixels: image.pixels().to_vec(),
        }
    }

    pub fn to_basalt(&self) -> Result<RawU16Image, String> {
        RawU16Image::new(
            self.width as usize,
            self.height as usize,
            self.pixels.clone(),
        )
        .map_err(|error| format!("{error:?}"))
    }

    pub fn is_empty(&self) -> bool {
        self.pixels.is_empty()
    }
}

/// A camera frame: the left (cam0) image and, for a stereo rig, the right
/// (cam1) image taken at the same time. `stamp_ns` is the camera clock; the
/// VIO task adds the calibration's `cam_time_offset_ns`.
#[derive(Default, Debug, Clone, PartialEq, Encode, Decode, Serialize, Deserialize, Reflect)]
#[bincode(crate = "cu29::bincode")]
pub struct CameraFrame {
    pub stamp_ns: i64,
    pub left: GrayImage16,
    /// `None` on a monocular rig.
    pub right: Option<GrayImage16>,
}

/// One VIO estimate in Basalt's conventions: the world frame is
/// gravity-aligned (z up) and the body frame is the IMU.
#[derive(Default, Debug, Clone, PartialEq, Encode, Decode, Serialize, Deserialize, Reflect)]
#[bincode(crate = "cu29::bincode")]
pub struct VioPose {
    /// Index of the frame in the estimator's stream (restarts at 0 after a
    /// reset).
    pub frame_id: u64,
    /// Frame time in the IMU clock.
    pub stamp_ns: i64,
    /// The camera frame's own stamp ([`CameraFrame::stamp_ns`]).
    pub camera_stamp_ns: i64,
    /// Body (IMU) position in the world frame, m.
    pub translation: [f64; 3],
    /// Body-to-world rotation, quaternion `[x, y, z, w]`.
    pub rotation_xyzw: [f64; 4],
    pub velocity_world_m_s: [f64; 3],
    pub gyro_bias_rad_s: [f64; 3],
    pub accel_bias_m_s2: [f64; 3],
    pub is_keyframe: bool,
    /// Feature tracks the frontend observed in the frame.
    pub observation_count: u32,
    /// Resets of the output frame so far; a change means a new world frame.
    /// (An estimator reset that [`crate::tasks::BasaltVioFusionTask`]
    /// bridges on wheel odometry keeps the frame and does not count.)
    pub reset_count: u32,
    /// Carried on wheel odometry while tracking is lost
    /// ([`crate::tasks::BasaltVioFusionTask`]): no VIO estimate, so
    /// `frame_id`, biases and `observation_count` are those of the last
    /// estimate or zero.
    pub on_wheels: bool,
}

impl VioPose {
    pub fn rotation(&self) -> UnitQuaternion<f64> {
        let [x, y, z, w] = self.rotation_xyzw;
        UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(w, x, y, z))
    }

    /// The pose as a TUM trajectory line (`t tx ty tz qx qy qz qw`, t in s).
    pub fn tum_line(&self) -> String {
        let [tx, ty, tz] = self.translation;
        let [qx, qy, qz, qw] = self.rotation_xyzw;
        format!(
            "{:.9} {tx:.9} {ty:.9} {tz:.9} {qx:.9} {qy:.9} {qz:.9} {qw:.9}",
            self.stamp_ns as f64 * 1e-9
        )
    }
}

/// The body pose in the map frame, from the VIO odometry corrected by map
/// localization (`map -> odom`, REP-105), at a [`VioPose`]'s camera stamp.
#[derive(Default, Debug, Clone, PartialEq, Encode, Decode, Serialize, Deserialize, Reflect)]
#[bincode(crate = "cu29::bincode")]
pub struct MapPose {
    /// The camera stamp of the VIO frame ([`VioPose::camera_stamp_ns`]).
    pub stamp_ns: i64,
    /// Body (IMU) position in the map frame, m.
    pub translation: [f64; 3],
    /// Body-to-map rotation, quaternion `[x, y, z, w]`.
    pub rotation_xyzw: [f64; 4],
    /// The correction: the VIO world (odometry) frame in the map frame.
    pub map_from_odom_translation: [f64; 3],
    pub map_from_odom_rotation_xyzw: [f64; 4],
    /// Time and odometry travel since the correction's newest fix.
    pub seconds_since_fix: f64,
    pub metres_since_fix: f64,
}

impl MapPose {
    /// The body-to-map pose as an `SE3`.
    pub fn se3(&self) -> visloc_core::geometry::SE3 {
        se3_from_arrays(self.translation, self.rotation_xyzw)
    }

    /// The pose as a TUM trajectory line (`t tx ty tz qx qy qz qw`, t in s).
    pub fn tum_line(&self) -> String {
        let [tx, ty, tz] = self.translation;
        let [qx, qy, qz, qw] = self.rotation_xyzw;
        format!(
            "{:.9} {tx:.9} {ty:.9} {tz:.9} {qx:.9} {qy:.9} {qz:.9} {qw:.9}",
            self.stamp_ns as f64 * 1e-9
        )
    }
}

/// `[x, y, z]` and `[x, y, z, w]` of an `SE3`.
pub(crate) fn se3_arrays(pose: &visloc_core::geometry::SE3) -> ([f64; 3], [f64; 4]) {
    let q = pose.rotation.quaternion();
    let t = pose.translation;
    ([t.x, t.y, t.z], [q.i, q.j, q.k, q.w])
}

impl VioPose {
    /// The body-to-world pose as an `SE3`.
    pub fn se3(&self) -> visloc_core::geometry::SE3 {
        visloc_core::geometry::SE3::new(self.rotation(), Vector3::from(self.translation))
    }
}

/// A wheel odometry reading (`nav_msgs/Odometry`'s content): the pose of the
/// wheel odometry's body (its child frame) in its gravity-aligned odometry
/// frame, and the body's twist in the body frame. `stamp_ns` is in the
/// camera clock ([`CameraFrame::stamp_ns`]).
#[derive(Default, Debug, Clone, PartialEq, Encode, Decode, Serialize, Deserialize, Reflect)]
#[bincode(crate = "cu29::bincode")]
pub struct WheelOdometry {
    pub stamp_ns: i64,
    pub translation: [f64; 3],
    /// Body-to-odometry rotation, quaternion `[x, y, z, w]`.
    pub rotation_xyzw: [f64; 4],
    /// Linear velocity of the body in the body frame, m/s.
    pub linear_velocity_m_s: [f64; 3],
    /// Angular velocity of the body in the body frame, rad/s.
    pub angular_velocity_rad_s: [f64; 3],
}

impl WheelOdometry {
    pub fn se3(&self) -> visloc_core::geometry::SE3 {
        se3_from_arrays(self.translation, self.rotation_xyzw)
    }
}

/// A map fix the correction used, as the body (IMU) pose in the VIO's
/// output odometry frame at a VIO pose's camera stamp: what
/// `visloc_map_localize_node` publishes on `odom_fix`.
#[derive(Default, Debug, Clone, PartialEq, Encode, Decode, Serialize, Deserialize, Reflect)]
#[bincode(crate = "cu29::bincode")]
pub struct OdomFix {
    /// [`VioPose::camera_stamp_ns`] of the pose the fix was paired with.
    pub stamp_ns: i64,
    pub translation: [f64; 3],
    pub rotation_xyzw: [f64; 4],
}

impl OdomFix {
    pub fn se3(&self) -> visloc_core::geometry::SE3 {
        se3_from_arrays(self.translation, self.rotation_xyzw)
    }
}

/// One image localized in a COLMAP map
/// ([`crate::tasks::ColmapLocalizeTask`]): `visloc_localize_node`'s `pose`,
/// `inlier_count` and diagnostics in one message.
#[derive(Default, Debug, Clone, PartialEq, Encode, Decode, Serialize, Deserialize, Reflect)]
#[bincode(crate = "cu29::bincode")]
pub struct CameraLocalization {
    /// Camera stamp of the image.
    pub stamp_ns: i64,
    /// Whether a pose was found; the pose is the identity otherwise.
    pub localized: bool,
    /// The camera's (optical frame's) pose in the map, `T_map_camera`.
    pub translation: [f64; 3],
    pub rotation_xyzw: [f64; 4],
    pub feature_count: u32,
    pub match_count: u32,
    pub inlier_count: u32,
    /// The pose's reprojection error as the localization reports it (px;
    /// NaN without one).
    pub reprojection_error_px: f64,
    /// Why it failed (empty on success).
    pub failure: String,
}

impl CameraLocalization {
    pub fn se3(&self) -> visloc_core::geometry::SE3 {
        se3_from_arrays(self.translation, self.rotation_xyzw)
    }
}

/// One person placed in the map ([`crate::tasks::PeopleTask`]).
#[derive(Default, Debug, Clone, PartialEq, Encode, Decode, Serialize, Deserialize, Reflect)]
#[bincode(crate = "cu29::bincode")]
pub struct PersonInMap {
    /// The person's ID in the map (kept over image track changes and when
    /// seen again, within `reid_forget_s`).
    pub id: u64,
    /// The image track's (ByteTrack's) ID.
    pub track_id: u64,
    /// Where the person stands (the middle of the body on the ground), map
    /// frame, z up, m.
    pub position: [f64; 3],
    /// Height above the ground, m (a lower bound if the head is cut off).
    pub height: f64,
    /// Horizontal distance from the camera, m.
    pub distance: f64,
    /// Tracked detection score.
    pub score: f64,
}

/// The people placed in the map at one image: `visloc_people_node`'s
/// `people` cloud.
#[derive(Default, Debug, Clone, PartialEq, Encode, Decode, Serialize, Deserialize, Reflect)]
#[bincode(crate = "cu29::bincode")]
pub struct PeopleInMap {
    /// Camera stamp of the image.
    pub stamp_ns: i64,
    pub people: Vec<PersonInMap>,
}

/// A localization in the map: the body (IMU) pose in the map frame at a
/// camera stamp, as `visloc_map_localize_node` publishes on `map_fix`.
#[derive(Default, Debug, Clone, PartialEq, Encode, Decode, Serialize, Deserialize, Reflect)]
#[bincode(crate = "cu29::bincode")]
pub struct MapFix {
    /// Camera stamp of the localized image.
    pub stamp_ns: i64,
    pub translation: [f64; 3],
    pub rotation_xyzw: [f64; 4],
    /// RANSAC inliers.
    pub inliers: u32,
}

impl MapFix {
    pub fn se3(&self) -> visloc_core::geometry::SE3 {
        se3_from_arrays(self.translation, self.rotation_xyzw)
    }
}

/// What map localization sends back through a [`crate::feedback`] loop
/// ([`crate::tasks::MapLocalizeFusionTask`] ->
/// [`crate::tasks::BasaltVioFusionTask`] and
/// [`crate::tasks::WheelCalibrationTask`]): since the previous message, the
/// fixes the correction used (for the VIO's `map_prior`) and every
/// localization in the map frame (for the wheel calibration), and the
/// recoveries asked for so far (for the VIO's `map_recover`).
#[derive(Default, Debug, Clone, PartialEq, Encode, Decode, Serialize, Deserialize, Reflect)]
#[bincode(crate = "cu29::bincode")]
pub struct VioFeedback {
    pub fixes: Vec<OdomFix>,
    pub map_fixes: Vec<MapFix>,
    /// Recoveries asked for so far (grows by one per request): the map's
    /// fixes show the VIO left the map, so it should reset.
    pub recover_requests: u64,
}

impl VioFeedback {
    /// Whether it carries anything.
    pub fn is_empty(&self) -> bool {
        self.fixes.is_empty() && self.map_fixes.is_empty() && self.recover_requests == 0
    }

    /// Merges a later message into this one.
    pub fn merge(&mut self, later: Self) {
        self.fixes.extend(later.fixes);
        self.map_fixes.extend(later.map_fixes);
        self.recover_requests = self.recover_requests.max(later.recover_requests);
    }
}

pub(crate) fn se3_from_arrays(
    translation: [f64; 3],
    rotation_xyzw: [f64; 4],
) -> visloc_core::geometry::SE3 {
    let [x, y, z, w] = rotation_xyzw;
    visloc_core::geometry::SE3::new(
        UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(w, x, y, z)),
        Vector3::from(translation),
    )
}
