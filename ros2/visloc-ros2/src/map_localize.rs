//! The ROS side of `visloc_map_localize_node`: its message conversions.
//!
//! The transport-agnostic core (map loading, localization, the odometry
//! correction and fusion) lives in the `visloc-map-localize` crate, shared
//! with the Copper task, and is re-exported here, so
//! `visloc_ros2::map_localize::*` keeps every name it had.

pub use visloc_map_localize::*;

use nalgebra::{Quaternion as NaQuaternion, UnitQuaternion, Vector3};
use visloc_core::geometry::SE3;

use crate::msgs::{
    Covariance6, DiagnosticArray, DiagnosticStatus, Header, KeyValue, Pose, PoseWithCovariance,
    PoseWithCovarianceStamped, TfMessage, Time, Transform, TransformStamped, Vector3 as RosVector3,
};
use crate::vio::ros_pose;

/// Converts a ROS pose to an SE3 (`T_frame_child`).
pub fn se3_from_ros(pose: &Pose) -> SE3 {
    SE3::new(
        UnitQuaternion::from_quaternion(NaQuaternion::new(
            pose.orientation.w,
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
        )),
        Vector3::new(pose.position.x, pose.position.y, pose.position.z),
    )
}

/// `/tf` with `map_frame -> odom_frame` from a map pose.
pub fn map_to_odom_tf(pose: &MapPose, map_frame: &str, odom_frame: &str) -> TfMessage {
    let ros = ros_pose(&pose.map_from_odom);
    TfMessage {
        transforms: vec![TransformStamped {
            header: Header::new(Time::from_nanos(pose.stamp_ns), map_frame),
            child_frame_id: odom_frame.into(),
            transform: Transform {
                translation: RosVector3 {
                    x: ros.position.x,
                    y: ros.position.y,
                    z: ros.position.z,
                },
                rotation: ros.orientation,
            },
        }],
    }
}

/// The body pose in the map frame, with a position covariance that grows
/// with the VIO travel since the last fix.
pub fn map_pose_msg(
    pose: &MapPose,
    map_frame: &str,
    options: &MapLocalizeOptions,
) -> PoseWithCovarianceStamped {
    let position_stddev =
        options.position_stddev_m + options.position_stddev_per_m * pose.metres_since_fix;
    PoseWithCovarianceStamped {
        header: Header::new(Time::from_nanos(pose.stamp_ns), map_frame),
        pose: PoseWithCovariance {
            pose: ros_pose(&pose.map_from_body),
            covariance: Covariance6::diagonal(
                position_stddev.powi(2),
                options.orientation_stddev_rad.powi(2),
            ),
        },
    }
}

/// One localization against the map (`map_fix`): the body pose of the
/// image at `stamp_ns`, with the covariance of a fresh fix.
pub fn map_fix_msg(
    stamp_ns: i64,
    map_from_body: &SE3,
    map_frame: &str,
    options: &MapLocalizeOptions,
) -> PoseWithCovarianceStamped {
    PoseWithCovarianceStamped {
        header: Header::new(Time::from_nanos(stamp_ns), map_frame),
        pose: PoseWithCovariance {
            pose: ros_pose(map_from_body),
            covariance: Covariance6::diagonal(
                options.position_stddev_m.powi(2),
                options.orientation_stddev_rad.powi(2),
            ),
        },
    }
}

/// A fix the correction used, as the body pose it implies in the odometry
/// frame (`OdomCorrector::take_odom_fixes`), for `odom_fix`.
pub fn odom_fix_msg(
    stamp_ns: i64,
    odom_from_body: &SE3,
    odom_frame: &str,
    options: &MapLocalizeOptions,
) -> PoseWithCovarianceStamped {
    let mut msg = map_fix_msg(stamp_ns, odom_from_body, odom_frame, options);
    msg.header.frame_id = odom_frame.into();
    msg
}

/// `diagnostic_msgs/DiagnosticArray` for one localization attempt.
pub fn map_diagnostics_msg(
    fix: &Fix,
    stamp: Time,
    map_pose: Option<&MapPose>,
    pending_fixes: usize,
    node_name: &str,
) -> DiagnosticArray {
    let value = |key: &str, value: String| KeyValue {
        key: key.into(),
        value,
    };
    let (level, message) = match (map_pose, &fix.map_from_body) {
        (Some(_), Some(_)) => (
            DiagnosticStatus::OK,
            format!("localized with {} inliers", fix.inliers),
        ),
        (Some(_), None) => (
            DiagnosticStatus::OK,
            "map pose from the odometry; this image did not localize".to_owned(),
        ),
        (None, _) => (
            DiagnosticStatus::WARN,
            "no map pose yet: waiting for agreeing fixes".to_owned(),
        ),
    };
    DiagnosticArray {
        header: Header::new(stamp, ""),
        status: vec![DiagnosticStatus {
            level,
            name: format!("{node_name}: map localization"),
            message,
            hardware_id: String::new(),
            values: vec![
                value("localized", fix.map_from_body.is_some().to_string()),
                value("weak", fix.weak_map_from_body.is_some().to_string()),
                value("inliers", fix.inliers.to_string()),
                value("matches", fix.matches.to_string()),
                value("keypoints", fix.keypoints.to_string()),
                value(
                    "matching",
                    fix.matching.map_or("", Matching::name).to_owned(),
                ),
                value("processing_ms", format!("{:.2}", fix.elapsed_ms)),
                value("failure", fix.failure.clone().unwrap_or_default()),
                value("map_pose", map_pose.is_some().to_string()),
                value(
                    "seconds_since_fix",
                    map_pose.map_or_else(String::new, |p| format!("{:.3}", p.seconds_since_fix)),
                ),
                value(
                    "metres_since_fix",
                    map_pose.map_or_else(String::new, |p| format!("{:.3}", p.metres_since_fix)),
                ),
                value("pending_fixes", pending_fixes.to_string()),
            ],
        }],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: i64 = 1_000_000;

    fn offset() -> SE3 {
        SE3::new(
            UnitQuaternion::from_euler_angles(0.0, 0.0, 0.7),
            Vector3::new(2.0, -1.0, 0.3),
        )
    }

    #[test]
    fn published_covariance_grows_with_travel_since_the_fix() {
        let options = MapLocalizeOptions::default();
        let mut pose = MapPose {
            stamp_ns: 5 * MS,
            map_from_odom: offset(),
            map_from_body: offset(),
            seconds_since_fix: 0.0,
            metres_since_fix: 0.0,
        };
        let near = map_pose_msg(&pose, "map", &options).pose.covariance.0[0];
        pose.metres_since_fix = 10.0;
        let far = map_pose_msg(&pose, "map", &options).pose.covariance.0[0];
        assert!((near - 0.03_f64.powi(2)).abs() < 1e-12);
        assert!((far - 0.28_f64.powi(2)).abs() < 1e-12);

        let tf = map_to_odom_tf(&pose, "map", "odom");
        assert_eq!(tf.transforms[0].header.frame_id, "map");
        assert_eq!(tf.transforms[0].child_frame_id, "odom");
        assert_eq!(tf.transforms[0].header.stamp, Time::from_nanos(5 * MS));
    }
}
