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

/// [`map_fix_msg`] for an accepted `fix`: with
/// [`FixIntegrityOptions::publish_covariance`], the covariance is the fix's
/// integrity covariance (position, then rotation about fixed map axes, as
/// ROS expects).
pub fn map_fix_msg_for(
    stamp_ns: i64,
    fix: &Fix,
    map_from_body: &SE3,
    map_frame: &str,
    options: &MapLocalizeOptions,
) -> PoseWithCovarianceStamped {
    let mut msg = map_fix_msg(stamp_ns, map_from_body, map_frame, options);
    if let (Some(integrity), Some(true)) = (
        &fix.integrity,
        options.integrity.map(|i| i.publish_covariance),
    ) {
        let mut values = [0.0; 36];
        for row in 0..6 {
            for col in 0..6 {
                values[row * 6 + col] = integrity.covariance[(row, col)];
            }
        }
        msg.pose.covariance = Covariance6(values);
    }
    msg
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

/// Marks the diagnostics of a node whose map is inconsistent
/// (`SavedBasaltMap::problem`): at least WARN, the problem first in the
/// message, and `map_problem` among the values.
pub fn flag_map_problem(diagnostics: &mut DiagnosticArray, problem: &str) {
    for status in &mut diagnostics.status {
        status.level = status.level.max(DiagnosticStatus::WARN);
        status.message = format!("{problem}; {}", status.message);
        status.values.push(KeyValue {
            key: "map_problem".into(),
            value: problem.into(),
        });
    }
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
    let integrity_failure = fix
        .failure
        .as_deref()
        .filter(|failure| failure.starts_with("integrity: "));
    let (level, message) = match (map_pose, &fix.map_from_body) {
        // A localization the integrity gate turned down: a likely wrong or
        // poorly determined fix, worth a warning even with a map pose.
        (_, None) if integrity_failure.is_some() => (
            DiagnosticStatus::WARN,
            format!(
                "localization turned down by the {}",
                integrity_failure.unwrap_or_default()
            ),
        ),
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
            ]
            .into_iter()
            .chain(fix.integrity.iter().flat_map(|integrity| {
                [
                    value(
                        "position_stddev_m",
                        format!("{:.4}", integrity.position_stddev_m),
                    ),
                    value(
                        "rotation_stddev_deg",
                        format!("{:.3}", integrity.rotation_stddev_rad.to_degrees()),
                    ),
                    value(
                        "protection_level_m",
                        format!("{:.4}", integrity.horizontal_protection_level_m),
                    ),
                    value(
                        "residual_chi2",
                        format!("{:.2}", integrity.residual_statistic),
                    ),
                    value(
                        "residual_chi2_threshold",
                        format!("{:.2}", integrity.residual_threshold),
                    ),
                    value(
                        "variance_factor",
                        format!("{:.3}", integrity.variance_factor),
                    ),
                    value(
                        "weakest_direction_stddev_m",
                        format!("{:.4}", integrity.weakest_direction_stddev_m()),
                    ),
                ]
            }))
            .collect(),
        }],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use visloc_core::types::Camera;
    use visloc_localization::{pose_integrity, PoseIntegrity, PoseIntegrityConfig};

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

    /// The integrity of a well-determined pose, from points at mixed depths.
    fn integrity() -> PoseIntegrity {
        let camera = Camera::pinhole(1, 640, 480, 400.0, 400.0, 320.0, 240.0);
        let pose = visloc_core::geometry::Pose::identity();
        let observations: Vec<_> = (0..24)
            .map(|i| {
                let (x, y) = (f64::from(i % 6) - 2.5, f64::from(i / 6) - 1.5);
                let point = nalgebra::Point3::new(x, y, 5.0 + f64::from(i % 5));
                (camera.project(&point).expect("visible"), point)
            })
            .collect();
        pose_integrity(
            &camera,
            &pose,
            &observations,
            &Vector3::zeros(),
            &PoseIntegrityConfig::default(),
        )
        .expect("integrity")
    }

    #[test]
    fn a_map_problem_is_a_warning_on_every_message() {
        let mut fix = Fix::failed(String::new());
        fix.map_from_body = Some(offset());
        let map_pose = MapPose {
            stamp_ns: 0,
            map_from_body: offset(),
            map_from_odom: offset(),
            seconds_since_fix: 0.0,
            metres_since_fix: 0.0,
        };
        let mut diagnostics =
            map_diagnostics_msg(&fix, Time::default(), Some(&map_pose), 0, "node");
        assert_eq!(diagnostics.status[0].level, DiagnosticStatus::OK);
        flag_map_problem(&mut diagnostics, "bad map");
        let status = &diagnostics.status[0];
        assert_eq!(status.level, DiagnosticStatus::WARN);
        assert!(status.message.starts_with("bad map; localized with"));
        assert!(status.values.iter().any(|kv| kv.key == "map_problem"));
    }

    #[test]
    fn integrity_reaches_map_fix_and_diagnostics() {
        let integrity = integrity();
        let mut fix = Fix::failed("integrity: residual test".to_owned());
        fix.integrity = Some(integrity.clone());
        let diagnostics = map_diagnostics_msg(&fix, Time::default(), None, 0, "node");
        assert_eq!(diagnostics.status[0].level, DiagnosticStatus::WARN);
        assert!(diagnostics.status[0].message.contains("integrity"));

        fix.failure = None;
        fix.map_from_body = Some(offset());
        let options = MapLocalizeOptions {
            integrity: Some(FixIntegrityOptions {
                publish_covariance: true,
                ..FixIntegrityOptions::default()
            }),
            ..MapLocalizeOptions::default()
        };
        let msg = map_fix_msg_for(0, &fix, &offset(), "map", &options);
        assert!((msg.pose.covariance.0[0] - integrity.covariance[(0, 0)]).abs() < 1e-15);
        assert!((msg.pose.covariance.0[35] - integrity.covariance[(5, 5)]).abs() < 1e-15);
        let diagnostics = map_diagnostics_msg(&fix, Time::default(), None, 0, "node");
        assert!(diagnostics.status[0]
            .values
            .iter()
            .any(|kv| kv.key == "protection_level_m"));

        // Without the integrity covariance, map_fix keeps the fixed one.
        let fixed = map_fix_msg_for(0, &fix, &offset(), "map", &MapLocalizeOptions::default());
        assert_eq!(
            fixed.pose.covariance,
            Covariance6::diagonal(0.03f64.powi(2), 0.02f64.powi(2))
        );
    }
}
