//! `visloc_localize_node`'s localization of single images in a COLMAP map:
//! the transport-agnostic core, shared with the Copper tasks
//! ([`visloc_map_localize::colmap_localize`]), and its ROS 2 messages.

pub use visloc_map_localize::colmap_localize::*;

use visloc_core::types::{Camera, CameraId, CameraModel};

use crate::image::LumaImage;
use crate::msgs::{
    CameraInfo, Covariance6, DiagnosticArray, DiagnosticStatus, Header, KeyValue,
    PoseWithCovariance, PoseWithCovarianceStamped, Time,
};
use crate::vio::ros_pose;

/// [`LocalizeCore`] on ROS 2 images and messages.
pub trait LocalizeRos {
    /// Localizes a decoded `sensor_msgs/Image` against the map. `camera`
    /// overrides the map camera (e.g. from `CameraInfo`).
    fn localize(&self, image: &LumaImage, camera: Option<&Camera>) -> LocalizeOutcome;

    /// The pose of a successful outcome, with the configured covariance.
    fn pose_msg(
        &self,
        outcome: &LocalizeOutcome,
        stamp: Time,
        map_frame: &str,
    ) -> Option<PoseWithCovarianceStamped>;
}

impl LocalizeRos for LocalizeCore {
    fn localize(&self, image: &LumaImage, camera: Option<&Camera>) -> LocalizeOutcome {
        self.localize_unit(image.width, image.height, &image.to_unit_f32(), camera)
    }

    fn pose_msg(
        &self,
        outcome: &LocalizeOutcome,
        stamp: Time,
        map_frame: &str,
    ) -> Option<PoseWithCovarianceStamped> {
        let pose = outcome.camera_to_map.as_ref()?;
        Some(PoseWithCovarianceStamped {
            header: Header::new(stamp, map_frame),
            pose: PoseWithCovariance {
                pose: ros_pose(pose),
                covariance: Covariance6::diagonal(
                    self.options().position_stddev_m.powi(2),
                    self.options().orientation_stddev_rad.powi(2),
                ),
            },
        })
    }
}

/// `diagnostic_msgs/DiagnosticArray` describing one localization attempt.
pub fn diagnostics_msg(outcome: &LocalizeOutcome, stamp: Time, node_name: &str) -> DiagnosticArray {
    let value = |key: &str, value: String| KeyValue {
        key: key.into(),
        value,
    };
    DiagnosticArray {
        header: Header::new(stamp, ""),
        status: vec![DiagnosticStatus {
            level: if outcome.success {
                DiagnosticStatus::OK
            } else {
                DiagnosticStatus::WARN
            },
            name: format!("{node_name}: localization"),
            message: if outcome.success {
                format!("localized with {} inliers", outcome.inlier_count)
            } else {
                outcome
                    .failure
                    .clone()
                    .unwrap_or_else(|| "localization failed".into())
            },
            hardware_id: String::new(),
            values: vec![
                value("success", outcome.success.to_string()),
                value("inliers", outcome.inlier_count.to_string()),
                value("matches", outcome.match_count.to_string()),
                value("correspondences", outcome.correspondence_count.to_string()),
                value("features", outcome.feature_count.to_string()),
                value(
                    "mean_reprojection_error_px",
                    outcome
                        .reprojection_error
                        .map(|error| format!("{error:.4}"))
                        .unwrap_or_default(),
                ),
                value("processing_ms", format!("{:.2}", outcome.elapsed_ms)),
            ],
        }],
    }
}

/// Builds a visloc camera from `sensor_msgs/CameraInfo`.
///
/// Uses the **unrectified** intrinsics `K` and distortion `D` (the node
/// expects raw images). `plumb_bob` / `rational_polynomial` map to COLMAP's
/// `OPENCV` / `FULL_OPENCV`, `equidistant` to `OPENCV_FISHEYE`; an all-zero
/// or empty `D` gives a plain pinhole.
pub fn camera_from_info(info: &CameraInfo, id: CameraId) -> Result<Camera, String> {
    let (fx, fy, cx, cy) = (info.k[0], info.k[4], info.k[2], info.k[5]);
    if !(fx > 0.0 && fy > 0.0) || info.width == 0 || info.height == 0 {
        return Err("CameraInfo has no valid intrinsics".into());
    }
    let mut d = info.d.clone();
    let no_distortion = d.iter().all(|value| *value == 0.0);
    let (model, params) = if no_distortion {
        (CameraModel::Pinhole, vec![fx, fy, cx, cy])
    } else {
        match info.distortion_model.as_str() {
            "plumb_bob" | "rational_polynomial" => {
                d.resize(8, 0.0);
                if d[4..].iter().all(|value| *value == 0.0) {
                    (
                        CameraModel::OpenCv,
                        vec![fx, fy, cx, cy, d[0], d[1], d[2], d[3]],
                    )
                } else {
                    let mut params = vec![fx, fy, cx, cy];
                    params.extend_from_slice(&d[..8]);
                    (CameraModel::FullOpenCv, params)
                }
            }
            "equidistant" => {
                d.resize(4, 0.0);
                let mut params = vec![fx, fy, cx, cy];
                params.extend_from_slice(&d[..4]);
                (CameraModel::OpenCvFisheye, params)
            }
            other => return Err(format!("unsupported CameraInfo distortion model `{other}`")),
        }
    };
    Ok(Camera {
        id,
        model,
        width: info.width,
        height: info.height,
        params,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(model: &str, d: Vec<f64>) -> CameraInfo {
        CameraInfo {
            width: 640,
            height: 480,
            distortion_model: model.into(),
            d,
            k: [500.0, 0.0, 320.0, 0.0, 501.0, 240.0, 0.0, 0.0, 1.0],
            ..CameraInfo::default()
        }
    }

    #[test]
    fn camera_info_models() {
        let pinhole = camera_from_info(&info("plumb_bob", vec![0.0; 5]), 1).unwrap();
        assert_eq!(pinhole.model, CameraModel::Pinhole);
        assert_eq!(pinhole.params, vec![500.0, 501.0, 320.0, 240.0]);
        let opencv =
            camera_from_info(&info("plumb_bob", vec![-0.1, 0.01, 0.001, 0.002, 0.0]), 1).unwrap();
        assert_eq!(opencv.model, CameraModel::OpenCv);
        assert_eq!(opencv.params.len(), 8);
        let full =
            camera_from_info(&info("plumb_bob", vec![-0.1, 0.01, 0.001, 0.002, 0.003]), 1).unwrap();
        assert_eq!(full.model, CameraModel::FullOpenCv);
        assert_eq!(full.params.len(), 12);
        let fisheye = camera_from_info(&info("equidistant", vec![0.1, 0.01, 0.0, 0.0]), 1).unwrap();
        assert_eq!(fisheye.model, CameraModel::OpenCvFisheye);
        assert!(camera_from_info(&info("unknown", vec![0.1]), 1).is_err());
        let mut bad = info("plumb_bob", vec![]);
        bad.k[0] = 0.0;
        assert!(camera_from_info(&bad, 1).is_err());
    }
}
