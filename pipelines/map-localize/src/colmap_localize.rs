//! Localization of single images in a COLMAP map: the transport-agnostic
//! core of the ROS 2 `visloc_localize_node` (`ros2/visloc-ros2`, which
//! re-exports it as `visloc_ros2::localize`) and of the Copper
//! `ColmapLocalizeTask`.
//!
//! Same API path as `examples/localize_openloris_map.rs`: a COLMAP model
//! (text or binary) provides cameras and 3D landmarks, a landmark descriptor
//! store (`<landmark_id> <descriptor floats>` per line, as written by
//! `scripts/export_openloris_localization_map.py`) provides the matching
//! descriptors, and `LocalizationPipeline::<BruteForceMatcher,
//! AllLandmarksSelector, LocalizationRansac>` estimates the pose. The only difference
//! is that query features are extracted here from the incoming image with
//! the repository's pure-Rust SIFT, instead of being read from a text file.
//!
//! The map's descriptors must live in the same descriptor space as the
//! node's extractor (128-D SIFT, L2 or RootSIFT normalization selectable);
//! otherwise matching silently degrades. See the README.

use std::path::Path;
use std::time::Instant;

use visloc_core::geometry::SE3;
use visloc_core::types::{Camera, CameraId, LandmarkDescriptorStore, QueryImage, VisualMap};
use visloc_io::colmap::{read_colmap_binary_model, read_colmap_text_model};
use visloc_io::descriptors::read_landmark_descriptors_txt;
use visloc_localization::{
    AllLandmarksSelector, LocalizationConfig, LocalizationPipeline, LocalizationRansac,
};
use visloc_vision::features::sift::{extract_sift_features, GrayImage, SiftConfig};
use visloc_vision::matching::BruteForceMatcher;

/// Tunables of the localization node.
#[derive(Clone, Debug)]
pub struct LocalizeOptions {
    pub sift: SiftConfig,
    pub config: LocalizationConfig,
    /// 1-sigma position / orientation uncertainty written into the
    /// published covariance diagonal (the PnP solver does not provide a
    /// calibrated covariance).
    pub position_stddev_m: f64,
    pub orientation_stddev_rad: f64,
}

impl Default for LocalizeOptions {
    fn default() -> Self {
        Self {
            sift: SiftConfig {
                max_keypoints: 4000,
                ..SiftConfig::default()
            },
            config: LocalizationConfig {
                // `LocalizationConfig::min_inliers` defaults to 0; require a
                // real floor like `localize_openloris_map` does.
                min_inliers: 12,
                ..LocalizationConfig::default()
            },
            position_stddev_m: 0.1,
            orientation_stddev_rad: 0.05,
        }
    }
}

/// Result of localizing one image.
#[derive(Clone, Debug, PartialEq)]
pub struct LocalizeOutcome {
    pub success: bool,
    /// Camera pose in the map frame (`T_map_camera`).
    pub camera_to_map: Option<SE3>,
    pub feature_count: usize,
    pub match_count: usize,
    pub correspondence_count: usize,
    pub inlier_count: usize,
    pub reprojection_error: Option<f64>,
    pub failure: Option<String>,
    pub elapsed_ms: f64,
}

pub struct LocalizeCore {
    map: VisualMap,
    descriptors: LandmarkDescriptorStore,
    default_camera: Camera,
    pipeline: LocalizationPipeline<BruteForceMatcher, AllLandmarksSelector, LocalizationRansac>,
    options: LocalizeOptions,
}

/// Reads a COLMAP model directory, binary (`cameras.bin`) preferred.
pub fn read_colmap_model(dir: &Path) -> Result<VisualMap, String> {
    if dir.join("cameras.bin").is_file() {
        read_colmap_binary_model(dir)
            .map_err(|error| format!("COLMAP binary model {}: {error}", dir.display()))
    } else {
        read_colmap_text_model(dir)
            .map_err(|error| format!("COLMAP text model {}: {error}", dir.display()))
    }
}

impl LocalizeCore {
    /// Loads a COLMAP model and an optional descriptor store from disk.
    /// Without a store, per-landmark descriptors embedded in the map are
    /// used (COLMAP models normally carry none).
    pub fn load(
        map_dir: &Path,
        descriptors_path: Option<&Path>,
        camera_id: Option<CameraId>,
        options: LocalizeOptions,
    ) -> Result<Self, String> {
        let map = read_colmap_model(map_dir)?;
        let descriptors = match descriptors_path {
            Some(path) => read_landmark_descriptors_txt(path)
                .map_err(|error| format!("descriptor store {}: {error}", path.display()))?,
            None => LandmarkDescriptorStore::from_visual_map(&map),
        };
        Self::new(map, descriptors, camera_id, options)
    }

    pub fn new(
        map: VisualMap,
        descriptors: LandmarkDescriptorStore,
        camera_id: Option<CameraId>,
        options: LocalizeOptions,
    ) -> Result<Self, String> {
        if descriptors.is_empty() {
            return Err(
                "the map has no landmark descriptors: pass a landmark descriptor store".into(),
            );
        }
        let camera_id = match camera_id {
            Some(id) => id,
            None => *map
                .cameras
                .keys()
                .min()
                .ok_or("the map contains no cameras")?,
        };
        let default_camera = map
            .cameras
            .get(&camera_id)
            .cloned()
            .ok_or_else(|| format!("the map has no camera id {camera_id}"))?;
        let pipeline = LocalizationPipeline::new(
            BruteForceMatcher {
                ratio: options.config.ratio,
            },
            options.config.clone(),
        );
        Ok(Self {
            map,
            descriptors,
            default_camera,
            pipeline,
            options,
        })
    }

    pub const fn map(&self) -> &VisualMap {
        &self.map
    }

    pub const fn default_camera(&self) -> &Camera {
        &self.default_camera
    }

    pub fn descriptor_count(&self) -> usize {
        self.descriptors.len()
    }

    pub const fn options(&self) -> &LocalizeOptions {
        &self.options
    }

    /// Extracts SIFT on a grayscale image (`width * height` intensities in
    /// `[0, 1]`, row-major) and localizes it against the map. `camera`
    /// overrides the map camera (e.g. from a camera driver's calibration).
    pub fn localize_unit(
        &self,
        width: usize,
        height: usize,
        pixels: &[f32],
        camera: Option<&Camera>,
    ) -> LocalizeOutcome {
        let started = Instant::now();
        let camera = camera.unwrap_or(&self.default_camera).clone();
        let failure = |message: String, feature_count: usize| LocalizeOutcome {
            success: false,
            camera_to_map: None,
            feature_count,
            match_count: 0,
            correspondence_count: 0,
            inlier_count: 0,
            reprojection_error: None,
            failure: Some(message),
            elapsed_ms: started.elapsed().as_secs_f64() * 1e3,
        };
        if (camera.width as usize, camera.height as usize) != (width, height) {
            return failure(
                format!(
                    "image is {width}x{height} but camera {} is {}x{}",
                    camera.id, camera.width, camera.height
                ),
                0,
            );
        }
        let gray = match GrayImage::new(width, height, pixels) {
            Ok(gray) => gray,
            Err(error) => return failure(format!("SIFT input: {error}"), 0),
        };
        let features = match extract_sift_features(&gray, &self.options.sift) {
            Ok(features) => features,
            Err(error) => return failure(format!("SIFT: {error}"), 0),
        };
        let feature_count = features.keypoints.len();
        let query = QueryImage {
            camera,
            keypoints: features.keypoints,
            descriptors: features.descriptors,
        };
        let result =
            self.pipeline
                .localize_with_descriptor_store(&query, &self.map, &self.descriptors);
        let camera_to_map = result
            .success
            .then(|| result.pose.as_ref().map(|pose| pose.camera_to_world()))
            .flatten();
        LocalizeOutcome {
            success: camera_to_map.is_some(),
            camera_to_map,
            feature_count,
            match_count: result.match_count,
            correspondence_count: result.correspondence_count,
            inlier_count: result.inlier_count,
            reprojection_error: result.reprojection_error,
            failure: result
                .failure_reason
                .map(|reason| format!("{reason:?}"))
                .or_else(|| (!result.success).then(|| "no pose".to_string())),
            elapsed_ms: started.elapsed().as_secs_f64() * 1e3,
        }
    }
}
