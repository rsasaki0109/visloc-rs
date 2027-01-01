use crate::mapper::{GlobalBaConfig, MapperConfig, OfflineMapperConfig};
use crate::stream::{MultiCameraFlowOptions, StereoMatchingGuess};
use crate::vio::aom::LmConfig;
use crate::vio::estimator::{
    EstimatorConfig, OutlierFilter, UrgentKeyframePolicy, EARTH_ROTATION_RAD_S,
};
use crate::vio::margdata::WindowPolicy;
use crate::vio::scalar::ScalarMode;
use crate::vio::window::RestPrior;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use thiserror::Error;

const KEYS: &[&str] = &[
    "config.optical_flow_type",
    "config.optical_flow_detection_grid_size",
    "config.optical_flow_max_recovered_dist2",
    "config.optical_flow_pattern",
    "config.optical_flow_max_iterations",
    "config.optical_flow_epipolar_error",
    "config.optical_flow_levels",
    "config.optical_flow_skip_frames",
    "config.vio_linearization_type",
    "config.vio_sqrt_marg",
    "config.vio_max_states",
    "config.vio_max_kfs",
    "config.vio_min_frames_after_kf",
    "config.vio_new_kf_keypoints_thresh",
    "config.vio_debug",
    "config.vio_extended_logging",
    "config.vio_obs_std_dev",
    "config.vio_obs_huber_thresh",
    "config.vio_min_triangulation_dist",
    "config.vio_outlier_threshold",
    "config.vio_filter_iteration",
    "config.vio_max_iterations",
    "config.vio_enforce_realtime",
    "config.vio_use_lm",
    "config.vio_lm_lambda_initial",
    "config.vio_lm_lambda_min",
    "config.vio_lm_lambda_max",
    "config.vio_lm_landmark_damping_variant",
    "config.vio_lm_pose_damping_variant",
    "config.vio_scale_jacobian",
    "config.vio_init_pose_weight",
    "config.vio_init_ba_weight",
    "config.vio_init_bg_weight",
    "config.vio_marg_lost_landmarks",
    "config.vio_kf_marg_feature_ratio",
    "config.mapper_obs_std_dev",
    "config.mapper_obs_huber_thresh",
    "config.mapper_detection_num_points",
    "config.mapper_num_frames_to_match",
    "config.mapper_frames_to_match_threshold",
    "config.mapper_min_matches",
    "config.mapper_ransac_threshold",
    "config.mapper_min_track_length",
    "config.mapper_max_hamming_distance",
    "config.mapper_second_best_test_ratio",
    "config.mapper_bow_num_bits",
    "config.mapper_min_triangulation_dist",
    "config.mapper_no_factor_weights",
    "config.mapper_use_factors",
    "config.mapper_use_lm",
    "config.mapper_lm_lambda_min",
    "config.mapper_lm_lambda_max",
];
/// Opt-in keys that are not part of the upstream config schema.
const OPTIONAL_KEYS: &[&str] = &[
    "config.vio_urgent_kf_keypoints_thresh",
    "config.vio_urgent_min_frames_after_kf",
    // Raw-gyro rotation seed for temporal cam0 KLT (default false).  It was
    // already read by `adapter::direct_klt_config`, but only programmatic
    // callers could set it because this list rejected it in a JSON file.
    "config.optical_flow_imu_seed_rotation",
    // Fit every track's first patch again after the frame-to-frame search
    // (default false); see `crate::first_patch`.
    "config.optical_flow_hold_to_first_patch",
    // Multi-camera extensions for divergent rigs (all default off); see
    // `docs/lamaria_multicam.md`.
    "config.optical_flow_matching_guess_type",
    "config.optical_flow_matching_default_depth",
    "config.optical_flow_detect_all_cameras",
    "config.vio_landmarks_all_cameras",
    "config.vio_kf_connectivity_all_cameras",
    // Post-solve visual outlier removal with `vio_outlier_threshold`
    // (default false); see `EstimatorConfig::outlier_filter`.
    "config.vio_filter_outliers",
    // While the newest frame sees fewer landmarks than this (default 0:
    // off), the outlier threshold is at least
    // `vio_outlier_sparse_threshold` pixels (default the threshold); see
    // `OutlierFilter::sparse_landmarks`.
    "config.vio_outlier_sparse_landmarks",
    "config.vio_outlier_sparse_threshold",
    // At a keyframe that still sees at least this many landmarks (default 0:
    // off), the new ones enter the solve only after the outlier filter; see
    // `OutlierFilter::screen_new_landmarks`.
    "config.vio_screen_new_landmarks",
    // Latitude in degrees for Earth-rotation compensation of the gyro
    // (absent: off); see `EstimatorConfig::earth_rotation_up_rad_s`.
    "config.vio_earth_rotation_latitude_deg",
    // IMU noise discretized by each preintegration step's length (default
    // false); see `EstimatorConfig::imu_noise_per_step`.
    "config.vio_imu_noise_per_step",
    // Moving-platform filter (default false): during a ride, only the
    // tracks that move with the street reach the estimator; see
    // `crate::platform`.
    "config.vio_platform_filter",
    // Monocular visual-only odometry (default false); see
    // `docs/mono_visual_only_vio.md`.
    "config.vio_visual_only",
    // Seconds of accelerometer averaged to level the initial pose; the
    // EuRoC reader starts that much later (absent: off, upstream's single
    // sample); see `BasaltConfig::init_accel_average_s`.
    "config.vio_init_accel_average_s",
    // Start the biases from the averaged static span (absent: false, zero
    // biases); needs vio_init_accel_average_s. See `init_static_bias` in
    // `vio::estimator`.
    "config.vio_init_static_bias",
    // Hold the first roll/pitch (1/rad^2) and velocity (1/(m/s)^2) to what
    // the static span gives (absent: 0, free); need vio_init_static_bias.
    // See `EstimatorConfig::rest_prior`.
    "config.vio_init_rest_tilt_weight",
    "config.vio_init_rest_velocity_weight",
    // Solve the window in double precision (absent: false, upstream's
    // float); see `BasaltConfig::estimator_config`.
    "config.vio_double_precision",
    // Filter outliers after vio_filter_iteration LM iterations (upstream's
    // schedule) instead of after a full solve (absent: false).
    "config.vio_filter_upstream_schedule",
    // Which camera a monocular EuRoC replay uses (absent: 0, cam0); see
    // `BasaltConfig::mono_camera`.
    "config.vio_mono_camera",
    // Visual standard deviation per camera in pixels, e.g. [0.5, 2.0] for
    // RGB + thermal (absent: vio_obs_std_dev for every camera); see
    // `EstimatorConfig::camera_observation_stddev`.
    "config.vio_obs_std_dev_per_camera",
    // Cap in pixels for the per-camera visual standard deviation learnt
    // from reprojection errors (absent: off); see
    // `EstimatorConfig::adaptive_stddev_max`.
    "config.vio_obs_std_dev_adaptive_max",
];
#[derive(Debug, Error, PartialEq)]
pub enum ConfigError {
    #[error("missing config key: {0}")]
    Missing(String),
    #[error("unknown config key: {0}")]
    Unknown(String),
    #[error("invalid config wrapper")]
    Wrapper,
    #[error("invalid config value: {0}")]
    Value(String),
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BasaltConfig {
    pub values: BTreeMap<String, Value>,
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompatProfile {
    pub enforce_realtime: bool,
    pub velocity_seed: bool,
    pub temporal_fb_threshold: Option<f64>,
    pub rebootstrap: bool,
}
impl BasaltConfig {
    pub fn from_json(s: &str) -> Result<Self, ConfigError> {
        let root: Value = serde_json::from_str(s).map_err(|e| ConfigError::Value(e.to_string()))?;
        let obj = root
            .get("value0")
            .and_then(Value::as_object)
            .ok_or(ConfigError::Wrapper)?;
        let mut values = BTreeMap::new();
        for k in obj.keys() {
            if !KEYS.contains(&k.as_str()) && !OPTIONAL_KEYS.contains(&k.as_str()) {
                return Err(ConfigError::Unknown(k.clone()));
            }
            values.insert(k.clone(), obj[k].clone());
        }
        for k in KEYS {
            if !values.contains_key(*k) {
                return Err(ConfigError::Missing((*k).into()));
            }
        }
        Ok(Self { values })
    }
    pub fn value<T: serde::de::DeserializeOwned>(&self, key: &str) -> Result<T, ConfigError> {
        self.values
            .get(key)
            .ok_or_else(|| ConfigError::Missing(key.into()))
            .and_then(|v| {
                serde_json::from_value(v.clone())
                    .map_err(|e| ConfigError::Value(format!("{key}: {e}")))
            })
    }
    fn urgent_kf_policy(&self) -> Result<Option<UrgentKeyframePolicy>, ConfigError> {
        let threshold = "config.vio_urgent_kf_keypoints_thresh";
        let spacing = "config.vio_urgent_min_frames_after_kf";
        match (
            self.values.contains_key(threshold),
            self.values.contains_key(spacing),
        ) {
            (false, false) => Ok(None),
            (true, true) => Ok(Some(UrgentKeyframePolicy {
                threshold: self.value(threshold)?,
                min_frames_after_kf: self.value(spacing)?,
            })),
            _ => Err(ConfigError::Value(format!(
                "{threshold} and {spacing} must be set together"
            ))),
        }
    }
    pub fn estimator_config(&self) -> Result<EstimatorConfig, ConfigError> {
        Ok(EstimatorConfig {
            // Opt-in (`config.vio_double_precision`, not upstream).  An IMU
            // far better than EuRoC's makes the normal equations too stiff
            // for `f32`; it also needs smaller `vio_lm_lambda_*`, since the
            // damping scales with their diagonal.
            scalar_mode: if self.optional_bool("config.vio_double_precision")? {
                ScalarMode::ExtendedF64
            } else {
                ScalarMode::UpstreamF32
            },
            window: WindowPolicy {
                max_states: self.value("config.vio_max_states")?,
                max_kfs: self.value("config.vio_max_kfs")?,
                min_feature_ratio: self.value("config.vio_kf_marg_feature_ratio")?,
            },
            min_frames_after_kf: self.value("config.vio_min_frames_after_kf")?,
            new_kf_keypoints_threshold: self.value("config.vio_new_kf_keypoints_thresh")?,
            min_triangulation_distance: self.value("config.vio_min_triangulation_dist")?,
            observation_stddev: self.value("config.vio_obs_std_dev")?,
            observation_huber: self.value("config.vio_obs_huber_thresh")?,
            camera_observation_stddev: self.camera_observation_stddev()?,
            urgent_kf: self.urgent_kf_policy()?,
            solver: LmConfig {
                lambda_initial: self.value("config.vio_lm_lambda_initial")?,
                lambda_min: self.value("config.vio_lm_lambda_min")?,
                lambda_max: self.value("config.vio_lm_lambda_max")?,
                max_iterations: self.value("config.vio_max_iterations")?,
                // Pinned upstream terminates when the infinity norm of the
                // accepted increment falls below 1e-4.
                convergence_step: 1e-4,
            },
            initial_pose_weight: self.value("config.vio_init_pose_weight")?,
            initial_accel_bias_weight: self.value("config.vio_init_ba_weight")?,
            initial_gyro_bias_weight: self.value("config.vio_init_bg_weight")?,
            landmarks_all_cameras: self.optional_bool("config.vio_landmarks_all_cameras")?,
            kf_connectivity_all_cameras: self
                .optional_bool("config.vio_kf_connectivity_all_cameras")?,
            outlier_filter: self.outlier_filter()?,
            adaptive_stddev_max: self.adaptive_stddev_max()?,
            earth_rotation_up_rad_s: self.earth_rotation_up_rad_s()?,
            imu_noise_per_step: self.optional_bool("config.vio_imu_noise_per_step")?,
            visual_only: self.optional_bool("config.vio_visual_only")?,
            init_static_bias: self.optional_bool("config.vio_init_static_bias")?,
            rest_prior: self.rest_prior()?,
        })
    }
    /// `config.vio_init_accel_average_s` (opt-in, not upstream): upstream
    /// levels the first pose with the one accelerometer sample at the first
    /// frame, so a single vibration spike tilts the whole run (6.9 deg on
    /// EuRoC V2_01).  `Some(s)` makes the EuRoC reader start at the first
    /// frame `s` seconds in and level with the mean sample over that span.
    pub fn init_accel_average_s(&self) -> Result<Option<f64>, ConfigError> {
        let key = "config.vio_init_accel_average_s";
        if !self.values.contains_key(key) {
            return Ok(None);
        }
        let span: f64 = self.value(key)?;
        if !span.is_finite() || span <= 0.0 || span > 60.0 {
            return Err(ConfigError::Value(format!(
                "{key}: {span} is not a span in (0, 60] seconds"
            )));
        }
        Ok(Some(span))
    }
    /// `config.vio_init_rest_tilt_weight`, `config.vio_init_rest_velocity_weight`.
    fn rest_prior(&self) -> Result<Option<RestPrior>, ConfigError> {
        let weight = |key: &str| -> Result<f64, ConfigError> {
            if !self.values.contains_key(key) {
                return Ok(0.0);
            }
            let weight: f64 = self.value(key)?;
            if !weight.is_finite() || weight < 0.0 {
                return Err(ConfigError::Value(format!(
                    "{key}: {weight} is not a weight"
                )));
            }
            if weight > 0.0 && !self.optional_bool("config.vio_init_static_bias")? {
                return Err(ConfigError::Value(format!(
                    "{key} needs config.vio_init_static_bias"
                )));
            }
            Ok(weight)
        };
        let rest = RestPrior {
            tilt_weight: weight("config.vio_init_rest_tilt_weight")?,
            velocity_weight: weight("config.vio_init_rest_velocity_weight")?,
        };
        Ok((rest.tilt_weight > 0.0 || rest.velocity_weight > 0.0).then_some(rest))
    }
    /// `config.vio_mono_camera` (opt-in, not upstream): the camera index a
    /// monocular replay ([`crate::EurocSensorDataset::open_monocular`])
    /// reads, 0 (cam0, the default) or 1 (cam1). EuRoC V2_03's cam0 drops
    /// every other frame for about 20 s while its cam1 stays at 20 Hz; a
    /// single camera loses its tracks across those gaps.
    pub fn mono_camera(&self) -> Result<usize, ConfigError> {
        let key = "config.vio_mono_camera";
        if !self.values.contains_key(key) {
            return Ok(0);
        }
        let camera: u64 = self.value(key)?;
        if camera > 1 {
            return Err(ConfigError::Value(format!(
                "{key}: {camera} is not a camera index (0 or 1)"
            )));
        }
        Ok(camera as usize)
    }
    /// `config.vio_earth_rotation_latitude_deg`: `w_e sin(latitude)`, or 0
    /// when the key is absent.
    fn earth_rotation_up_rad_s(&self) -> Result<f64, ConfigError> {
        let key = "config.vio_earth_rotation_latitude_deg";
        if !self.values.contains_key(key) {
            return Ok(0.0);
        }
        let latitude: f64 = self.value(key)?;
        if !(-90.0..=90.0).contains(&latitude) {
            return Err(ConfigError::Value(format!(
                "{key}: {latitude} is not a latitude in degrees"
            )));
        }
        Ok(EARTH_ROTATION_RAD_S * latitude.to_radians().sin())
    }
    /// `config.vio_filter_outliers`: the threshold is upstream's
    /// `vio_outlier_threshold` (pixels), the minimum observation count is
    /// `keypoint_vio.cpp`'s 4, and the re-solve gets the iterations that
    /// remain after `vio_filter_iteration`.
    fn outlier_filter(&self) -> Result<Option<OutlierFilter>, ConfigError> {
        if !self.optional_bool("config.vio_filter_outliers")? {
            return Ok(None);
        }
        let threshold_px: f64 = self.value("config.vio_outlier_threshold")?;
        if !(threshold_px.is_finite() && threshold_px > 0.0) {
            return Err(ConfigError::Value(format!(
                "config.vio_outlier_threshold: {threshold_px} must be positive"
            )));
        }
        let key = "config.vio_outlier_sparse_landmarks";
        let sparse_landmarks: usize = if self.values.contains_key(key) {
            self.value(key)?
        } else {
            0
        };
        let key = "config.vio_outlier_sparse_threshold";
        let sparse_threshold_px: f64 = if self.values.contains_key(key) {
            self.value(key)?
        } else {
            threshold_px
        };
        if !(sparse_threshold_px.is_finite() && sparse_threshold_px > 0.0) {
            return Err(ConfigError::Value(format!(
                "{key}: {sparse_threshold_px} must be positive"
            )));
        }
        let key = "config.vio_screen_new_landmarks";
        let screen_new_landmarks: usize = if self.values.contains_key(key) {
            self.value(key)?
        } else {
            0
        };
        let max_iterations: usize = self.value("config.vio_max_iterations")?;
        let filter_iteration: usize = self.value("config.vio_filter_iteration")?;
        Ok(Some(OutlierFilter {
            threshold_px,
            sparse_landmarks,
            sparse_threshold_px,
            screen_new_landmarks,
            min_num_obs: 4,
            refine_iterations: max_iterations.saturating_sub(filter_iteration).max(1),
            upstream_schedule: self.optional_bool("config.vio_filter_upstream_schedule")?,
        }))
    }
    /// `config.vio_obs_std_dev_per_camera`: one positive standard deviation
    /// (pixels) per camera, at most `MAX_STDDEV_CAMERAS`.  Absent: all zero,
    /// which keeps `vio_obs_std_dev` for every camera.
    pub fn camera_observation_stddev(
        &self,
    ) -> Result<[f64; crate::vio::aom::MAX_STDDEV_CAMERAS], ConfigError> {
        let key = "config.vio_obs_std_dev_per_camera";
        let mut out = [0.0; crate::vio::aom::MAX_STDDEV_CAMERAS];
        if !self.values.contains_key(key) {
            return Ok(out);
        }
        let values: Vec<f64> = self.value(key)?;
        if values.len() > out.len() || values.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err(ConfigError::Value(format!(
                "{key} must hold at most {} finite positive values",
                out.len()
            )));
        }
        out[..values.len()].copy_from_slice(&values);
        Ok(out)
    }
    /// `config.vio_obs_std_dev_adaptive_max`: absent is off; present must be
    /// a finite positive cap in pixels.
    fn adaptive_stddev_max(&self) -> Result<Option<f64>, ConfigError> {
        let key = "config.vio_obs_std_dev_adaptive_max";
        if !self.values.contains_key(key) {
            return Ok(None);
        }
        let max_px: f64 = self.value(key)?;
        if !(max_px.is_finite() && max_px > 0.0) {
            return Err(ConfigError::Value(format!(
                "{key}: {max_px} must be positive"
            )));
        }
        Ok(Some(max_px))
    }
    /// An optional boolean key; absent means `false`.
    pub fn optional_bool(&self, key: &str) -> Result<bool, ConfigError> {
        if self.values.contains_key(key) {
            self.value(key)
        } else {
            Ok(false)
        }
    }
    /// The opt-in multi-camera optical-flow options.  With none of the keys
    /// present this is [`MultiCameraFlowOptions::default`], the pinned
    /// cam0-centric frontend.
    ///
    /// * `config.optical_flow_matching_guess_type`: `"SAME_PIXEL"` (default)
    ///   or `"REPROJ_FIX_DEPTH"`, as in newer upstream Basalt.
    ///   `"REPROJ_AVG_DEPTH"` is not implemented and is rejected.  `"NONE"`
    ///   (not upstream) turns cam0 to cam1 matching off, for cameras of
    ///   different kinds (RGB + thermal).
    /// * `config.optical_flow_matching_default_depth`: metres along the cam0
    ///   ray for `REPROJ_FIX_DEPTH` (default 2.0, upstream's default).
    /// * `config.optical_flow_detect_all_cameras`: also replenish cam1.
    pub fn multi_camera_flow_options(&self) -> Result<MultiCameraFlowOptions, ConfigError> {
        let guess_key = "config.optical_flow_matching_guess_type";
        let depth_key = "config.optical_flow_matching_default_depth";
        let depth_m = if self.values.contains_key(depth_key) {
            let depth: f64 = self.value(depth_key)?;
            if !depth.is_finite() || depth <= 0.0 {
                return Err(ConfigError::Value(format!(
                    "{depth_key} must be finite and positive"
                )));
            }
            depth
        } else {
            2.0
        };
        let stereo_guess = if self.values.contains_key(guess_key) {
            let guess: String = self.value(guess_key)?;
            match guess.as_str() {
                "SAME_PIXEL" => StereoMatchingGuess::SamePixel,
                "REPROJ_FIX_DEPTH" => StereoMatchingGuess::ReprojectFixedDepth { depth_m },
                "NONE" => StereoMatchingGuess::Disabled,
                other => {
                    return Err(ConfigError::Value(format!(
                        "{guess_key}: unsupported value {other:?} (expected \"SAME_PIXEL\", \"REPROJ_FIX_DEPTH\" or \"NONE\")"
                    )))
                }
            }
        } else {
            StereoMatchingGuess::SamePixel
        };
        Ok(MultiCameraFlowOptions {
            stereo_guess,
            detect_all_cameras: self.optional_bool("config.optical_flow_detect_all_cameras")?,
        })
    }
    pub fn compat_profile(&self) -> Result<CompatProfile, ConfigError> {
        Ok(CompatProfile {
            enforce_realtime: self.value("config.vio_enforce_realtime")?,
            velocity_seed: false,
            temporal_fb_threshold: None,
            rebootstrap: false,
        })
    }
    pub fn mapper_config(&self) -> Result<MapperConfig, ConfigError> {
        if self.value::<bool>("config.mapper_no_factor_weights")? {
            return Err(ConfigError::Value(
                "config.mapper_no_factor_weights=true is outside the pinned weighted-factor profile"
                    .into(),
            ));
        }
        Ok(MapperConfig::default())
    }
    pub fn offline_mapper_config(&self) -> Result<OfflineMapperConfig, ConfigError> {
        Ok(OfflineMapperConfig {
            max_points: self.value("config.mapper_detection_num_points")?,
            max_hamming: self.value("config.mapper_max_hamming_distance")?,
            second_best_ratio: self.value("config.mapper_second_best_test_ratio")?,
            bow_bits: self.value("config.mapper_bow_num_bits")?,
            match_window: self.value("config.mapper_num_frames_to_match")?,
            frames_to_match_threshold: self.value("config.mapper_frames_to_match_threshold")?,
            min_matches: self.value("config.mapper_min_matches")?,
            ransac_threshold: self.value("config.mapper_ransac_threshold")?,
            min_track_length: self.value("config.mapper_min_track_length")?,
            min_triangulation_distance: self.value("config.mapper_min_triangulation_dist")?,
        })
    }
    pub fn mapper_global_ba_config(&self) -> Result<GlobalBaConfig, ConfigError> {
        Ok(GlobalBaConfig {
            enabled: true,
            use_lm: self.value("config.mapper_use_lm")?,
            lambda_initial: self.value("config.mapper_lm_lambda_min")?,
            lambda_min: self.value("config.mapper_lm_lambda_min")?,
            lambda_max: self.value("config.mapper_lm_lambda_max")?,
            max_iterations: GlobalBaConfig::default().max_iterations,
            huber_delta: self.value("config.mapper_obs_huber_thresh")?,
            observation_std_dev: self.value("config.mapper_obs_std_dev")?,
            use_factors: self.value("config.mapper_use_factors")?,
        })
    }
    pub fn consumed_keys(&self) -> usize {
        self.values.len()
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    const FIX: &str = include_str!("../../../configs/basalt/euroc_config.json");
    #[test]
    fn upstream_fixture_semantic_roundtrip_and_all_keys_consumed() {
        let c = BasaltConfig::from_json(FIX).unwrap();
        assert_eq!(c.consumed_keys(), KEYS.len());
        let e = c.estimator_config().unwrap();
        assert_eq!(e.window.max_states, 3);
        assert_eq!(e.window.max_kfs, 7);
        assert_eq!(e.window.min_feature_ratio, 0.1);
        assert_eq!(e.min_frames_after_kf, 5);
        assert_eq!(e.new_kf_keypoints_threshold, 0.7);
        assert_eq!(e.min_triangulation_distance, 0.05);
        assert_eq!(e.observation_stddev, 0.5);
        assert_eq!(e.observation_huber, 1.0);
        assert_eq!(e.urgent_kf, None);
        assert_eq!(e.solver.max_iterations, 7);
        assert_eq!(e.initial_pose_weight, 1.0e8);
        assert_eq!(e.initial_accel_bias_weight, 1.0e1);
        assert_eq!(e.initial_gyro_bias_weight, 1.0e2);
        assert_eq!(c.mapper_config().unwrap(), MapperConfig::default());
        assert_eq!(
            c.offline_mapper_config().unwrap(),
            OfflineMapperConfig::default()
        );
        assert_eq!(
            c.mapper_global_ba_config().unwrap(),
            GlobalBaConfig::default()
        );
        assert_eq!(
            serde_json::to_string(&c).unwrap(),
            serde_json::to_string(&c).unwrap()
        );
    }
    #[test]
    fn the_accurate_imu_variant_solves_in_double_precision() {
        let pinned = BasaltConfig::from_json(FIX).unwrap();
        assert_eq!(
            pinned.estimator_config().unwrap().scalar_mode,
            ScalarMode::UpstreamF32
        );
        let accurate = BasaltConfig::from_json(include_str!(
            "../../../configs/basalt/variants/accurate_imu/config.json"
        ))
        .unwrap();
        let e = accurate.estimator_config().unwrap();
        assert_eq!(e.scalar_mode, ScalarMode::ExtendedF64);
        assert_eq!(e.solver.lambda_initial, 1e-8);
        assert_eq!(accurate.init_accel_average_s().unwrap(), Some(10.0));
        // The key named after the accelerometer weights the gyro's bias.
        assert!(e.init_static_bias);
        assert_eq!(e.initial_accel_bias_weight, 2.5e10);
        assert_eq!(e.initial_gyro_bias_weight, 1.0e7);
        assert_eq!(
            e.rest_prior,
            Some(RestPrior {
                tilt_weight: 7.0e8,
                velocity_weight: 1.0e6
            })
        );
        assert_eq!(e.observation_huber, 0.15);
        assert_eq!(e.outlier_filter.unwrap().threshold_px, 1.5);
    }
    #[test]
    fn rest_prior_is_off_by_default_and_needs_the_static_span() {
        let pinned = BasaltConfig::from_json(FIX).unwrap();
        assert_eq!(pinned.estimator_config().unwrap().rest_prior, None);
        let mut v: Value = serde_json::from_str(FIX).unwrap();
        v["value0"]["config.vio_init_rest_tilt_weight"] = serde_json::json!(1.0e8);
        let config = |v: &Value| {
            BasaltConfig::from_json(&v.to_string())
                .unwrap()
                .estimator_config()
        };
        assert!(matches!(config(&v), Err(ConfigError::Value(_))));
        v["value0"]["config.vio_init_static_bias"] = Value::Bool(true);
        assert_eq!(
            config(&v).unwrap().rest_prior,
            Some(RestPrior {
                tilt_weight: 1.0e8,
                velocity_weight: 0.0
            })
        );
        v["value0"]["config.vio_init_rest_tilt_weight"] = serde_json::json!(-1.0);
        assert!(matches!(config(&v), Err(ConfigError::Value(_))));
    }
    #[test]
    fn unknown_and_missing_keys_rejected() {
        let mut v: Value = serde_json::from_str(FIX).unwrap();
        v["value0"]["config.unknown"] = Value::Bool(true);
        assert!(matches!(
            BasaltConfig::from_json(&v.to_string()),
            Err(ConfigError::Unknown(_))
        ));
        let mut v: Value = serde_json::from_str(FIX).unwrap();
        v["value0"]
            .as_object_mut()
            .unwrap()
            .remove("config.vio_max_states");
        assert!(matches!(
            BasaltConfig::from_json(&v.to_string()),
            Err(ConfigError::Missing(_))
        ));
    }
    #[test]
    fn urgent_keyframe_keys_are_optional_and_paired() {
        let mut v: Value = serde_json::from_str(FIX).unwrap();
        v["value0"]["config.vio_urgent_kf_keypoints_thresh"] = serde_json::json!(0.3);
        let partial = BasaltConfig::from_json(&v.to_string()).unwrap();
        assert!(matches!(
            partial.estimator_config(),
            Err(ConfigError::Value(_))
        ));
        v["value0"]["config.vio_urgent_min_frames_after_kf"] = serde_json::json!(2);
        let e = BasaltConfig::from_json(&v.to_string())
            .unwrap()
            .estimator_config()
            .unwrap();
        assert_eq!(
            e.urgent_kf,
            Some(UrgentKeyframePolicy {
                threshold: 0.3,
                min_frames_after_kf: 2,
            })
        );
    }
    #[test]
    fn multi_camera_keys_default_off_and_parse() {
        let pinned = BasaltConfig::from_json(FIX).unwrap();
        assert!(pinned.multi_camera_flow_options().unwrap().is_default());
        let e = pinned.estimator_config().unwrap();
        assert!(!e.landmarks_all_cameras);
        assert!(!e.kf_connectivity_all_cameras);

        let mut v: Value = serde_json::from_str(FIX).unwrap();
        v["value0"]["config.optical_flow_imu_seed_rotation"] = serde_json::json!(true);
        v["value0"]["config.optical_flow_matching_guess_type"] =
            serde_json::json!("REPROJ_FIX_DEPTH");
        v["value0"]["config.optical_flow_matching_default_depth"] = serde_json::json!(3.5);
        v["value0"]["config.optical_flow_detect_all_cameras"] = serde_json::json!(true);
        v["value0"]["config.vio_landmarks_all_cameras"] = serde_json::json!(true);
        v["value0"]["config.vio_kf_connectivity_all_cameras"] = serde_json::json!(true);
        let c = BasaltConfig::from_json(&v.to_string()).unwrap();
        assert!(c
            .optional_bool("config.optical_flow_imu_seed_rotation")
            .unwrap());
        assert_eq!(
            c.multi_camera_flow_options().unwrap(),
            MultiCameraFlowOptions {
                stereo_guess: StereoMatchingGuess::ReprojectFixedDepth { depth_m: 3.5 },
                detect_all_cameras: true,
            }
        );
        let e = c.estimator_config().unwrap();
        assert!(e.landmarks_all_cameras);
        assert!(e.kf_connectivity_all_cameras);

        // Upstream's default depth is 2 m.
        v["value0"]
            .as_object_mut()
            .unwrap()
            .remove("config.optical_flow_matching_default_depth");
        let c = BasaltConfig::from_json(&v.to_string()).unwrap();
        assert_eq!(
            c.multi_camera_flow_options().unwrap().stereo_guess,
            StereoMatchingGuess::ReprojectFixedDepth { depth_m: 2.0 }
        );
        // Per-camera visual standard deviation (RGB + thermal rigs).
        assert_eq!(
            c.estimator_config().unwrap().camera_observation_stddev,
            [0.0; 4]
        );
        v["value0"]["config.vio_obs_std_dev_per_camera"] = serde_json::json!([0.5, 2.0]);
        let c = BasaltConfig::from_json(&v.to_string()).unwrap();
        let e = c.estimator_config().unwrap();
        assert_eq!(e.camera_observation_stddev, [0.5, 2.0, 0.0, 0.0]);
        // Adaptive per-camera standard deviation: off when absent.
        assert_eq!(e.adaptive_stddev_max, None);
        v["value0"]["config.vio_obs_std_dev_adaptive_max"] = serde_json::json!(4.0);
        let c = BasaltConfig::from_json(&v.to_string()).unwrap();
        assert_eq!(c.estimator_config().unwrap().adaptive_stddev_max, Some(4.0));
        v["value0"]["config.vio_obs_std_dev_adaptive_max"] = serde_json::json!(0.0);
        let c = BasaltConfig::from_json(&v.to_string()).unwrap();
        assert!(c.estimator_config().is_err());
        v["value0"]
            .as_object_mut()
            .unwrap()
            .remove("config.vio_obs_std_dev_adaptive_max");
        for bad in [
            serde_json::json!([0.5, 0.0]),
            serde_json::json!([1.0, 1.0, 1.0, 1.0, 1.0]),
        ] {
            v["value0"]["config.vio_obs_std_dev_per_camera"] = bad;
            let c = BasaltConfig::from_json(&v.to_string()).unwrap();
            assert!(c.estimator_config().is_err());
        }
        v["value0"]
            .as_object_mut()
            .unwrap()
            .remove("config.vio_obs_std_dev_per_camera");
        // "NONE" turns cross-camera matching off (RGB + thermal rigs).
        v["value0"]["config.optical_flow_matching_guess_type"] = serde_json::json!("NONE");
        let c = BasaltConfig::from_json(&v.to_string()).unwrap();
        assert_eq!(
            c.multi_camera_flow_options().unwrap().stereo_guess,
            StereoMatchingGuess::Disabled
        );
        for bad in [
            (
                "config.optical_flow_matching_guess_type",
                serde_json::json!("REPROJ_AVG_DEPTH"),
            ),
            (
                "config.optical_flow_matching_default_depth",
                serde_json::json!(-1.0),
            ),
            (
                "config.optical_flow_detect_all_cameras",
                serde_json::json!("yes"),
            ),
        ] {
            let mut w = v.clone();
            w["value0"][bad.0] = bad.1;
            let c = BasaltConfig::from_json(&w.to_string()).unwrap();
            assert!(
                matches!(c.multi_camera_flow_options(), Err(ConfigError::Value(_))),
                "{} accepted",
                bad.0
            );
        }
    }
    #[test]
    fn outlier_filter_key_default_off_and_parses() {
        let pinned = BasaltConfig::from_json(FIX).unwrap();
        assert_eq!(pinned.estimator_config().unwrap().outlier_filter, None);

        let mut v: Value = serde_json::from_str(FIX).unwrap();
        v["value0"]["config.vio_filter_outliers"] = serde_json::json!(true);
        let c = BasaltConfig::from_json(&v.to_string()).unwrap();
        assert_eq!(
            c.estimator_config().unwrap().outlier_filter,
            Some(OutlierFilter {
                threshold_px: 3.0,
                sparse_landmarks: 0,
                sparse_threshold_px: 3.0,
                screen_new_landmarks: 0,
                min_num_obs: 4,
                refine_iterations: 3,
                upstream_schedule: false,
            })
        );

        v["value0"]["config.vio_filter_upstream_schedule"] = serde_json::json!(true);
        let c = BasaltConfig::from_json(&v.to_string()).unwrap();
        assert!(
            c.estimator_config()
                .unwrap()
                .outlier_filter
                .unwrap()
                .upstream_schedule
        );

        v["value0"]["config.vio_outlier_sparse_landmarks"] = serde_json::json!(40);
        v["value0"]["config.vio_outlier_sparse_threshold"] = serde_json::json!(5.0);
        let c = BasaltConfig::from_json(&v.to_string()).unwrap();
        let filter = c.estimator_config().unwrap().outlier_filter.unwrap();
        assert_eq!(filter.sparse_landmarks, 40);
        assert_eq!(filter.sparse_threshold_px, 5.0);
        v["value0"]["config.vio_screen_new_landmarks"] = serde_json::json!(30);
        let c = BasaltConfig::from_json(&v.to_string()).unwrap();
        let filter = c.estimator_config().unwrap().outlier_filter.unwrap();
        assert_eq!(filter.screen_new_landmarks, 30);
        let mut bad = v.clone();
        bad["value0"]["config.vio_outlier_sparse_threshold"] = serde_json::json!(-1.0);
        let c = BasaltConfig::from_json(&bad.to_string()).unwrap();
        assert!(matches!(c.estimator_config(), Err(ConfigError::Value(_))));

        v["value0"]["config.vio_outlier_threshold"] = serde_json::json!(0.0);
        let c = BasaltConfig::from_json(&v.to_string()).unwrap();
        assert!(matches!(c.estimator_config(), Err(ConfigError::Value(_))));
    }
    #[test]
    fn earth_rotation_key_default_off_and_parses() {
        let pinned = BasaltConfig::from_json(FIX).unwrap();
        assert_eq!(
            pinned.estimator_config().unwrap().earth_rotation_up_rad_s,
            0.0
        );

        let mut v: Value = serde_json::from_str(FIX).unwrap();
        v["value0"]["config.vio_earth_rotation_latitude_deg"] = serde_json::json!(30.0);
        let c = BasaltConfig::from_json(&v.to_string()).unwrap();
        let rate = c.estimator_config().unwrap().earth_rotation_up_rad_s;
        assert!((rate - EARTH_ROTATION_RAD_S * 0.5).abs() < 1e-15);

        v["value0"]["config.vio_earth_rotation_latitude_deg"] = serde_json::json!(91.0);
        let c = BasaltConfig::from_json(&v.to_string()).unwrap();
        assert!(matches!(c.estimator_config(), Err(ConfigError::Value(_))));
    }
    #[test]
    fn lamaria_multicam_variant_parses() {
        let big = BasaltConfig::from_json(include_str!(
            "../../../configs/basalt/variants/lamaria/euroc_config_big_window.json"
        ))
        .unwrap();
        let multi = BasaltConfig::from_json(include_str!(
            "../../../configs/basalt/variants/lamaria/euroc_config_big_window_multicam.json"
        ))
        .unwrap();
        assert!(big.multi_camera_flow_options().unwrap().is_default());
        assert_eq!(
            multi.multi_camera_flow_options().unwrap(),
            MultiCameraFlowOptions {
                stereo_guess: StereoMatchingGuess::ReprojectFixedDepth { depth_m: 2.0 },
                detect_all_cameras: true,
            }
        );
        let mut expected = big.estimator_config().unwrap();
        expected.landmarks_all_cameras = true;
        expected.kf_connectivity_all_cameras = true;
        assert_eq!(multi.estimator_config().unwrap(), expected);
        // Every other key is the big-window value.
        for (key, value) in &big.values {
            assert_eq!(multi.values.get(key), Some(value), "{key}");
        }
        assert_eq!(multi.values.len(), big.values.len() + 5);
    }
    #[test]
    fn compat_profile_has_no_out_of_json_extensions() {
        let c = BasaltConfig::from_json(FIX).unwrap();
        let p = c.compat_profile().unwrap();
        assert!(!p.velocity_seed);
        assert!(p.temporal_fb_threshold.is_none());
        assert!(!p.rebootstrap);
        assert!(!p.enforce_realtime);
    }
}
