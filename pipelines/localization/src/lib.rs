#![forbid(unsafe_code)]
// The DPVO-port and verification modules document internal (crate-private)
// items extensively; intra-doc links to them are intentional and resolve
// under --document-private-items. Tolerated repo-wide until that doc pass.
#![allow(rustdoc::private_intra_doc_links, rustdoc::broken_intra_doc_links)]
//! Stateless visual localization pipeline composition.
//!
//! The pipeline builds 2D-3D correspondences from query features and a visual
//! map, runs robust pose estimation, applies optional quality gates, and returns
//! diagnostics-rich localization results. Map providers, descriptor providers,
//! candidate selectors, matchers, and pose estimators are all replaceable.

mod binary_index;
mod correspondence;
mod fusion;
mod integrity;
mod keyframe_retrieval;
mod map_merge;
mod odom_correction;
mod sequential;
mod view_diagnostics;
mod vio_degeneracy;
mod vio_health;
mod wheel_calibration;
mod wheel_gyro;

use std::collections::HashSet;

use nalgebra::Point3;
use visloc_core::geometry::Pose;
use visloc_core::types::{
    Camera, CameraId, Frame, FrameId, LandmarkDescriptorStore, LandmarkId,
    LocalizationFailureReason, LocalizationResult, LocalizationSuccess, QueryImage, VisualMap,
};
use visloc_vision::features::{FeatureExtractor, FeatureSet};
use visloc_vision::matching::{BruteForceMatcher, Matcher};
use visloc_vision::pnp::{
    estimate_pose_with_focal, Correspondence2D3D, P4PfRansacConfig, PnpMinimalSolver,
};
use visloc_vision::ransac::{PnPRansac, RobustPoseEstimator};

pub use binary_index::{BinaryLandmarkIndex, BinaryMatchGates, PackedDescriptors};
pub use correspondence::{
    AllLandmarksSelector, CandidateSelector, CorrespondenceBuildError, CorrespondenceBuilder,
    CorrespondenceSet, FixedLandmarkSelector, IntersectCandidateSelector,
    ProjectionCorrespondenceBuilder, RadiusLandmarkSelector,
};
pub use fusion::{
    fixes_agree_under_a_source, fixes_move_as_one_source, MapFusion, MapFusionConfig,
    OdometryNoise, MAX_HOLD_S,
};
pub use integrity::{
    chi_square_quantile, normal_quantile, pose_integrity, position_nis, IntegrityFault,
    IntegrityGate, PoseIntegrity, PoseIntegrityConfig,
};
pub use keyframe_retrieval::KeyframeRetrieval;
pub use map_merge::{
    merge_maps, register_map, MapMergeConfig, MapMergeError, MapRegistration, MergedMap,
};
pub use odom_correction::{FixNis, FixOutcome, OdomCorrection, OdomCorrectionConfig};
pub use sequential::{ChiSquareCusum, ChiSquareCusumConfig};
pub use view_diagnostics::{
    apply_inlier_spread_gate, view_diagnostics, ExpectedVisibility, ImageGrid, ViewDiagnostics,
    VisibilityGates, MAX_GRID as VIEW_GRID_MAX,
};
pub use vio_degeneracy::{vio_degeneracy, CameraInBody, VioDegeneracy, VioDegeneracyConfig};
pub use vio_health::{VioHealthCheck, VioHealthFault, VioHealthMonitor, VioHealthStatus};
pub use wheel_calibration::{
    CalibrationSource, WheelCalibration, WheelCalibrationConfig, WheelCalibrationEstimate,
};
pub use wheel_gyro::{GyroWheelConfig, GyroWheelOdometry};

#[derive(Debug, Clone, PartialEq)]
pub struct LocalizationConfig {
    pub ratio: Option<f32>,
    pub ransac_iterations: usize,
    pub reprojection_threshold: f64,
    pub min_inliers: usize,
    pub min_inlier_ratio: f64,
    pub max_mean_reprojection_error: Option<f64>,
    pub max_median_reprojection_error: Option<f64>,
    pub max_reprojection_error: Option<f64>,
    /// Minimal PnP solver inside RANSAC. [`PnpMinimalSolver::Dlt`] (the
    /// default) is degenerate when the matched landmarks are coplanar; set
    /// [`PnpMinimalSolver::P3p`] for scenes dominated by walls or façades.
    ///
    /// Read when the pipeline is built ([`LocalizationPipeline::default`],
    /// [`LocalizationPipeline::new`],
    /// [`LocalizationPipeline::with_candidate_selector`]); to change the
    /// solver of a built pipeline use [`LocalizationPipeline::set_pnp_solver`].
    /// A pipeline built with [`LocalizationPipeline::with_pose_estimator`]
    /// uses the estimator it was given and ignores this field.
    pub pnp_solver: PnpMinimalSolver,
}

/// The RANSAC PnP estimator of the default [`LocalizationPipeline`]: its
/// minimal solver is chosen at run time by [`LocalizationConfig::pnp_solver`].
pub type LocalizationRansac = PnPRansac<PnpMinimalSolver>;

fn localization_ransac(config: &LocalizationConfig) -> LocalizationRansac {
    let defaults = PnPRansac::default();
    PnPRansac {
        pose_estimator: config.pnp_solver,
        pose_refiner: defaults.pose_refiner,
        iterations: config.ransac_iterations,
        reprojection_threshold: config.reprojection_threshold,
        seed: defaults.seed,
        early_stop_min_iterations: defaults.early_stop_min_iterations,
        early_stop_inlier_ratio: defaults.early_stop_inlier_ratio,
        confidence: defaults.confidence,
        inlier_refits: 0,
    }
}

impl Default for LocalizationConfig {
    fn default() -> Self {
        Self {
            ratio: Some(0.8),
            ransac_iterations: 128,
            reprojection_threshold: 4.0,
            min_inliers: 0,
            min_inlier_ratio: 0.0,
            max_mean_reprojection_error: None,
            max_median_reprojection_error: None,
            max_reprojection_error: None,
            pnp_solver: PnpMinimalSolver::default(),
        }
    }
}

/// Result of [`LocalizationPipeline::localize_with_unknown_focal`].
#[derive(Debug, Clone, PartialEq)]
pub struct UnknownFocalLocalization {
    /// The localization, gated like every other `localize_*` result, with the
    /// pose estimated under [`Self::camera`].
    pub result: LocalizationResult,
    /// The query camera with the focal length P4Pf estimated (square pixels,
    /// the query camera's principal point), or `None` when P4Pf found no
    /// estimate.
    pub camera: Option<Camera>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FrameLocalizationResult {
    pub frame_id: FrameId,
    pub result: LocalizationResult,
}

pub trait MapProvider {
    fn visual_map(&self) -> &VisualMap;
}

pub trait DescriptorProvider {
    fn landmark_descriptor_store(&self) -> Option<&LandmarkDescriptorStore>;
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MapProviderStats {
    pub camera_count: usize,
    pub landmark_count: usize,
    pub keyframe_count: usize,
    pub descriptor_count: usize,
}

pub fn map_provider_stats<P>(provider: &P) -> MapProviderStats
where
    P: MapProvider + DescriptorProvider,
{
    let map = provider.visual_map();
    let descriptor_count = provider.landmark_descriptor_store().map_or_else(
        || {
            map.landmarks
                .values()
                .filter(|landmark| landmark.descriptor.is_some())
                .count()
        },
        LandmarkDescriptorStore::len,
    );

    MapProviderStats {
        camera_count: map.cameras.len(),
        landmark_count: map.landmarks.len(),
        keyframe_count: map.keyframes.len(),
        descriptor_count,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LocalizationPrior {
    pub pose: Option<Pose>,
    pub position_world: Option<Point3<f64>>,
    pub radius: Option<f64>,
}

impl LocalizationPrior {
    pub const fn none() -> Self {
        Self {
            pose: None,
            position_world: None,
            radius: None,
        }
    }

    pub const fn from_pose(pose: Pose, radius: f64) -> Self {
        Self {
            pose: Some(pose),
            position_world: None,
            radius: Some(radius),
        }
    }

    pub const fn from_position(position_world: Point3<f64>, radius: f64) -> Self {
        Self {
            pose: None,
            position_world: Some(position_world),
            radius: Some(radius),
        }
    }

    pub fn center_world(&self) -> Option<Point3<f64>> {
        if let Some(position_world) = self.position_world {
            Some(position_world)
        } else {
            self.pose.as_ref().map(Pose::camera_center_world)
        }
    }

    pub fn to_radius_submap_selector(&self) -> Option<RadiusSubmapSelector> {
        Some(RadiusSubmapSelector::new(
            self.center_world()?,
            self.radius?,
        ))
    }
}

impl Default for LocalizationPrior {
    fn default() -> Self {
        Self::none()
    }
}

pub trait SubmapSelector<P>
where
    P: MapProvider + DescriptorProvider,
{
    fn select_submap(&self, provider: &P) -> InMemoryMapProvider;
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AllMapSelector;

impl<P> SubmapSelector<P> for AllMapSelector
where
    P: MapProvider + DescriptorProvider,
{
    fn select_submap(&self, provider: &P) -> InMemoryMapProvider {
        if let Some(descriptor_store) = provider.landmark_descriptor_store() {
            InMemoryMapProvider::with_descriptor_store(
                provider.visual_map().clone(),
                descriptor_store.clone(),
            )
        } else {
            InMemoryMapProvider::new(provider.visual_map().clone())
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FixedLandmarkSubmapSelector {
    pub landmark_ids: Vec<LandmarkId>,
}

impl FixedLandmarkSubmapSelector {
    pub fn new(mut landmark_ids: Vec<LandmarkId>) -> Self {
        landmark_ids.sort_unstable();
        landmark_ids.dedup();
        Self { landmark_ids }
    }
}

impl<P> SubmapSelector<P> for FixedLandmarkSubmapSelector
where
    P: MapProvider + DescriptorProvider,
{
    fn select_submap(&self, provider: &P) -> InMemoryMapProvider {
        InMemoryMapProvider::from_provider_landmarks(provider, self.landmark_ids.iter().copied())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RadiusSubmapSelector {
    pub center_world: Point3<f64>,
    pub radius: f64,
}

impl RadiusSubmapSelector {
    pub const fn new(center_world: Point3<f64>, radius: f64) -> Self {
        Self {
            center_world,
            radius,
        }
    }
}

impl<P> SubmapSelector<P> for RadiusSubmapSelector
where
    P: MapProvider + DescriptorProvider,
{
    fn select_submap(&self, provider: &P) -> InMemoryMapProvider {
        InMemoryMapProvider::from_provider_radius(provider, self.center_world, self.radius)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PriorSubmapSelector {
    pub prior: LocalizationPrior,
}

impl PriorSubmapSelector {
    pub const fn new(prior: LocalizationPrior) -> Self {
        Self { prior }
    }
}

impl<P> SubmapSelector<P> for PriorSubmapSelector
where
    P: MapProvider + DescriptorProvider,
{
    fn select_submap(&self, provider: &P) -> InMemoryMapProvider {
        if let Some(selector) = self.prior.to_radius_submap_selector() {
            selector.select_submap(provider)
        } else {
            AllMapSelector.select_submap(provider)
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SelectableMapProvider<P, S>
where
    P: MapProvider + DescriptorProvider,
    S: SubmapSelector<P>,
{
    pub base_provider: P,
    pub selector: S,
    selected_provider: InMemoryMapProvider,
}

impl<P, S> SelectableMapProvider<P, S>
where
    P: MapProvider + DescriptorProvider,
    S: SubmapSelector<P>,
{
    pub fn new(base_provider: P, selector: S) -> Self {
        let selected_provider = selector.select_submap(&base_provider);
        Self {
            base_provider,
            selector,
            selected_provider,
        }
    }

    pub fn refresh(&mut self) {
        self.selected_provider = self.selector.select_submap(&self.base_provider);
    }

    pub const fn selected_provider(&self) -> &InMemoryMapProvider {
        &self.selected_provider
    }
}

impl<P, S> MapProvider for SelectableMapProvider<P, S>
where
    P: MapProvider + DescriptorProvider,
    S: SubmapSelector<P>,
{
    fn visual_map(&self) -> &VisualMap {
        self.selected_provider.visual_map()
    }
}

impl<P, S> DescriptorProvider for SelectableMapProvider<P, S>
where
    P: MapProvider + DescriptorProvider,
    S: SubmapSelector<P>,
{
    fn landmark_descriptor_store(&self) -> Option<&LandmarkDescriptorStore> {
        self.selected_provider.landmark_descriptor_store()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct InMemoryMapProvider {
    pub map: VisualMap,
    pub descriptor_store: Option<LandmarkDescriptorStore>,
}

impl InMemoryMapProvider {
    pub const fn new(map: VisualMap) -> Self {
        Self {
            map,
            descriptor_store: None,
        }
    }

    pub const fn with_descriptor_store(
        map: VisualMap,
        descriptor_store: LandmarkDescriptorStore,
    ) -> Self {
        Self {
            map,
            descriptor_store: Some(descriptor_store),
        }
    }

    pub fn from_provider_landmarks<P, I>(provider: &P, landmark_ids: I) -> Self
    where
        P: MapProvider + DescriptorProvider,
        I: IntoIterator<Item = LandmarkId>,
    {
        let source_map = provider.visual_map();
        let landmark_ids = landmark_ids.into_iter().collect::<HashSet<_>>();
        let mut map = VisualMap::new();
        map.cameras = source_map.cameras.clone();
        map.landmarks = source_map
            .landmarks
            .iter()
            .filter(|(landmark_id, _)| landmark_ids.contains(landmark_id))
            .map(|(landmark_id, landmark)| (*landmark_id, landmark.clone()))
            .collect();
        map.landmark_position_covariances = source_map
            .landmark_position_covariances
            .iter()
            .filter(|(landmark_id, _)| landmark_ids.contains(landmark_id))
            .map(|(landmark_id, covariance)| (*landmark_id, *covariance))
            .collect();
        map.keyframes = source_map
            .keyframes
            .iter()
            .filter_map(|(keyframe_id, keyframe)| {
                let mut keyframe = keyframe.clone();
                keyframe
                    .observations
                    .retain(|observation| landmark_ids.contains(&observation.landmark_id));
                if keyframe.observations.is_empty() {
                    None
                } else {
                    Some((*keyframe_id, keyframe))
                }
            })
            .collect();

        let descriptor_store = descriptor_store_for_submap(provider, &map);
        Self {
            map,
            descriptor_store,
        }
    }

    pub fn from_provider_radius<P>(provider: &P, center_world: Point3<f64>, radius: f64) -> Self
    where
        P: MapProvider + DescriptorProvider,
    {
        let landmark_ids = if radius < 0.0 {
            Vec::new()
        } else {
            let radius_squared = radius * radius;
            provider
                .visual_map()
                .landmarks
                .values()
                .filter(|landmark| {
                    (landmark.position - center_world).norm_squared() <= radius_squared
                })
                .map(|landmark| landmark.id)
                .collect::<Vec<_>>()
        };
        Self::from_provider_landmarks(provider, landmark_ids)
    }
}

impl MapProvider for InMemoryMapProvider {
    fn visual_map(&self) -> &VisualMap {
        &self.map
    }
}

impl DescriptorProvider for InMemoryMapProvider {
    fn landmark_descriptor_store(&self) -> Option<&LandmarkDescriptorStore> {
        self.descriptor_store.as_ref()
    }
}

fn descriptor_store_for_submap<P>(
    provider: &P,
    submap: &VisualMap,
) -> Option<LandmarkDescriptorStore>
where
    P: MapProvider + DescriptorProvider,
{
    let mut descriptor_store = LandmarkDescriptorStore::new();
    if let Some(source_store) = provider.landmark_descriptor_store() {
        // Sort the submap landmark ids before iterating so the
        // insertion order into the new `LandmarkDescriptorStore` is
        // independent of the per-process `HashMap` SipHash seed. The
        // store itself is a `HashMap` but downstream callers should
        // not observe ordering differences across binary builds.
        let mut landmark_ids: Vec<u64> = submap.landmarks.keys().copied().collect();
        landmark_ids.sort();
        for landmark_id in landmark_ids {
            if let Some(descriptor) = source_store.get(landmark_id) {
                descriptor_store.insert(landmark_id, descriptor.to_vec());
            }
        }
    } else {
        descriptor_store = LandmarkDescriptorStore::from_visual_map(submap);
    }

    if descriptor_store.is_empty() {
        None
    } else {
        Some(descriptor_store)
    }
}

#[derive(Debug, Clone)]
pub struct ImageLocalizer<X, P = LocalizationPipeline> {
    pub extractor: X,
    pub pipeline: P,
}

impl<X> ImageLocalizer<X, LocalizationPipeline>
where
    X: FeatureExtractor,
{
    pub fn new(extractor: X) -> Self {
        Self {
            extractor,
            pipeline: LocalizationPipeline::default(),
        }
    }
}

impl<X, P> ImageLocalizer<X, P>
where
    X: FeatureExtractor,
{
    pub const fn with_pipeline(extractor: X, pipeline: P) -> Self {
        Self {
            extractor,
            pipeline,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LocalizationPipeline<
    M = BruteForceMatcher,
    S = AllLandmarksSelector,
    E = LocalizationRansac,
> {
    pub matcher: M,
    pub candidate_selector: S,
    pub pose_estimator: E,
    pub config: LocalizationConfig,
}

impl Default for LocalizationPipeline<BruteForceMatcher, AllLandmarksSelector, LocalizationRansac> {
    fn default() -> Self {
        let config = LocalizationConfig::default();
        Self {
            matcher: BruteForceMatcher {
                ratio: config.ratio,
            },
            candidate_selector: AllLandmarksSelector,
            pose_estimator: localization_ransac(&config),
            config,
        }
    }
}

impl<M> LocalizationPipeline<M, AllLandmarksSelector, LocalizationRansac>
where
    M: Matcher + Clone,
{
    pub fn new(matcher: M, config: LocalizationConfig) -> Self {
        Self {
            matcher,
            candidate_selector: AllLandmarksSelector,
            pose_estimator: localization_ransac(&config),
            config,
        }
    }
}

impl<M, S> LocalizationPipeline<M, S, LocalizationRansac>
where
    M: Matcher + Clone,
    S: CandidateSelector + Clone,
{
    pub fn with_candidate_selector(
        matcher: M,
        candidate_selector: S,
        config: LocalizationConfig,
    ) -> Self {
        Self {
            matcher,
            candidate_selector,
            pose_estimator: localization_ransac(&config),
            config,
        }
    }
}

impl<M, S> LocalizationPipeline<M, S, LocalizationRansac> {
    /// Switches the RANSAC minimal solver (and [`LocalizationConfig::pnp_solver`]
    /// with it) on a built pipeline, e.g. to [`PnpMinimalSolver::P3p`] for a
    /// map dominated by walls.
    pub fn set_pnp_solver(&mut self, solver: PnpMinimalSolver) {
        self.config.pnp_solver = solver;
        self.pose_estimator.pose_estimator = solver;
    }

    /// Builder form of [`Self::set_pnp_solver`].
    #[must_use]
    pub fn with_pnp_solver(mut self, solver: PnpMinimalSolver) -> Self {
        self.set_pnp_solver(solver);
        self
    }
}

impl<M, S, E> LocalizationPipeline<M, S, E>
where
    M: Matcher + Clone,
    S: CandidateSelector + Clone,
    E: RobustPoseEstimator + Clone,
{
    pub const fn with_pose_estimator(
        matcher: M,
        candidate_selector: S,
        pose_estimator: E,
        config: LocalizationConfig,
    ) -> Self {
        Self {
            matcher,
            candidate_selector,
            pose_estimator,
            config,
        }
    }

    pub fn localize(&self, query: &QueryImage, map: &VisualMap) -> LocalizationResult {
        let descriptor_store = LandmarkDescriptorStore::from_visual_map(map);
        self.localize_with_descriptor_store(query, map, &descriptor_store)
    }

    pub fn localize_with_provider<P>(&self, query: &QueryImage, provider: &P) -> LocalizationResult
    where
        P: MapProvider + DescriptorProvider,
    {
        let map = provider.visual_map();
        if let Some(descriptor_store) = provider.landmark_descriptor_store() {
            self.localize_with_descriptor_store(query, map, descriptor_store)
        } else {
            let descriptor_store = LandmarkDescriptorStore::from_visual_map(map);
            self.localize_with_descriptor_store(query, map, &descriptor_store)
        }
    }

    pub fn localize_image_with_extractor<X>(
        &self,
        image: &X::Image,
        camera: Camera,
        map: &VisualMap,
        extractor: &X,
    ) -> Result<LocalizationResult, X::Error>
    where
        X: FeatureExtractor,
    {
        let descriptor_store = LandmarkDescriptorStore::from_visual_map(map);
        self.localize_image_with_extractor_and_descriptor_store(
            image,
            camera,
            map,
            &descriptor_store,
            extractor,
        )
    }

    pub fn localize_image_with_extractor_and_provider<X, P>(
        &self,
        image: &X::Image,
        camera: Camera,
        provider: &P,
        extractor: &X,
    ) -> Result<LocalizationResult, X::Error>
    where
        X: FeatureExtractor,
        P: MapProvider + DescriptorProvider,
    {
        let features = extractor.extract(image)?;
        let query = query_from_features(camera, features);
        Ok(self.localize_with_provider(&query, provider))
    }

    pub fn localize_image_with_extractor_and_descriptor_store<X>(
        &self,
        image: &X::Image,
        camera: Camera,
        map: &VisualMap,
        descriptor_store: &LandmarkDescriptorStore,
        extractor: &X,
    ) -> Result<LocalizationResult, X::Error>
    where
        X: FeatureExtractor,
    {
        let features = extractor.extract(image)?;
        let query = query_from_features(camera, features);
        Ok(self.localize_with_descriptor_store(&query, map, descriptor_store))
    }

    pub fn localize_frame(&self, frame: &Frame, map: &VisualMap) -> LocalizationResult {
        let descriptor_store = LandmarkDescriptorStore::from_visual_map(map);
        self.localize_frame_with_descriptor_store(frame, map, &descriptor_store)
    }

    pub fn localize_frame_with_provider<P>(&self, frame: &Frame, provider: &P) -> LocalizationResult
    where
        P: MapProvider + DescriptorProvider,
    {
        let map = provider.visual_map();
        if let Some(descriptor_store) = provider.landmark_descriptor_store() {
            self.localize_frame_with_descriptor_store(frame, map, descriptor_store)
        } else {
            let descriptor_store = LandmarkDescriptorStore::from_visual_map(map);
            self.localize_frame_with_descriptor_store(frame, map, &descriptor_store)
        }
    }

    pub fn localize_frame_image_with_extractor<X>(
        &self,
        frame_id: FrameId,
        camera_id: CameraId,
        image: &X::Image,
        map: &VisualMap,
        extractor: &X,
    ) -> Result<FrameLocalizationResult, X::Error>
    where
        X: FeatureExtractor,
    {
        let descriptor_store = LandmarkDescriptorStore::from_visual_map(map);
        self.localize_frame_image_with_extractor_and_descriptor_store(
            frame_id,
            camera_id,
            image,
            map,
            &descriptor_store,
            extractor,
        )
    }

    pub fn localize_frame_image_with_extractor_and_provider<X, P>(
        &self,
        frame_id: FrameId,
        camera_id: CameraId,
        image: &X::Image,
        provider: &P,
        extractor: &X,
    ) -> Result<FrameLocalizationResult, X::Error>
    where
        X: FeatureExtractor,
        P: MapProvider + DescriptorProvider,
    {
        let map = provider.visual_map();
        if let Some(descriptor_store) = provider.landmark_descriptor_store() {
            self.localize_frame_image_with_extractor_and_descriptor_store(
                frame_id,
                camera_id,
                image,
                map,
                descriptor_store,
                extractor,
            )
        } else {
            let descriptor_store = LandmarkDescriptorStore::from_visual_map(map);
            self.localize_frame_image_with_extractor_and_descriptor_store(
                frame_id,
                camera_id,
                image,
                map,
                &descriptor_store,
                extractor,
            )
        }
    }

    pub fn localize_frame_image_with_extractor_and_descriptor_store<X>(
        &self,
        frame_id: FrameId,
        camera_id: CameraId,
        image: &X::Image,
        map: &VisualMap,
        descriptor_store: &LandmarkDescriptorStore,
        extractor: &X,
    ) -> Result<FrameLocalizationResult, X::Error>
    where
        X: FeatureExtractor,
    {
        let Some(camera) = map.cameras.get(&camera_id).cloned() else {
            return Ok(FrameLocalizationResult {
                frame_id,
                result: LocalizationResult::failure(
                    LocalizationFailureReason::MissingCamera { camera_id },
                    0,
                    0,
                    0,
                ),
            });
        };
        let result = self.localize_image_with_extractor_and_descriptor_store(
            image,
            camera,
            map,
            descriptor_store,
            extractor,
        )?;
        Ok(FrameLocalizationResult { frame_id, result })
    }

    pub fn localize_frames(
        &self,
        frames: &[Frame],
        map: &VisualMap,
    ) -> Vec<FrameLocalizationResult> {
        let descriptor_store = LandmarkDescriptorStore::from_visual_map(map);
        self.localize_frames_with_descriptor_store(frames, map, &descriptor_store)
    }

    pub fn localize_frame_with_descriptor_store(
        &self,
        frame: &Frame,
        map: &VisualMap,
        descriptor_store: &LandmarkDescriptorStore,
    ) -> LocalizationResult {
        let Some(camera) = map.cameras.get(&frame.camera_id).cloned() else {
            return LocalizationResult::failure(
                LocalizationFailureReason::MissingCamera {
                    camera_id: frame.camera_id,
                },
                0,
                0,
                0,
            );
        };
        let query = QueryImage::from_frame(frame, camera);
        self.localize_with_descriptor_store(&query, map, descriptor_store)
    }

    pub fn localize_frame_with_candidate_selector_and_descriptor_store<S2>(
        &self,
        frame: &Frame,
        map: &VisualMap,
        descriptor_store: &LandmarkDescriptorStore,
        candidate_selector: S2,
    ) -> LocalizationResult
    where
        S2: CandidateSelector + Clone,
    {
        let Some(camera) = map.cameras.get(&frame.camera_id).cloned() else {
            return LocalizationResult::failure(
                LocalizationFailureReason::MissingCamera {
                    camera_id: frame.camera_id,
                },
                0,
                0,
                0,
            );
        };
        let query = QueryImage::from_frame(frame, camera);
        self.localize_with_candidate_selector_and_descriptor_store(
            &query,
            map,
            descriptor_store,
            candidate_selector,
        )
    }

    pub fn localize_frames_with_descriptor_store(
        &self,
        frames: &[Frame],
        map: &VisualMap,
        descriptor_store: &LandmarkDescriptorStore,
    ) -> Vec<FrameLocalizationResult> {
        frames
            .iter()
            .map(|frame| FrameLocalizationResult {
                frame_id: frame.id,
                result: self.localize_frame_with_descriptor_store(frame, map, descriptor_store),
            })
            .collect()
    }

    pub fn localize_with_candidate_selector_and_descriptor_store<S2>(
        &self,
        query: &QueryImage,
        map: &VisualMap,
        descriptor_store: &LandmarkDescriptorStore,
        candidate_selector: S2,
    ) -> LocalizationResult
    where
        S2: CandidateSelector + Clone,
    {
        self.run_localization(query, map, descriptor_store, candidate_selector, None)
    }

    pub fn localize_with_candidate_selector_and_descriptor_store_and_pose_prior<S2>(
        &self,
        query: &QueryImage,
        map: &VisualMap,
        descriptor_store: &LandmarkDescriptorStore,
        candidate_selector: S2,
        pose_prior: Option<&Pose>,
    ) -> LocalizationResult
    where
        S2: CandidateSelector + Clone,
    {
        self.run_localization(query, map, descriptor_store, candidate_selector, pose_prior)
    }

    pub fn localize_with_descriptor_store(
        &self,
        query: &QueryImage,
        map: &VisualMap,
        descriptor_store: &LandmarkDescriptorStore,
    ) -> LocalizationResult {
        self.run_localization(
            query,
            map,
            descriptor_store,
            self.candidate_selector.clone(),
            None,
        )
    }

    /// ORB-SLAM3-style projection-guided variant of
    /// [`Self::localize_frame_with_pose_prior_and_descriptor_store`]: instead
    /// of an appearance-global descriptor search restricted to a radius
    /// candidate set, each candidate landmark is projected into the frame
    /// with `pose_prior` and matched only against query keypoints within
    /// `search_radius_px` pixels of the projection (see
    /// [`ProjectionCorrespondenceBuilder`]). Falls through to the existing
    /// pose-estimation-and-quality-gate path unchanged.
    pub fn localize_frame_with_projection_window_and_descriptor_store(
        &self,
        frame: &Frame,
        map: &VisualMap,
        descriptor_store: &LandmarkDescriptorStore,
        pose_prior: &Pose,
        candidate_radius: Option<f64>,
        search_radius_px: f64,
    ) -> LocalizationResult {
        self.localize_frame_with_projection_window_descriptor_store_and_query_landmark_ratio(
            frame,
            map,
            descriptor_store,
            pose_prior,
            candidate_radius,
            search_radius_px,
            None,
        )
    }

    // This compatibility entry point exposes the existing projection-window
    // arguments plus the optional reverse-ratio gate without replacing the
    // shorter public wrapper above.
    #[allow(clippy::too_many_arguments)]
    pub fn localize_frame_with_projection_window_descriptor_store_and_query_landmark_ratio(
        &self,
        frame: &Frame,
        map: &VisualMap,
        descriptor_store: &LandmarkDescriptorStore,
        pose_prior: &Pose,
        candidate_radius: Option<f64>,
        search_radius_px: f64,
        max_query_landmark_distance_ratio: Option<f32>,
    ) -> LocalizationResult {
        let Some(camera) = map.cameras.get(&frame.camera_id).cloned() else {
            return LocalizationResult::failure(
                LocalizationFailureReason::MissingCamera {
                    camera_id: frame.camera_id,
                },
                0,
                0,
                0,
            );
        };
        let query = QueryImage::from_frame(frame, camera);

        if let Some(radius) = candidate_radius {
            let radius_selector =
                RadiusLandmarkSelector::new(pose_prior.camera_center_world(), radius);
            let candidate_selector =
                IntersectCandidateSelector::new(self.candidate_selector.clone(), radius_selector);
            self.localize_with_projection_window_descriptor_store_and_query_landmark_ratio(
                &query,
                map,
                descriptor_store,
                candidate_selector,
                pose_prior,
                search_radius_px,
                max_query_landmark_distance_ratio,
            )
        } else {
            self.localize_with_projection_window_descriptor_store_and_query_landmark_ratio(
                &query,
                map,
                descriptor_store,
                self.candidate_selector.clone(),
                pose_prior,
                search_radius_px,
                max_query_landmark_distance_ratio,
            )
        }
    }

    pub fn localize_with_projection_window_and_descriptor_store<S2>(
        &self,
        query: &QueryImage,
        map: &VisualMap,
        descriptor_store: &LandmarkDescriptorStore,
        candidate_selector: S2,
        pose_prior: &Pose,
        search_radius_px: f64,
    ) -> LocalizationResult
    where
        S2: CandidateSelector + Clone,
    {
        self.localize_with_projection_window_descriptor_store_and_query_landmark_ratio(
            query,
            map,
            descriptor_store,
            candidate_selector,
            pose_prior,
            search_radius_px,
            None,
        )
    }

    // Keep the selector-generic compatibility entry point parallel to the
    // frame wrapper; callers that do not need the reverse ratio use the
    // shorter method above.
    #[allow(clippy::too_many_arguments)]
    pub fn localize_with_projection_window_descriptor_store_and_query_landmark_ratio<S2>(
        &self,
        query: &QueryImage,
        map: &VisualMap,
        descriptor_store: &LandmarkDescriptorStore,
        candidate_selector: S2,
        pose_prior: &Pose,
        search_radius_px: f64,
        max_query_landmark_distance_ratio: Option<f32>,
    ) -> LocalizationResult
    where
        S2: CandidateSelector + Clone,
    {
        let correspondence_set = match ProjectionCorrespondenceBuilder::with_candidate_selector(
            self.matcher.clone(),
            candidate_selector,
        )
        .build_with_pose_prior_and_query_landmark_ratio(
            query,
            map,
            descriptor_store,
            pose_prior,
            search_radius_px,
            max_query_landmark_distance_ratio,
        ) {
            Ok(correspondence_set) => correspondence_set,
            Err(error) => return result_from_correspondence_error(error),
        };
        self.estimate_and_gate(&query.camera, correspondence_set, Some(pose_prior))
    }

    /// Stage-3 local-map refinement: given an already-successful `estimated`
    /// localization for `frame`, project `local_map_descriptor_store`'s
    /// landmarks with the ESTIMATED pose, harvest additional correspondences
    /// within `refinement_search_radius_px`, and re-run pose estimation over
    /// the union with `estimated`'s own inlier correspondences (duplicates
    /// by landmark id are dropped, preferring the already-known-good inlier
    /// entry). Returns `None` when `estimated` carries no pose or the
    /// combined correspondence set is too small for the estimator to run;
    /// callers are responsible for accept/reject decisions (this method does
    /// not compare inlier counts against `estimated`).
    pub fn refine_frame_pose_with_local_map_and_descriptor_store(
        &self,
        frame: &Frame,
        map: &VisualMap,
        local_map_descriptor_store: &LandmarkDescriptorStore,
        estimated: &LocalizationResult,
        refinement_search_radius_px: f64,
    ) -> Option<LocalizationResult> {
        let estimated_pose = estimated.pose.as_ref()?;
        let camera = map.cameras.get(&frame.camera_id)?.clone();
        let query = QueryImage::from_frame(frame, camera.clone());

        let harvested = ProjectionCorrespondenceBuilder::new(self.matcher.clone())
            .build_with_pose_prior(
                &query,
                map,
                local_map_descriptor_store,
                estimated_pose,
                refinement_search_radius_px,
            )
            .ok();

        let mut seen_landmarks: HashSet<LandmarkId> = HashSet::new();
        let mut seen_query_indices: HashSet<usize> = HashSet::new();
        let mut correspondences = Vec::new();
        let mut query_indices = Vec::new();
        let mut landmark_ids = Vec::new();

        for ((&query_index, &landmark_id), confidence) in estimated
            .inlier_query_indices
            .iter()
            .zip(estimated.inlier_landmark_ids.iter())
            .zip(estimated.inlier_confidences.iter().copied())
        {
            let Some(point2d) = frame.keypoints.get(query_index).copied() else {
                continue;
            };
            let Some(landmark) = map.landmarks.get(&landmark_id) else {
                continue;
            };
            if !seen_landmarks.insert(landmark_id) || !seen_query_indices.insert(query_index) {
                continue;
            }
            correspondences.push(Correspondence2D3D {
                point2d,
                point3d: landmark.position,
                confidence,
            });
            query_indices.push(query_index);
            landmark_ids.push(landmark_id);
        }

        if let Some(harvested) = &harvested {
            for ((correspondence, &query_index), &landmark_id) in harvested
                .correspondences
                .iter()
                .zip(harvested.query_indices.iter())
                .zip(harvested.landmark_ids.iter())
            {
                if !seen_landmarks.insert(landmark_id) || !seen_query_indices.insert(query_index) {
                    continue;
                }
                correspondences.push(correspondence.clone());
                query_indices.push(query_index);
                landmark_ids.push(landmark_id);
            }
        }

        if same_inlier_assignment(&query_indices, &landmark_ids, estimated) {
            return None;
        }

        let correspondence_count = correspondences.len();
        let confidence_weights = correspondence_confidence_weights(&correspondences);
        let report = self.pose_estimator.estimate_with_pose_prior_and_weights(
            &correspondences,
            &camera,
            Some(estimated_pose),
            confidence_weights.as_deref(),
        )?;

        let inlier_query_indices = report
            .inliers
            .iter()
            .filter_map(|inlier| query_indices.get(*inlier).copied())
            .collect::<Vec<_>>();
        let inlier_landmark_ids = report
            .inliers
            .iter()
            .filter_map(|inlier| landmark_ids.get(*inlier).copied())
            .collect::<Vec<_>>();
        let inlier_confidences = report
            .inliers
            .iter()
            .filter_map(|inlier| correspondences.get(*inlier).map(|corr| corr.confidence))
            .collect::<Vec<_>>();

        let result = LocalizationResult::success(LocalizationSuccess {
            pose: report.pose,
            candidate_landmark_count: correspondence_count,
            match_count: correspondence_count,
            correspondence_count,
            inliers: report.inliers,
            inlier_query_indices,
            inlier_landmark_ids,
            inlier_confidences,
            inlier_reprojection_errors: report.inlier_reprojection_errors,
            mean_reprojection_error: report.mean_reprojection_error,
            median_reprojection_error: report.median_reprojection_error,
            max_reprojection_error: report.max_reprojection_error,
        })
        .with_estimator_diagnostics(report.diagnostics);

        Some(if passes_quality_gate(&result, &self.config) {
            result
        } else {
            result.rejected_by_quality_gate()
        })
    }

    /// DROID-style correspondence-revision primitive for the sparse tracker:
    /// discard the previous 2D-3D assignment, project the local map with the
    /// latest pose, rebuild a fresh one-to-one correspondence set, and solve
    /// PnP again. Repeating this operation alternates correspondence and pose
    /// updates while preserving the existing robust estimator and quality
    /// gate. Unlike [`Self::refine_frame_pose_with_local_map_and_descriptor_store`],
    /// query keypoints may switch to a different landmark between iterations.
    pub fn revise_frame_pose_with_local_map_and_descriptor_store(
        &self,
        frame: &Frame,
        map: &VisualMap,
        local_map_descriptor_store: &LandmarkDescriptorStore,
        estimated: &LocalizationResult,
        refinement_search_radius_px: f64,
    ) -> Option<LocalizationResult> {
        let estimated_pose = estimated.pose.as_ref()?;
        let camera = map.cameras.get(&frame.camera_id)?.clone();
        let query = QueryImage::from_frame(frame, camera);
        let correspondence_set = ProjectionCorrespondenceBuilder::new(self.matcher.clone())
            .build_with_pose_prior(
                &query,
                map,
                local_map_descriptor_store,
                estimated_pose,
                refinement_search_radius_px,
            )
            .ok()?;
        if same_inlier_assignment(
            &correspondence_set.query_indices,
            &correspondence_set.landmark_ids,
            estimated,
        ) {
            return None;
        }
        Some(self.estimate_and_gate(&query.camera, correspondence_set, Some(estimated_pose)))
    }

    fn run_localization<S2>(
        &self,
        query: &QueryImage,
        map: &VisualMap,
        descriptor_store: &LandmarkDescriptorStore,
        candidate_selector: S2,
        pose_prior: Option<&Pose>,
    ) -> LocalizationResult
    where
        S2: CandidateSelector + Clone,
    {
        let correspondence_set = match CorrespondenceBuilder::with_candidate_selector(
            self.matcher.clone(),
            candidate_selector,
        )
        .build(query, map, descriptor_store)
        {
            Ok(correspondence_set) => correspondence_set,
            Err(error) => {
                return result_from_correspondence_error(error);
            }
        };
        self.estimate_and_gate(&query.camera, correspondence_set, pose_prior)
    }

    /// Pose estimation and quality gate over correspondences built outside
    /// the pipeline, e.g. by [`BinaryLandmarkIndex`]: the same tail as every
    /// `localize_*` method, so results are gated identically.
    pub fn localize_correspondences(
        &self,
        camera: &Camera,
        correspondence_set: CorrespondenceSet,
    ) -> LocalizationResult {
        self.estimate_and_gate(camera, correspondence_set, None)
    }

    /// Localize a query whose focal length is unknown, such as a photo with
    /// no EXIF or a cropped one: the 2D-3D correspondences are built as in
    /// [`Self::localize_with_descriptor_store`], P4Pf RANSAC
    /// ([`estimate_pose_with_focal`]) estimates the focal length from them,
    /// and the configured pose estimator and quality gate then run with that
    /// focal length, so the result is gated exactly like the known-focal path.
    ///
    /// The focal length in `query.camera` is ignored; its size and principal
    /// point (`cx`, `cy`, or the image centre when it has no pinhole
    /// intrinsics) are kept. Assumes square pixels and no lens distortion.
    pub fn localize_with_unknown_focal(
        &self,
        query: &QueryImage,
        map: &VisualMap,
        descriptor_store: &LandmarkDescriptorStore,
        focal_config: &P4PfRansacConfig,
    ) -> UnknownFocalLocalization {
        let correspondence_set = match CorrespondenceBuilder::with_candidate_selector(
            self.matcher.clone(),
            self.candidate_selector.clone(),
        )
        .build(query, map, descriptor_store)
        {
            Ok(set) => set,
            Err(error) => {
                return UnknownFocalLocalization {
                    result: result_from_correspondence_error(error),
                    camera: None,
                };
            }
        };
        let (width, height) = (query.camera.width, query.camera.height);
        let (cx, cy) = query.camera.intrinsics().map_or(
            (width as f64 / 2.0, height as f64 / 2.0),
            |(_, _, cx, cy)| (cx, cy),
        );
        let Some(report) = estimate_pose_with_focal(
            &correspondence_set.correspondences,
            nalgebra::Point2::new(cx, cy),
            focal_config,
        ) else {
            return UnknownFocalLocalization {
                result: LocalizationResult::failure(
                    LocalizationFailureReason::PoseEstimationFailed {
                        correspondence_count: correspondence_set.correspondences.len(),
                    },
                    correspondence_set.candidate_landmark_count,
                    correspondence_set.match_count,
                    correspondence_set.correspondences.len(),
                ),
                camera: None,
            };
        };
        let focal = report.estimate.focal_px;
        let camera = Camera::pinhole(query.camera.id, width, height, focal, focal, cx, cy);
        UnknownFocalLocalization {
            result: self.estimate_and_gate(&camera, correspondence_set, None),
            camera: Some(camera),
        }
    }

    /// Shared tail of both `run_localization` (appearance-global) and
    /// `localize_with_projection_window_and_descriptor_store`
    /// (projection-guided): run the configured `RobustPoseEstimator` over an
    /// already-built `CorrespondenceSet` and apply the quality gate. Kept as
    /// one function so PnP/gate behaviour cannot drift between the two
    /// correspondence-building strategies.
    fn estimate_and_gate(
        &self,
        camera: &Camera,
        correspondence_set: CorrespondenceSet,
        pose_prior: Option<&Pose>,
    ) -> LocalizationResult {
        let match_count = correspondence_set.match_count;
        let candidate_landmark_count = correspondence_set.candidate_landmark_count;
        let correspondence_count = correspondence_set.correspondences.len();

        let confidence_weights =
            correspondence_confidence_weights(&correspondence_set.correspondences);
        let pose_report = if pose_prior.is_some() {
            self.pose_estimator.estimate_with_pose_prior_and_weights(
                &correspondence_set.correspondences,
                camera,
                pose_prior,
                confidence_weights.as_deref(),
            )
        } else if let Some(weights) = confidence_weights.as_deref() {
            self.pose_estimator.estimate_with_weights(
                &correspondence_set.correspondences,
                camera,
                weights,
            )
        } else {
            self.pose_estimator
                .estimate(&correspondence_set.correspondences, camera)
        };

        let Some(report) = pose_report else {
            let result = LocalizationResult::failure(
                LocalizationFailureReason::PoseEstimationFailed {
                    correspondence_count,
                },
                candidate_landmark_count,
                match_count,
                correspondence_count,
            );
            if let Some(diagnostics) = self
                .pose_estimator
                .failure_diagnostics(&correspondence_set.correspondences, camera)
            {
                return result.with_pose_failure_diagnostics(diagnostics);
            }
            return result;
        };

        let inlier_query_indices = report
            .inliers
            .iter()
            .filter_map(|inlier| correspondence_set.query_indices.get(*inlier).copied())
            .collect::<Vec<_>>();
        let inlier_landmark_ids = report
            .inliers
            .iter()
            .filter_map(|inlier| correspondence_set.landmark_ids.get(*inlier).copied())
            .collect::<Vec<_>>();
        let inlier_confidences = report
            .inliers
            .iter()
            .filter_map(|inlier| {
                correspondence_set
                    .correspondences
                    .get(*inlier)
                    .map(|corr| corr.confidence)
            })
            .collect::<Vec<_>>();

        let result = LocalizationResult::success(LocalizationSuccess {
            pose: report.pose,
            candidate_landmark_count,
            match_count,
            correspondence_count,
            inliers: report.inliers,
            inlier_query_indices,
            inlier_landmark_ids,
            inlier_confidences,
            inlier_reprojection_errors: report.inlier_reprojection_errors,
            mean_reprojection_error: report.mean_reprojection_error,
            median_reprojection_error: report.median_reprojection_error,
            max_reprojection_error: report.max_reprojection_error,
        })
        .with_estimator_diagnostics(report.diagnostics);

        if passes_quality_gate(&result, &self.config) {
            result
        } else {
            result.rejected_by_quality_gate()
        }
    }
}

fn correspondence_confidence_weights(
    correspondences: &[visloc_vision::pnp::Correspondence2D3D],
) -> Option<Vec<f32>> {
    let weights = correspondences
        .iter()
        .map(|correspondence| {
            correspondence
                .confidence
                .filter(|confidence| confidence.is_finite() && *confidence > 0.0)
                // A missing signal is uniform evidence, per
                // `Correspondence2D3D`'s contract. In a mixed classical /
                // learned set it must not be turned into a zero-weight
                // correspondence merely because another match has a score.
                .unwrap_or(1.0)
        })
        .collect::<Vec<_>>();
    weights
        .iter()
        .zip(correspondences.iter())
        .any(|(weight, correspondence)| *weight > 0.0 && correspondence.confidence.is_some())
        .then_some(weights)
}

/// Returns true when rebuilding correspondences produced exactly the same
/// one-to-one query/landmark assignment as the current PnP inliers. Re-solving
/// an unchanged set is not a correspondence update; it only exposes the
/// tracker to another RANSAC/order-dependent pose sample and can accumulate
/// drift when repeated every frame.
fn same_inlier_assignment(
    query_indices: &[usize],
    landmark_ids: &[LandmarkId],
    estimated: &LocalizationResult,
) -> bool {
    let new_count = query_indices.len().min(landmark_ids.len());
    let old_count = estimated
        .inlier_query_indices
        .len()
        .min(estimated.inlier_landmark_ids.len());
    if new_count != old_count {
        return false;
    }
    let mut new_pairs = query_indices
        .iter()
        .copied()
        .zip(landmark_ids.iter().copied())
        .take(new_count)
        .collect::<Vec<_>>();
    let mut old_pairs = estimated
        .inlier_query_indices
        .iter()
        .copied()
        .zip(estimated.inlier_landmark_ids.iter().copied())
        .take(old_count)
        .collect::<Vec<_>>();
    new_pairs.sort_unstable();
    old_pairs.sort_unstable();
    new_pairs == old_pairs
}

impl<X, M, S, E> ImageLocalizer<X, LocalizationPipeline<M, S, E>>
where
    X: FeatureExtractor,
    M: Matcher + Clone,
    S: CandidateSelector + Clone,
    E: RobustPoseEstimator + Clone,
{
    pub fn localize_image(
        &self,
        image: &X::Image,
        camera: Camera,
        map: &VisualMap,
    ) -> Result<LocalizationResult, X::Error> {
        self.pipeline
            .localize_image_with_extractor(image, camera, map, &self.extractor)
    }

    pub fn localize_image_with_descriptor_store(
        &self,
        image: &X::Image,
        camera: Camera,
        map: &VisualMap,
        descriptor_store: &LandmarkDescriptorStore,
    ) -> Result<LocalizationResult, X::Error> {
        self.pipeline
            .localize_image_with_extractor_and_descriptor_store(
                image,
                camera,
                map,
                descriptor_store,
                &self.extractor,
            )
    }

    pub fn localize_image_with_provider<P2>(
        &self,
        image: &X::Image,
        camera: Camera,
        provider: &P2,
    ) -> Result<LocalizationResult, X::Error>
    where
        P2: MapProvider + DescriptorProvider,
    {
        self.pipeline.localize_image_with_extractor_and_provider(
            image,
            camera,
            provider,
            &self.extractor,
        )
    }

    pub fn localize_frame_image(
        &self,
        frame_id: FrameId,
        camera_id: CameraId,
        image: &X::Image,
        map: &VisualMap,
    ) -> Result<FrameLocalizationResult, X::Error> {
        self.pipeline.localize_frame_image_with_extractor(
            frame_id,
            camera_id,
            image,
            map,
            &self.extractor,
        )
    }

    pub fn localize_frame_image_with_descriptor_store(
        &self,
        frame_id: FrameId,
        camera_id: CameraId,
        image: &X::Image,
        map: &VisualMap,
        descriptor_store: &LandmarkDescriptorStore,
    ) -> Result<FrameLocalizationResult, X::Error> {
        self.pipeline
            .localize_frame_image_with_extractor_and_descriptor_store(
                frame_id,
                camera_id,
                image,
                map,
                descriptor_store,
                &self.extractor,
            )
    }

    pub fn localize_frame_image_with_provider<P2>(
        &self,
        frame_id: FrameId,
        camera_id: CameraId,
        image: &X::Image,
        provider: &P2,
    ) -> Result<FrameLocalizationResult, X::Error>
    where
        P2: MapProvider + DescriptorProvider,
    {
        self.pipeline
            .localize_frame_image_with_extractor_and_provider(
                frame_id,
                camera_id,
                image,
                provider,
                &self.extractor,
            )
    }
}

pub fn localize(query: QueryImage, map: VisualMap) -> LocalizationResult {
    LocalizationPipeline::<BruteForceMatcher, AllLandmarksSelector, LocalizationRansac>::default()
        .localize(&query, &map)
}

pub fn localize_frame(frame: Frame, map: VisualMap) -> LocalizationResult {
    LocalizationPipeline::<BruteForceMatcher, AllLandmarksSelector, LocalizationRansac>::default()
        .localize_frame(&frame, &map)
}

pub fn localize_frames(frames: Vec<Frame>, map: VisualMap) -> Vec<FrameLocalizationResult> {
    LocalizationPipeline::<BruteForceMatcher, AllLandmarksSelector, LocalizationRansac>::default()
        .localize_frames(&frames, &map)
}

pub fn localize_with_descriptor_store(
    query: QueryImage,
    map: VisualMap,
    descriptor_store: LandmarkDescriptorStore,
) -> LocalizationResult {
    LocalizationPipeline::<BruteForceMatcher, AllLandmarksSelector, LocalizationRansac>::default()
        .localize_with_descriptor_store(&query, &map, &descriptor_store)
}

pub fn localize_frame_with_descriptor_store(
    frame: Frame,
    map: VisualMap,
    descriptor_store: LandmarkDescriptorStore,
) -> LocalizationResult {
    LocalizationPipeline::<BruteForceMatcher, AllLandmarksSelector, LocalizationRansac>::default()
        .localize_frame_with_descriptor_store(&frame, &map, &descriptor_store)
}

pub fn localize_frames_with_descriptor_store(
    frames: Vec<Frame>,
    map: VisualMap,
    descriptor_store: LandmarkDescriptorStore,
) -> Vec<FrameLocalizationResult> {
    LocalizationPipeline::<BruteForceMatcher, AllLandmarksSelector, LocalizationRansac>::default()
        .localize_frames_with_descriptor_store(&frames, &map, &descriptor_store)
}

fn query_from_features(camera: Camera, features: FeatureSet) -> QueryImage {
    QueryImage {
        camera,
        keypoints: features.keypoints,
        descriptors: features.descriptors,
    }
}

const fn result_from_correspondence_error(error: CorrespondenceBuildError) -> LocalizationResult {
    match error {
        CorrespondenceBuildError::QueryFeatureShapeMismatch {
            keypoint_count,
            descriptor_count,
        } => LocalizationResult::failure(
            LocalizationFailureReason::QueryFeatureShapeMismatch {
                keypoint_count,
                descriptor_count,
            },
            0,
            0,
            0,
        ),
        CorrespondenceBuildError::NoCandidateLandmarks => {
            LocalizationResult::failure(LocalizationFailureReason::NoCandidateLandmarks, 0, 0, 0)
        }
        CorrespondenceBuildError::NoMapDescriptors {
            candidate_landmark_count,
        } => LocalizationResult::failure(
            LocalizationFailureReason::NoMapDescriptors,
            candidate_landmark_count,
            0,
            0,
        ),
        CorrespondenceBuildError::NoDescriptorMatches {
            candidate_landmark_count,
        } => LocalizationResult::failure(
            LocalizationFailureReason::NoDescriptorMatches,
            candidate_landmark_count,
            0,
            0,
        ),
        CorrespondenceBuildError::InvalidQueryLandmarkRatio => LocalizationResult::failure(
            LocalizationFailureReason::InvalidProjectionQueryLandmarkRatio,
            0,
            0,
            0,
        ),
    }
}

fn passes_quality_gate(result: &LocalizationResult, config: &LocalizationConfig) -> bool {
    if result.inlier_count < config.min_inliers {
        return false;
    }
    if result.inlier_ratio < config.min_inlier_ratio {
        return false;
    }
    if let Some(max_error) = config.max_mean_reprojection_error {
        if result.reprojection_error.unwrap_or(f64::INFINITY) > max_error {
            return false;
        }
    }
    if let Some(max_error) = config.max_median_reprojection_error {
        if result.median_reprojection_error.unwrap_or(f64::INFINITY) > max_error {
            return false;
        }
    }
    if let Some(max_error) = config.max_reprojection_error {
        if result.max_reprojection_error.unwrap_or(f64::INFINITY) > max_error {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod confidence_weight_tests {
    use super::*;
    use nalgebra::{Point2, Point3};
    use visloc_vision::pnp::Correspondence2D3D;

    fn correspondence(confidence: Option<f32>) -> Correspondence2D3D {
        Correspondence2D3D {
            point2d: Point2::origin(),
            point3d: Point3::new(0.0, 0.0, 1.0),
            confidence,
        }
    }

    #[test]
    fn mixed_confidence_keeps_classical_correspondences_uniform() {
        let correspondences = vec![correspondence(None), correspondence(Some(0.25))];
        assert_eq!(
            correspondence_confidence_weights(&correspondences),
            Some(vec![1.0, 0.25])
        );
    }

    #[test]
    fn all_classical_correspondences_keep_unweighted_path() {
        let correspondences = vec![correspondence(None), correspondence(None)];
        assert_eq!(correspondence_confidence_weights(&correspondences), None);
    }
}
