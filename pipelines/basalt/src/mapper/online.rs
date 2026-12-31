//! Online (incremental) wrapper around the offline `NfrMapper`.
//!
//! This module is additive only: it does not modify
//! `pipelines/basalt/src/mapper/{mod.rs,session.rs,features.rs,triangulation.rs}`,
//! which remain the pinned offline/parity path (see
//! `docs/basalt_online_mapper_design.md`). `OnlineNfrMapper` wraps a plain
//! [`NfrMapper`] and calls its existing public methods (`add_marg_data`,
//! `build_tracks`, `setup_opt`, `optimize`, `filter_outliers`,
//! `trajectory_tum`, ...) plus the same lower-level pure frontend functions
//! `session.rs` itself calls (`extract_mapper_features`,
//! `match_stereo_features`, `query_bow_candidates`, `match_temporal_stage`,
//! `match_temporal_ransac[_seeded]`) -- it adds new incremental entry points,
//! it does not change any existing one's behavior.
//!
//! Design basis: `docs/basalt_online_mapper_design.md` Sec3. Three rules
//! drive every method here:
//!
//! 1. **Never retain raw pixel buffers past the packet that produced them.**
//!    Phase A measurement showed `img_data` (retained `OfImageData`) is the
//!    dominant term in the offline mapper's 3-6 GB RSS (Sec1.2 of the design
//!    doc); `ingest_packet` extracts features for every eligible image in a
//!    packet and removes that image's raw buffer from `NfrMapper::img_data`
//!    in the same call.
//! 2. **Query each new keyframe against the BoW database exactly once**,
//!    instead of re-querying every already-processed key on every call the
//!    way batch `NfrMapper::match_all` does. `match_new_keyframe` calls the
//!    identical `query_bow_candidates`/`match_temporal_stage`/
//!    `match_temporal_ransac` sequence `match_all`'s inner loop body uses,
//!    scoped to one query. Because `query_bow_candidates` itself already
//!    restricts candidates to strictly older frame IDs, and this module only
//!    ever calls it for a key once every strictly-older key is already
//!    inserted, the accepted-pair set is identical to a batch call over the
//!    same packets (`tests::incremental_matches_equal_batch` below).
//! 3. **The final trajectory comes from the same optimization code path as
//!    the offline mapper.** `optimize_pass` is literally the tail of
//!    `NfrMapper::run_headless` (`build_tracks` -> `setup_opt` -> `optimize`
//!    -> `filter_outliers` -> `optimize`), called via the same public
//!    methods `run_headless` calls; `finalize` runs it one last time so the
//!    reported trajectory's last optimization is not distinguishable from
//!    the offline path's.

use std::collections::{BTreeSet, HashSet};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender};
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use nalgebra::{Matrix3, Point3, UnitQuaternion, Vector3};
use rayon::prelude::*;
use thiserror::Error;
use visloc_core::geometry::SE3;

use crate::{
    calibration::BasaltCalibration,
    contrast::LocalContrast,
    pyramid::{ImageError, RawU16Image},
    smoothing::GaussianSmoothing,
    vio::margdata::{MargData, OfImageData},
    ImuSample,
};

use crate::mapper::{
    features::{
        extract_mapper_features_with, match_stereo_features, match_temporal_ransac_rotation_prior,
        match_temporal_ransac_with_matches, mutual_descriptor_matches_fused, BowQueryCandidate,
        FeaturePipelineError, MapperImageFeatures, MapperImageId, MAPPING_QUALITY_LEVEL,
    },
    hamming_distance,
    session::{
        NfrMapper, NfrMapperError, NfrMapperFilterReport, NfrMapperHeadlessConfig,
        NfrMapperLandmarkDb, NfrMapperMatchData, NfrMapperOptimizeReport, NfrMapperResult,
    },
    FeatureTracks, GlobalBaConfig, GlobalBaOptimizerState, ImagePair, MapperConfig, MatchData,
    OfflineMapperConfig, RelativePoseFactor, TimeCamId,
};

/// Diagnostic-only fine-grained stage trace, gated by the
/// `BASALT_ONLINE_MAPPER_TRACE` environment variable so it costs nothing
/// (beyond one `OnceLock` read) on every production call site. Added while
/// investigating a `--pipeline` mapper-thread stall (see
/// `docs/basalt_online_mapper_pipelined_stall.md` if present, or the fix
/// commit that introduced this): the per-packet counters in
/// [`OnlineIngestReport`] only ever surface *after* a whole `ingest_packet`
/// call returns, which gives no visibility into which sub-stage a hung call
/// is stuck in. Kept permanently since it is zero-cost when unset and cheap
/// to reach for the next time a live run needs the same visibility.
fn mapper_trace_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("BASALT_ONLINE_MAPPER_TRACE").is_some())
}

/// `BASALT_ONLINE_MAPPER_LOOP_LOG`: one `[loop]` line on stderr per loop
/// candidate that reaches the pose gates in `match_new_keyframe` (accepted or
/// rejected), with its geometry against the current map. Zero-cost when unset.
fn loop_log_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("BASALT_ONLINE_MAPPER_LOOP_LOG").is_some())
}

macro_rules! mapper_trace {
    ($($arg:tt)*) => {
        if mapper_trace_enabled() {
            eprintln!("[mapper-trace] {}", format!($($arg)*));
        }
    };
}

/// Errors raised by the online mapper's incremental entry points.
#[derive(Debug, Error)]
pub enum OnlineMapperError {
    #[error("online mapper requires calibration")]
    MissingCalibration,
    #[error("packet ingest failed: {0:?}")]
    Ingest(NfrMapperError),
    #[error("mapper calibration has no camera {camera_id} for image {timestamp_ns}")]
    MissingCamera { timestamp_ns: i64, camera_id: u16 },
    #[error("raw mapper image {timestamp_ns}/{camera_id} is invalid: {source}")]
    Image {
        timestamp_ns: i64,
        camera_id: u16,
        #[source]
        source: ImageError,
    },
    #[error("mapper feature extraction failed for image {timestamp_ns}/{camera_id}: {source}")]
    Extraction {
        timestamp_ns: i64,
        camera_id: u16,
        #[source]
        source: FeaturePipelineError,
    },
    #[error("stereo essential computation failed for timestamp {timestamp_ns}: {source}")]
    Stereo {
        timestamp_ns: i64,
        #[source]
        source: FeaturePipelineError,
    },
}

/// Policy knobs for the online mapper's background optimization trigger.
///
/// A full warm-started global optimize is superlinear in pose/landmark
/// count (dense pose-pose Hessian, `mod.rs::linearize_vision`), so running
/// one at full iteration count on every `optimize_every_k` keyframes is
/// itself superlinear in total sequence length. The periodic trigger below
/// is deliberately cheap: a small `periodic_iterations` budget, a large
/// `optimize_every_k`, and only the final pass at channel close
/// ([`OnlineNfrMapper::finalize`]) runs the full unbounded
/// `headless.num_opt_iter` budget -- literally `run_headless`'s tail, not a
/// capped approximation of it.
#[derive(Debug, Clone)]
pub struct OnlineMapperConfig {
    /// Full sorted raw IMU stream, used only when `imu_preintegration_weight > 0.0`.
    /// Empty by default; no sample copies or scans when unused.
    pub imu_samples: Arc<[ImuSample]>,
    /// Scalar weight for preintegrated-IMU factors between consecutive keyframes.
    /// <= 0.0 (the default) disables retention, keyframe scans and IMU integration.
    pub imu_preintegration_weight: f64,
    /// Scalar weight for the joint visual-inertial global BA (`mapper::imu_ba`):
    /// preintegrated-IMU relative-state factors and bias random-walk factors
    /// between consecutive keyframes, solved *jointly* with pose (full
    /// 15-dof-per-keyframe navigation state), gravity fixed in world. This is
    /// a different, more expensive lever than `imu_preintegration_weight`
    /// (which folds a *frozen*-velocity IMU delta into the existing pose-only
    /// solver as a plain relative-pose factor); see
    /// `docs/vi_slam_global_consistency_plan.md` section 1.8 for why the
    /// frozen-velocity variants could not move MH_04/MH_05. `<= 0.0` (the
    /// default) disables it -- no raw-delta retention, no extra
    /// linearization, and `optimize_pass`/`spawn_background_optimize` keep
    /// calling the unmodified pose-only `NfrMapper::optimize` path.
    pub joint_vi_ba_weight: f64,
    /// Run a periodic `build_tracks -> setup_opt -> optimize ->
    /// filter -> optimize` pass (capped at `periodic_iterations` LM
    /// iterations per `optimize` call) after this many newly accepted
    /// keyframes.
    pub optimize_every_k: usize,
    /// LM iteration budget for each *periodic* optimize call (both the
    /// pre-filter and post-filter `optimize` calls in one pass). Kept small
    /// (default 4) because the periodic trigger's job is to keep the map
    /// roughly consistent between loop events, not to fully converge every
    /// time -- full convergence happens once, in `finalize`, which uses
    /// `headless.num_opt_iter` instead.
    pub periodic_iterations: usize,
    /// An accepted temporal match pair whose two frame IDs differ by more
    /// than this many keyframes is classified as a loop closure (reported
    /// via `OnlineIngestReport::accepted_loop_pair_count`) and, like every
    /// accepted pair, is immediately in `feature_matches`. It does *not*
    /// force its own optimize trigger: the rate limit in `ingest_packet`
    /// (see `last_optimize_started_at`'s field doc) picks it up whenever
    /// the next `optimize_every_k`-or-cooldown trigger fires, so a
    /// loop-rich revisited segment cannot make every single packet start
    /// its own background job.
    pub loop_gap_keyframes: u64,
    /// Whether a match pair classified as a loop (rank gap >
    /// `loop_gap_keyframes`) is inserted into `feature_matches`/`build_tracks`.
    ///
    /// Default **on** (matches the pin). Turning it off is a diagnostic /
    /// robustness control: on V2_03 with the default VIO keyframe spacing and a
    /// short `optimize_every_k`, a single loop match was measured to drive the
    /// global BA into a catastrophic pose excursion (see the keyframe-density
    /// section in `work/vi_slam_lean_margdata_lm_speedup_20260920.md`).
    pub loop_matching: bool,
    /// Maximum angular disagreement (degrees) between a loop match's two-view
    /// RANSAC rotation and the current pose-graph relative rotation before the
    /// loop match is discarded (not inserted into `feature_matches`, so it
    /// cannot corrupt `build_tracks`/BA). The two-view rotation is metric and
    /// reliable even when translation has drifted, so a large disagreement
    /// indicates a false loop (repeated structure). `180` disables the gate.
    ///
    /// This is the map-safety gate: unlike `loop_closure_max_rotation_error_deg`
    /// (which only gates the optional extra factor), this gates the loop
    /// *match itself*, which always feeds the global problem. A single
    /// ungated false loop was measured to destroy the V2_03 estimate.
    pub loop_match_max_rotation_error_deg: f64,
    /// Minimum path length (metres, along the current map's keyframe poses)
    /// between the two keyframes of a loop match. A pair past the
    /// `loop_gap_keyframes` rank gap but closer than this along the path is
    /// discarded (`reject-short`) instead of being inserted as a loop.
    ///
    /// On long, straight forest trails (FoMo magenta) a forward camera keeps
    /// seeing the same trail 30+ keyframes later; with loose BoW thresholds
    /// hundreds of such near-sequential pairs (median 26 m apart) were
    /// accepted as loops. They add no global information, pull in local
    /// drift, and slow down the global optimisation. `0` (the default) disables the gate.
    pub loop_min_travelled_m: f64,
    /// Reject a loop match whose two keyframes are farther apart in the
    /// current map than `loop_max_map_distance_m +
    /// loop_max_map_distance_per_m * travelled` (`reject-far`), where
    /// `travelled` is the map path length between them.
    ///
    /// Repetitive structure passes the appearance and RANSAC checks. In
    /// the 4Seasons parking garage, the bays and pillars of one floor match
    /// another floor's or a neighbouring bay's. 198 of 1584 accepted loops
    /// joined keyframes more than 5 m apart in the ground truth, and they
    /// lay 9.5 m apart in the map (median) against 1.7 m for the true ones.
    /// `0` for both (the default) disables the gate.
    pub loop_max_map_distance_m: f64,
    /// Allowed drift per metre travelled, added to
    /// [`Self::loop_max_map_distance_m`].
    pub loop_max_map_distance_per_m: f64,
    /// Verify each candidate pair with a 2-point, translation-only RANSAC
    /// whose rotation is the pair's relative camera rotation in the current
    /// map (`match_temporal_ransac_rotation_prior`), and fall back to the
    /// 5-point solver when that finds too few inliers.
    ///
    /// In low-parallax forward motion (the 4Seasons parking garage) the
    /// 5-point solver mistakes forward motion for sideways motion plus a few
    /// degrees of yaw (5.3 degrees median disagreement with the map, against
    /// 0.7 on EuRoC), while the VIO's relative rotation is within 0.5 degrees
    /// of the ground truth. Default off.
    pub rotation_prior_ransac: bool,
    /// Before each optimize pass, drop feature tracks whose observations do
    /// not meet at one point under the keyframes' first VIO poses: a track
    /// is triangulated from its rays, and dropped when any ray misses the
    /// point by more than this many degrees (`drop_tracks_inconsistent_with_poses`).
    ///
    /// Repetitive texture can join observations of different physical
    /// points into one track. On the 4Seasons parking garage's perforated
    /// facade, loop matches pass RANSAC (they lie on the epipolar lines),
    /// and 36-40% of the map's tracks then mix observations that point
    /// away from each other (ray residual near 180 degrees under both the
    /// ground truth and the VIO). The map bends to fit them, so the
    /// post-optimization outlier filter no longer sees them. `0` (the
    /// default) disables the check.
    pub track_check_max_residual_deg: f64,
    /// Metric check of loop matches against the map, from stereo depth:
    /// the loop's inlier matches that have a stereo point in both keyframes
    /// give a 3D-3D relative pose (RANSAC + Kabsch, `loop_metric_offset`),
    /// and the loop is rejected (`reject-metric`) when its translation
    /// differs from the map's relative camera pose by more than
    /// `loop_metric_check_max_m + loop_metric_check_per_m * travelled`.
    ///
    /// Look-alike places (parking bays 2.5 m apart, the same spot one floor
    /// up) match in appearance and pass the two-view epipolar check: the
    /// 4Seasons parking garage's facade pattern repeats along the epipolar
    /// lines. Their metric pose, however, is off from the map's by the
    /// distance between the look-alikes, while a true revisit's is off only
    /// by the VIO's drift. Loops without enough stereo points (mono rigs)
    /// are not checked. `0` for both (the default) disables the check.
    pub loop_metric_check_max_m: f64,
    /// Allowed drift per metre travelled, added to
    /// [`Self::loop_metric_check_max_m`].
    pub loop_metric_check_per_m: f64,
    /// With the metric check on, also reject loops it cannot check (fewer
    /// than 8 inliers with a stereo point on both sides): `reject-unverified`.
    pub loop_metric_check_strict: bool,
    /// Point-by-point check of loop matches against stereo depth: each
    /// keyframe's stereo points (up to [`POINTWISE_MAX_DEPTH_M`]) are
    /// projected into the other keyframe with a relative pose fitted to
    /// them (RANSAC from the map's relative rotation, then Gauss-Newton),
    /// and a match is kept only when its point lands within this many
    /// degrees of its observed ray (`loop_pointwise_matches`). Matches
    /// without a stereo point on either side are dropped. A loop left with
    /// fewer than `loop_pointwise_min_matches` matches is rejected
    /// (`reject-pointwise`).
    ///
    /// The two-view RANSAC only tests the epipolar constraint, and a
    /// repeating pattern lies along the epipolar lines (the 4Seasons parking
    /// garage's facade): a match one period off passes it even between two
    /// views of the same place, and joins different points into one track.
    /// With the stereo depth, such a match projects one period away from its
    /// observation. `0` (the default) disables the check.
    pub loop_pointwise_check_deg: f64,
    /// Matches a loop must keep after [`Self::loop_pointwise_check_deg`].
    pub loop_pointwise_min_matches: usize,
    /// Map with cam0 only: the other cameras' images are not ingested and
    /// no cam0/cam1 stereo match is made, as for a mono rig.  For rigs whose
    /// cameras do not form a stereo pair, e.g. RGB + thermal: their
    /// "stereo" matches and cross-camera loop matches would be wrong.
    /// `false` (the default) maps every camera.
    pub cam0_only: bool,
    /// Reproducible scheduling for evaluation: a background optimize is
    /// joined (blocking) at the start of the next packet instead of being
    /// merged whenever it happens to finish, and the wall-clock cooldown
    /// between optimizes is skipped. The mapper's output then depends only
    /// on the packet stream, not on thread timing or machine load. The VIO
    /// thread may wait on a full channel more often. `false` (the default)
    /// keeps the real-time behaviour.
    pub deterministic: bool,
    /// Wall-clock wait between periodic optimizes, as a multiple of the
    /// last optimize's duration (measured from its start). `2.0` (the
    /// default) keeps the mapper idle for about half the time; `0.0`
    /// starts the next optimize as soon as the previous one is merged.
    /// Ignored under `deterministic`.
    pub optimize_cooldown_factor: f64,
    /// Carry each merged optimize's correction to the keyframes it did not
    /// see. A background optimize corrects only the keyframes in its
    /// snapshot; keyframes ingested while it ran (and every later one) keep
    /// the VIO's raw pose, so the map has a step at the snapshot boundary
    /// that grows with the optimize's run time. With this set, the newest
    /// snapshot keyframe's correction `T_map_vio = T_merged * T_raw^-1` is
    /// applied to those keyframes at the merge and to every keyframe pose
    /// ingested after it. `false` (the default) keeps the raw poses.
    pub propagate_merge_correction: bool,
    /// Fixed base seed for loop/temporal RANSAC when the caller passes none:
    /// each image pair gets its own seed derived from it and the pair's
    /// ids. `None` (the default) seeds every RANSAC from the wall clock.
    pub ransac_seed: Option<u32>,
    /// Candidates considered per new keyframe query in
    /// `match_new_keyframe`, i.e. the `num_results` truncation passed to
    /// `query_bow_candidates` -- independent of (and by default smaller
    /// than) `OfflineMapperConfig::match_window` (30), which batch
    /// `NfrMapper::match_all` still uses unchanged. This is a genuine
    /// semantic difference from the offline/batch path, not merely a
    /// performance tweak: RANSAC (bounded by this many attempts per query)
    /// dominated match_new_keyframe's cost on a real MH_01 run (up to
    /// ~2.7s/packet at match_window=30, well above the real-time budget a
    /// live VIO stream needs from the mapper), and a query's true loop/
    /// temporal-continuation candidates are almost always within its
    /// highest-scoring few. `tests::inverted_index_candidates_equal_full_scan`
    /// and `tests::incremental_matches_equal_batch` compare against a batch
    /// call truncated to this same value, not the offline default, so
    /// exactness is still proven at whatever `k` is configured -- just not
    /// against the *offline mapper's own* candidate count.
    pub match_top_k: usize,
    /// Also match each new image with the same camera's image in this many
    /// preceding keyframes, whatever their BoW score.
    ///
    /// The candidates above are chosen by appearance alone, and one whose
    /// score is at most `frames_to_match_threshold` (0.04) is skipped. Where
    /// the texture is dense and repetitive (bricks, racks, gravel), the
    /// score between consecutive keyframes falls to 0.02-0.04 although they
    /// share 100-200 inliers, so their match is dropped, no track reaches
    /// `min_track_length`, and the saved map has no landmarks there.
    /// These pairs still have to pass the descriptor match count and the
    /// two-view RANSAC. `0` (the default) matches BoW candidates only.
    pub match_recent_keyframes: usize,
    /// Knobs `NfrMapper::run_headless` uses for `finalize`'s pass
    /// (`num_opt_iter`, `outlier_threshold`, `min_num_obs`,
    /// `temporal_seed`); `num_opt_iter` is unused by the periodic trigger,
    /// which uses `periodic_iterations` instead. Production runs use
    /// `temporal_seed: None`, exactly like the offline mapper's default
    /// `run_headless` call; tests use a fixed seed for determinism.
    pub headless: NfrMapperHeadlessConfig,
    /// L1 projection re-observation: for each new keyframe, project the
    /// persistent landmark map (surfaced by `merge_background_result`) into
    /// the new keyframe's image using the current pose and add descriptor
    /// matches found within `projection_search_radius_px`. This is the
    /// ORB-SLAM3-style local-map association that keeps map points alive
    /// across many keyframes; without it tracks die after a few keyframes
    /// (median 9 observations on MH_04).
    ///
    /// Default **off**: this adds matches beyond the batch `match_all`
    /// candidate set, so `tests::incremental_matches_equal_batch` (and the
    /// byte-exact online/batch contract) only hold when it is disabled.
    pub projection_rematch: bool,
    /// Pixel radius of the projection search window. A candidate landmark's
    /// projected pixel must fall within this radius of the matched keypoint.
    pub projection_search_radius_px: f64,
    /// Maximum Hamming distance accepted for a projection descriptor match.
    pub projection_max_hamming: u32,
    /// Only consider landmarks hosted by keyframes within this many
    /// keyframe-ranks of the query (a cheap covisibility proxy). Bounds the
    /// per-keyframe projection cost as the map grows.
    pub projection_host_window: u64,
    /// Incremental local mapping: after each new keyframe is matched and
    /// before projection re-observation, triangulate new landmarks from the
    /// just-accepted pairs and append re-observations to existing landmarks
    /// (`NfrMapper::local_map_new_keyframes`). This keeps the live `lmdb`
    /// populated between optimize merges so projection can link a new keyframe
    /// to older landmarks.
    ///
    /// Default **off** for the same byte-exactness reason as
    /// `projection_rematch`.
    pub incremental_local_mapping: bool,
    /// Loop-closure relative-pose factors: when a newly accepted match is
    /// classified as a loop (`keyframe_rank` gap > `loop_gap_keyframes`),
    /// recover its metric SE3 from the map landmarks observed in both
    /// keyframes and append it as a `RelativePoseFactor`. This is the
    /// constraint that kills long-horizon drift (see the full-sequence MH_04
    /// diagnosis in `work/vi_slam_lean_margdata_lm_speedup_20260920.md`).
    ///
    /// Default **off**; opt-in until the byte-exactness A/B is re-baselined.
    pub loop_closure_factors: bool,
    /// Keep each accepted loop's relative pose, fitted rigidly to the two
    /// keyframes' stereo points (at least `pose_graph_min_points` agreeing),
    /// for the 4-DoF pose graph ([`OnlineNfrMapper::solve_pose_graph`]).
    /// Default **off**.
    pub pose_graph_loops: bool,
    /// Stereo points a loop's rigid fit needs to enter the pose graph.
    pub pose_graph_min_points: usize,
    /// Farthest stereo point (m) a loop's rigid fit for the pose graph
    /// uses. The default suits rooms; a camera flying 10-30 m over a street
    /// sees few points that near and needs a longer reach.
    pub pose_graph_max_depth_m: f64,
    /// When positive, a loop's relative pose for the pose graph is fitted
    /// to the angles between each stereo point and its ray in the other
    /// keyframe (inliers within this many degrees) rather than rigidly to
    /// the two keyframes' points: far points' depth errors hardly move the
    /// angles, so it holds where the points are tens of metres away.
    pub pose_graph_pointwise_deg: f64,
    /// Minimum number of 3D-3D correspondences required before a loop factor is
    /// accepted. Guards against fitting a relative pose from a handful of
    /// outliers.
    pub loop_closure_min_correspondences: usize,
    /// Scalar weight multiplied into the loop factor's information matrix.
    pub loop_closure_weight: f64,
    /// Maximum angular disagreement (degrees) between a loop's two-view RANSAC
    /// rotation and the current VIO relative rotation for the loop to be
    /// trusted. Genuine loops can have large *translation* drift but the
    /// relative rotation estimate is robust, so a large rotation disagreement
    /// indicates a false loop (repeated structure) and the loop factor is
    /// dropped. `loop_closure_factors` must be enabled.
    pub loop_closure_max_rotation_error_deg: f64,
    /// Maximum median angular residual (degrees) for the map-based metric loop
    /// translation solve before the loop is rejected as geometrically
    /// inconsistent.
    pub loop_closure_max_metric_residual_deg: f64,
    /// Covisibility local-BA window size in keyframes (0 disables). When
    /// non-zero, `optimize_pass` runs a local windowed BA around the newest
    /// keyframe after the global steps, cheaply refining the active part of the
    /// map between global merges.
    pub local_ba_window: usize,
    /// LM iteration budget for the local windowed BA.
    pub local_ba_iterations: usize,
    /// Equalize each keyframe image's local contrast before ORB detection
    /// and description (`crate::contrast`), for maps that must localize
    /// images taken under other lighting. `None` (the default) extracts from
    /// the raw image. The VIO always tracks the raw images.
    pub local_contrast: Option<LocalContrast>,
    /// Blur each keyframe image (after `local_contrast`) before ORB
    /// detection and description (`crate::smoothing`), for grainy images
    /// whose noise ORB's pixel comparisons would pick up. `None` (the
    /// default) extracts from the image as is.
    pub feature_smoothing: Option<GaussianSmoothing>,
    /// The ORB detector's quality level
    /// (`features::detect_keypoints_mapping_with`); `None` (the default) is
    /// upstream's 0.01. Lower keeps weak texture next to strong corners.
    pub feature_quality_level: Option<f32>,
}

impl Default for OnlineMapperConfig {
    fn default() -> Self {
        Self {
            imu_samples: Arc::from([]),
            imu_preintegration_weight: 0.0,
            joint_vi_ba_weight: 0.0,
            optimize_every_k: 100,
            periodic_iterations: 4,
            loop_gap_keyframes: 30,
            loop_matching: true,
            loop_match_max_rotation_error_deg: 30.0,
            loop_min_travelled_m: 0.0,
            loop_max_map_distance_m: 0.0,
            loop_max_map_distance_per_m: 0.0,
            rotation_prior_ransac: false,
            track_check_max_residual_deg: 0.0,
            loop_metric_check_max_m: 0.0,
            loop_metric_check_per_m: 0.0,
            loop_metric_check_strict: false,
            loop_pointwise_check_deg: 0.0,
            loop_pointwise_min_matches: 15,
            cam0_only: false,
            deterministic: false,
            optimize_cooldown_factor: 2.0,
            propagate_merge_correction: false,
            ransac_seed: None,
            match_top_k: 5,
            match_recent_keyframes: 0,
            headless: NfrMapperHeadlessConfig::default(),
            projection_rematch: false,
            projection_search_radius_px: 12.0,
            projection_max_hamming: 70,
            projection_host_window: 20,
            incremental_local_mapping: false,
            loop_closure_factors: false,
            pose_graph_loops: false,
            pose_graph_min_points: 12,
            pose_graph_max_depth_m: STEREO_POINT_MAX_DEPTH_M,
            pose_graph_pointwise_deg: 0.0,
            loop_closure_min_correspondences: 10,
            loop_closure_weight: 1.0,
            loop_closure_max_rotation_error_deg: 180.0,
            loop_closure_max_metric_residual_deg: 5.0,
            local_ba_window: 0,
            local_ba_iterations: 4,
            local_contrast: None,
            feature_smoothing: None,
            feature_quality_level: None,
        }
    }
}

/// Per-packet counters returned by [`OnlineNfrMapper::ingest_packet`], used
/// by the online demo's stats/RTF/lag reporting and by the exactness tests.
#[derive(Debug, Clone, Copy, Default)]
pub struct OnlineIngestReport {
    pub processed_timestamp_count: usize,
    pub skipped_ineligible_timestamp_count: usize,
    pub new_key_count: usize,
    pub detect_seconds: f64,
    pub stereo_seconds: f64,
    pub match_seconds: f64,
    pub accepted_temporal_pair_count: usize,
    pub accepted_loop_pair_count: usize,
    /// A new background optimize job was *started* this packet (see
    /// [`BackgroundOptimizeBreakdown`] -- ingestion is not blocked by it;
    /// its result is merged, and reported via `optimize_merge`, on a later
    /// packet once the background thread finishes).
    pub optimize_triggered: bool,
    /// A previously started background optimize job *finished and was
    /// merged* into the live mapper state during this packet's call. `None`
    /// on every packet where no job happened to complete.
    pub optimize_merge: Option<BackgroundOptimizeBreakdown>,
    /// Bytes retained in `NfrMapper::img_data` immediately after this call
    /// returns. Phase A identified this field as the dominant term in the
    /// offline mapper's RSS; the online demo asserts this stays ~0 (only
    /// non-zero when a packet's images are not yet pose-eligible, which is
    /// not expected on a live VIO stream since a packet's own frame poses
    /// are installed by `add_marg_data` before this method runs).
    pub retained_image_bytes: usize,
}

/// Per-stage timing for one completed background optimize job (see rule 3
/// in [`OnlineNfrMapper`]'s trigger policy): where a periodic pass's wall
/// time actually goes. `build_tracks`/`setup_opt` are full rebuilds over the
/// whole accumulated match/track graph on every call (Sec2 of the design
/// doc -- there is no incremental union-find/triangulation port), so their
/// cost grows with total sequence length regardless of the LM iteration
/// cap; `optimize1`/`optimize2` are bounded by `periodic_iterations`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BackgroundOptimizeBreakdown {
    pub build_tracks_seconds: f64,
    pub setup_opt_seconds: f64,
    pub optimize1_seconds: f64,
    pub filter_seconds: f64,
    pub optimize2_seconds: f64,
    pub total_seconds: f64,
}

/// Result of the final `optimize_pass` run when the ingest channel closes.
#[derive(Debug, Clone, PartialEq)]
pub struct OnlineFinalReport {
    pub first_optimize: NfrMapperOptimizeReport,
    pub filter: NfrMapperFilterReport,
    pub second_optimize: NfrMapperOptimizeReport,
    pub result: NfrMapperResult,
    pub trajectory_tum: String,
}

/// Incremental wrapper around [`NfrMapper`]. See the module documentation
/// for the design rationale.
pub struct OnlineNfrMapper {
    mapper: NfrMapper,
    /// Each keyframe's pose as the VIO first delivered it (`T_w_i`), before
    /// any optimize pass moved it: the reference for
    /// [`OnlineMapperConfig::track_check_max_residual_deg`].
    reference_poses: std::collections::BTreeMap<u64, SE3>,
    /// Accepted loops' relative poses, under `pose_graph_loops`.
    pose_graph_edges: Vec<crate::mapper_pose_graph::LoopEdge>,
    /// `T_map_vio` of the last merged optimize, applied to newly ingested
    /// keyframe poses under
    /// [`OnlineMapperConfig::propagate_merge_correction`].
    map_from_vio: Option<SE3>,
    config: OnlineMapperConfig,
    last_imu_factor_keyframe: Option<u64>,
    // Cumulative history; poses are looked up afresh at each optimize pass.
    imu_pairs: Vec<(u64, u64, crate::mapper::imu_factor::CorrectedDelta)>,
    /// Same cadence/bookkeeping as `last_imu_factor_keyframe`/`imu_pairs`,
    /// but for the joint VI-BA solver: retains the *raw* preintegrated delta
    /// (bias Jacobians + covariance) instead of `imu_pairs`'s already
    /// bias-corrected, covariance-free `CorrectedDelta`, since the joint
    /// solver relinearizes around the current bias estimate at every LM
    /// iteration (see `mapper::imu_ba`). Independent of `imu_pairs`/
    /// `imu_preintegration_weight`: the two features are gated by separate
    /// config knobs and can be enabled independently (though only one is
    /// meant to be on at a time in practice).
    last_imu_ba_factor_keyframe: Option<u64>,
    imu_ba_pairs: Vec<(u64, u64, crate::imu::ImuPreintegratedDelta)>,
    keyframes_since_optimize: usize,
    total_accepted_loops: usize,
    total_optimize_passes: usize,
    /// Assigns each distinct `frame_id` a small monotonically increasing
    /// rank the first time an image for it is detected. `TimeCamId::frame_id`
    /// is the VIO's raw per-frame index (every processed frame, not just
    /// keyframes -- see `vio/margdata.rs`'s `OfImageData::frame_id` doc), so
    /// a fixed *frame_id* gap is not a stable proxy for "how many keyframes
    /// apart": consecutive mapper keyframes can already differ by dozens of
    /// raw frame IDs. `loop_gap_keyframes` in [`OnlineMapperConfig`] is
    /// compared against this rank gap instead.
    keyframe_rank: std::collections::BTreeMap<u64, u64>,
    next_keyframe_rank: u64,
    /// Inverted HashBoW index: hash bucket -> images whose `bow_vector`
    /// contains that hash. `query_bow_candidates` (batch `match_all`'s own
    /// primitive) only ever scores a database image as a candidate when it
    /// shares at least one hash bucket with the query (`shared` in its
    /// source); every other database image is skipped regardless of the
    /// database's size. So querying only `hash_index`'s union of
    /// hash-bucket members for the query's own hashes -- instead of every
    /// detected image -- is an *exact* reduction of the candidate set
    /// `query_bow_candidates` scans, not an approximation: see
    /// `tests::inverted_index_candidates_equal_full_scan` below.
    ///
    /// Each posting also carries that image's weight for the hash, so a
    /// query's scores are accumulated from the postings alone
    /// (`bow_candidates_via_index`), without searching every candidate's
    /// `bow_vector`.
    hash_index: std::collections::BTreeMap<u32, std::collections::BTreeMap<TimeCamId, f64>>,
    /// At most one background optimize job in flight at a time (rule 3):
    /// `ingest_packet` never blocks on it, but also never starts a second
    /// one while the first is still running, so the mapper thread's own
    /// ingestion work (detect/stereo/match, all cheap) is what determines
    /// whether the mapper keeps up with the VIO, not a growing backlog of
    /// stacked optimize jobs.
    pending_optimizer: Option<JoinHandle<BackgroundOptimizeResult>>,
    /// When the currently-pending (or most recently completed) job started,
    /// and how long the most recently *completed* one took. Used by the
    /// trigger's rate limit: don't start another job until at least
    /// `last_optimize_duration * 2` has elapsed since the last one started,
    /// even if loop pairs keep arriving in the meantime (they still get
    /// recorded as accepted match-graph factors immediately; they just
    /// don't each force their own optimize job the way the first cut of
    /// this trigger policy did -- confirmed by an MH_01 run where a
    /// loop-rich revisited corridor made `optimize_triggered` fire on
    /// nearly every packet, each costing 80-130s, because every single
    /// accepted loop pair triggered its own full rebuild).
    last_optimize_started_at: Option<Instant>,
    last_optimize_duration: Duration,
    total_optimize_triggers: usize,
    /// Accepted loop pairs (image pairs, query first) collected by
    /// `match_new_keyframe`. Loop factors are **re-derived from the current
    /// map** in `optimize_pass` after every `setup_opt`, so they must not be
    /// appended to the persistent `NfrMapper::factors` (which accumulates VIO
    /// marginalization factors by design). Keeping the pairs here lets the
    /// background clone rebuild a fresh, map-consistent loop factor set each
    /// merge.
    loop_pairs: BTreeSet<ImagePair>,
}

/// Owned inputs/outputs of one background optimize job (rule 3). Computed
/// entirely on a clone of the mapper state taken at trigger time -- the
/// live `NfrMapper` (and therefore `ingest_packet`) is never touched while
/// this runs.
struct BackgroundOptimizeResult {
    poses: std::collections::BTreeMap<u64, SE3>,
    optimizer_state: GlobalBaOptimizerState,
    /// Persistent track graph and landmark database produced by this job's
    /// `build_tracks` + `setup_opt` + `filter_outliers` sequence.  Before this
    /// was carried back, the live mapper's `feature_tracks`/`lmdb` stayed
    /// empty for the whole run (they are only otherwise populated by
    /// `finalize`'s live `optimize_pass`), so there was no persistent map for
    /// projection-based re-observation to use.
    feature_tracks: FeatureTracks,
    lmdb: NfrMapperLandmarkDb,
    /// Joint-VI-BA-refined velocity/gyro-bias/accel-bias, carried back the
    /// same way `poses` is. Empty (and ignored by `merge_background_result`)
    /// whenever the joint solver did not run this pass.
    velocities: std::collections::BTreeMap<u64, Vector3<f64>>,
    gyro_biases: std::collections::BTreeMap<u64, Vector3<f64>>,
    accel_biases: std::collections::BTreeMap<u64, Vector3<f64>>,
    breakdown: BackgroundOptimizeBreakdown,
}

impl OnlineNfrMapper {
    pub fn new(
        mapper_config: MapperConfig,
        calibration: BasaltCalibration,
        feature_config: OfflineMapperConfig,
        optimize_config: GlobalBaConfig,
        config: OnlineMapperConfig,
    ) -> Self {
        let mut mapper = NfrMapper::with_calibration(mapper_config, calibration);
        mapper.set_feature_config(feature_config);
        mapper.set_optimize_config(optimize_config);
        Self {
            mapper,
            config,
            last_imu_factor_keyframe: None,
            imu_pairs: Vec::new(),
            last_imu_ba_factor_keyframe: None,
            imu_ba_pairs: Vec::new(),
            keyframes_since_optimize: 0,
            total_accepted_loops: 0,
            total_optimize_passes: 0,
            keyframe_rank: std::collections::BTreeMap::new(),
            next_keyframe_rank: 0,
            reference_poses: std::collections::BTreeMap::new(),
            pose_graph_edges: Vec::new(),
            map_from_vio: None,
            hash_index: std::collections::BTreeMap::new(),
            pending_optimizer: None,
            last_optimize_started_at: None,
            last_optimize_duration: Duration::ZERO,
            total_optimize_triggers: 0,
            loop_pairs: BTreeSet::new(),
        }
    }

    pub const fn total_optimize_triggers(&self) -> usize {
        self.total_optimize_triggers
    }

    pub const fn total_accepted_loops(&self) -> usize {
        self.total_accepted_loops
    }

    pub const fn total_optimize_passes(&self) -> usize {
        self.total_optimize_passes
    }

    /// Bytes currently retained in the wrapped mapper's raw-image map. Should
    /// be ~0 after every [`Self::ingest_packet`] call on a live stream (see
    /// [`OnlineIngestReport::retained_image_bytes`]).
    pub fn retained_image_bytes(&self) -> usize {
        self.mapper
            .img_data
            .values()
            .flatten()
            .map(|image| image.data.len() * 2)
            .sum()
    }

    /// Direct access to the wrapped mapper, e.g. for `trajectory_tum`/
    /// `result` mid-run diagnostics. Prefer [`Self::finalize`] for the
    /// end-of-sequence output.
    pub const fn inner(&self) -> &NfrMapper {
        &self.mapper
    }

    /// Ingest one MargData packet: `add_marg_data`, then incremental
    /// detect/stereo/BoW-match for exactly the images this packet
    /// introduced, then (if the trigger policy fires) a periodic
    /// optimization pass. `seed` is `None` in production (matching
    /// `NfrMapper::match_all`'s wall-clock RANSAC seed) and `Some` only for
    /// deterministic tests. With a `None` seed,
    /// [`OnlineMapperConfig::ransac_seed`] (or, under `deterministic`,
    /// [`DETERMINISTIC_RANSAC_SEED`]) seeds each image pair separately.
    pub fn ingest_packet(
        &mut self,
        data: &mut MargData,
        seed: Option<u32>,
    ) -> Result<OnlineIngestReport, OnlineMapperError> {
        mapper_trace!("ingest_packet: enter, images={}", data.of_images.len());
        // Non-blocking: pick up a background optimize job's result if one
        // finished since the last packet (rule 3). Ingestion below proceeds
        // immediately either way.
        mapper_trace!("ingest_packet: poll_pending_optimizer start");
        let optimize_merge = self.poll_pending_optimizer();
        mapper_trace!(
            "ingest_packet: poll_pending_optimizer done merged={}",
            optimize_merge.is_some()
        );

        mapper_trace!("ingest_packet: add_marg_data start");
        let retain_velocity_bias =
            self.config.imu_preintegration_weight > 0.0 || self.config.joint_vi_ba_weight > 0.0;
        self.mapper
            .add_marg_data_with_velocity_bias(data, retain_velocity_bias)
            .map_err(OnlineMapperError::Ingest)?;
        {
            let first_new = self
                .reference_poses
                .keys()
                .next_back()
                .map_or(0, |&last| last + 1);
            for (&id, pose) in self.mapper.frame_poses.range(first_new..) {
                self.reference_poses.insert(id, pose.clone());
            }
        }
        if let Some(correction) = self.map_from_vio.clone() {
            // The packet just wrote raw VIO poses for its frames (new ones
            // and keyframes still in the VIO window): move them into the
            // map frame of the last merge.
            let keyframes = data.kfs_all.iter().copied().collect::<BTreeSet<_>>();
            let ids = data
                .frame_poses
                .iter()
                .map(|pose| pose.frame_id)
                .chain(
                    data.frame_states
                        .iter()
                        .map(|state| state.frame_id)
                        .filter(|id| keyframes.contains(id)),
                )
                .collect::<BTreeSet<_>>();
            for id in ids {
                if let Some(raw) = self.mapper.frame_poses.get(&id) {
                    let corrected = correction.compose(raw);
                    self.mapper.frame_poses.insert(id, corrected);
                }
            }
        }
        if self.config.imu_preintegration_weight > 0.0 {
            use std::ops::Bound::{Excluded, Unbounded};
            // An unbounded initial range includes the legitimate frame ID zero.
            let lower = self.last_imu_factor_keyframe.map_or(Unbounded, Excluded);
            let new_ids = self
                .mapper
                .frame_poses
                .range((lower, Unbounded))
                .map(|(&id, _)| id)
                .collect::<Vec<_>>();
            let ids = self
                .last_imu_factor_keyframe
                .iter()
                .copied()
                .chain(new_ids.iter().copied())
                .collect::<Vec<_>>();
            for pair in ids.windows(2) {
                let (prev_id, cur_id) = (pair[0], pair[1]);
                let (Some(&start), Some(&end), Some(&(_, bg, ba))) = (
                    self.mapper.frame_timestamps.get(&prev_id),
                    self.mapper.frame_timestamps.get(&cur_id),
                    self.mapper.frame_velocity_bias.get(&prev_id),
                ) else {
                    continue;
                };
                if end <= start {
                    continue;
                }
                let samples = &self.config.imu_samples;
                let first = samples.partition_point(|sample| sample.timestamp_ns <= start);
                let last = samples.partition_point(|sample| sample.timestamp_ns <= end);
                if let Some(delta) = crate::mapper::imu_factor::preintegrate_corrected_delta(
                    bg,
                    ba,
                    start,
                    end,
                    &samples[first..last],
                ) {
                    self.imu_pairs.push((prev_id, cur_id, delta));
                }
            }
            if let Some(&last) = new_ids.last() {
                self.last_imu_factor_keyframe = Some(last);
            }
        }
        if self.config.joint_vi_ba_weight > 0.0 {
            if let Some(calibration) = self.mapper.calibration.clone() {
                let noise = crate::mapper::imu_ba::imu_noise_model_from_calibration(&calibration);
                use std::ops::Bound::{Excluded, Unbounded};
                let lower = self.last_imu_ba_factor_keyframe.map_or(Unbounded, Excluded);
                let new_ids = self
                    .mapper
                    .frame_poses
                    .range((lower, Unbounded))
                    .map(|(&id, _)| id)
                    .collect::<Vec<_>>();
                let ids = self
                    .last_imu_ba_factor_keyframe
                    .iter()
                    .copied()
                    .chain(new_ids.iter().copied())
                    .collect::<Vec<_>>();
                for pair in ids.windows(2) {
                    let (prev_id, cur_id) = (pair[0], pair[1]);
                    let (Some(&start), Some(&end), Some(&(_, bg, ba))) = (
                        self.mapper.frame_timestamps.get(&prev_id),
                        self.mapper.frame_timestamps.get(&cur_id),
                        self.mapper.frame_velocity_bias.get(&prev_id),
                    ) else {
                        continue;
                    };
                    if end <= start {
                        continue;
                    }
                    let samples = &self.config.imu_samples;
                    let first = samples.partition_point(|sample| sample.timestamp_ns <= start);
                    let last = samples.partition_point(|sample| sample.timestamp_ns <= end);
                    if let Some(delta) = crate::mapper::imu_ba::preintegrate_delta_for_joint_ba(
                        bg,
                        ba,
                        start,
                        end,
                        &samples[first..last],
                        noise,
                    ) {
                        self.imu_ba_pairs.push((prev_id, cur_id, delta));
                    }
                }
                if let Some(&last) = new_ids.last() {
                    self.last_imu_ba_factor_keyframe = Some(last);
                }
            }
        }

        mapper_trace!("ingest_packet: add_marg_data done");
        let calibration = self
            .mapper
            .calibration
            .clone()
            .ok_or(OnlineMapperError::MissingCalibration)?;

        // Snapshot the timestamps present right now. On a live stream this
        // is exactly the packet just ingested, because every prior call
        // purges every timestamp it successfully processed (rule 1 above);
        // an entry can only still be here if a previous call found it
        // ineligible (no installed pose yet) and left it for retry.
        let timestamps = self.mapper.img_data.keys().copied().collect::<Vec<_>>();

        let mut new_keys = Vec::new();
        let mut processed_timestamp_count = 0;
        let mut skipped_ineligible_timestamp_count = 0;
        let detect_stereo_start = Instant::now();
        let mut stereo_seconds_accum = 0.0;
        mapper_trace!(
            "ingest_packet: detect/stereo loop start, timestamps={}",
            timestamps.len()
        );

        // Phase 1 (sequential, cheap): snapshot every eligible timestamp's
        // images and collect the (still-empty) set of genuinely new keys
        // each one needs detected -- the same overlap-skip filter as
        // before (a MargData packet's `of_images` is the marginalization
        // event's whole AOM window, up to 16 images, and consecutive
        // packets' windows overlap heavily; re-detecting an already-known
        // key would reproduce batch `match_all`'s exact re-querying cost,
        // per the fix note this replaced). This pass only reads mapper
        // state, so it stays a plain sequential loop; the expensive part
        // (phase 2) is what moves to rayon.
        struct EligibleTimestamp {
            timestamp_ns: i64,
            images: Vec<OfImageData>,
            new_keys: Vec<TimeCamId>,
        }
        let mut eligible_timestamps = Vec::new();
        let mut jobs: Vec<(TimeCamId, usize, usize)> = Vec::new();
        for timestamp_ns in timestamps {
            let Some(images) = self.mapper.img_data.get(&timestamp_ns).cloned() else {
                continue;
            };
            let eligible = images
                .iter()
                .any(|image| self.mapper.frame_poses.contains_key(&image.frame_id));
            if !eligible {
                skipped_ineligible_timestamp_count += 1;
                continue;
            }
            let timestamp_index = eligible_timestamps.len();
            for (image_index, image) in images.iter().enumerate() {
                if !self.mapper.frame_poses.contains_key(&image.frame_id) {
                    continue;
                }
                if self.config.cam0_only && image.camera_id != 0 {
                    continue;
                }
                let key = TimeCamId::new(image.frame_id, image.camera_id);
                if self.mapper.feature_corners.contains_key(&key) {
                    continue;
                }
                jobs.push((key, timestamp_index, image_index));
            }
            eligible_timestamps.push(EligibleTimestamp {
                timestamp_ns,
                images,
                new_keys: Vec::new(),
            });
        }

        // Phase 2 (parallel): pure per-image feature extraction (FAST
        // corners, descriptors, BoW hashing) on rayon's shared pool --
        // dominated detect_seconds at ~0.1s/packet on a full MH_01
        // --pipeline run before this change; every job reads only its own
        // raw pixel buffer, so this is embarrassingly parallel regardless
        // of which timestamp or camera it belongs to.
        mapper_trace!("ingest_packet: parallel detect start, jobs={}", jobs.len());
        let extracted: Vec<Result<(TimeCamId, usize, MapperImageFeatures), OnlineMapperError>> =
            jobs.par_iter()
                .map(|&(key, timestamp_index, image_index)| {
                    let image = &eligible_timestamps[timestamp_index].images[image_index];
                    extract_one_image_features(
                        image,
                        &calibration,
                        self.mapper.feature_config,
                        self.config.local_contrast,
                        self.config.feature_smoothing,
                        self.config.feature_quality_level,
                    )
                    .map(|features| (key, timestamp_index, features))
                })
                .collect();
        mapper_trace!("ingest_packet: parallel detect done");

        // Phase 3 (sequential): apply results in original job order,
        // propagating the first error exactly like the prior sequential
        // loop's `?` did -- an image after a failing one is never
        // inserted, matching the old early-return's observable state even
        // though every job was already computed in parallel.
        for result in extracted {
            let (key, timestamp_index, features) = result?;
            self.insert_detected_image(key, key.frame_id, features);
            new_keys.push(key);
            eligible_timestamps[timestamp_index].new_keys.push(key);
        }

        // Phase 4 (sequential): stereo matching + cleanup, unchanged from
        // the prior per-timestamp behavior -- stereo needs both of a
        // timestamp's images already detected (from this call or an
        // earlier one), and this stays cheap (~4ms/packet total) so it is
        // not itself a parallelization target.
        for entry in eligible_timestamps {
            // Same overlap reasoning as detection: if both of this
            // timestamp's camera images were already matched by an earlier
            // packet, re-running stereo matching would just recompute an
            // identical (deterministic) result for free-standing cost.
            if !entry.new_keys.is_empty() {
                mapper_trace!(
                    "ingest_packet: match_stereo_one_timestamp start ts={}",
                    entry.timestamp_ns
                );
                let stereo_start = Instant::now();
                self.match_stereo_one_timestamp(entry.timestamp_ns, &entry.images, &calibration)?;
                stereo_seconds_accum += stereo_start.elapsed().as_secs_f64();
                mapper_trace!(
                    "ingest_packet: match_stereo_one_timestamp done ts={}",
                    entry.timestamp_ns
                );
            }

            // Rule 1: drop the raw pixels now that detection and stereo
            // matching (which only needs already-extracted features, not
            // pixels) are both done for this timestamp.
            self.mapper.img_data.remove(&entry.timestamp_ns);
            processed_timestamp_count += 1;
        }
        let detect_seconds =
            (detect_stereo_start.elapsed().as_secs_f64() - stereo_seconds_accum).max(0.0);

        // Rule 2: query each newly detected key exactly once, in ascending
        // frame order, against the database of already-inserted keys.
        new_keys.sort();
        let match_start = Instant::now();
        let mut accepted_temporal_pair_count = 0;
        let mut accepted_loop_pair_count = 0;
        mapper_trace!(
            "ingest_packet: match loop start, new_keys={}",
            new_keys.len()
        );
        for &key in &new_keys {
            mapper_trace!("ingest_packet: match_new_keyframe start key={key:?}");
            let (accepted, loops) = self.match_new_keyframe(key, seed);
            mapper_trace!("ingest_packet: match_new_keyframe done key={key:?} accepted={accepted} loops={loops}");
            accepted_temporal_pair_count += accepted;
            accepted_loop_pair_count += loops;
        }
        let match_seconds = match_start.elapsed().as_secs_f64();
        self.total_accepted_loops += accepted_loop_pair_count;

        let new_keyframe_count = new_keys
            .iter()
            .map(|key| key.frame_id)
            .collect::<BTreeSet<_>>()
            .len();
        self.keyframes_since_optimize += new_keyframe_count;

        // Rate limit (rule 1): a keyframe-count threshold alone re-triggers
        // on literally every packet through a loop-rich revisited segment,
        // since each packet's own newly accepted loop pair satisfies
        // `accepted_loop_pair_count > 0` independently -- confirmed by an
        // MH_01 run where that fired ~120 times in a row at 80-130s each.
        // Loops accepted while a job is running or cooling down still land
        // in `feature_matches`/`feature_match_data` immediately (rule 2 is
        // unaffected); they are simply picked up by whichever optimize job
        // runs next instead of each forcing their own.
        let cooldown_elapsed = self.config.deterministic
            || self.last_optimize_started_at.is_none_or(|started| {
                started.elapsed().as_secs_f64()
                    >= self.last_optimize_duration.as_secs_f64()
                        * self.config.optimize_cooldown_factor
            });
        let should_trigger = self.pending_optimizer.is_none()
            && !new_keys.is_empty()
            && self.keyframes_since_optimize >= self.config.optimize_every_k
            && cooldown_elapsed;
        if should_trigger {
            mapper_trace!("ingest_packet: spawn_background_optimize start");
            self.spawn_background_optimize();
            mapper_trace!("ingest_packet: spawn_background_optimize done");
            self.keyframes_since_optimize = 0;
            self.total_optimize_triggers += 1;
        }

        mapper_trace!("ingest_packet: exit");
        Ok(OnlineIngestReport {
            processed_timestamp_count,
            skipped_ineligible_timestamp_count,
            new_key_count: new_keys.len(),
            detect_seconds,
            stereo_seconds: stereo_seconds_accum,
            match_seconds,
            accepted_temporal_pair_count,
            accepted_loop_pair_count,
            optimize_triggered: should_trigger,
            optimize_merge,
            retained_image_bytes: self.retained_image_bytes(),
        })
    }

    /// Mirrors `NfrMapper::detect_keypoints`'s per-image body
    /// (`session.rs`), scoped to one already pose-eligible image: runs the
    /// pure [`extract_one_image_features`] step and applies its result to
    /// mapper state. Detection itself (the expensive part) has moved to
    /// `ingest_packet`'s own parallel phase; this method now only does the
    /// cheap, must-stay-sequential bookkeeping insert.
    fn insert_detected_image(
        &mut self,
        key: TimeCamId,
        frame_id: u64,
        features: MapperImageFeatures,
    ) {
        if let Some(previous) = self.mapper.feature_corners.get(&key) {
            for entry in &previous.bow_vector {
                if let Some(postings) = self.hash_index.get_mut(&entry.hash) {
                    postings.remove(&key);
                }
            }
        }
        for entry in &features.bow_vector {
            // `bow_vector` holds each hash once (`compute_hash_bow`), so this
            // is the weight `query_bow_candidates`' `find` would return.
            self.hash_index
                .entry(entry.hash)
                .or_default()
                .insert(key, entry.weight);
        }
        self.mapper.feature_corners.insert(key, features);
        self.keyframe_rank.entry(frame_id).or_insert_with(|| {
            let rank = self.next_keyframe_rank;
            self.next_keyframe_rank += 1;
            rank
        });
    }

    /// Mirrors `NfrMapper::match_stereo`'s per-timestamp body, scoped to one
    /// timestamp whose images were just detected.
    fn match_stereo_one_timestamp(
        &mut self,
        timestamp_ns: i64,
        images: &[OfImageData],
        calibration: &BasaltCalibration,
    ) -> Result<(), OnlineMapperError> {
        // Monocular rig (`BasaltCalibration::retain_cameras(1)`, the
        // `--mono` replay): there is no stereo pair to match. Landmarks come
        // from temporal matches between keyframes alone, which
        // `match_new_keyframe` already provides; a stereo rig never takes
        // this branch.
        if calibration.cameras.len() < 2 || self.config.cam0_only {
            return Ok(());
        }
        let camera_0 = calibration
            .camera_to_imu(0)
            .ok_or(OnlineMapperError::MissingCamera {
                timestamp_ns,
                camera_id: 0,
            })?;
        let camera_1 = calibration
            .camera_to_imu(1)
            .ok_or(OnlineMapperError::MissingCamera {
                timestamp_ns,
                camera_id: 1,
            })?;
        let t_0_1 = camera_0.inverse().compose(camera_1);

        let Some(frame_id) = stereo_frame_id(timestamp_ns, images, 0) else {
            return Ok(());
        };
        let left_id = TimeCamId::new(frame_id, 0);
        let right_id = TimeCamId::new(
            stereo_frame_id(timestamp_ns, images, 1).unwrap_or(frame_id),
            1,
        );
        self.mapper
            .feature_corners
            .entry(left_id)
            .or_insert_with(empty_mapper_features);
        self.mapper
            .feature_corners
            .entry(right_id)
            .or_insert_with(empty_mapper_features);

        let stereo = {
            let left = self
                .mapper
                .feature_corners
                .get(&left_id)
                .expect("stereo left feature map materialized");
            let right = self
                .mapper
                .feature_corners
                .get(&right_id)
                .expect("stereo right feature map materialized");
            match_stereo_features(left, right, &t_0_1, self.mapper.feature_config).map_err(
                |source| OnlineMapperError::Stereo {
                    timestamp_ns,
                    source,
                },
            )?
        };
        if stereo.mapper_feature_matches_stored {
            let inliers = stereo
                .essential_inliers
                .into_iter()
                .map(|(left, right)| (left as u64, right as u64))
                .collect::<Vec<_>>();
            self.mapper.feature_match_data.insert(
                (left_id, right_id),
                NfrMapperMatchData {
                    t_i_j: t_0_1,
                    matches: stereo
                        .raw_matches
                        .into_iter()
                        .map(|match_| (match_.left, match_.right))
                        .collect(),
                    inliers: inliers.clone(),
                },
            );
            self.mapper
                .feature_matches
                .insert((left_id, right_id), MatchData::new(inliers));
        }
        Ok(())
    }

    /// Query the BoW database (already-inserted keys only -- see rule 2 in
    /// the module documentation) for one newly detected image and run the
    /// same descriptor-match/RANSAC accept logic `NfrMapper::match_all`'s
    /// inner loop uses. Returns `(accepted_pair_count, loop_pair_count)`.
    /// Build the candidate list for one query using the inverted
    /// `hash_index` instead of a full scan of every detected image.
    ///
    /// Exact reduction, not an approximation: `query_bow_candidates` (the
    /// same primitive batch `NfrMapper::match_all` uses) only ever scores a
    /// database entry when it shares a hash bucket with the query (see
    /// `hash_index`'s field doc), so restricting the scanned set to the
    /// union of this query's own hash buckets' members is guaranteed to
    /// include every image that could possibly score, and excludes only
    /// images that would have scored zero/unshared anyway. Exposed as its
    /// own method (rather than inlined in `match_new_keyframe`) so
    /// `tests::inverted_index_candidates_equal_full_scan` can compare it
    /// directly against a full-scan call with the same inputs.
    fn bow_candidates_via_index(
        &self,
        query_id: TimeCamId,
        query_features: &MapperImageFeatures,
        match_window: usize,
    ) -> Vec<BowQueryCandidate> {
        // `query_bow_candidates` scores a database image by walking the
        // query's `bow_vector` in order and adding one term per hash the
        // image shares. Walking the same query entries in the same order and
        // adding each posting's term to that image's running sum performs
        // the identical sequence of floating-point additions per image, so
        // the scores are bit-identical, at a cost of the postings visited
        // instead of (query hashes x candidate hashes) per candidate.
        let mut scores = std::collections::BTreeMap::<TimeCamId, f64>::new();
        for query_entry in &query_features.bow_vector {
            let Some(postings) = self.hash_index.get(&query_entry.hash) else {
                continue;
            };
            for (&id, &weight) in postings {
                if id.frame_id >= query_id.frame_id
                    || !self.mapper.feature_corners.contains_key(&id)
                {
                    continue;
                }
                *scores.entry(id).or_insert(0.0) +=
                    (query_entry.weight - weight).abs() - query_entry.weight.abs() - weight.abs();
            }
        }
        let mut candidates = scores
            .into_iter()
            .map(|(id, score)| BowQueryCandidate {
                image: MapperImageId::from(id),
                score: -score / 2.0,
            })
            .collect::<Vec<_>>();
        // The same ordering and truncation as `query_bow_candidates`.
        candidates.sort_by(|left, right| {
            right
                .score
                .total_cmp(&left.score)
                .then_with(|| left.image.cmp(&right.image))
        });
        candidates.truncate(match_window);
        candidates.sort_by(|left, right| {
            left.image
                .cmp(&right.image)
                .then_with(|| right.score.total_cmp(&left.score))
        });
        candidates
    }

    /// Adds the same camera's images of the last
    /// [`OnlineMapperConfig::match_recent_keyframes`] keyframes before
    /// `query_id` to its BoW candidates, with an infinite score so that the
    /// BoW threshold does not drop them. One that is already a candidate is
    /// not added twice.
    fn add_recent_keyframe_candidates(
        &self,
        query_id: TimeCamId,
        candidates: &mut Vec<BowQueryCandidate>,
    ) {
        let recent = self
            .mapper
            .feature_corners
            .range(..query_id)
            .rev()
            .map(|(&id, _)| id)
            .filter(|id| id.cam_id == query_id.cam_id && id.frame_id < query_id.frame_id)
            .take(self.config.match_recent_keyframes);
        for id in recent {
            let image = MapperImageId::from(id);
            match candidates.iter_mut().find(|c| c.image == image) {
                Some(candidate) => candidate.score = f64::INFINITY,
                None => candidates.push(BowQueryCandidate {
                    image,
                    score: f64::INFINITY,
                }),
            }
        }
    }

    fn match_new_keyframe(&mut self, query_id: TimeCamId, seed: Option<u32>) -> (usize, usize) {
        // A config seed (`ransac_seed`, or the deterministic default) gives
        // each image pair its own seed; a caller seed is shared as before.
        let pair_seed_base = if seed.is_none() {
            self.config.ransac_seed.or(self
                .config
                .deterministic
                .then_some(DETERMINISTIC_RANSAC_SEED))
        } else {
            None
        };
        let config = self.mapper.feature_config;
        let mut match_config = config;
        match_config.max_hamming = 70;
        match_config.second_best_ratio = 1.2;

        let Some(query_features) = self.mapper.feature_corners.get(&query_id).cloned() else {
            return (0, 0);
        };
        // Deliberately `self.config.match_top_k`, not
        // `config.match_window` (which batch `match_all` still uses
        // unchanged) -- see `OnlineMapperConfig::match_top_k`'s field doc.
        let mut candidates =
            self.bow_candidates_via_index(query_id, &query_features, self.config.match_top_k);
        self.add_recent_keyframe_candidates(query_id, &mut candidates);
        mapper_trace!(
            "match_new_keyframe: query={query_id:?} candidates={}",
            candidates.len()
        );

        // Per-candidate descriptor matching + 5-point RANSAC dominates
        // per-packet wall time (~0.5s/packet of the ~2.4s total measured on
        // a full MH_01 --pipeline run, vs ~0.1s/packet for detection) and is
        // embarrassingly parallel: each candidate's outcome depends only on
        // `feature_corners` (read-only here -- no candidate mutates it) and
        // its own gate/RANSAC result, never on another candidate's outcome.
        // Run every candidate's match+RANSAC concurrently on the shared
        // rayon pool the demo's `--threads` flag sizes, collecting outcomes
        // into a `Vec` (an `IndexedParallelIterator`, so `collect` preserves
        // the original candidate order regardless of completion order), and
        // apply the accepted ones -- the `feature_match_data`/
        // `feature_matches` inserts and the loop-count bookkeeping -- back
        // on `self` sequentially, in that same original order. This keeps
        // the accepted-pair set and insertion order bit-identical to the
        // fully sequential version; only the wall-clock cost of getting
        // there changes. (An earlier revision tried a small dedicated pool
        // here on the theory that sharing the global pool would
        // oversubscribe VIO's own concurrent frontend/estimator work; a
        // second full-MH_01 measurement showed that variant with *both*
        // worse per-packet mapper cost and worse whole-system wall time,
        // consistent with rising host contention across the measurement
        // session rather than a real effect of pool choice, so the simpler
        // shared-pool version is what's kept.)
        // With `rotation_prior_ransac`, each candidate's relative camera
        // rotation in the current map (read here, before the parallel part).
        let rotation_priors = candidates
            .iter()
            .map(|candidate| {
                if !self.config.rotation_prior_ransac {
                    return None;
                }
                let other = TimeCamId::from(candidate.image);
                let query_pose = self.mapper.frame_poses.get(&query_id.frame_id)?;
                let other_pose = self.mapper.frame_poses.get(&other.frame_id)?;
                let relative =
                    self.camera_relative_pose(query_id, query_pose, other, other_pose)?;
                Some(relative.rotation.to_rotation_matrix().into_inner())
            })
            .collect::<Vec<_>>();
        let feature_corners = &self.mapper.feature_corners;
        let outcomes: Vec<Option<CandidateMatchOutcome>> = candidates
            .par_iter()
            .zip(rotation_priors.par_iter())
            .map(|(candidate, rotation_prior)| {
                evaluate_match_candidate(
                    feature_corners,
                    query_id,
                    candidate,
                    config,
                    match_config,
                    pair_seed_base
                        .map(|base| {
                            pair_ransac_seed(base, query_id, TimeCamId::from(candidate.image))
                        })
                        .or(seed),
                    *rotation_prior,
                )
            })
            .collect();

        let mut accepted_count = 0;
        let mut loop_count = 0;
        let mut loop_pairs: Vec<ImagePair> = Vec::new();
        for outcome in outcomes.into_iter().flatten() {
            let CandidateMatchOutcome {
                left_id,
                right_id,
                t_i_j,
                raw_matches,
                mut inliers,
            } = outcome;
            // Compare keyframe *rank* (assignment order), not raw
            // frame_id: frame_id is the VIO's per-frame index and
            // advances on every processed frame, not just keyframes, so
            // a frame_id gap is not a stable "how many keyframes apart"
            // proxy (see the `keyframe_rank` field doc).
            let left_rank = self
                .keyframe_rank
                .get(&left_id.frame_id)
                .copied()
                .unwrap_or(0);
            let right_rank = self
                .keyframe_rank
                .get(&right_id.frame_id)
                .copied()
                .unwrap_or(0);
            let gap = left_rank.abs_diff(right_rank);
            let is_loop = gap > self.config.loop_gap_keyframes;
            if is_loop && !self.config.loop_matching {
                continue;
            }
            if is_loop {
                let rotation_error = self.loop_match_rotation_error_deg(left_id, right_id, &t_i_j);
                let distance_gate = self.config.loop_max_map_distance_m > 0.0
                    || self.config.loop_max_map_distance_per_m > 0.0;
                let metric_check = self.config.loop_metric_check_max_m > 0.0
                    || self.config.loop_metric_check_per_m > 0.0;
                let geometry = if self.config.loop_min_travelled_m > 0.0
                    || distance_gate
                    || metric_check
                    || loop_log_enabled()
                {
                    self.loop_match_geometry(left_id, right_id)
                } else {
                    None
                };
                let too_short = self.config.loop_min_travelled_m > 0.0
                    && geometry.is_some_and(|(_, travelled, _)| {
                        travelled < self.config.loop_min_travelled_m
                    });
                let too_far = distance_gate
                    && geometry.is_some_and(|(distance, travelled, _)| {
                        distance
                            > self.config.loop_max_map_distance_m
                                + self.config.loop_max_map_distance_per_m * travelled
                    });
                // (metric offset from the map in metres, 3D-3D inliers)
                let metric = if metric_check || loop_log_enabled() {
                    self.loop_metric_offset(left_id, right_id, &inliers)
                } else {
                    None
                };
                let too_inconsistent = metric_check
                    && metric.is_some_and(|(offset, _)| {
                        let travelled = geometry.map_or(0.0, |(_, travelled, _)| travelled);
                        offset
                            > self.config.loop_metric_check_max_m
                                + self.config.loop_metric_check_per_m * travelled
                    });
                let unverified =
                    metric_check && self.config.loop_metric_check_strict && metric.is_none();
                // (matches kept, matches checked) of the point-by-point check.
                let mut pointwise_pose = None;
                let pointwise = if self.config.loop_pointwise_check_deg > 0.0 {
                    let before = inliers.len();
                    match self.loop_pointwise_matches(left_id, right_id, &inliers) {
                        Some((kept, checked, rotation, translation)) => {
                            inliers = kept;
                            pointwise_pose = Some((rotation, translation));
                            Some((inliers.len(), checked, before))
                        }
                        None => {
                            inliers.clear();
                            Some((0, 0, before))
                        }
                    }
                } else {
                    None
                };
                let pointwise_failed = pointwise.is_some_and(|(kept, _, _)| {
                    kept < self.config.loop_pointwise_min_matches.max(1)
                });
                let verdict = if too_short {
                    "reject-short"
                } else if too_far {
                    "reject-far"
                } else if too_inconsistent {
                    "reject-metric"
                } else if unverified {
                    "reject-unverified"
                } else if pointwise_failed {
                    "reject-pointwise"
                } else if self.config.loop_match_max_rotation_error_deg < 180.0
                    && rotation_error
                        .is_some_and(|angle| angle > self.config.loop_match_max_rotation_error_deg)
                {
                    "reject-rotation"
                } else {
                    "accept"
                };
                if loop_log_enabled() {
                    let (distance, travelled, seconds) =
                        geometry.unwrap_or((f64::NAN, f64::NAN, f64::NAN));
                    let timestamp = |id: TimeCamId| {
                        self.mapper
                            .frame_timestamps
                            .get(&id.frame_id)
                            .copied()
                            .unwrap_or(-1)
                    };
                    eprintln!(
                        "[loop] {verdict} left={} right={} left_ts={} right_ts={} gap={gap} inliers={} raw={} rot_err_deg={:.2} dist_m={distance:.2} travelled_m={travelled:.1} dt_s={seconds:.1} metric_offset_m={:.2} metric_inliers={} pointwise_kept={} pointwise_checked={} pointwise_of={}",
                        left_id.frame_id,
                        right_id.frame_id,
                        timestamp(left_id),
                        timestamp(right_id),
                        inliers.len(),
                        raw_matches.len(),
                        rotation_error.unwrap_or(f64::NAN),
                        metric.map_or(f64::NAN, |(offset, _)| offset),
                        metric.map_or(0, |(_, count)| count),
                        pointwise.map_or(0, |(kept, _, _)| kept),
                        pointwise.map_or(0, |(_, checked, _)| checked),
                        pointwise.map_or(0, |(_, _, of)| of),
                    );
                    if let Some((rotation, translation)) = pointwise_pose {
                        let q = nalgebra::UnitQuaternion::from_matrix(&rotation);
                        eprintln!(
                            "[loop-pointwise] left_ts={} right_ts={} left_cam={} right_cam={} t={:.4},{:.4},{:.4} q={:.6},{:.6},{:.6},{:.6}",
                            timestamp(left_id),
                            timestamp(right_id),
                            left_id.cam_id,
                            right_id.cam_id,
                            translation.x, translation.y, translation.z,
                            q.i, q.j, q.k, q.w,
                        );
                    }
                    if let Some((_, _, fit, map)) =
                        self.loop_metric_fit(left_id, right_id, &inliers)
                    {
                        eprintln!(
                            "[loop-metric] left_ts={} right_ts={} t_fit={:.3},{:.3},{:.3} t_map={:.3},{:.3},{:.3}",
                            timestamp(left_id),
                            timestamp(right_id),
                            fit.x, fit.y, fit.z, map.x, map.y, map.z,
                        );
                    }
                }
                if verdict != "accept" {
                    mapper_trace!("match_new_keyframe: {verdict} loop {left_id:?}/{right_id:?}");
                    continue;
                }
            }
            let pose_graph_edge = (is_loop && self.config.pose_graph_loops)
                .then(|| self.loop_pose_graph_edge(left_id, right_id, &inliers))
                .flatten();
            self.mapper.feature_match_data.insert(
                (left_id, right_id),
                NfrMapperMatchData {
                    t_i_j,
                    matches: raw_matches,
                    inliers: inliers.clone(),
                },
            );
            self.mapper
                .feature_matches
                .insert((left_id, right_id), MatchData::new(inliers));
            accepted_count += 1;
            if is_loop {
                loop_count += 1;
                if let Some(edge) = pose_graph_edge {
                    self.pose_graph_edges.push(edge);
                }
                if self.config.loop_closure_factors {
                    loop_pairs.push((left_id, right_id));
                }
            }
        }
        if self.config.loop_closure_factors {
            // Record the pairs only; `optimize_pass` re-derives factors from the
            // fresh map after `setup_opt`.
            for pair in loop_pairs {
                self.loop_pairs.insert(pair);
            }
        }
        if self.config.incremental_local_mapping {
            let (attempted, accepted, rejected) = self
                .mapper
                .local_map_new_keyframes(std::slice::from_ref(&query_id));
            mapper_trace!(
                "local_map_new_keyframes: query={query_id:?} attempted={attempted} accepted={accepted} rejected={rejected}"
            );
        }
        if self.config.projection_rematch {
            accepted_count += self.projection_rematch(query_id);
        }
        mapper_trace!(
            "match_new_keyframe: query={query_id:?} accepted={accepted_count} loops={loop_count}"
        );
        (accepted_count, loop_count)
    }

    /// Angular disagreement (degrees) between a loop match's two-view RANSAC
    /// rotation and the current pose-graph relative rotation. `None` when
    /// either frame pose is unknown. Used by the loop-match safety gate in
    /// `match_new_keyframe`.
    fn loop_match_rotation_error_deg(
        &self,
        left_id: TimeCamId,
        right_id: TimeCamId,
        t_i_j: &SE3,
    ) -> Option<f64> {
        let left_pose = self.mapper.frame_poses.get(&left_id.frame_id)?;
        let right_pose = self.mapper.frame_poses.get(&right_id.frame_id)?;
        let camera_relative =
            self.camera_relative_pose(left_id, left_pose, right_id, right_pose)?;
        let delta = camera_relative.rotation.inverse() * t_i_j.rotation;
        Some(delta.angle().to_degrees())
    }

    /// `T_cl_cr` from the map's IMU poses (`frame_poses` are `T_w_i`): the
    /// frame in which the two-view RANSAC result `t_i_j` lives. Comparing
    /// `t_i_j` with the IMU-frame relative pose instead mixes frames, which
    /// on a camera mounted at a large angle to the IMU (Aria) turns the
    /// viewpoint change itself into "rotation error".
    fn camera_relative_pose(
        &self,
        left_id: TimeCamId,
        left_pose: &SE3,
        right_id: TimeCamId,
        right_pose: &SE3,
    ) -> Option<SE3> {
        let calibration = self.mapper.calibration.as_ref()?;
        Some(camera_relative_from_imu(
            left_pose,
            calibration.camera_to_imu(left_id.cam_id)?,
            right_pose,
            calibration.camera_to_imu(right_id.cam_id)?,
        ))
    }

    /// `T_ir_il` (IMU frames) from a camera-frame relative pose `T_cl_cr`:
    /// `T_il_ir = T_i_cl * T_cl_cr * T_i_cr^-1`.
    fn imu_right_left_from_cameras(
        &self,
        left_id: TimeCamId,
        right_id: TimeCamId,
        t_cl_cr: &SE3,
    ) -> Option<SE3> {
        let calibration = self.mapper.calibration.as_ref()?;
        Some(imu_right_left_from_camera_relative(
            calibration.camera_to_imu(left_id.cam_id)?,
            t_cl_cr,
            calibration.camera_to_imu(right_id.cam_id)?,
        ))
    }

    /// Current-map geometry of a loop pair: (distance between the two
    /// keyframes' positions, path length along the keyframes in between,
    /// seconds between them). `None` when either pose is unknown.
    /// Points triangulated from the stereo pair of `image`'s frame, by
    /// feature index of `image`, in `image`'s camera frame. Empty without a
    /// stored stereo match for the frame.
    fn stereo_points(&self, image: TimeCamId) -> std::collections::BTreeMap<u64, Vector3<f64>> {
        self.stereo_points_within(image, STEREO_POINT_MAX_DEPTH_M)
    }

    /// [`Self::stereo_points`] up to `max_depth` metres.
    fn stereo_points_within(
        &self,
        image: TimeCamId,
        max_depth: f64,
    ) -> std::collections::BTreeMap<u64, Vector3<f64>> {
        let mut points = std::collections::BTreeMap::new();
        let left_key = TimeCamId::new(image.frame_id, 0);
        // The stereo pair is stored under (frame cam0, frame cam1).
        let right_key = TimeCamId::new(image.frame_id, 1);
        let Some(data) = self.mapper.feature_match_data.get(&(left_key, right_key)) else {
            return points;
        };
        let (Some(left), Some(right)) = (
            self.mapper.feature_corners.get(&left_key),
            self.mapper.feature_corners.get(&right_key),
        ) else {
            return points;
        };
        // `t_i_j` of a stereo entry is T_c0_c1.
        let rotation = data.t_i_j.rotation.to_rotation_matrix().into_inner();
        let baseline = data.t_i_j.translation;
        let ray = |features: &MapperImageFeatures, index: u64| {
            features
                .rays
                .get(index as usize)
                .map(|r| Vector3::new(r[0], r[1], r[2]))
        };
        for &(left_index, right_index) in &data.inliers {
            let (Some(a), Some(b)) = (ray(left, left_index), ray(right, right_index)) else {
                continue;
            };
            let b = rotation * b;
            // a * s = baseline + b * u, least squares in (s, u).
            let (aa, ab, bb) = (a.dot(&a), a.dot(&b), b.dot(&b));
            let (ac, bc) = (a.dot(&baseline), b.dot(&baseline));
            let det = aa * bb - ab * ab;
            if det.abs() < 1e-9 {
                continue;
            }
            let s = (ac * bb - ab * bc) / det;
            let u = (ab * ac - aa * bc) / det;
            let point_0 = (a * s + baseline + b * u) / 2.0;
            // In front of both cameras, and near enough for its depth to be
            // reliable: the stereo depth error grows with the square of the
            // depth (about 0.3 m at 10 m for a 0.3 m baseline and a 0.5 px
            // disparity error), and far points made the 3D-3D fit worse than
            // the map it is meant to check.
            if s <= 0.0 || u <= 0.0 || point_0.norm() > max_depth {
                continue;
            }
            if image.cam_id == 0 {
                points.insert(left_index, point_0);
            } else {
                points.insert(right_index, rotation.transpose() * (point_0 - baseline));
            }
        }
        points
    }

    /// The loop inliers that pass the point-by-point stereo check
    /// ([`OnlineMapperConfig::loop_pointwise_check_deg`]), and how many of
    /// the inliers had a stereo point on either side. `None` when the
    /// relative pose cannot be fitted (too few stereo points, or no map
    /// poses for the rotation prior).
    fn loop_pointwise_matches(
        &self,
        left_id: TimeCamId,
        right_id: TimeCamId,
        inliers: &[(u64, u64)],
    ) -> Option<(Vec<(u64, u64)>, usize, Matrix3<f64>, Vector3<f64>)> {
        self.pointwise_fit(
            left_id,
            right_id,
            inliers,
            POINTWISE_MAX_DEPTH_M,
            self.config.loop_pointwise_check_deg.to_radians(),
        )
    }

    /// [`Self::loop_pointwise_matches`] with stereo points up to
    /// `max_depth` metres and inliers within `threshold` radians.
    fn pointwise_fit(
        &self,
        left_id: TimeCamId,
        right_id: TimeCamId,
        inliers: &[(u64, u64)],
        max_depth: f64,
        threshold: f64,
    ) -> Option<(Vec<(u64, u64)>, usize, Matrix3<f64>, Vector3<f64>)> {
        let left_features = self.mapper.feature_corners.get(&left_id)?;
        let right_features = self.mapper.feature_corners.get(&right_id)?;
        let left_points = self.stereo_points_within(left_id, max_depth);
        let right_points = self.stereo_points_within(right_id, max_depth);
        let left_pose = self.mapper.frame_poses.get(&left_id.frame_id)?;
        let right_pose = self.mapper.frame_poses.get(&right_id.frame_id)?;
        let prior = self
            .camera_relative_pose(left_id, left_pose, right_id, right_pose)?
            .rotation
            .to_rotation_matrix()
            .into_inner();
        let ray = |features: &MapperImageFeatures, index: u64| {
            features
                .rays
                .get(index as usize)
                .map(|r| Vector3::new(r[0], r[1], r[2]).normalize())
        };
        let mut observations = Vec::new();
        for (k, &(l, r)) in inliers.iter().enumerate() {
            if let (Some(point), Some(bearing)) = (right_points.get(&r), ray(left_features, l)) {
                observations.push(PointwiseObservation {
                    match_index: k,
                    point: *point,
                    bearing,
                    point_in_left: false,
                });
            }
            if let (Some(point), Some(bearing)) = (left_points.get(&l), ray(right_features, r)) {
                observations.push(PointwiseObservation {
                    match_index: k,
                    point: *point,
                    bearing,
                    point_in_left: true,
                });
            }
        }
        let checked = observations
            .iter()
            .map(|o| o.match_index)
            .collect::<BTreeSet<_>>()
            .len();
        let (rotation, translation) = fit_pose_pointwise(&observations, &prior, threshold)?;
        // A match passes when every stereo point it has projects onto its
        // observation.
        let mut verdict = vec![None::<bool>; inliers.len()];
        for o in &observations {
            let ok = pointwise_residual(o, &rotation, &translation) <= threshold;
            let entry = &mut verdict[o.match_index];
            *entry = Some(entry.unwrap_or(true) && ok);
        }
        let kept = inliers
            .iter()
            .zip(&verdict)
            .filter(|(_, v)| **v == Some(true))
            .map(|(m, _)| *m)
            .collect();
        Some((kept, checked, rotation, translation))
    }

    /// The loop's metric disagreement with the map: the translation
    /// difference (m) between the relative camera pose from a 3D-3D fit of
    /// the loop inliers' stereo points and the map's relative camera pose,
    /// and the fit's inlier count. `None` with fewer than 8 inliers with a
    /// stereo point on both sides, or without the map poses.
    fn loop_metric_offset(
        &self,
        left_id: TimeCamId,
        right_id: TimeCamId,
        inliers: &[(u64, u64)],
    ) -> Option<(f64, usize)> {
        self.loop_metric_fit(left_id, right_id, inliers)
            .map(|(offset, count, _, _)| (offset, count))
    }

    /// A loop's relative IMU pose `T_il_ir` for the pose graph: a rigid fit
    /// of the inliers' stereo points, with at least
    /// `pose_graph_min_points` agreeing.
    fn loop_pose_graph_edge(
        &self,
        left_id: TimeCamId,
        right_id: TimeCamId,
        inliers: &[(u64, u64)],
    ) -> Option<crate::mapper_pose_graph::LoopEdge> {
        let reach = self.config.pose_graph_max_depth_m;
        let left_points = self.stereo_points_within(left_id, reach);
        let right_points = self.stereo_points_within(right_id, reach);
        let pairs = inliers
            .iter()
            .filter_map(|(l, r)| Some((*left_points.get(l)?, *right_points.get(r)?)))
            .collect::<Vec<_>>();
        let fit = if self.config.pose_graph_pointwise_deg > 0.0 {
            self.pointwise_fit(
                left_id,
                right_id,
                inliers,
                reach,
                self.config.pose_graph_pointwise_deg.to_radians(),
            )
            .map(|(kept, _, rotation, translation)| {
                (
                    SE3::new(
                        nalgebra::UnitQuaternion::from_matrix(&rotation),
                        translation,
                    ),
                    kept.len(),
                )
            })
        } else {
            fit_rigid_ransac(&pairs)
        };
        mapper_trace!(
            "pose-graph edge {}/{} (cams {}/{}): {} inliers, stereo points {}/{}, {} stereo pairs, {} agree",
            left_id.frame_id,
            right_id.frame_id,
            left_id.cam_id,
            right_id.cam_id,
            inliers.len(),
            left_points.len(),
            right_points.len(),
            pairs.len(),
            fit.as_ref().map_or(0, |(_, count)| *count)
        );
        if self.config.pose_graph_pointwise_deg <= 0.0
            && pairs.len() < self.config.pose_graph_min_points
        {
            return None;
        }
        let (t_cl_cr, count) = fit?;
        if count < self.config.pose_graph_min_points {
            return None;
        }

        let calibration = self.mapper.calibration.as_ref()?;
        let t_i_cl = calibration.camera_to_imu(left_id.cam_id)?;
        let t_i_cr = calibration.camera_to_imu(right_id.cam_id)?;
        // T_il_ir = T_i_cl * T_cl_cr * T_i_cr^-1.
        let relative = t_i_cl.compose(&t_cl_cr).compose(&t_i_cr.inverse());
        if mapper_trace_enabled() {
            let stamp = |id: TimeCamId| {
                self.mapper
                    .frame_timestamps
                    .get(&id.frame_id)
                    .copied()
                    .unwrap_or(-1)
            };
            let q = relative.rotation;
            let t = relative.translation;
            eprintln!(
                "[pose-graph-edge] {} {} {} {} {} {} {} {} {}",
                stamp(left_id),
                stamp(right_id),
                t.x,
                t.y,
                t.z,
                q.i,
                q.j,
                q.k,
                q.w
            );
        }
        Some(crate::mapper_pose_graph::LoopEdge {
            left: left_id.frame_id,
            right: right_id.frame_id,
            relative,
        })
    }

    /// The loops kept for the pose graph so far (`pose_graph_loops`).
    pub fn pose_graph_edges(&self) -> &[crate::mapper_pose_graph::LoopEdge] {
        &self.pose_graph_edges
    }

    /// The 4-DoF pose graph over the keyframes' VIO poses with the loops
    /// kept so far. Cheap (linear solves on the keyframe chain), so it can
    /// run on every accepted loop; the first keyframe keeps its VIO pose.
    pub fn solve_pose_graph(
        &self,
        config: &crate::mapper_pose_graph::PoseGraphConfig,
    ) -> crate::mapper_pose_graph::PoseGraphSolution {
        crate::mapper_pose_graph::solve(&self.reference_poses, &self.pose_graph_edges, config)
    }

    /// [`Self::solve_pose_graph`] with absolute pose measurements of
    /// keyframes as well (see [`Self::pose_graph_keyframes`]).
    pub fn solve_pose_graph_with_priors(
        &self,
        config: &crate::mapper_pose_graph::PoseGraphConfig,
        priors: &[crate::mapper_pose_graph::PosePrior],
    ) -> crate::mapper_pose_graph::PoseGraphSolution {
        crate::mapper_pose_graph::solve_with_priors(
            &self.reference_poses,
            &self.pose_graph_edges,
            priors,
            config,
        )
    }

    /// The pose graph's nodes: each keyframe's VIO pose `T_w_i` as ingested.
    pub fn pose_graph_keyframes(&self) -> &std::collections::BTreeMap<u64, SE3> {
        &self.reference_poses
    }

    /// [`Self::loop_metric_offset`] with the two relative camera
    /// translations it compares: `(offset, count, t_fit, t_map)`, both in
    /// the left camera frame.
    fn loop_metric_fit(
        &self,
        left_id: TimeCamId,
        right_id: TimeCamId,
        inliers: &[(u64, u64)],
    ) -> Option<(f64, usize, Vector3<f64>, Vector3<f64>)> {
        const MIN_POINTS: usize = 8;
        let left_points = self.stereo_points(left_id);
        let right_points = self.stereo_points(right_id);
        let pairs = inliers
            .iter()
            .filter_map(|(l, r)| Some((*left_points.get(l)?, *right_points.get(r)?)))
            .collect::<Vec<_>>();
        if pairs.len() < MIN_POINTS {
            return None;
        }
        let (t_l_r, count) = fit_rigid_ransac(&pairs)?;
        if count < MIN_POINTS {
            return None;
        }
        let left_pose = self.mapper.frame_poses.get(&left_id.frame_id)?;
        let right_pose = self.mapper.frame_poses.get(&right_id.frame_id)?;
        let map = self.camera_relative_pose(left_id, left_pose, right_id, right_pose)?;
        Some((
            (t_l_r.translation - map.translation).norm(),
            count,
            t_l_r.translation,
            map.translation,
        ))
    }

    fn loop_match_geometry(
        &self,
        left_id: TimeCamId,
        right_id: TimeCamId,
    ) -> Option<(f64, f64, f64)> {
        let left = self.mapper.frame_poses.get(&left_id.frame_id)?.translation;
        let right = self.mapper.frame_poses.get(&right_id.frame_id)?.translation;
        let (lo, hi) = if left_id.frame_id <= right_id.frame_id {
            (left_id.frame_id, right_id.frame_id)
        } else {
            (right_id.frame_id, left_id.frame_id)
        };
        let mut travelled = 0.0_f64;
        let mut previous: Option<Vector3<f64>> = None;
        for pose in self
            .mapper
            .frame_poses
            .range(lo..=hi)
            .map(|(_, pose)| pose.translation)
        {
            if let Some(prev) = previous {
                travelled += (pose - prev).norm();
            }
            previous = Some(pose);
        }
        let seconds = match (
            self.mapper.frame_timestamps.get(&lo),
            self.mapper.frame_timestamps.get(&hi),
        ) {
            (Some(a), Some(b)) => (b - a) as f64 * 1e-9,
            _ => f64::NAN,
        };
        Some(((left - right).norm(), travelled, seconds))
    }

    /// Build a metric loop-closure `RelativePoseFactor` for an accepted loop
    /// pair `(left_id, right_id)`.
    ///
    /// The two-view RANSAC measurement (`t_i_j`) is scale-free because the
    /// temporal matcher works on unit rays, so it cannot constrain metric
    /// drift. Instead this gathers the map landmarks observed in *both*
    /// images, expresses each landmark in its observing camera's frame, and
    /// solves the point-set registration `p_left ≈ T_left_right * p_right`.
    /// The result is the metric relative pose ORB-SLAM3 derives from its loop
    /// map points, and it is the constraint that kills long-horizon drift.
    ///
    /// Returns `None` when fewer than `loop_closure_min_correspondences`
    /// landmarks are shared or the fit is degenerate.
    fn loop_closure_factor(
        &self,
        left_id: TimeCamId,
        right_id: TimeCamId,
    ) -> Option<RelativePoseFactor> {
        let calibration = self.mapper.calibration.as_ref()?;
        let left_pose = self.mapper.frame_poses.get(&left_id.frame_id)?.clone();
        let right_pose = self.mapper.frame_poses.get(&right_id.frame_id)?.clone();
        let t_imu_cam_r = calibration.camera_to_imu(right_id.cam_id)?.clone();
        let t_world_cam_r = right_pose.compose(&t_imu_cam_r);
        let t_cam_r_world = t_world_cam_r.inverse();

        // `loop_pairs` come straight from `match_new_keyframe`, which inserts
        // `feature_match_data` under `(query_id, other_id)`.
        let data = self.mapper.feature_match_data.get(&(left_id, right_id))?;

        // Geometric plausibility gate: compare the loop's two-view RANSAC
        // rotation with the current VIO relative rotation. A false loop from
        // repeated structure disagrees grossly; a genuine loop, whose
        // translation may have drifted, agrees on rotation.
        {
            let vio_relative =
                self.camera_relative_pose(left_id, &left_pose, right_id, &right_pose)?;
            let measured = data.t_i_j.clone();
            let delta = vio_relative.rotation.inverse() * measured.rotation;
            let angle_deg = delta.angle().to_degrees();
            if angle_deg > self.config.loop_closure_max_rotation_error_deg {
                mapper_trace!(
                    "loop_closure_factor: reject rotation mismatch {angle_deg:.1} deg for {left_id:?}/{right_id:?}"
                );
                return None;
            }
        }

        // Metric loop recovery without requiring the new keyframe to already
        // own map landmarks (it never does: `setup_opt` predates it). The old
        // keyframe's landmarks are metric world points; each matched query
        // feature supplies a bearing. With the reliable two-view RANSAC
        // rotation `R` (from `t_i_j`), the metric translation `t` solves the
        // bearing constraint `d × (R * p_old + t) = 0`, which is linear in `t`:
        //
        //     [d]x * t = -[d]x * (R * p_old)
        //
        // Stacking at least two non-degenerate inliers gives `t`. The per-inlier
        // angular residual is a genuine geometric verification, so false loops
        // (repeated structure) are rejected by their large residual rather than
        // by the blunt VIO-prior gate above.
        let query_features = self.mapper.feature_corners.get(&left_id)?;
        let rotation = data.t_i_j.rotation;
        let mut normal = Matrix3::zeros();
        let mut rhs = Vector3::zeros();
        let mut correspondences: Vec<(Vector3<f64>, Vector3<f64>, Vector3<f64>)> = Vec::new();
        for &(query_feature, old_feature) in &data.inliers {
            let Some(landmark) = self
                .mapper
                .lmdb
                .landmark_for_observation(right_id, old_feature)
            else {
                continue;
            };
            let Some(p_host) = landmark.position_in_host() else {
                continue;
            };
            let Some(host_pose) = self.mapper.frame_poses.get(&landmark.host.frame_id) else {
                continue;
            };
            let Some(host_extrinsic) = calibration.camera_to_imu(landmark.host.cam_id) else {
                continue;
            };
            let p_world = host_pose
                .compose(host_extrinsic)
                .transform_point(&Point3::from(p_host))
                .coords;
            let p_old_cam = t_cam_r_world.transform_point(&Point3::from(p_world)).coords;
            let Some(ray) = query_features.rays.get(query_feature as usize) else {
                continue;
            };
            let d = Vector3::new(ray[0], ray[1], ray[2]);
            if !d.iter().all(|v| v.is_finite()) || d.norm() < 1e-9 {
                continue;
            }
            let d = d.normalize();
            let rotated = rotation.transform_vector(&p_old_cam);
            let skew = skew_vector(&d);
            normal += skew.transpose() * skew;
            rhs += -skew.transpose() * (skew * rotated);
            correspondences.push((d, rotated, p_old_cam));
        }
        mapper_trace!(
            "loop_closure_factor: metric candidates {}/{} {left_id:?}/{right_id:?}",
            correspondences.len(),
            data.inliers.len()
        );
        // A well-conditioned bearing system needs at least two inliers; require
        // the configured minimum before trusting the translation.
        if correspondences.len() >= self.config.loop_closure_min_correspondences.max(3) {
            if let Some(normal_inv) = normal.try_inverse() {
                let translation = normal_inv * rhs;
                // Geometric verification: angular residual between each query
                // bearing and the reprojected point.
                let mut residuals: Vec<f64> = correspondences
                    .iter()
                    .filter_map(|(d, rotated, _)| {
                        let predicted = rotated + translation;
                        let norm = predicted.norm();
                        if norm < 1e-9 {
                            return None;
                        }
                        let cos = (d.dot(&predicted) / norm).clamp(-1.0, 1.0);
                        Some(cos.acos().to_degrees())
                    })
                    .collect();
                residuals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let median = residuals[residuals.len() / 2];
                if median <= self.config.loop_closure_max_metric_residual_deg {
                    // `rotation`/`translation` relate the two *cameras*; the
                    // factor constrains the IMU poses.
                    let t_cl_cr = SE3::new(rotation, translation);
                    let t_right_left =
                        self.imu_right_left_from_cameras(left_id, right_id, &t_cl_cr)?;
                    let q = t_right_left.rotation.quaternion();
                    return Some(self.build_loop_factor(
                        right_id.frame_id,
                        left_id.frame_id,
                        t_right_left.translation,
                        [q.w, q.i, q.j, q.k],
                        true,
                        correspondences.len(),
                    ));
                }
                mapper_trace!(
                    "loop_closure_factor: metric reject median residual {median:.1} deg ({}/{} corr) {left_id:?}/{right_id:?}",
                    correspondences.len(),
                    data.inliers.len()
                );
            }
        }

        // Fallback: the two-view RANSAC measurement is scale-free, but its
        // rotation is a valid, VIO-independent loop constraint. Keep the
        // translation at the current VIO estimate (neutral) and put near-zero
        // information on it, so only rotation closes the loop (what removes yaw
        // drift, the dominant long-horizon error mode).
        //
        // A 2-3 inlier "loop" must not carry the same authority as a 100-inlier
        // one, so the factor is gated on inlier count and its information is
        // scaled by that count (see `build_loop_factor`).
        let inliers = data.inliers.len();
        let min_rotation_inliers = self.config.loop_closure_min_correspondences / 2;
        if inliers < min_rotation_inliers.max(5) {
            return None;
        }
        let relative = right_pose.inverse().compose(&left_pose);
        // `data.t_i_j` is the cameras' `T_cl_cr`; the factor wants the IMU
        // poses' `T_ir_il`.
        let rotation = self
            .imu_right_left_from_cameras(left_id, right_id, &data.t_i_j)?
            .rotation;
        let q = rotation.quaternion();
        Some(self.build_loop_factor(
            right_id.frame_id,
            left_id.frame_id,
            relative.translation,
            [q.w, q.i, q.j, q.k],
            false,
            inliers,
        ))
    }

    /// Assemble a loop `RelativePoseFactor`.
    ///
    /// When `metric` is true the information matrix is strong on all six DOF;
    /// otherwise only rotation is constrained (`1e-6` on translation). The
    /// information is scaled by `support` (the correspondence/inlier count)
    /// relative to `loop_closure_min_correspondences`, capped at 3x, so weak
    /// loops contribute weakly.
    fn build_loop_factor(
        &self,
        from: u64,
        to: u64,
        translation: Vector3<f64>,
        rotation: [f64; 4],
        metric: bool,
        support: usize,
    ) -> RelativePoseFactor {
        let reference = self.config.loop_closure_min_correspondences.max(1) as f64;
        let support_scale = (support as f64 / reference).clamp(0.25, 3.0);
        let strong = self.config.loop_closure_weight * support_scale / 1e-3;
        let weak = 1e-6;
        let mut information = vec![0.0; 36];
        for i in 0..6 {
            let is_translation = i < 3;
            let value = if metric || !is_translation {
                strong
            } else {
                weak
            };
            information[i * 6 + i] = value;
        }
        RelativePoseFactor {
            from,
            to,
            translation: translation.into(),
            rotation,
            information,
            weight: 1.0,
        }
    }

    /// L1 projection re-observation: project persistent landmarks into
    /// `query_id` using the current pose and add descriptor matches found in a
    /// pixel window as new inlier pairs.
    ///
    /// Returns the number of accepted projection matches. Only landmarks
    /// hosted within `projection_host_window` keyframe-ranks of the query are
    /// considered (a cheap covisibility proxy), and only the highest-scoring
    /// descriptor within `projection_search_radius_px` under
    /// `projection_max_hamming` is accepted. New pairs are inserted into
    /// `feature_match_data`/`feature_matches` with the host as the older
    /// image, so `build_tracks` folds them into longer tracks.
    fn projection_rematch(&mut self, query_id: TimeCamId) -> usize {
        let Some(calibration) = self.mapper.calibration.clone() else {
            return 0;
        };
        let Some(query_pose) = self.mapper.frame_poses.get(&query_id.frame_id).cloned() else {
            return 0;
        };
        let Some(query_camera) = calibration.camera(query_id.cam_id).copied() else {
            return 0;
        };
        let Some(t_imu_cam_q) = calibration.camera_to_imu(query_id.cam_id).cloned() else {
            return 0;
        };
        let Some(query_features) = self.mapper.feature_corners.get(&query_id) else {
            return 0;
        };
        let query_rank = self
            .keyframe_rank
            .get(&query_id.frame_id)
            .copied()
            .unwrap_or(0);
        let host_window = self.config.projection_host_window;
        let radius = self.config.projection_search_radius_px as f32;
        let radius_sq = radius * radius;
        let max_hamming = self.config.projection_max_hamming;

        // Snapshot the candidate landmarks and their host observations before
        // mutating the match graph below (borrow checker: `self.mapper.lmdb`
        // is read while `feature_match_data` is written).
        let candidates: Vec<(TimeCamId, u64, Point3<f64>, [u8; 32])> = self
            .mapper
            .lmdb
            .landmarks
            .values()
            .filter_map(|landmark| {
                let host = landmark.host;
                if host.frame_id == query_id.frame_id {
                    return None;
                }
                let host_rank = self.keyframe_rank.get(&host.frame_id).copied().unwrap_or(0);
                if query_rank.abs_diff(host_rank) > host_window {
                    return None;
                }
                let position_host = landmark.position_in_host()?;
                let observation = landmark
                    .observations
                    .iter()
                    .find(|observation| observation.image == host)?;
                let host_features = self.mapper.feature_corners.get(&host)?;
                let descriptor = host_features
                    .descriptors
                    .get(usize::try_from(observation.feature_id).ok()?)?;
                Some((
                    host,
                    observation.feature_id,
                    Point3::from(position_host),
                    *descriptor,
                ))
            })
            .collect();

        mapper_trace!(
            "projection_rematch: query={query_id:?} landmarks={} candidates={}",
            self.mapper.lmdb.landmarks.len(),
            candidates.len()
        );
        let mut added = 0usize;
        let mut touched: BTreeSet<ImagePair> = BTreeSet::new();
        for (host, host_feature, position_host, descriptor) in candidates {
            let Some(t_imu_cam_h) = calibration.camera_to_imu(host.cam_id).cloned() else {
                continue;
            };
            let Some(host_pose) = self.mapper.frame_poses.get(&host.frame_id).cloned() else {
                continue;
            };
            // T_w_c = T_w_i * T_i_c, then express the host-camera point in the
            // query camera frame: T_cq_ch = (T_w_cq)^-1 * T_w_ch.
            let t_w_cq = query_pose.compose(&t_imu_cam_q);
            let t_w_ch = host_pose.compose(&t_imu_cam_h);
            let t_cq_ch = t_w_cq.inverse().compose(&t_w_ch);
            let point_query = t_cq_ch.transform_point(&position_host);
            let Some(projected) = query_camera.project(&point_query) else {
                continue;
            };
            if point_query.z <= 0.0 {
                continue;
            }
            // Best descriptor within the pixel window.
            let mut best: Option<(u32, u64)> = None;
            for (index, corner) in query_features.corners.iter().enumerate() {
                let dx = corner.x as f32 - projected.x as f32;
                let dy = corner.y as f32 - projected.y as f32;
                if dx * dx + dy * dy > radius_sq {
                    continue;
                }
                let Some(query_descriptor) = query_features.descriptors.get(index) else {
                    continue;
                };
                let distance = hamming_distance(&descriptor, query_descriptor);
                if distance > max_hamming {
                    continue;
                }
                if best.is_none_or(|(best_distance, _)| distance < best_distance) {
                    best = Some((distance, index as u64));
                }
            }
            let Some((_distance, query_feature)) = best else {
                continue;
            };
            let pair = (host, query_id);
            let entry = self
                .mapper
                .feature_match_data
                .entry(pair)
                .or_insert_with(|| NfrMapperMatchData {
                    t_i_j: t_cq_ch.clone(),
                    matches: Vec::new(),
                    inliers: Vec::new(),
                });
            // One-to-one: skip if either endpoint already claimed in this pair.
            if entry
                .inliers
                .iter()
                .any(|(left, right)| *left == host_feature || *right == query_feature)
            {
                continue;
            }
            entry.matches.push((host_feature, query_feature));
            entry.inliers.push((host_feature, query_feature));
            touched.insert(pair);
            added += 1;
        }
        mapper_trace!("projection_rematch: query={query_id:?} added={added}");
        // Reflect the projection inliers in the inlier-only `feature_matches`
        // view for exactly the pairs this call touched, so `build_tracks`
        // folds them into longer tracks. Existing pairs keep their prior
        // entries for untouched pairs.
        for pair in touched {
            if let Some(data) = self.mapper.feature_match_data.get(&pair) {
                self.mapper
                    .feature_matches
                    .insert(pair, MatchData::new(data.inliers.clone()));
            }
        }
        added
    }

    /// Rule 3: the exact tail of `NfrMapper::run_headless`
    /// (`build_tracks -> setup_opt -> optimize -> filter_outliers ->
    /// optimize`), called through the same public methods `run_headless`
    /// itself calls. `num_opt_iter` is the LM iteration budget passed to
    /// both `optimize` calls: the periodic trigger passes
    /// `config.periodic_iterations` (small, warm-started off the persistent
    /// `GlobalBaOptimizerState`), while [`Self::finalize`] passes
    /// `config.headless.num_opt_iter` (the same unbounded budget
    /// `run_headless` itself uses) so the shipped trajectory's last
    /// optimization is not a capped approximation of the offline path's.
    /// Re-derive loop-closure relative-pose factors from the current map for
    /// every collected loop pair. Called after `setup_opt` in `optimize_pass`,
    /// so the factors reflect the freshly rebuilt landmark positions.
    fn rebuild_loop_factors(&self) -> Vec<RelativePoseFactor> {
        if !self.config.loop_closure_factors || self.loop_pairs.is_empty() {
            return Vec::new();
        }
        let mut factors = Vec::new();
        for &(left_id, right_id) in &self.loop_pairs {
            if let Some(factor) = self.loop_closure_factor(left_id, right_id) {
                factors.push(factor);
            }
        }
        mapper_trace!(
            "loop_closure_factors: pairs={} accepted={}",
            self.loop_pairs.len(),
            factors.len()
        );
        factors
    }

    /// Cumulative refinement uses current poses, including background BA merges.
    /// Bound the dense 3N solve (quadratic storage, cubic worst-case work).
    fn refresh_imu_factors(&mut self) {
        if self.config.imu_preintegration_weight > 0.0 && !self.imu_pairs.is_empty() {
            const MAX_IMU_PAIRS: usize = 2000;
            if self.imu_pairs.len() > MAX_IMU_PAIRS {
                mapper_trace!(
                    "imu velocity refresh skipped: {} pairs",
                    self.imu_pairs.len()
                );
                return;
            }
            let pairs = self
                .imu_pairs
                .iter()
                .filter_map(|(from, to, delta)| {
                    Some((
                        *from,
                        *to,
                        self.mapper.frame_poses.get(from)?.clone(),
                        self.mapper.frame_poses.get(to)?.clone(),
                        delta.dt,
                        delta.position,
                        delta.velocity,
                    ))
                })
                .collect::<Vec<_>>();
            self.mapper.frame_velocities = crate::mapper::imu_factor::refine_pair_velocities(
                &pairs,
                &self.mapper.frame_velocities,
            );
            self.mapper.factors.imu_relative_pose = self
                .imu_pairs
                .iter()
                .filter_map(|(from, to, delta)| {
                    self.mapper.frame_poses.get(to)?;
                    crate::mapper::imu_factor::relative_pose_factor_from_delta(
                        *from,
                        *to,
                        self.mapper.frame_poses.get(from)?.clone(),
                        *self.mapper.frame_velocities.get(from)?,
                        delta,
                        self.config.imu_preintegration_weight,
                    )
                })
                .collect();
        }
    }

    /// Build the joint solver's transient factor lists from `imu_ba_pairs`,
    /// or two empty `Vec`s if joint VI-BA is disabled, calibration is
    /// missing, or the pair count exceeds the same bound
    /// `refresh_imu_factors` uses for the frozen-velocity path (bounding the
    /// per-pass cost of a very long uninterrupted sequence). Callers use an
    /// empty result as the signal to keep calling the unmodified pose-only
    /// `NfrMapper::optimize`/`optimize_with_extra_factors`, so this method
    /// alone gates every bit of extra joint-solver cost.
    fn build_joint_imu_factors(
        &self,
    ) -> (
        Vec<crate::mapper::imu_ba::ImuPreintegratedFactor>,
        Vec<crate::mapper::imu_ba::BiasRandomWalkFactor>,
    ) {
        if self.config.joint_vi_ba_weight <= 0.0 || self.imu_ba_pairs.is_empty() {
            return (Vec::new(), Vec::new());
        }
        const MAX_IMU_BA_PAIRS: usize = 2000;
        if self.imu_ba_pairs.len() > MAX_IMU_BA_PAIRS {
            mapper_trace!(
                "joint VI-BA factor build skipped: {} pairs",
                self.imu_ba_pairs.len()
            );
            return (Vec::new(), Vec::new());
        }
        let Some(calibration) = self.mapper.calibration.as_ref() else {
            return (Vec::new(), Vec::new());
        };
        let bias_noise =
            crate::mapper::imu_ba::bias_random_walk_noise_from_calibration(calibration);
        let weight = self.config.joint_vi_ba_weight;
        let mut imu_factors = Vec::with_capacity(self.imu_ba_pairs.len());
        let mut bias_factors = Vec::with_capacity(self.imu_ba_pairs.len());
        for (from, to, delta) in &self.imu_ba_pairs {
            imu_factors.push(crate::mapper::imu_ba::ImuPreintegratedFactor {
                from: *from,
                to: *to,
                delta: delta.clone(),
                weight,
            });
            bias_factors.push(crate::mapper::imu_ba::BiasRandomWalkFactor {
                from: *from,
                to: *to,
                dt: delta.delta_time,
                noise: bias_noise,
                weight,
            });
        }
        (imu_factors, bias_factors)
    }

    fn optimize_pass(
        &mut self,
        num_opt_iter: usize,
    ) -> Result<
        (
            NfrMapperOptimizeReport,
            NfrMapperFilterReport,
            NfrMapperOptimizeReport,
        ),
        OnlineMapperError,
    > {
        let _ = self.mapper.build_tracks();
        if self.config.track_check_max_residual_deg > 0.0 {
            drop_tracks_inconsistent_with_poses(
                &mut self.mapper,
                &self.reference_poses,
                self.config.track_check_max_residual_deg,
            );
        }
        let _ = self
            .mapper
            .setup_opt()
            .map_err(|_| OnlineMapperError::MissingCalibration)?;
        // Re-derive loop factors from the freshly rebuilt map, so they are
        // consistent with the current landmark positions rather than stale
        // snapshots from when the loop was first matched.
        let loop_factors = self.rebuild_loop_factors();
        self.refresh_imu_factors();
        let (imu_factors, bias_factors) = self.build_joint_imu_factors();
        let use_joint = !imu_factors.is_empty() || !bias_factors.is_empty();
        let gravity_world = crate::mapper::imu_factor::gravity_world();
        let first_optimize = if use_joint {
            self.mapper.optimize_joint_with_extra_factors(
                &loop_factors,
                &imu_factors,
                &bias_factors,
                gravity_world,
                num_opt_iter,
            )
        } else {
            self.mapper
                .optimize_with_extra_factors(&loop_factors, num_opt_iter)
        }
        .map_err(|_| OnlineMapperError::MissingCalibration)?;
        let filter = self
            .mapper
            .filter_outliers(
                self.config.headless.outlier_threshold,
                self.config.headless.min_num_obs,
            )
            .map_err(|_| OnlineMapperError::MissingCalibration)?;
        let second_optimize = if use_joint {
            self.mapper.optimize_joint_with_extra_factors(
                &loop_factors,
                &imu_factors,
                &bias_factors,
                gravity_world,
                num_opt_iter,
            )
        } else {
            self.mapper
                .optimize_with_extra_factors(&loop_factors, num_opt_iter)
        }
        .map_err(|_| OnlineMapperError::MissingCalibration)?;
        if self.config.local_ba_window > 0 {
            let local = self
                .mapper
                .optimize_local_window(self.config.local_ba_window, self.config.local_ba_iterations)
                .map_err(|_| OnlineMapperError::MissingCalibration)?;
            mapper_trace!(
                "local_ba: window={} poses={} landmarks={} cost {:.3}->{:.3}",
                self.config.local_ba_window,
                local.pose_count,
                local.landmark_count,
                local.initial_cost,
                local.final_cost
            );
        }
        hold_gauge(
            &mut self.mapper.frame_poses,
            &mut self.mapper.frame_velocities,
            &self.reference_poses,
        );
        Ok((first_optimize, filter, second_optimize))
    }

    /// Run a final, full-budget `optimize_pass` (unconditionally, regardless
    /// of the periodic trigger's cadence) and return the propagated
    /// trajectory. Call this once the packet channel/source is exhausted.
    ///
    /// Joins any in-flight background optimize job first (rule 3) so the
    /// final pass warm-starts from the freshest `GlobalBaOptimizerState`
    /// and does not race a background merge landing mid-solve; this is the
    /// one place `OnlineNfrMapper` blocks on the background thread, and it
    /// only does so once, at the natural end of the run.
    pub fn finalize(&mut self) -> Result<OnlineFinalReport, OnlineMapperError> {
        mapper_trace!(
            "finalize: enter, pending_optimizer={}",
            self.pending_optimizer.is_some()
        );
        if let Some(handle) = self.pending_optimizer.take() {
            mapper_trace!("finalize: joining in-flight background optimize job");
            let result = handle.join().expect("background optimize thread panicked");
            mapper_trace!("finalize: background optimize job joined");
            self.merge_background_result(result);
        }
        mapper_trace!("finalize: optimize_pass start");
        let (first_optimize, filter, second_optimize) =
            self.optimize_pass(self.config.headless.num_opt_iter)?;
        mapper_trace!("finalize: optimize_pass done");
        self.total_optimize_passes += 1;
        Ok(OnlineFinalReport {
            first_optimize,
            filter,
            second_optimize,
            result: self.mapper.result(),
            trajectory_tum: self.mapper.trajectory_tum(),
        })
    }

    /// Non-blocking: if the in-flight background optimize job (if any) has
    /// finished, join and merge it, returning its breakdown. Called at the
    /// top of every [`Self::ingest_packet`] so a completed job is merged
    /// promptly without ever making ingestion wait for it.
    fn poll_pending_optimizer(&mut self) -> Option<BackgroundOptimizeBreakdown> {
        let finished = self
            .pending_optimizer
            .as_ref()
            .is_some_and(|handle| self.config.deterministic || handle.is_finished());
        if !finished {
            return None;
        }
        let handle = self.pending_optimizer.take().expect("checked Some above");
        let result = handle.join().expect("background optimize thread panicked");
        let breakdown = result.breakdown;
        self.merge_background_result(result);
        Some(breakdown)
    }

    /// Apply a finished background job's result to the live mapper state.
    /// Only poses present in the snapshot are overwritten -- a keyframe
    /// detected *after* the snapshot was taken keeps its live incremental
    /// pose estimate rather than being touched by a solve that never saw
    /// it. The result is first moved back to the VIO world ([`hold_gauge`]),
    /// where those later keyframes are.
    /// `optimizer_state` (lambda/lambda_vee) is always taken from the
    /// background result so the next job's warm start continues from it.
    fn merge_background_result(&mut self, mut result: BackgroundOptimizeResult) {
        hold_gauge(
            &mut result.poses,
            &mut result.velocities,
            &self.reference_poses,
        );
        let newest_in_snapshot = result.poses.keys().next_back().copied();
        for (frame_id, pose) in result.poses {
            self.mapper.frame_poses.insert(frame_id, pose);
        }
        if self.config.propagate_merge_correction {
            if let Some(newest) = newest_in_snapshot {
                self.propagate_merge_correction(newest);
            }
        }
        // Joint-VI-BA-refined state (a no-op merge when the joint solver did
        // not run this pass: `optimizer_snapshot` seeds these three maps
        // from the same live values, so an unrun joint pass merges each
        // entry back onto itself).
        for (frame_id, velocity) in result.velocities {
            self.mapper.frame_velocities.insert(frame_id, velocity);
        }
        for (frame_id, bias) in result.gyro_biases {
            self.mapper.frame_gyro_bias.insert(frame_id, bias);
        }
        for (frame_id, bias) in result.accel_biases {
            self.mapper.frame_accel_bias.insert(frame_id, bias);
        }
        // Surface the persistent track graph and landmark database on the live
        // mapper.  The snapshot was cloned from the live mapper and then
        // advanced by `build_tracks`/`setup_opt`/`filter_outliers`, so its
        // landmark state is the freshest available; keyframes detected after
        // the snapshot was taken simply have no landmarks yet and are picked
        // up by the next `build_tracks`.  This is what makes the map
        // persistent between optimizations instead of empty until `finalize`.
        if !result.feature_tracks.is_empty() {
            self.mapper.feature_tracks = result.feature_tracks;
        }
        if !result.lmdb.landmarks.is_empty() {
            self.mapper.lmdb = result.lmdb;
        }
        self.mapper.optimizer_state = result.optimizer_state;
        self.last_optimize_duration = Duration::from_secs_f64(result.breakdown.total_seconds);
        self.total_optimize_passes += 1;
    }

    /// Under [`OnlineMapperConfig::propagate_merge_correction`]: set
    /// `T_map_vio` from the newest merged keyframe and move every keyframe
    /// ingested after it from its raw VIO pose into the map frame.
    fn propagate_merge_correction(&mut self, newest: u64) {
        let (Some(merged), Some(raw)) = (
            self.mapper.frame_poses.get(&newest),
            self.reference_poses.get(&newest),
        ) else {
            return;
        };
        let correction = merged.compose(&raw.inverse());
        let later = self
            .reference_poses
            .range(newest + 1..)
            .map(|(&id, raw)| (id, correction.compose(raw)))
            .collect::<Vec<_>>();
        for (id, pose) in later {
            if self.mapper.frame_poses.contains_key(&id) {
                self.mapper.frame_poses.insert(id, pose);
            }
        }
        self.map_from_vio = Some(correction);
    }

    /// Rule 3: clone the current mapper state and run one periodic
    /// `optimize_pass`-equivalent sequence on the clone, on a dedicated
    /// thread, so ingestion (`detect`/`stereo`/`match_new_keyframe`, the
    /// cheap per-packet work) is never blocked by it. The clone is a
    /// snapshot: it does not observe any packet ingested after this call
    /// returns, and the live mapper is not touched until
    /// [`Self::poll_pending_optimizer`] or [`Self::finalize`] merges the
    /// result back.
    fn spawn_background_optimize(&mut self) {
        // The accepted loops' relative-pose factors (empty unless
        // `loop_closure_factors`), from the live map as `optimize_pass`
        // derives them: without them the periodic passes saw a loop only
        // through shared landmarks.
        let loop_factors = self.rebuild_loop_factors();
        self.refresh_imu_factors();
        let (imu_factors, bias_factors) = self.build_joint_imu_factors();
        let use_joint = !imu_factors.is_empty() || !bias_factors.is_empty();
        let gravity_world = crate::mapper::imu_factor::gravity_world();
        let mut snapshot = self.mapper.optimizer_snapshot();
        let track_check = (self.config.track_check_max_residual_deg > 0.0).then(|| {
            (
                self.reference_poses.clone(),
                self.config.track_check_max_residual_deg,
            )
        });
        let periodic_iterations = self.config.periodic_iterations;
        let outlier_threshold = self.config.headless.outlier_threshold;
        let min_num_obs = self.config.headless.min_num_obs;
        self.last_optimize_started_at = Some(Instant::now());
        self.pending_optimizer = Some(std::thread::spawn(move || {
            // Best-effort below-normal OS priority (see `crate::rt_priority`)
            // for this dedicated per-pass thread, same rationale as
            // `run_mapper_thread`'s: this pass must not win scheduling
            // contention against the real-time frontend/estimator threads.
            crate::rt_priority::set_current_thread_priority_below_normal_best_effort();
            // Run the whole periodic sequence inside a small, dedicated rayon
            // pool instead of the process-wide one. This pass's
            // `linearize_vision`/landmark-reduction `par_iter` work would
            // otherwise contend with the live VIO thread's own `--threads`
            // pool for cores; capping this background thread's own
            // parallelism keeps it from taking them, matching the joint VI-BA
            // background pass's fix for the same failure mode (uncapped, a
            // periodic background pass regressed VIO wall time 25-45% in
            // real runs -- see `docs/vi_slam_global_consistency_plan.md`
            // section 1.8 and the joint VI-BA background-thread commit
            // message). `1` leaves every other core to the real-time threads.
            const BACKGROUND_OPTIMIZE_THREADS: usize = 1;
            let run_pass = move || {
                let total_start = Instant::now();
                let start = Instant::now();
                let _ = snapshot.build_tracks();
                if let Some((reference_poses, max_residual_deg)) = &track_check {
                    drop_tracks_inconsistent_with_poses(
                        &mut snapshot,
                        reference_poses,
                        *max_residual_deg,
                    );
                }
                let build_tracks_seconds = start.elapsed().as_secs_f64();

                let start = Instant::now();
                // Calibration is always present on an online mapper (checked in
                // `OnlineNfrMapper::new`'s callers); a missing-calibration error
                // here would mean the snapshot itself is malformed, which
                // `ingest_packet` already could not have produced.
                let _ = snapshot.setup_opt();
                let setup_opt_seconds = start.elapsed().as_secs_f64();

                let start = Instant::now();
                if use_joint {
                    let _ = snapshot.optimize_joint_with_extra_factors(
                        &loop_factors,
                        &imu_factors,
                        &bias_factors,
                        gravity_world,
                        periodic_iterations,
                    );
                } else {
                    let _ =
                        snapshot.optimize_with_extra_factors(&loop_factors, periodic_iterations);
                }
                let optimize1_seconds = start.elapsed().as_secs_f64();

                let start = Instant::now();
                let _ = snapshot.filter_outliers(outlier_threshold, min_num_obs);
                let filter_seconds = start.elapsed().as_secs_f64();

                let start = Instant::now();
                if use_joint {
                    let _ = snapshot.optimize_joint_with_extra_factors(
                        &loop_factors,
                        &imu_factors,
                        &bias_factors,
                        gravity_world,
                        periodic_iterations,
                    );
                } else {
                    let _ =
                        snapshot.optimize_with_extra_factors(&loop_factors, periodic_iterations);
                }
                let optimize2_seconds = start.elapsed().as_secs_f64();

                BackgroundOptimizeResult {
                    poses: snapshot.frame_poses,
                    optimizer_state: snapshot.optimizer_state,
                    feature_tracks: snapshot.feature_tracks,
                    lmdb: snapshot.lmdb,
                    velocities: snapshot.frame_velocities,
                    gyro_biases: snapshot.frame_gyro_bias,
                    accel_biases: snapshot.frame_accel_bias,
                    breakdown: BackgroundOptimizeBreakdown {
                        build_tracks_seconds,
                        setup_opt_seconds,
                        optimize1_seconds,
                        filter_seconds,
                        optimize2_seconds,
                        total_seconds: total_start.elapsed().as_secs_f64(),
                    },
                }
            };
            if let Ok(pool) = rayon::ThreadPoolBuilder::new()
                .num_threads(BACKGROUND_OPTIMIZE_THREADS)
                .build()
            {
                return pool.install(run_pass);
            }
            run_pass()
        }));
    }
}

impl OnlineNfrMapper {
    /// The BoW candidates matched per new keyframe
    /// ([`OnlineMapperConfig::match_top_k`]).
    pub fn match_top_k(&self) -> usize {
        self.config.match_top_k
    }

    /// Changes [`OnlineMapperConfig::match_top_k`] for the packets ingested
    /// from now on (used by [`run_mapper_thread_with_catch_up`]).
    pub fn set_match_top_k(&mut self, match_top_k: usize) {
        self.config.match_top_k = match_top_k;
    }
}

/// Catch-up policy for [`run_mapper_thread_with_catch_up`]: while more than
/// `backlog_threshold` packets wait, ingest with `match_top_k` lowered to
/// `reduced_top_k`.
///
/// Every packet is still ingested (its poses and marginalization prior go
/// into the map, so the pose graph stays connected); only the loop and
/// temporal candidate matching, the mapper's dominant per-packet cost, is
/// cut. A mapper that has fallen behind catches up instead of growing its
/// queue until the VIO blocks on the full channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MapperCatchUp {
    pub backlog_threshold: usize,
    pub reduced_top_k: usize,
}

/// Stereo points farther than this are left out of the loop metric check.
const STEREO_POINT_MAX_DEPTH_M: f64 = 8.0;

/// Stereo depth limit of the point-by-point loop check. The check compares
/// angles, and a far point's depth error moves its projection only by the
/// loop's translation over its depth, so it can use far points.
pub const POINTWISE_MAX_DEPTH_M: f64 = 40.0;

/// One stereo point of a loop match and the other keyframe's ray to it.
#[derive(Clone, Copy, Debug)]
struct PointwiseObservation {
    match_index: usize,
    /// In the frame of the camera that triangulated it.
    point: Vector3<f64>,
    /// Unit ray in the other camera.
    bearing: Vector3<f64>,
    /// `point` is in the left camera (its ray is in the right one).
    point_in_left: bool,
}

/// The point in the observing camera's frame, under `T_l_r = (rotation,
/// translation)` (`p_left = rotation * p_right + translation`).
fn pointwise_predicted(
    o: &PointwiseObservation,
    rotation: &Matrix3<f64>,
    translation: &Vector3<f64>,
) -> Vector3<f64> {
    if o.point_in_left {
        rotation.transpose() * (o.point - translation)
    } else {
        rotation * o.point + translation
    }
}

/// Angle (radians) between an observation's ray and its predicted point.
fn pointwise_residual(
    o: &PointwiseObservation,
    rotation: &Matrix3<f64>,
    translation: &Vector3<f64>,
) -> f64 {
    let predicted = pointwise_predicted(o, rotation, translation);
    let norm = predicted.norm();
    if norm < 1e-9 {
        return std::f64::consts::PI;
    }
    (o.bearing.dot(&predicted) / norm).clamp(-1.0, 1.0).acos()
}

/// Least-squares translation for a fixed rotation from the linear
/// constraints `bearing x predicted = 0`.
fn pointwise_translation(
    observations: &[&PointwiseObservation],
    rotation: &Matrix3<f64>,
) -> Option<Vector3<f64>> {
    let mut a = Matrix3::zeros();
    let mut b = Vector3::zeros();
    for o in observations {
        // bearing x (M t + c) = 0, with M, c from the point's direction.
        let skew = skew_vector(&o.bearing);
        let (m, c) = if o.point_in_left {
            (-rotation.transpose(), rotation.transpose() * o.point)
        } else {
            (Matrix3::identity(), rotation * o.point)
        };
        let j = skew * m;
        a += j.transpose() * j;
        b -= j.transpose() * (skew * c);
    }
    a.try_inverse().map(|inverse| inverse * b)
}

/// `T_l_r` fitted to stereo-point observations: RANSAC over 2-point
/// translations with the rotation prior, then Gauss-Newton over rotation
/// and translation on the inliers (angle residuals within `threshold`).
fn fit_pose_pointwise(
    observations: &[PointwiseObservation],
    prior: &Matrix3<f64>,
    threshold: f64,
) -> Option<(Matrix3<f64>, Vector3<f64>)> {
    const MIN_OBSERVATIONS: usize = 8;
    const ITERATIONS: usize = 200;
    if observations.len() < MIN_OBSERVATIONS {
        return None;
    }
    let inliers_of = |rotation: &Matrix3<f64>, translation: &Vector3<f64>| {
        observations
            .iter()
            .filter(|o| pointwise_residual(o, rotation, translation) <= threshold)
            .collect::<Vec<_>>()
    };
    // Deterministic xorshift, as in `fit_rigid_ransac`.
    let mut state = 0x9e37_79b9_7f4a_7c15_u64 ^ observations.len() as u64;
    let mut next = |n: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % n as u64) as usize
    };
    let mut best: Option<(usize, Vector3<f64>)> = None;
    for _ in 0..ITERATIONS {
        let (i, j) = (next(observations.len()), next(observations.len()));
        if i == j {
            continue;
        }
        let Some(translation) = pointwise_translation(&[&observations[i], &observations[j]], prior)
        else {
            continue;
        };
        let count = inliers_of(prior, &translation).len();
        if best.is_none_or(|(best_count, _)| count > best_count) {
            best = Some((count, translation));
        }
    }
    let (_, mut translation) = best?;
    let mut rotation = *prior;
    // Gauss-Newton on the inliers: rotation update exp(w) * R, numeric
    // Jacobian of the ray-minus-unit-prediction residual.
    for _ in 0..5 {
        let inliers = inliers_of(&rotation, &translation);
        if inliers.len() < MIN_OBSERVATIONS {
            return None;
        }
        let residual = |rotation: &Matrix3<f64>, translation: &Vector3<f64>| {
            inliers
                .iter()
                .flat_map(|o| {
                    let p = pointwise_predicted(o, rotation, translation);
                    let r = p / p.norm().max(1e-9) - o.bearing;
                    [r.x, r.y, r.z]
                })
                .collect::<Vec<_>>()
        };
        let apply = |delta: &[f64; 6]| {
            let w = Vector3::new(delta[0], delta[1], delta[2]);
            let update = nalgebra::Rotation3::new(w).into_inner();
            (
                update * rotation,
                translation + Vector3::new(delta[3], delta[4], delta[5]),
            )
        };
        let r0 = residual(&rotation, &translation);
        let mut jacobian = nalgebra::DMatrix::<f64>::zeros(r0.len(), 6);
        const H: f64 = 1e-6;
        for k in 0..6 {
            let mut delta = [0.0; 6];
            delta[k] = H;
            let (rk, tk) = apply(&delta);
            for (row, (a, b)) in residual(&rk, &tk).iter().zip(&r0).enumerate() {
                jacobian[(row, k)] = (a - b) / H;
            }
        }
        let r0 = nalgebra::DVector::from_vec(r0);
        let jt = jacobian.transpose();
        let Some(step) = (&jt * &jacobian)
            .try_inverse()
            .map(|inverse| -(inverse * (jt * r0)))
        else {
            break;
        };
        let delta = [step[0], step[1], step[2], step[3], step[4], step[5]];
        (rotation, translation) = apply(&delta);
        if step.norm() < 1e-9 {
            break;
        }
    }
    (inliers_of(&rotation, &translation).len() >= MIN_OBSERVATIONS)
        .then_some((rotation, translation))
}

/// `T_l_r` with `left ~ T_l_r * right` from 3D-3D point pairs: RANSAC over
/// 3-point Kabsch fits (a pair is an inlier within 0.1 m + 5% of its depth),
/// then Kabsch over the inliers. Deterministic. Returns the pose and the
/// inlier count.
fn fit_rigid_ransac(pairs: &[(Vector3<f64>, Vector3<f64>)]) -> Option<(SE3, usize)> {
    fn kabsch(pairs: &[(Vector3<f64>, Vector3<f64>)], subset: &[usize]) -> Option<SE3> {
        let n = subset.len() as f64;
        let mean_l = subset.iter().map(|&i| pairs[i].0).sum::<Vector3<f64>>() / n;
        let mean_r = subset.iter().map(|&i| pairs[i].1).sum::<Vector3<f64>>() / n;
        let mut h = Matrix3::zeros();
        for &i in subset {
            h += (pairs[i].1 - mean_r) * (pairs[i].0 - mean_l).transpose();
        }
        let svd = h.svd(true, true);
        let (u, v_t) = (svd.u?, svd.v_t?);
        let mut rotation = v_t.transpose() * u.transpose();
        if rotation.determinant() < 0.0 {
            let mut v = v_t.transpose();
            v.column_mut(2).neg_mut();
            rotation = v * u.transpose();
        }
        let translation = mean_l - rotation * mean_r;
        Some(SE3::new(
            nalgebra::UnitQuaternion::from_matrix(&rotation),
            translation,
        ))
    }
    let inliers_of = |pose: &SE3| {
        pairs
            .iter()
            .enumerate()
            .filter(|(_, (l, r))| {
                let predicted = pose.transform_point(&Point3::from(*r)).coords;
                (predicted - l).norm() < 0.1 + 0.05 * l.norm()
            })
            .map(|(i, _)| i)
            .collect::<Vec<_>>()
    };
    let n = pairs.len();
    if n < 3 {
        return None;
    }
    let mut best: Vec<usize> = Vec::new();
    // Deterministic sample triples spread over the set.
    let mut state = 0x9e37_79b9_u64 ^ n as u64;
    for _ in 0..200 {
        let mut pick = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % n as u64) as usize
        };
        let sample = [pick(), pick(), pick()];
        if sample[0] == sample[1] || sample[1] == sample[2] || sample[0] == sample[2] {
            continue;
        }
        let Some(pose) = kabsch(pairs, &sample) else {
            continue;
        };
        let inliers = inliers_of(&pose);
        if inliers.len() > best.len() {
            best = inliers;
        }
    }
    if best.len() < 3 {
        return None;
    }
    let pose = kabsch(pairs, &best)?;
    let count = inliers_of(&pose).len();
    Some((pose, count))
}

/// Move an optimized map back to the VIO world at its first keyframe, by the
/// yaw and translation between that keyframe's pose in `reference_poses` (raw
/// VIO) and in `poses`.
///
/// Bundle adjustment leaves these four degrees of freedom free, as upstream
/// Basalt does: no factor sees them, so a step along them costs nothing and
/// is accepted however long it is. One nearly degenerate point can cost the
/// normal equations their precision, and the solve then moves the whole map by
/// tens of metres without changing its shape. Roll and pitch are left as
/// optimized, since gravity makes them observable.
/// Landmarks are stored relative to their host keyframe and follow it.
fn hold_gauge(
    poses: &mut std::collections::BTreeMap<u64, SE3>,
    velocities: &mut std::collections::BTreeMap<u64, Vector3<f64>>,
    reference_poses: &std::collections::BTreeMap<u64, SE3>,
) {
    let Some((reference, moved)) = poses
        .iter()
        .find_map(|(id, pose)| Some((reference_poses.get(id)?, pose)))
    else {
        return;
    };
    // The yaw that brings `moved`'s rotation closest to `reference`'s.
    let turn = (reference.rotation * moved.rotation.inverse()).to_rotation_matrix();
    let yaw = (turn[(1, 0)] - turn[(0, 1)]).atan2(turn[(0, 0)] + turn[(1, 1)]);
    let rotation = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), yaw);
    let back = SE3 {
        rotation,
        translation: reference.translation - rotation * moved.translation,
    };
    if !yaw.is_finite() || !back.translation.iter().all(|v| v.is_finite()) {
        return;
    }
    for pose in poses.values_mut() {
        *pose = back.compose(pose);
    }
    for velocity in velocities.values_mut() {
        *velocity = rotation * *velocity;
    }
}

/// Drops the tracks in `mapper.feature_tracks` whose observations do not
/// meet at one point under `reference_poses` (`T_w_i` by frame id): each
/// track with at least two usable observations is triangulated (least
/// squares over its world rays) and removed when any ray misses the point
/// by more than `max_residual_deg`, a point behind a camera included.
/// Observations without a reference pose, camera or valid ray are left out
/// of the test. Returns `(tracks checked, tracks dropped)`.
pub fn drop_tracks_inconsistent_with_poses(
    mapper: &mut NfrMapper,
    reference_poses: &std::collections::BTreeMap<u64, SE3>,
    max_residual_deg: f64,
) -> (usize, usize) {
    let Some(calibration) = mapper.calibration.as_ref() else {
        return (0, 0);
    };
    let min_cos = max_residual_deg.to_radians().cos();
    let mut checked = 0;
    let mut dropped = Vec::new();
    for (&track_id, track) in &mapper.feature_tracks {
        let mut rays = Vec::with_capacity(track.len());
        for (&image, &feature) in track {
            let (Some(pose), Some(camera), Some(t_i_c), Some(features)) = (
                reference_poses.get(&image.frame_id),
                calibration.camera(image.cam_id),
                calibration.camera_to_imu(image.cam_id),
                mapper.feature_corners.get(&image),
            ) else {
                continue;
            };
            let Some(corner) = features.corners.get(feature as usize) else {
                continue;
            };
            let Some(ray) = camera.unproject(corner) else {
                continue;
            };
            let t_w_c = pose.compose(t_i_c);
            rays.push((t_w_c.translation, t_w_c.transform_vector(&ray).normalize()));
        }
        if rays.len() < 2 {
            continue;
        }
        checked += 1;
        let mut a = Matrix3::zeros();
        let mut b = Vector3::zeros();
        for (center, direction) in &rays {
            let projector = Matrix3::identity() - direction * direction.transpose();
            a += projector;
            b += projector * center;
        }
        let Some(point) = a.try_inverse().map(|inverse| inverse * b) else {
            continue;
        };
        let consistent = rays.iter().all(|(center, direction)| {
            let to_point = point - center;
            let norm = to_point.norm();
            norm > 1e-9 && direction.dot(&(to_point / norm)) >= min_cos
        });
        if !consistent {
            dropped.push(track_id);
        }
    }
    for track_id in &dropped {
        mapper.feature_tracks.remove(track_id);
    }
    (checked, dropped.len())
}

/// Reason a packet source stopped feeding [`run_mapper_thread`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MapperThreadStopReason {
    /// The sender was dropped (the VIO thread finished the sequence).
    ChannelClosed,
}

/// Drive an [`OnlineNfrMapper`] from an `mpsc` channel of in-memory
/// `MargData` packets until the sender side closes, then run
/// [`OnlineNfrMapper::finalize`]. This is the mapper-thread half of the
/// two-thread design in `docs/basalt_online_mapper_design.md` Sec3.1: the
/// VIO thread owns the `Sender`, moves each mapper packet into it (no JSON/
/// base64 round trip -- `EstimatorOutput::marg_data` is already owned), and
/// drops the sender when the sequence ends; this function is meant to run on
/// a dedicated `std::thread` so the VIO thread is never blocked by it.
///
/// `on_packet` is called with each packet's [`OnlineIngestReport`] as it
/// completes (for live queue-lag/RTF instrumentation in the caller); it must
/// not block, since it runs on the mapper thread between packets.
///
/// Sets this thread's OS priority to below-normal (best-effort, see
/// `crate::rt_priority`) for the whole lifetime of the function -- so the
/// mapper's periodic background optimize pass (already capped to one rayon
/// thread, see `spawn_background_optimize`) does not also win scheduling
/// contention against the real-time frontend/estimator threads on a busy
/// machine. The caller's own `finalize()` call (made after joining this
/// thread, per its own doc comment) runs on whichever thread calls it and is
/// unaffected by this. Purely a scheduler hint: it cannot change any
/// packet's ingested result.
pub fn run_mapper_thread(
    mapper: OnlineNfrMapper,
    receiver: Receiver<MargData>,
    seed: Option<u32>,
    on_packet: impl FnMut(&OnlineIngestReport),
) -> (
    OnlineNfrMapper,
    MapperThreadStopReason,
    Vec<OnlineMapperError>,
) {
    run_mapper_thread_with_catch_up(mapper, receiver, seed, None, on_packet)
}

/// [`run_mapper_thread`] with an optional [`MapperCatchUp`] policy. With
/// `None` it ingests every packet as it arrives, exactly as before. With a
/// policy it moves every packet already waiting in the channel into a local
/// queue between packets, so it knows its backlog, and lowers
/// `match_top_k` while the backlog is above the threshold. It prints how
/// many packets were ingested in catch-up mode when the channel closes.
pub fn run_mapper_thread_with_catch_up(
    mut mapper: OnlineNfrMapper,
    receiver: Receiver<MargData>,
    seed: Option<u32>,
    catch_up: Option<MapperCatchUp>,
    mut on_packet: impl FnMut(&OnlineIngestReport),
) -> (
    OnlineNfrMapper,
    MapperThreadStopReason,
    Vec<OnlineMapperError>,
) {
    crate::rt_priority::set_current_thread_priority_below_normal_best_effort();
    let mut errors = Vec::new();
    let normal_top_k = mapper.match_top_k();
    let mut pending = std::collections::VecDeque::new();
    let mut closed = false;
    let mut caught_up_packets = 0_usize;
    let mut total_packets = 0_usize;
    loop {
        if pending.is_empty() {
            if closed {
                break;
            }
            match receiver.recv_timeout(Duration::from_secs(3600)) {
                Ok(packet) => pending.push_back(packet),
                // No packet in an hour: treat like a closed channel rather
                // than spinning forever. A live VIO stream at EuRoC's ~20 Hz
                // camera rate never approaches this.
                Err(RecvTimeoutError::Disconnected | RecvTimeoutError::Timeout) => break,
            }
        }
        if catch_up.is_some() {
            loop {
                match receiver.try_recv() {
                    Ok(packet) => pending.push_back(packet),
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        closed = true;
                        break;
                    }
                }
            }
        }
        let Some(mut packet) = pending.pop_front() else {
            continue;
        };
        if let Some(policy) = catch_up {
            let behind = pending.len() > policy.backlog_threshold;
            mapper.set_match_top_k(if behind {
                policy.reduced_top_k.min(normal_top_k)
            } else {
                normal_top_k
            });
            caught_up_packets += usize::from(behind);
        }
        total_packets += 1;
        match mapper.ingest_packet(&mut packet, seed) {
            Ok(report) => on_packet(&report),
            Err(error) => errors.push(error),
        }
    }
    if catch_up.is_some() {
        mapper.set_match_top_k(normal_top_k);
        eprintln!(
            "mapper catch-up: {caught_up_packets} of {total_packets} packets ingested with match_top_k lowered"
        );
    }
    (mapper, MapperThreadStopReason::ChannelClosed, errors)
}

/// RANSAC seed used under [`OnlineMapperConfig::deterministic`] when the
/// caller passes none.
pub const DETERMINISTIC_RANSAC_SEED: u32 = 0x5eed;

/// Producer-side filter that drops raw images already sent to the mapper.
///
/// Each MargData packet carries the whole AOM window's images, so
/// consecutive packets repeat almost every image. The mapper ignores a
/// repeated image: a processed key is skipped, and an image still waiting for
/// its pose stays in `img_data` until it becomes eligible. Queued packets,
/// however, hold their full pixel buffers until the mapper reads them. When
/// the mapper lags, the repeats dominate memory. Stripping them before
/// sending leaves the mapper's inputs unchanged and bounds queued pixels to
/// about one copy per image.
#[derive(Debug, Default)]
pub struct SentImageFilter {
    sent: HashSet<(u64, i64, u16)>,
}

impl SentImageFilter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Remove images whose `(frame_id, timestamp_ns, camera_id)` was already
    /// forwarded, keeping the canonical order of the rest.
    pub fn strip_sent(&mut self, data: &mut MargData) {
        data.of_images.retain(|image| {
            self.sent
                .insert((image.frame_id, image.timestamp_ns, image.camera_id))
        });
    }
}

/// Producer handle used by the VIO thread.
///
/// Bounded (`SyncSender`), not a plain `Sender`. An earlier revision used an
/// unbounded channel on the theory that a queued `MargData` is cheap to hold
/// -- it is consumed (features extracted, raw pixels dropped) in the same
/// `ingest_packet` call that receives it, so *processed* queue growth only
/// costs keypoints/descriptors, not images (Sec1.2 of the design doc). That
/// reasoning misses the *unprocessed* case: a packet sitting in the channel
/// before `ingest_packet` ever sees it still carries its full `of_images`
/// raw pixel buffers, and `--pipeline`'s frontend/estimator overlap (PR
/// #153) makes the VIO producer meaningfully faster than the serial path --
/// fast enough to run many hundreds of packets ahead of a mapper that is
/// still working through an earlier, larger match graph. That gap has no
/// ceiling with an unbounded channel: multi-GB backlog growth was observed
/// on a full-MH_01 `--pipeline` run whose mapper thread also happened to hit
/// a slow packet (production `seed: None` -- see `OnlineIngestReport`'s
/// docs -- makes per-packet cost timing-dependent, and `--pipeline`'s higher
/// throughput changes that timing relative to the serial path), and the
/// resulting memory pressure turned a transient slow packet into a
/// multi-hour apparent stall (100% CPU, no forward progress) rather than a
/// bounded delay. A bounded channel keeps the "VIO never blocks on a
/// keeping-pace mapper" property from rule (1) above (the earlier "a small
/// bound stalled the VIO thread for minutes" regression was measured at a
/// bound small enough to contend during ordinary operation, not one sized
/// to the sliding-AOM-window packet rate this channel actually sees) while
/// putting a hard ceiling on backlog size, and therefore on backlog memory,
/// so a slow mapper packet degrades into bounded VIO backpressure instead of
/// unbounded queue growth. The online demo still reports queue depth/lag as
/// an honest diagnostic; the bound only caps how bad that diagnostic number
/// can get.
pub type MapperPacketSender = SyncSender<MargData>;

/// Pure per-image feature-extraction step of `NfrMapper::detect_keypoints`'s
/// per-image body (`session.rs`): reads only its own raw pixel buffer plus
/// calibration/config, and mutates no mapper state, so `ingest_packet` can
/// run it concurrently across every newly eligible image in a packet (up to
/// the AOM window's 16) without any image's outcome depending on another's
/// or on processing order.
fn extract_one_image_features(
    image: &OfImageData,
    calibration: &BasaltCalibration,
    feature_config: OfflineMapperConfig,
    local_contrast: Option<LocalContrast>,
    feature_smoothing: Option<GaussianSmoothing>,
    feature_quality_level: Option<f32>,
) -> Result<MapperImageFeatures, OnlineMapperError> {
    let timestamp_ns = image.timestamp_ns;
    let camera_id = image.camera_id;
    let camera = calibration
        .camera(camera_id)
        .ok_or(OnlineMapperError::MissingCamera {
            timestamp_ns,
            camera_id,
        })?;
    let width = usize::try_from(image.width).map_err(|_| OnlineMapperError::Image {
        timestamp_ns,
        camera_id,
        source: ImageError::DimensionOverflow,
    })?;
    let height = usize::try_from(image.height).map_err(|_| OnlineMapperError::Image {
        timestamp_ns,
        camera_id,
        source: ImageError::DimensionOverflow,
    })?;
    let raw = RawU16Image::new(width, height, image.data.clone()).map_err(|source| {
        OnlineMapperError::Image {
            timestamp_ns,
            camera_id,
            source,
        }
    })?;
    let raw = match local_contrast {
        Some(local_contrast) => local_contrast.apply(&raw),
        None => raw,
    };
    let raw = match feature_smoothing {
        Some(feature_smoothing) => feature_smoothing.apply(&raw),
        None => raw,
    };
    extract_mapper_features_with(
        &raw,
        camera,
        feature_config,
        feature_quality_level.unwrap_or(MAPPING_QUALITY_LEVEL),
    )
    .map_err(|source| OnlineMapperError::Extraction {
        timestamp_ns,
        camera_id,
        source,
    })
}

/// One accepted candidate pair's match-graph payload, computed by
/// [`evaluate_match_candidate`] on the shared rayon pool and applied back to
/// `self.mapper` sequentially by [`OnlineNfrMapper::match_new_keyframe`].
struct CandidateMatchOutcome {
    left_id: TimeCamId,
    right_id: TimeCamId,
    t_i_j: SE3,
    raw_matches: Vec<(u64, u64)>,
    inliers: Vec<(u64, u64)>,
}

/// Descriptor-match/RANSAC accept logic for one BoW candidate, factored out
/// of [`OnlineNfrMapper::match_new_keyframe`] so it can run on rayon's
/// shared pool: reads only `feature_corners` (never mutates it, and no
/// candidate's outcome depends on another's), so every candidate for a
/// query can be evaluated concurrently without changing which pairs get
/// accepted or their computed match data. Mirrors the sequential body this
/// replaced exactly -- same gate order, same RANSAC entry point selection,
/// same final `mutual_descriptor_matches` recomputation for the accepted
/// pair's stored raw matches.
/// A per-pair RANSAC seed from a base seed: a fixed seed shared by every
/// pair would make every RANSAC draw the same index sequence, which on FoMo
/// night_blue cost 0.1 m of ATE against the wall-clock seed.
fn pair_ransac_seed(base: u32, query: TimeCamId, other: TimeCamId) -> u32 {
    // SplitMix64 finalizer over the base seed and both image ids.
    let mut x = u64::from(base)
        ^ query.frame_id.wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ other
            .frame_id
            .wrapping_mul(0xbf58_476d_1ce4_e5b9)
            .rotate_left(17)
        ^ (u64::from(query.cam_id) << 48)
        ^ (u64::from(other.cam_id) << 56);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    x as u32
}

fn evaluate_match_candidate(
    feature_corners: &std::collections::BTreeMap<TimeCamId, MapperImageFeatures>,
    query_id: TimeCamId,
    candidate: &BowQueryCandidate,
    config: OfflineMapperConfig,
    match_config: OfflineMapperConfig,
    seed: Option<u32>,
    rotation_prior: Option<Matrix3<f64>>,
) -> Option<CandidateMatchOutcome> {
    if candidate.image.frame_id == query_id.frame_id
        || candidate.score <= config.frames_to_match_threshold
    {
        return None;
    }
    let other_id = TimeCamId::from(candidate.image);
    let (left_id, right_id) = (query_id, other_id);
    let left = feature_corners.get(&left_id)?;
    let right = feature_corners.get(&right_id)?;

    // The mutual matches are computed once and serve the gate
    // (`match_temporal_stage`'s count), RANSAC (in the order
    // `match_temporal_ransac_seeded` would compute them) and the output.
    let mutual =
        mutual_descriptor_matches_fused(&left.descriptors, &right.descriptors, match_config);
    if mutual.len() <= match_config.min_matches {
        return None;
    }
    // With a rotation prior, a 2-point translation-only RANSAC first; the
    // 5-point solver when it does not find enough inliers (e.g. a loop the
    // map has drifted on).
    let result = rotation_prior
        .map(|rotation| {
            match_temporal_ransac_rotation_prior(left, right, &mutual, match_config, rotation, seed)
        })
        .filter(|result| result.accepted && !result.refined_inlier_ids.is_empty())
        .unwrap_or_else(|| {
            match_temporal_ransac_with_matches(left, right, &mutual, match_config, seed)
        });
    if !result.accepted || result.refined_inlier_ids.is_empty() {
        return None;
    }

    let raw_matches = mutual
        .into_iter()
        .map(|match_| (match_.left, match_.right))
        .collect::<Vec<_>>();
    Some(CandidateMatchOutcome {
        left_id,
        right_id,
        t_i_j: temporal_result_se3(&result),
        raw_matches,
        inliers: result.refined_inlier_ids.clone(),
    })
}

const fn empty_mapper_features() -> MapperImageFeatures {
    MapperImageFeatures {
        corners: Vec::new(),
        corner_angles: Vec::new(),
        descriptors: Vec::new(),
        rays: Vec::new(),
        hashes: Vec::new(),
        bow_vector: Vec::new(),
    }
}

/// Verbatim copy of `session.rs`'s private helper of the same name (that
/// file is not modified -- see the module documentation).
fn stereo_frame_id(timestamp_ns: i64, images: &[OfImageData], camera_id: u16) -> Option<u64> {
    images
        .iter()
        .find(|image| image.camera_id == camera_id)
        .or_else(|| images.first())
        .map(|image| image.frame_id)
        .or_else(|| u64::try_from(timestamp_ns).ok())
}

/// Verbatim copy of `session.rs`'s private helper of the same name (that
/// file is not modified -- see the module documentation).
/// `T_cl_cr` of two cameras from their IMU poses `T_w_il`, `T_w_ir` and
/// extrinsics `T_i_cl`, `T_i_cr`.
fn camera_relative_from_imu(t_w_il: &SE3, t_i_cl: &SE3, t_w_ir: &SE3, t_i_cr: &SE3) -> SE3 {
    t_w_il
        .compose(t_i_cl)
        .inverse()
        .compose(&t_w_ir.compose(t_i_cr))
}

/// `T_ir_il` of the IMU poses from a camera-frame `T_cl_cr`:
/// `T_il_ir = T_i_cl * T_cl_cr * T_i_cr^-1`.
fn imu_right_left_from_camera_relative(t_i_cl: &SE3, t_cl_cr: &SE3, t_i_cr: &SE3) -> SE3 {
    t_i_cl.compose(t_cl_cr).compose(&t_i_cr.inverse()).inverse()
}

fn temporal_result_se3(result: &crate::mapper::features::TemporalRansacResult) -> SE3 {
    let rotation = Matrix3::from_row_slice(&[
        result.refined_model_rotation[0][0],
        result.refined_model_rotation[0][1],
        result.refined_model_rotation[0][2],
        result.refined_model_rotation[1][0],
        result.refined_model_rotation[1][1],
        result.refined_model_rotation[1][2],
        result.refined_model_rotation[2][0],
        result.refined_model_rotation[2][1],
        result.refined_model_rotation[2][2],
    ]);
    SE3::new(
        visloc_core::geometry::rotation_from_matrix(&rotation),
        Vector3::new(
            result.refined_model_translation[0],
            result.refined_model_translation[1],
            result.refined_model_translation[2],
        ),
    )
}

/// Skew-symmetric matrix `[v]x` such that `[v]x * w = v × w`.
fn skew_vector(v: &Vector3<f64>) -> Matrix3<f64> {
    Matrix3::new(0.0, -v.z, v.y, v.z, 0.0, -v.x, -v.y, v.x, 0.0)
}

/// Least-squares SE(3) registration aligning `source` onto `target`
/// (Umeyama / Horn without scale): returns `T` minimizing
/// `sum || T * source_i - target_i ||^2`.
///
/// Returns `None` for fewer than three points or a degenerate (rank-deficient)
/// cross-covariance.
fn fit_se3(source: &[Vector3<f64>], target: &[Vector3<f64>]) -> Option<SE3> {
    if source.len() != target.len() || source.len() < 3 {
        return None;
    }
    let n = source.len() as f64;
    let mean_source = source.iter().sum::<Vector3<f64>>() / n;
    let mean_target = target.iter().sum::<Vector3<f64>>() / n;
    let mut cov = Matrix3::zeros();
    for (s, t) in source.iter().zip(target) {
        cov += (s - mean_source) * (t - mean_target).transpose();
    }
    let svd = cov.svd(true, true);
    let u = svd.u?;
    let v_t = svd.v_t?;
    let mut d = Matrix3::identity();
    if (v_t.transpose() * u.transpose()).determinant() < 0.0 {
        d[(2, 2)] = -1.0;
    }
    let rotation = v_t.transpose() * d * u.transpose();
    let rotation = visloc_core::geometry::rotation_from_matrix(&rotation);
    let translation = mean_target - rotation.transform_vector(&mean_source);
    Some(SE3::new(rotation, translation))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::DoubleSphereCamera;
    use crate::mapper::MapperConfig;
    use crate::vio::margdata::{
        AomBlockData, FramePoseData, FrameStateData, MarginalizationTargets, MatrixData,
        MARGDATA_SCHEMA_VERSION_V3,
    };
    use crate::BasaltCalibration;
    use serde_json::Value;

    const TEST_SEED: u32 = 12345;

    fn se3(axis: [f64; 3], angle_deg: f64, t: [f64; 3]) -> SE3 {
        SE3::new(
            UnitQuaternion::from_axis_angle(
                &nalgebra::Unit::new_normalize(Vector3::from(axis)),
                angle_deg.to_radians(),
            ),
            Vector3::from(t),
        )
    }

    #[test]
    fn loop_frame_conversions_are_consistent_with_tilted_cameras() {
        // Aria-like: two cameras tilted far from the IMU axes.
        let t_i_cl = se3([0.3, 1.0, 0.2], 75.0, [0.05, 0.01, -0.02]);
        let t_i_cr = se3([-0.4, 0.8, 0.5], -70.0, [-0.05, 0.02, 0.01]);
        // A 40 deg yaw turn plus 3 m of motion between the keyframes.
        let t_w_il = se3([0.0, 0.0, 1.0], 10.0, [1.0, 2.0, 0.5]);
        let t_w_ir = se3([0.1, 0.0, 1.0], 50.0, [3.5, 3.0, 0.4]);

        let t_cl_cr = camera_relative_from_imu(&t_w_il, &t_i_cl, &t_w_ir, &t_i_cr);
        // A correct loop measurement agrees exactly with the map in camera frames.
        let delta = t_cl_cr.rotation.inverse() * t_cl_cr.rotation;
        assert!(delta.angle().to_degrees() < 1e-9);
        // The IMU-frame relative rotation is not the camera-frame one: the
        // frame mix-up this guards against reports a large error here.
        let imu_relative = t_w_il.inverse().compose(&t_w_ir);
        let mixed = (imu_relative.rotation.inverse() * t_cl_cr.rotation)
            .angle()
            .to_degrees();
        assert!(mixed > 10.0, "mixed-frame error {mixed}");

        // Converting the camera measurement back gives the IMU poses' T_ir_il.
        let t_ir_il = imu_right_left_from_camera_relative(&t_i_cl, &t_cl_cr, &t_i_cr);
        let expected = t_w_ir.inverse().compose(&t_w_il);
        assert!((t_ir_il.translation - expected.translation).norm() < 1e-9);
        assert!((t_ir_il.rotation.inverse() * expected.rotation).angle() < 1e-9);
    }

    // The exact real MH_01 M8a/M8b marginalization-event fixture the pinned
    // `pipelines/basalt/tests/m8f_nfr_session.rs` gate uses, reused here
    // unmodified so this module's tests exercise real AOM/pose data rather
    // than a synthetic identity system. Path is relative to this file
    // (`pipelines/basalt/src/mapper/online.rs`), four levels up to the repo
    // root.
    const FIXTURE: &str =
        include_str!("../../../../benchmarks/basalt/m8a_m8b_mh01_1403636579763555584.json");

    fn array(value: &Value) -> Vec<f64> {
        value
            .as_array()
            .expect("array")
            .iter()
            .map(|item| item.as_f64().expect("finite number"))
            .collect()
    }

    /// Verbatim adaptation of `tests/m8f_nfr_session.rs::fixture_packet`.
    fn fixture_packet() -> MargData {
        let root: Value = serde_json::from_str(FIXTURE).expect("M8a/M8b fixture JSON");
        let input = &root["input"];

        let h_rows = input["abs_H"].as_array().expect("input abs_H");
        let h_cols = h_rows
            .first()
            .and_then(Value::as_array)
            .expect("abs_H row")
            .len();
        let mut h_column_major = Vec::with_capacity(h_cols * h_rows.len());
        for col in 0..h_cols {
            for row in h_rows {
                h_column_major.push(
                    row.as_array()
                        .and_then(|values| values.get(col))
                        .and_then(Value::as_f64)
                        .expect("abs_H entry"),
                );
            }
        }

        let frame_poses = input["frame_poses"]
            .as_array()
            .expect("frame_poses")
            .iter()
            .map(|pose| {
                let q = array(&pose["pose"]["quaternion_xyzw"]);
                let t = array(&pose["pose"]["translation"]);
                FramePoseData {
                    frame_id: pose["id"].as_u64().expect("pose id"),
                    timestamp_ns: pose["t_ns"].as_i64().expect("pose timestamp"),
                    pose: [t[0], t[1], t[2], q[3], q[0], q[1], q[2]],
                    is_keyframe: true,
                }
            })
            .collect::<Vec<_>>();

        let frame_states = input["frame_states"]
            .as_array()
            .expect("frame_states")
            .iter()
            .map(|state| {
                let q = array(&state["pose"]["quaternion_xyzw"]);
                let t = array(&state["pose"]["translation"]);
                let velocity = array(&state["velocity"]);
                let gyro_bias = array(&state["bias_gyro"]);
                let accel_bias = array(&state["bias_accel"]);
                FrameStateData {
                    frame_id: state["id"].as_u64().expect("state id"),
                    timestamp_ns: state["t_ns"].as_i64().expect("state timestamp"),
                    pose: [t[0], t[1], t[2], q[3], q[0], q[1], q[2]],
                    velocity: velocity.try_into().expect("velocity length"),
                    gyro_bias: gyro_bias.try_into().expect("gyro bias length"),
                    accel_bias: accel_bias.try_into().expect("accel bias length"),
                    linearized: state["linearized"].as_bool().expect("linearized"),
                    is_keyframe: input["kfs_all"]
                        .as_array()
                        .expect("kfs_all")
                        .iter()
                        .any(|id| id.as_u64() == Some(state["id"].as_u64().unwrap())),
                    is_latest: false,
                }
            })
            .collect::<Vec<_>>();

        let aom_order = input["aom"]["blocks"]
            .as_array()
            .expect("AOM blocks")
            .iter()
            .map(|block| AomBlockData {
                frame_id: block["id"].as_u64().expect("block id"),
                offset: block["offset"].as_u64().expect("block offset") as usize,
                dof: block["size"].as_u64().expect("block size") as usize,
                kind: if block["size"].as_u64() == Some(6) {
                    "pose".into()
                } else {
                    "state".into()
                },
            })
            .collect::<Vec<_>>();

        MargData {
            schema_version: MARGDATA_SCHEMA_VERSION_V3,
            aom_sqrt_jacobian: MatrixData::new(0, h_cols, Vec::new()).expect("sqrt shape"),
            aom_sqrt_rhs: Vec::new(),
            aom_abs_h: Some(MatrixData::new(h_rows.len(), h_cols, h_column_major).unwrap()),
            aom_abs_b: Some(array(&input["abs_b"])),
            frame_poses,
            frame_states,
            keyframes: input["kfs_all"]
                .as_array()
                .unwrap()
                .iter()
                .map(|id| id.as_u64().unwrap())
                .collect(),
            kf_to_marg: Vec::new(),
            kfs_all: input["kfs_all"]
                .as_array()
                .unwrap()
                .iter()
                .map(|id| id.as_u64().unwrap())
                .collect(),
            kfs_to_marg: input["kfs_to_marg"]
                .as_array()
                .unwrap()
                .iter()
                .map(|id| id.as_u64().unwrap())
                .collect(),
            aom_order,
            marginalization: MarginalizationTargets::default(),
            prior: None,
            row_counts: [0; 4],
            of_observations: Vec::new(),
            of_images: Vec::new(),
            frame_poses_fej: Default::default(),
            frame_states_fej: Default::default(),
            fej_complete: false,
            measurement_poses: Vec::new(),
            used_imu: input["use_imu"].as_bool().expect("use_imu"),
            provenance_version: "basalt-0f3b2b52-online-mapper-test-fixture".into(),
        }
    }

    /// Verbatim adaptation of `tests/m8f_nfr_session.rs::feature_calibration`.
    fn feature_calibration() -> BasaltCalibration {
        let camera = DoubleSphereCamera::new(300.0, 300.0, 320.0, 240.0, 0.5, 0.7, 640, 480)
            .expect("camera");
        BasaltCalibration {
            t_imu_cam: vec![
                SE3::identity(),
                SE3::new(UnitQuaternion::identity(), Vector3::new(0.1, 0.0, 0.0)),
            ],
            cameras: vec![camera, camera],
            resolutions: vec![(640, 480), (640, 480)],
            calib_accel_bias: vec![0.0; 3],
            calib_gyro_bias: vec![0.0; 3],
            imu_update_rate_hz: 200.0,
            accel_noise_std: Vector3::repeat(1.0),
            gyro_noise_std: Vector3::repeat(1.0),
            accel_bias_std: Vector3::repeat(1.0),
            gyro_bias_std: Vector3::repeat(1.0),
            t_mocap_world: SE3::identity(),
            t_imu_marker: SE3::identity(),
            mocap_time_offset_ns: 0,
            mocap_to_imu_offset_ns: 0,
            cam_time_offset_ns: 0,
        }
    }

    /// Verbatim adaptation of `tests/m8f_nfr_session.rs::feature_image`.
    fn feature_image(frame_id: u64, timestamp_ns: i64, camera_id: u16) -> OfImageData {
        let pixels = (0..128)
            .flat_map(|y| {
                (0..128).map(move |x| {
                    let mut value = (x as u32).wrapping_mul(0x9e37_79b9)
                        ^ (y as u32).wrapping_mul(0x85eb_ca6b)
                        ^ ((x as u32) << 16 | y as u32);
                    value ^= value >> 13;
                    value = value.wrapping_mul(0xc2b2_ae35);
                    (value ^ u32::from(camera_id)).wrapping_shr(16) as u16
                })
            })
            .collect();
        OfImageData::new(frame_id, timestamp_ns, camera_id, 128, 128, pixels).expect("image")
    }

    /// Two eligible stereo frames from the real fixture's own keyframe
    /// list, split across two packets so the equivalence test exercises
    /// more than one `ingest_packet`/`add_marg_data` call -- one keyframe
    /// per packet, matching how the online demo will actually receive
    /// packets from the VIO stream.
    fn two_packets_with_images() -> (MargData, MargData) {
        let base = fixture_packet();
        let first = base.frame_poses.first().expect("fixture pose").clone();
        let second = base
            .frame_poses
            .get(1)
            .expect("second fixture pose")
            .clone();

        let mut packet_one = base.clone();
        packet_one.of_images = vec![
            feature_image(first.frame_id, first.timestamp_ns, 0),
            feature_image(first.frame_id, first.timestamp_ns, 1),
        ];

        let mut packet_two = base;
        packet_two.of_images = vec![
            feature_image(second.frame_id, second.timestamp_ns, 0),
            feature_image(second.frame_id, second.timestamp_ns, 1),
        ];

        (packet_one, packet_two)
    }

    /// Like [`two_packets_with_images`], but `packet_two`'s window
    /// *overlaps* `packet_one`'s -- it carries images for both `first` and
    /// `second`, exactly like a real MargData stream's sliding AOM window
    /// (Phase A: one packet's `of_images` is the whole marginalization-event
    /// window, and consecutive packets' windows share all but the oldest
    /// keyframe). Used to prove the overlap-skip fix below.
    fn overlapping_packets_with_images() -> (MargData, MargData) {
        let base = fixture_packet();
        let first = base.frame_poses.first().expect("fixture pose").clone();
        let second = base
            .frame_poses
            .get(1)
            .expect("second fixture pose")
            .clone();

        let mut packet_one = base.clone();
        packet_one.of_images = vec![
            feature_image(first.frame_id, first.timestamp_ns, 0),
            feature_image(first.frame_id, first.timestamp_ns, 1),
        ];

        let mut packet_two = base;
        packet_two.of_images = vec![
            feature_image(first.frame_id, first.timestamp_ns, 0),
            feature_image(first.frame_id, first.timestamp_ns, 1),
            feature_image(second.frame_id, second.timestamp_ns, 0),
            feature_image(second.frame_id, second.timestamp_ns, 1),
        ];

        (packet_one, packet_two)
    }

    /// A packet whose window overlaps the previous one's must only detect
    /// and match the genuinely new images, not re-process the whole window
    /// every time -- the exact bug an MH_01 smoke run caught (every packet
    /// reporting `new_key_count=16`, the full window, with per-packet match
    /// cost growing monotonically as a result).
    #[test]
    fn imu_ingestion_retains_navigation_states_before_pose_conversion() {
        let mut packet = fixture_packet();
        let states = packet
            .frame_states
            .iter()
            .filter(|state| packet.kfs_all.contains(&state.frame_id))
            .cloned()
            .collect::<Vec<_>>();
        assert!(!states.is_empty());
        let mut mapper = NfrMapper::new(MapperConfig::default());
        let mut repeated_packet = packet.clone();
        assert!(mapper.add_marg_data(&mut packet).unwrap().accepted);
        for state in &states {
            assert_eq!(
                mapper.frame_velocities[&state.frame_id],
                Vector3::from(state.velocity)
            );
            assert!(!packet
                .frame_states
                .iter()
                .any(|s| s.frame_id == state.frame_id));
            assert_eq!(
                mapper.frame_velocity_bias[&state.frame_id],
                (
                    Vector3::from(state.velocity),
                    Vector3::from(state.gyro_bias),
                    Vector3::from(state.accel_bias)
                )
            );
        }
        let refined = Vector3::new(123.0, 456.0, 789.0);
        mapper.frame_velocities.insert(states[0].frame_id, refined);
        mapper.add_marg_data(&mut repeated_packet).unwrap();
        assert_eq!(mapper.frame_velocities[&states[0].frame_id], refined);
        mapper.calibration = Some(feature_calibration());
        // `frame_velocity_bias` (the frozen original VIO estimate) is dead
        // weight in every snapshot and stays empty. `frame_velocities` used
        // to be dropped too, back when only the pose-only frozen-velocity
        // IMU factor existed (it bakes the live velocity into a relative-pose
        // factor *before* the snapshot is taken, so the snapshot's own
        // `optimize()` call never reads it). The joint VI-BA solver
        // (`optimize_joint_with_extra_factors`) optimizes velocity as
        // first-class state instead, so it now needs the live value carried
        // into the snapshot; see `optimizer_snapshot`'s doc comment.
        let snapshot = mapper.optimizer_snapshot();
        assert!(snapshot.frame_velocity_bias.is_empty());
        assert_eq!(snapshot.frame_velocities[&states[0].frame_id], refined);
    }

    #[test]
    fn imu_ingestion_connects_packets_once_and_is_disabled_by_default() {
        let mut base = fixture_packet();
        // Supplement pose-only fixture entries with navigation estimates as if
        // retained from earlier VIO packets, including frame ID zero.
        base.frame_poses.push(FramePoseData {
            frame_id: 0,
            timestamp_ns: 0,
            pose: [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            is_keyframe: true,
        });
        base.kfs_all.push(0);
        let mut all_ids = base.kfs_all.clone();
        all_ids.sort_unstable();
        all_ids.dedup();
        let last = *all_ids.last().unwrap();
        let mut next = base.clone();
        next.frame_poses.push(FramePoseData {
            frame_id: last + 1,
            timestamp_ns: last as i64 + 1_000_000_000,
            pose: [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            is_keyframe: true,
        });
        next.kfs_all.push(last + 1);
        let samples: Arc<[ImuSample]> = all_ids
            .iter()
            .skip(1)
            .map(|&id| ImuSample::new(id as i64, Vector3::zeros(), Vector3::zeros()))
            .chain(std::iter::once(ImuSample::new(
                last as i64 + 1_000_000_000,
                Vector3::zeros(),
                Vector3::zeros(),
            )))
            .collect::<Vec<_>>()
            .into();
        for weight in [0.0, 7.0] {
            let mut online = OnlineNfrMapper::new(
                MapperConfig::default(),
                feature_calibration(),
                OfflineMapperConfig::default(),
                GlobalBaConfig::default(),
                OnlineMapperConfig {
                    imu_samples: samples.clone(),
                    imu_preintegration_weight: weight,
                    optimize_every_k: usize::MAX,
                    ..OnlineMapperConfig::default()
                },
            );
            if weight > 0.0 {
                // Pose-only entries have already lost their navigation fields;
                // model the history retained from their original VIO packets.
                for &id in &all_ids {
                    online
                        .mapper
                        .frame_velocity_bias
                        .insert(id, (Vector3::zeros(), Vector3::zeros(), Vector3::zeros()));
                }
            }
            online
                .ingest_packet(&mut base.clone(), Some(TEST_SEED))
                .unwrap();
            online
                .ingest_packet(&mut next.clone(), Some(TEST_SEED))
                .unwrap();
            online
                .ingest_packet(&mut next.clone(), Some(TEST_SEED))
                .unwrap();
            assert!(online.mapper.factors.imu_relative_pose.is_empty());
            online.refresh_imu_factors();
            let pairs = online
                .mapper
                .factors
                .imu_relative_pose
                .iter()
                .filter(|f| f.weight == 7.0)
                .map(|f| (f.from, f.to))
                .collect::<Vec<_>>();
            if weight == 0.0 {
                assert!(pairs.is_empty());
                assert!(online.mapper.frame_velocity_bias.is_empty());
                assert!(online.mapper.frame_velocities.is_empty());
                assert!(online.imu_pairs.is_empty());
                assert_eq!(online.last_imu_factor_keyframe, None);
            } else {
                let mut expected = all_ids
                    .windows(2)
                    .map(|ids| (ids[0], ids[1]))
                    .collect::<Vec<_>>();
                expected.push((last, last + 1));
                assert_eq!(pairs, expected);
                let original = online.mapper.factors.imu_relative_pose.clone();
                // A later pass must rebuild old pairs from the latest poses,
                // not append duplicate factors or reuse ingestion-time poses.
                online
                    .mapper
                    .frame_poses
                    .get_mut(&(last + 1))
                    .unwrap()
                    .translation
                    .x += 1.0;
                online.refresh_imu_factors();
                assert_eq!(
                    online.mapper.factors.imu_relative_pose.len(),
                    expected.len()
                );
                assert_ne!(online.mapper.factors.imu_relative_pose, original);
                let snapshot = online.mapper.optimizer_snapshot();
                assert_eq!(
                    snapshot.factors.imu_relative_pose,
                    online.mapper.factors.imu_relative_pose
                );
                // `frame_velocities` is now carried into every snapshot (see
                // `optimizer_snapshot`'s doc comment): the joint VI-BA solver
                // needs it as first-class state, and carrying it is harmless
                // for this pose-only frozen-velocity factor path, which never
                // reads it back off the snapshot.
                assert_eq!(snapshot.frame_velocities, online.mapper.frame_velocities);
            }
        }
    }

    /// Mirrors `imu_ingestion_connects_packets_once_and_is_disabled_by_default`
    /// for the joint VI-BA path: `joint_vi_ba_weight <= 0.0` (the default)
    /// must retain zero `imu_ba_pairs` and build zero joint factors, while a
    /// positive weight builds one `imu_ba_pairs` entry per consecutive
    /// keyframe pair and non-empty, equal-length preintegrated/bias-walk
    /// factor lists from `build_joint_imu_factors`.
    #[test]
    fn joint_vi_ba_ingestion_is_disabled_by_default_and_builds_pairs_when_enabled() {
        let mut base = fixture_packet();
        base.frame_poses.push(FramePoseData {
            frame_id: 0,
            timestamp_ns: 0,
            pose: [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            is_keyframe: true,
        });
        base.kfs_all.push(0);
        let mut all_ids = base.kfs_all.clone();
        all_ids.sort_unstable();
        all_ids.dedup();
        let last = *all_ids.last().unwrap();
        let mut next = base.clone();
        next.frame_poses.push(FramePoseData {
            frame_id: last + 1,
            timestamp_ns: last as i64 + 1_000_000_000,
            pose: [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            is_keyframe: true,
        });
        next.kfs_all.push(last + 1);
        let samples: Arc<[ImuSample]> = all_ids
            .iter()
            .skip(1)
            .map(|&id| ImuSample::new(id as i64, Vector3::zeros(), Vector3::zeros()))
            .chain(std::iter::once(ImuSample::new(
                last as i64 + 1_000_000_000,
                Vector3::zeros(),
                Vector3::zeros(),
            )))
            .collect::<Vec<_>>()
            .into();
        for weight in [0.0, 3.0] {
            let mut online = OnlineNfrMapper::new(
                MapperConfig::default(),
                feature_calibration(),
                OfflineMapperConfig::default(),
                GlobalBaConfig::default(),
                OnlineMapperConfig {
                    imu_samples: samples.clone(),
                    joint_vi_ba_weight: weight,
                    optimize_every_k: usize::MAX,
                    ..OnlineMapperConfig::default()
                },
            );
            if weight > 0.0 {
                for &id in &all_ids {
                    online
                        .mapper
                        .frame_velocity_bias
                        .insert(id, (Vector3::zeros(), Vector3::zeros(), Vector3::zeros()));
                }
            }
            online
                .ingest_packet(&mut base.clone(), Some(TEST_SEED))
                .unwrap();
            online
                .ingest_packet(&mut next.clone(), Some(TEST_SEED))
                .unwrap();
            online
                .ingest_packet(&mut next.clone(), Some(TEST_SEED))
                .unwrap();
            let (imu_factors, bias_factors) = online.build_joint_imu_factors();
            if weight == 0.0 {
                assert!(online.imu_ba_pairs.is_empty());
                assert_eq!(online.last_imu_ba_factor_keyframe, None);
                assert!(imu_factors.is_empty());
                assert!(bias_factors.is_empty());
                // Disabled joint mode must never touch the frozen-velocity
                // feature's own state.
                assert!(online.imu_pairs.is_empty());
            } else {
                let mut expected = all_ids
                    .windows(2)
                    .map(|ids| (ids[0], ids[1]))
                    .collect::<Vec<_>>();
                expected.push((last, last + 1));
                let pairs = online
                    .imu_ba_pairs
                    .iter()
                    .map(|(from, to, _)| (*from, *to))
                    .collect::<Vec<_>>();
                assert_eq!(pairs, expected);
                assert_eq!(imu_factors.len(), expected.len());
                assert_eq!(bias_factors.len(), expected.len());
                assert!(imu_factors.iter().all(|f| f.weight == 3.0));
                assert!(bias_factors.iter().all(|f| f.weight == 3.0));
                assert!(online.imu_pairs.is_empty());
            }
        }
    }

    /// Direct regression test for a real bug caught while running the joint
    /// solver online: `ingest_packet` only retained navigation states
    /// (`frame_velocity_bias`) when `imu_preintegration_weight > 0.0`, so
    /// `joint_vi_ba_weight`-only mode built zero `imu_ba_pairs` (the ingest
    /// block's `self.mapper.frame_velocity_bias.get(&prev_id)` was always
    /// `None`) despite loading raw IMU samples and appearing to run
    /// normally -- a silent no-op, not a crash, which the manual
    /// `frame_velocity_bias` pre-seed in the test above did not catch since
    /// it bypassed real ingestion. This test does not pre-seed anything: it
    /// only checks that `ingest_packet` itself populates
    /// `mapper.frame_velocity_bias` when only `joint_vi_ba_weight` is set.
    #[test]
    fn joint_vi_ba_only_mode_retains_velocity_bias_at_ingest() {
        let mut packet = fixture_packet();
        let calibration = feature_calibration();
        let mut online = OnlineNfrMapper::new(
            MapperConfig::default(),
            calibration,
            OfflineMapperConfig::default(),
            GlobalBaConfig::default(),
            OnlineMapperConfig {
                imu_samples: Arc::from([]),
                imu_preintegration_weight: 0.0,
                joint_vi_ba_weight: 5.0,
                ..OnlineMapperConfig::default()
            },
        );
        assert!(online.mapper.frame_velocity_bias.is_empty());
        online.ingest_packet(&mut packet, Some(TEST_SEED)).unwrap();
        assert!(
            !online.mapper.frame_velocity_bias.is_empty(),
            "joint_vi_ba_weight-only ingest must retain navigation states, \
             the same way imu_preintegration_weight-only ingest does"
        );
    }

    #[test]
    fn hold_gauge_takes_a_slid_map_back_without_changing_its_shape() {
        let reference = std::collections::BTreeMap::from([
            (3, se3([0.0, 0.0, 1.0], 0.0, [0.1, 0.0, 0.02])),
            (5, se3([0.0, 0.0, 1.0], 6.0, [4.0, 1.0, 0.5])),
        ]);
        // What the optimization found: a small change of shape and tilt.
        let tilt = se3([1.0, -2.0, 0.0], 1.0, [0.0, 0.0, 0.0]);
        let wanted = std::collections::BTreeMap::from([
            (
                3,
                SE3 {
                    rotation: tilt.rotation,
                    translation: reference[&3].translation,
                },
            ),
            (5, se3([0.0, 0.0, 1.0], 7.0, [4.1, 0.9, 0.5])),
        ]);
        let speed = Vector3::new(1.0, 2.0, 0.3);
        // The slide a flight's map showed: 254 m, and a turn.
        let slide = SE3 {
            rotation: UnitQuaternion::from_axis_angle(&Vector3::z_axis(), 0.7),
            translation: Vector3::new(254.6, 2.7, -2.5),
        };
        let mut poses: std::collections::BTreeMap<u64, SE3> = wanted
            .iter()
            .map(|(&id, pose)| (id, slide.compose(pose)))
            .collect();
        let mut velocities = std::collections::BTreeMap::from([(5, slide.rotation * speed)]);

        hold_gauge(&mut poses, &mut velocities, &reference);

        // The tilt's own yaw (second order) is all that may be left.
        for (id, pose) in &poses {
            assert!((pose.translation - wanted[id].translation).norm() < 1e-3);
            assert!(pose.rotation.angle_to(&wanted[id].rotation) < 2e-4);
        }
        assert!((velocities[&5] - speed).norm() < 1e-3);
        let between =
            |map: &std::collections::BTreeMap<u64, SE3>| map[&3].inverse().compose(&map[&5]);
        let (before, after) = (between(&wanted), between(&poses));
        assert!((before.translation - after.translation).norm() < 1e-9);
        assert!(before.rotation.angle_to(&after.rotation) < 1e-7);

        // Nothing to hold on to: left as it is.
        let slid = poses.clone();
        hold_gauge(
            &mut poses,
            &mut velocities,
            &std::collections::BTreeMap::new(),
        );
        assert_eq!(poses[&3].translation, slid[&3].translation);
    }

    #[test]
    fn merge_correction_moves_keyframes_after_the_snapshot() {
        let mut online = OnlineNfrMapper::new(
            MapperConfig::default(),
            feature_calibration(),
            OfflineMapperConfig::default(),
            GlobalBaConfig::default(),
            OnlineMapperConfig {
                propagate_merge_correction: true,
                ..OnlineMapperConfig::default()
            },
        );
        // Raw VIO poses: a straight line along x.
        for id in 0..4_u64 {
            let raw = se3([0.0, 0.0, 1.0], 0.0, [id as f64, 0.0, 0.0]);
            online.reference_poses.insert(id, raw.clone());
            online.mapper.frame_poses.insert(id, raw);
        }
        // The merge moved keyframe 1 (the newest in its snapshot) by +1 m in
        // y and 10 degrees of yaw.
        let correction = se3([0.0, 0.0, 1.0], 10.0, [0.0, 1.0, 0.0]);
        let merged = correction.compose(&online.reference_poses[&1]);
        online.mapper.frame_poses.insert(1, merged);
        online.propagate_merge_correction(1);
        for id in 2..4_u64 {
            let expected = correction.compose(&online.reference_poses[&id]);
            let got = &online.mapper.frame_poses[&id];
            assert!((got.translation - expected.translation).norm() < 1e-12);
        }
        // Keyframe 0 (in the snapshot, not re-merged here) is left alone.
        assert!(online.mapper.frame_poses[&0].translation.norm() < 1e-12);
        assert!(online.map_from_vio.is_some());
    }

    /// Deterministic mode merges a background optimize at the next packet,
    /// however long it runs, and two runs with no caller seed agree exactly.
    #[test]
    fn deterministic_mode_merges_at_next_packet_and_repeats_exactly() {
        let run = || {
            let (mut packet_one, mut packet_two) = overlapping_packets_with_images();
            let mut online = OnlineNfrMapper::new(
                MapperConfig::default(),
                feature_calibration(),
                OfflineMapperConfig::default(),
                GlobalBaConfig::default(),
                OnlineMapperConfig {
                    optimize_every_k: 1,
                    deterministic: true,
                    ..OnlineMapperConfig::default()
                },
            );
            let first = online
                .ingest_packet(&mut packet_one, None)
                .expect("ingest 1");
            assert!(first.optimize_triggered, "packet 1 starts an optimize");
            let second = online
                .ingest_packet(&mut packet_two, None)
                .expect("ingest 2");
            assert!(
                second.optimize_merge.is_some(),
                "packet 2 must wait for and merge packet 1's optimize"
            );
            online.finalize().expect("finalize").trajectory_tum
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn overlapping_packet_window_only_processes_new_images() {
        let (mut packet_one, mut packet_two) = overlapping_packets_with_images();
        let mut online = OnlineNfrMapper::new(
            MapperConfig::default(),
            feature_calibration(),
            OfflineMapperConfig::default(),
            GlobalBaConfig::default(),
            OnlineMapperConfig {
                optimize_every_k: usize::MAX,
                ..OnlineMapperConfig::default()
            },
        );
        let report_one = online
            .ingest_packet(&mut packet_one, Some(TEST_SEED))
            .expect("online ingest 1");
        assert_eq!(
            report_one.new_key_count, 2,
            "packet 1 detects its own 2 images"
        );

        let report_two = online
            .ingest_packet(&mut packet_two, Some(TEST_SEED))
            .expect("online ingest 2");
        assert_eq!(
            report_two.new_key_count, 2,
            "packet 2 must only detect the 2 genuinely new images (second's stereo pair), \
             not re-detect first's images already processed by packet 1"
        );
        assert_eq!(
            online.mapper.feature_corners.len(),
            4,
            "feature_corners must contain exactly 4 keys total, not a duplicate 6"
        );
    }

    fn synthetic_ba_mapper() -> NfrMapper {
        let calibration = feature_calibration();
        let camera = *calibration.camera(0).expect("camera");
        let mut mapper = NfrMapper::with_calibration(MapperConfig::default(), calibration);
        let mut state = 0x2545_f491_u32;
        let mut next = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f64::from(state >> 8) / f64::from(1u32 << 24) - 0.5
        };
        let points = (0..60)
            .map(|_| nalgebra::Point3::new(2.0 * next(), 1.4 * next(), 4.5 + 3.0 * next()))
            .collect::<Vec<_>>();
        // `min_track_length` defaults to 5, so tracks need six images.
        let frames = 6_u64;
        for frame in 0..frames {
            let pose = SE3::new(
                UnitQuaternion::identity(),
                Vector3::new(0.15 * frame as f64, 0.02 * next(), 0.0),
            );
            let world_to_camera = pose.inverse();
            let corners = points
                .iter()
                .map(|point| {
                    let pixel = camera
                        .project(&world_to_camera.transform_point(point))
                        .expect("visible point");
                    nalgebra::Point2::new(pixel.x + 0.3 * next(), pixel.y + 0.3 * next())
                })
                .collect::<Vec<_>>();
            let count = corners.len();
            mapper.feature_corners.insert(
                TimeCamId::new(frame, 0),
                MapperImageFeatures {
                    corners,
                    corner_angles: vec![0.25; count],
                    descriptors: vec![[7; 32]; count],
                    rays: vec![[0.0, 0.0, 1.0, 0.0]; count],
                    hashes: vec![3; count],
                    bow_vector: Vec::new(),
                },
            );
            mapper.frame_poses.insert(frame, pose);
            mapper.frame_timestamps.insert(frame, 1_000 + frame as i64);
        }
        for step in [1, 2] {
            for frame in 0..frames.saturating_sub(step) {
                let inliers = (0..points.len() as u64)
                    .map(|id| (id, id))
                    .collect::<Vec<_>>();
                mapper.feature_matches.insert(
                    (TimeCamId::new(frame, 0), TimeCamId::new(frame + step, 0)),
                    MatchData::new(inliers),
                );
            }
        }
        mapper
    }

    /// The compact optimizer snapshot must drive the background pipeline to
    /// exactly the same poses, tracks, landmarks and optimizer state as a
    /// full clone of the mapper.  Synthetic state: 60 points seen by six
    /// translated cam0 frames with deterministic pixel noise, chained by
    /// consecutive and skip-one temporal matches.
    #[test]
    fn optimizer_snapshot_matches_full_clone_pipeline() {
        let mapper = synthetic_ba_mapper();
        let headless = OnlineMapperConfig::default().headless;
        let run = |mut mapper: NfrMapper| {
            let _ = mapper.build_tracks();
            mapper.setup_opt().expect("setup_opt");
            let _ = mapper.optimize(4);
            let _ = mapper.filter_outliers(headless.outlier_threshold, headless.min_num_obs);
            let _ = mapper.optimize(4);
            mapper
        };
        let full = run(mapper.clone());
        let compact = run(mapper.optimizer_snapshot());
        assert!(
            full.lmdb.landmarks.len() > 30,
            "fixture must triangulate landmarks, got {}",
            full.lmdb.landmarks.len()
        );
        assert_ne!(
            full.frame_poses, mapper.frame_poses,
            "BA must move the poses"
        );
        assert_eq!(full.frame_poses, compact.frame_poses);
        assert_eq!(full.feature_tracks, compact.feature_tracks);
        assert_eq!(full.lmdb, compact.lmdb);
        assert_eq!(full.optimizer_state, compact.optimizer_state);
        assert!(compact
            .feature_corners
            .values()
            .all(|f| f.descriptors.is_empty()));
    }

    /// Batching the observation-index rebuild in `filter_outliers` must give
    /// exactly the landmark database of the previous per-removal rebuild,
    /// including both whole-landmark and single-observation removals.
    #[test]
    fn filter_outliers_batched_rebuild_matches_per_removal_reference() {
        let mut mapper = synthetic_ba_mapper();
        // Corrupt a few pixels so some observations become outliers: points
        // 0..4 in one frame (observation removal) and points 10..14 in
        // three frames (landmark removal once too few observations remain).
        for (frame, ids) in [(3_u64, 0..4), (1, 10..14), (2, 10..14), (4, 10..14)] {
            let features = mapper
                .feature_corners
                .get_mut(&TimeCamId::new(frame, 0))
                .expect("frame features");
            for id in ids {
                features.corners[id].x += 40.0;
                features.corners[id].y -= 25.0;
            }
        }
        let _ = mapper.build_tracks();
        mapper.setup_opt().expect("setup_opt");
        let _ = mapper.optimize(4);
        let headless = OnlineMapperConfig::default().headless;
        let mut reference = mapper.clone();
        reference.filter_outliers_per_removal_reference(
            headless.outlier_threshold,
            headless.min_num_obs,
        );
        let report = mapper
            .filter_outliers(headless.outlier_threshold, headless.min_num_obs)
            .expect("filter");
        assert!(
            report.removed_landmark_count > 0 && report.removed_observation_count > 0,
            "fixture must exercise both removal kinds: {report:?}"
        );
        assert_eq!(mapper.lmdb, reference.lmdb);
    }

    /// Stripping images that an earlier packet already carried must leave
    /// the mapper's detection, stereo, and temporal-match state unchanged.
    #[test]
    fn sent_image_filter_preserves_online_mapper_state() {
        let new_online = || {
            OnlineNfrMapper::new(
                MapperConfig::default(),
                feature_calibration(),
                OfflineMapperConfig::default(),
                GlobalBaConfig::default(),
                OnlineMapperConfig {
                    optimize_every_k: usize::MAX,
                    ..OnlineMapperConfig::default()
                },
            )
        };
        let (packet_one, packet_two) = overlapping_packets_with_images();

        let mut full = new_online();
        for packet in [packet_one.clone(), packet_two.clone()] {
            let mut packet = packet;
            full.ingest_packet(&mut packet, Some(TEST_SEED))
                .expect("full ingest");
        }

        let mut filter = SentImageFilter::new();
        let mut stripped = new_online();
        let mut sizes = Vec::new();
        for packet in [packet_one, packet_two] {
            let mut packet = packet;
            filter.strip_sent(&mut packet);
            sizes.push(packet.of_images.len());
            stripped
                .ingest_packet(&mut packet, Some(TEST_SEED))
                .expect("stripped ingest");
        }

        assert_eq!(sizes, vec![2, 2], "packet 2 keeps only its 2 new images");
        assert_eq!(full.mapper.feature_corners, stripped.mapper.feature_corners);
        assert_eq!(full.mapper.feature_matches, stripped.mapper.feature_matches);
        assert_eq!(
            full.mapper.feature_match_data,
            stripped.mapper.feature_match_data
        );
        assert_eq!(full.mapper.frame_poses, stripped.mapper.frame_poses);
        assert_eq!(full.retained_image_bytes(), stripped.retained_image_bytes());
    }

    /// Guardrail (1): the incremental matcher must accept exactly the same
    /// pair set as a batch `match_all` call over the same packets, with the
    /// same seed. This is the same real fixture and the same
    /// two-frame/four-key shape `tests/m8f_nfr_session.rs::
    /// pinned_mh01_packet_match_all_preserves_bow_order_and_payload`
    /// already proves produces stereo *and* accepted temporal pairs (not a
    /// vacuous all-empty comparison).
    #[test]
    fn incremental_matches_equal_batch() {
        let (packet_one, packet_two) = two_packets_with_images();
        let calibration = feature_calibration();

        // Batch reference: ingest both packets, then detect/stereo/match_all
        // once over the fully accumulated state, exactly like the offline
        // demo (`run_headless`'s frontend order).
        let mut batch = NfrMapper::with_calibration(MapperConfig::default(), calibration.clone());
        let mut p1 = packet_one.clone();
        let mut p2 = packet_two.clone();
        batch.add_marg_data(&mut p1).expect("batch ingest 1");
        batch.add_marg_data(&mut p2).expect("batch ingest 2");
        batch.detect_keypoints().expect("batch detect");
        batch.match_stereo().expect("batch stereo");
        let batch_report = batch.match_all_seeded(TEST_SEED);
        assert!(
            batch_report.accepted_pair_count > 0,
            "fixture must produce at least one accepted pair for this test to be meaningful"
        );

        // Incremental: one packet at a time through OnlineNfrMapper.
        let mut online = OnlineNfrMapper::new(
            MapperConfig::default(),
            calibration,
            OfflineMapperConfig::default(),
            GlobalBaConfig::default(),
            OnlineMapperConfig {
                // Isolate the match-graph comparison from the periodic BA
                // trigger for this test.
                optimize_every_k: usize::MAX,
                ..OnlineMapperConfig::default()
            },
        );
        let mut p1 = packet_one;
        let mut p2 = packet_two;
        online
            .ingest_packet(&mut p1, Some(TEST_SEED))
            .expect("online ingest 1");
        online
            .ingest_packet(&mut p2, Some(TEST_SEED))
            .expect("online ingest 2");

        assert_eq!(
            batch.feature_matches, online.mapper.feature_matches,
            "incremental match graph must equal the batch match graph"
        );
        assert_eq!(
            batch.feature_corners, online.mapper.feature_corners,
            "incremental detection must produce exactly the batch features (same keys, same pixels, same descriptors), \
             not merely the same key count"
        );
        assert_eq!(
            batch.feature_match_data, online.mapper.feature_match_data,
            "incremental per-pair match data must equal the batch match data"
        );
    }

    /// `match_recent_keyframes` adds the same camera's preceding keyframe
    /// images with a score that passes the BoW threshold, once each; `0`
    /// leaves the BoW candidates as they are.
    #[test]
    fn recent_keyframes_are_candidates_whatever_their_bow_score() {
        let (mut packet_one, mut packet_two) = two_packets_with_images();
        let mut online = OnlineNfrMapper::new(
            MapperConfig::default(),
            feature_calibration(),
            OfflineMapperConfig::default(),
            GlobalBaConfig::default(),
            OnlineMapperConfig {
                optimize_every_k: usize::MAX,
                ..OnlineMapperConfig::default()
            },
        );
        online
            .ingest_packet(&mut packet_one, Some(TEST_SEED))
            .expect("online ingest 1");
        online
            .ingest_packet(&mut packet_two, Some(TEST_SEED))
            .expect("online ingest 2");
        let last = *online
            .mapper
            .feature_corners
            .keys()
            .next_back()
            .expect("the fixture has images");
        let previous = online
            .mapper
            .feature_corners
            .keys()
            .copied()
            .rfind(|id| id.cam_id == last.cam_id && id.frame_id < last.frame_id)
            .expect("the fixture has two keyframes");
        let low = BowQueryCandidate {
            image: MapperImageId::from(previous),
            score: 0.02,
        };

        let mut candidates = vec![low];
        online.add_recent_keyframe_candidates(last, &mut candidates);
        assert_eq!(candidates, vec![low], "off by default");

        online.config.match_recent_keyframes = 1;
        for mut candidates in [vec![low], Vec::new()] {
            online.add_recent_keyframe_candidates(last, &mut candidates);
            assert_eq!(candidates.len(), 1);
            assert_eq!(candidates[0].image, low.image);
            assert_eq!(candidates[0].score, f64::INFINITY);
        }
    }

    /// The inverted `hash_index` lookup `match_new_keyframe` uses must
    /// return exactly the same candidate list `query_bow_candidates` returns
    /// from a full scan of every detected image, for every query in a
    /// multi-packet prefix -- not merely the same *final accepted pairs*
    /// (`incremental_matches_equal_batch` above already covers that; this
    /// test isolates the BoW candidate-selection step itself, per the
    /// specific guardrail that the index change must not silently narrow or
    /// reorder candidates before RANSAC ever runs).
    #[test]
    fn inverted_index_candidates_equal_full_scan() {
        let (mut packet_one, mut packet_two) = two_packets_with_images();
        let mut online = OnlineNfrMapper::new(
            MapperConfig::default(),
            feature_calibration(),
            OfflineMapperConfig::default(),
            GlobalBaConfig::default(),
            OnlineMapperConfig {
                optimize_every_k: usize::MAX,
                ..OnlineMapperConfig::default()
            },
        );
        online
            .ingest_packet(&mut packet_one, Some(TEST_SEED))
            .expect("online ingest 1");
        online
            .ingest_packet(&mut packet_two, Some(TEST_SEED))
            .expect("online ingest 2");

        let match_window = online.mapper.feature_config.match_window as usize;
        let keys = online
            .mapper
            .feature_corners
            .keys()
            .copied()
            .collect::<Vec<_>>();
        assert!(
            keys.len() >= 4,
            "fixture must produce more than one frame's worth of keys"
        );
        let mut checked_nonempty = false;
        for query_id in keys {
            let query_features = online
                .mapper
                .feature_corners
                .get(&query_id)
                .expect("key present")
                .clone();

            let via_index =
                online.bow_candidates_via_index(query_id, &query_features, match_window);

            let full_database = online
                .mapper
                .feature_corners
                .iter()
                .map(|(&id, features)| (MapperImageId::from(id), features))
                .collect::<Vec<_>>();
            let via_full_scan = crate::mapper::features::query_bow_candidates(
                MapperImageId::from(query_id),
                &query_features,
                &full_database,
                match_window,
            );

            assert_eq!(
                via_index, via_full_scan,
                "inverted-index candidates must equal a full-scan call for query {query_id:?}"
            );
            checked_nonempty |= !via_full_scan.is_empty();
        }
        assert!(
            checked_nonempty,
            "fixture must produce at least one non-empty candidate list for this test to be meaningful"
        );
    }

    /// Guardrail (2): raw image bytes must not accumulate across packets.
    #[test]
    fn retained_image_bytes_stay_bounded() {
        let (mut packet_one, mut packet_two) = two_packets_with_images();
        let mut online = OnlineNfrMapper::new(
            MapperConfig::default(),
            feature_calibration(),
            OfflineMapperConfig::default(),
            GlobalBaConfig::default(),
            OnlineMapperConfig::default(),
        );
        for packet in [&mut packet_one, &mut packet_two] {
            let report = online
                .ingest_packet(packet, Some(TEST_SEED))
                .expect("online ingest");
            assert_eq!(
                report.skipped_ineligible_timestamp_count, 0,
                "fixture packets are expected to be immediately pose-eligible"
            );
            assert_eq!(
                report.retained_image_bytes, 0,
                "raw image bytes must be dropped in the same call that detects them"
            );
            assert_eq!(online.retained_image_bytes(), 0);
        }
    }

    /// The channel-close path exists and runs the tail exactly once even
    /// with zero packets (degenerate but must not panic).
    #[test]
    fn mapper_thread_runs_finalize_on_channel_close() {
        let online = OnlineNfrMapper::new(
            MapperConfig::default(),
            feature_calibration(),
            OfflineMapperConfig::default(),
            GlobalBaConfig::default(),
            OnlineMapperConfig::default(),
        );
        let (sender, receiver) = std::sync::mpsc::sync_channel::<MargData>(1);
        drop(sender);
        let (mut online, reason, errors) =
            run_mapper_thread(online, receiver, Some(TEST_SEED), |_report| {});
        assert_eq!(reason, MapperThreadStopReason::ChannelClosed);
        assert!(errors.is_empty());
        // No packets were ingested, so setup_opt has no tracks and
        // optimize_pass runs on an empty problem -- finalize must still not
        // panic.
        let _ = online.finalize();
    }

    /// With a backlog over the threshold, catch-up still ingests every
    /// packet (poses and priors stay connected), lowers `match_top_k` only
    /// for the packets behind, and restores it afterwards.
    #[test]
    fn mapper_thread_catch_up_ingests_every_packet_and_restores_top_k() {
        let (packet_one, packet_two) = two_packets_with_images();
        let config = OnlineMapperConfig {
            optimize_every_k: usize::MAX,
            ..OnlineMapperConfig::default()
        };
        let normal_top_k = config.match_top_k;
        let online = OnlineNfrMapper::new(
            MapperConfig::default(),
            feature_calibration(),
            OfflineMapperConfig::default(),
            GlobalBaConfig::default(),
            config,
        );
        let (sender, receiver) = std::sync::mpsc::sync_channel::<MargData>(2);
        sender.send(packet_one).expect("queue packet one");
        sender.send(packet_two).expect("queue packet two");
        drop(sender);
        let mut reports = Vec::new();
        let (online, reason, errors) = run_mapper_thread_with_catch_up(
            online,
            receiver,
            Some(TEST_SEED),
            Some(MapperCatchUp {
                backlog_threshold: 0,
                reduced_top_k: 0,
            }),
            |report| {
                reports.push(report.accepted_temporal_pair_count + report.accepted_loop_pair_count)
            },
        );
        assert_eq!(reason, MapperThreadStopReason::ChannelClosed);
        assert!(errors.is_empty());
        assert_eq!(reports.len(), 2, "both packets are ingested");
        // The first packet had one more waiting (over threshold 0), so it
        // matched no candidates; the second had none waiting.
        assert_eq!(reports[0], 0);
        assert_eq!(online.match_top_k(), normal_top_k);
        assert!(!online.mapper.frame_poses.is_empty());
    }

    /// The 3D-3D loop fit recovers a known pose with a third of the pairs
    /// replaced by outliers.
    #[test]
    fn pointwise_fit_rejects_matches_shifted_along_a_pattern() {
        // T_l_r: a small yaw and a 1.5 m sideways offset.
        let rotation = nalgebra::Rotation3::from_euler_angles(0.0, 0.03, 0.0).into_inner();
        let translation = Vector3::new(1.5, 0.0, 0.2);
        let mut observations = Vec::new();
        for k in 0..60 {
            let point_r = Vector3::new(
                -4.0 + (k % 10) as f64 * 0.8,
                -1.0 + (k / 10) as f64 * 0.4,
                8.0 + (k % 7) as f64,
            );
            let mut in_left = rotation * point_r + translation;
            // Every fifth match is one pattern period (0.4 m) off.
            if k % 5 == 0 {
                in_left.x += 0.4;
            }
            observations.push(PointwiseObservation {
                match_index: k,
                point: point_r,
                bearing: in_left.normalize(),
                point_in_left: false,
            });
        }
        // The prior is off by 1 degree of yaw, as a drifted map would be.
        let prior =
            nalgebra::Rotation3::from_euler_angles(0.0, 0.03 + 1f64.to_radians(), 0.0).into_inner();
        let threshold = 0.5f64.to_radians();
        let (r, t) = fit_pose_pointwise(&observations, &prior, threshold).unwrap();
        assert!((t - translation).norm() < 0.05, "t = {t}");
        assert!((r - rotation).norm() < 1e-3);
        for o in &observations {
            let ok = pointwise_residual(o, &r, &t) <= threshold;
            assert_eq!(ok, o.match_index % 5 != 0, "match {}", o.match_index);
        }
    }

    #[test]
    fn pointwise_fit_holds_on_far_points_with_depth_error() {
        // Points 20-60 m out whose stereo depth is off by up to 10%: the
        // rigid point fit is pulled metres away, the angle fit is not.
        let truth = SE3::new(
            UnitQuaternion::from_euler_angles(0.01, 0.2, -0.02),
            Vector3::new(1.5, -0.3, 0.8),
        );
        let rotation = truth.rotation.to_rotation_matrix().into_inner();
        let mut state = 7_u64;
        let mut uniform = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % 10_000) as f64 / 10_000.0
        };
        let mut observations = Vec::new();
        let mut pairs = Vec::new();
        for k in 0..40 {
            let right = Vector3::new(
                uniform() * 30.0 - 15.0,
                uniform() * 10.0 - 5.0,
                20.0 + uniform() * 40.0,
            );
            let left = truth.transform_point(&Point3::from(right)).coords;
            let noisy_right = right * (1.0 + 0.2 * (uniform() - 0.5));
            let noisy_left = left * (1.0 + 0.2 * (uniform() - 0.5));
            observations.push(PointwiseObservation {
                match_index: k,
                point: noisy_right,
                bearing: left.normalize(),
                point_in_left: false,
            });
            pairs.push((noisy_left, noisy_right));
        }
        let prior = nalgebra::Rotation3::from_euler_angles(0.0, 0.21, 0.0).into_inner();
        let (r, t) =
            fit_pose_pointwise(&observations, &prior, 0.5_f64.to_radians()).expect("pointwise fit");
        let angle = nalgebra::Rotation3::from_matrix(&(r * rotation.transpose())).angle();
        assert!((t - truth.translation).norm() < 0.3, "pointwise t {t}");
        assert!(angle < 0.2_f64.to_radians(), "pointwise angle {angle}");
        if let Some((rigid, _)) = fit_rigid_ransac(&pairs) {
            assert!(
                (rigid.translation - truth.translation).norm() > (t - truth.translation).norm()
            );
        }
    }

    #[test]
    fn fit_rigid_ransac_recovers_pose_with_outliers() {
        let truth = SE3::new(
            UnitQuaternion::from_euler_angles(0.05, -0.3, 0.1),
            Vector3::new(1.2, -0.4, 2.5),
        );
        let mut state = 11_u64;
        let mut uniform = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % 10_000) as f64 / 10_000.0
        };
        let pairs = (0..60)
            .map(|i| {
                let right = Vector3::new(
                    uniform() * 8.0 - 4.0,
                    uniform() * 3.0 - 1.5,
                    3.0 + uniform() * 15.0,
                );
                let mut left = truth.transform_point(&Point3::from(right)).coords;
                if i % 3 == 0 {
                    left += Vector3::new(2.5, 0.0, 0.0);
                }
                (left, right)
            })
            .collect::<Vec<_>>();
        let (pose, count) = fit_rigid_ransac(&pairs).expect("fit");
        assert!((38..=42).contains(&count), "{count} inliers");
        assert!((pose.translation - truth.translation).norm() < 1e-6);
        assert!(pose.rotation.angle_to(&truth.rotation) < 1e-6);
    }

    #[test]
    fn fit_se3_recovers_a_known_transform() {
        let expected = SE3::new(
            UnitQuaternion::from_euler_angles(0.2, -0.35, 0.5),
            Vector3::new(0.4, -0.2, 1.3),
        );
        let source: Vec<Vector3<f64>> = vec![
            Vector3::new(1.0, 0.0, 0.5),
            Vector3::new(0.0, 1.0, -0.5),
            Vector3::new(-1.0, 0.5, 0.0),
            Vector3::new(0.3, -0.7, 2.0),
            Vector3::new(2.0, 1.0, -1.0),
        ];
        let target: Vec<Vector3<f64>> = source
            .iter()
            .map(|p| expected.transform_point(&Point3::from(*p)).coords)
            .collect();
        let fitted = fit_se3(&source, &target).expect("fit");
        for (a, b) in fitted.translation.iter().zip(expected.translation.iter()) {
            assert!((a - b).abs() < 1e-9, "{fitted:?} != {expected:?}");
        }
        let r = fitted.rotation.to_rotation_matrix().into_inner()
            * expected
                .rotation
                .to_rotation_matrix()
                .into_inner()
                .transpose();
        assert!((r - Matrix3::identity()).norm() < 1e-9);
    }

    #[test]
    fn fit_se3_rejects_degenerate_input() {
        assert!(fit_se3(&[], &[]).is_none());
        let p = vec![Vector3::zeros(), Vector3::new(1.0, 0.0, 0.0)];
        assert!(fit_se3(&p, &p).is_none());
    }
}
