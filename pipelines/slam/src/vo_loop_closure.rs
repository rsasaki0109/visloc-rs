//! Loop-closure pose-graph optimization for an open stereo-VO trajectory.
//!
//! A streaming stereo-VO frontend (classical or learned) produces a
//! drift-accumulating *open* trajectory: only the first pose is gauge-fixed and
//! nothing ties a revisited place back to its earlier observation. On a loopy
//! sequence (KITTI seq00 revisits frame 86 around frame 1561, and closes the
//! grand loop near frame 4404) the accumulated drift is exactly what a loop
//! closure removes — and dense global bundle adjustment provably cannot, because
//! a loop-free reprojection-minimum just deforms the trajectory without a
//! constraint pulling the revisit back.
//!
//! This module is the glue that turns the per-frame VO products — poses, left
//! [`FeatureSet`]s, and per-frame stereo depth ([`StereoFeature`]) — into a
//! [`PoseGraph`] and runs the robust GNC SE(3) optimizer:
//!
//! 1. **Appearance** — a VLAD global descriptor per frame, from a k-means
//!    vocabulary pooled over (subsampled) left descriptors.
//! 2. **Proposal** — for each frame, the most similar earlier frames beyond a
//!    temporal gap, above a cosine-similarity floor.
//! 3. **Verification** — brute-force descriptor matching between the two frames'
//!    left features, lifted to 2D-3D via the older frame's stereo depth, then
//!    [`PnPLoopClosureVerifier`]. PnP yields a *metric* relative pose, so no
//!    separate scale source is needed.
//! 4. **Optimization** — sequential odometry edges (from the VO poses) plus the
//!    verified loop edges, anchored at frame 0, solved with [`PoseGraph::optimize_se3_gnc`]
//!    so a surviving spurious loop is down-weighted rather than trusted.
//!
//! The map-bound online-SLAM helpers ([`crate::verify_loop_closure_candidates_pnp`])
//! require a [`crate::VisualMap`]/[`crate::Keyframe`] that the file-backed VO path
//! never builds; this module reuses the same map-free primitives
//! ([`PnPLoopClosureVerifier::verify`], [`LoopClosureConstraint`], [`PoseGraph`])
//! over raw feature sets instead.

use std::collections::{HashMap, HashSet};

use nalgebra::{Matrix6, Point2, Point3, Vector6};
use rayon::prelude::*;

use visloc_core::geometry::{Pose, SE3};
use visloc_core::types::Camera;
use visloc_vision::features::FeatureSet;
use visloc_vision::matching::{BruteForceMatcher, DescriptorMatch, Matcher};
use visloc_vision::place_recognition::{cosine_similarity, vlad, Vocabulary};
use visloc_vision::pnp::Correspondence2D3D;
use visloc_vision::ransac::PnPRansac;
use visloc_vision::stereo_vo::StereoFeature;
use visloc_vision::two_view::TwoViewCorrespondence;

use crate::gnc::{GncConfig, AUTO_SCALE_K};
use crate::{
    relative_world_to_camera, BaConfig, BaObservation, BaStereoObservation, BundleAdjustment,
    EssentialMatrixLoopClosureVerifier, LinearSolver, LoopClosureConstraint,
    LoopClosureVerificationFailureReason, PnPLoopClosureVerifier, PnPLoopClosureVerifierConfig,
    PoseGraph, PoseGraphEdgeKind, PoseGraphError, PoseGraphGncResult, PoseGraphSe3Config,
    RobustKernel,
};

/// Configuration for [`close_loops_on_vo_trajectory`].
#[derive(Debug, Clone)]
pub struct VoLoopClosureConfig {
    /// Visual-word count for the VLAD vocabulary (k-means centroids).
    pub vocab_k: usize,
    /// Lloyd iterations for vocabulary construction.
    pub vocab_iterations: usize,
    /// Deterministic seed for vocabulary k-means++ seeding.
    pub vocab_seed: u64,
    /// Keep every `vocab_descriptor_stride`-th left descriptor when pooling for
    /// vocabulary construction (`1` = use all; larger keeps k-means tractable on
    /// thousand-frame sequences).
    pub vocab_descriptor_stride: usize,
    /// Optional hard cap on the pooled descriptor count fed to k-means, applied
    /// after striding by evenly sub-sampling the pool. k-means is
    /// `O(pool · k · dim · iters)`, so without a cap a 4500-frame sequence pools
    /// millions of descriptors and vocabulary construction alone runs for the
    /// better part of an hour. A few tens of thousands of descriptors already
    /// seed a stable `k=64` vocabulary. `None` uses the full strided pool.
    pub vocab_max_pool: Option<usize>,
    /// Minimum temporal gap (in frames) between the two frames of a loop
    /// candidate. A cheap floor; the portable gate is `min_path_length`.
    pub min_frame_gap: usize,
    /// Optional minimum accumulated VO path length (metres travelled along the
    /// trajectory) between a candidate's two frames. This is the *frame-rate-
    /// and speed-independent* loop gate: a loop only corrects drift if drift had
    /// room to accumulate between the revisit and its original observation, and
    /// drift grows with distance travelled — not with frame index. A small
    /// frame gap during slow motion (e.g. a hovering UAV at 20 Hz) travels
    /// almost nothing and yields odometry-consistent "loops" that contribute no
    /// correction; gating on path length rejects them without per-dataset
    /// frame-gap tuning. `None` disables the gate (frame gap only). Measured on
    /// EuRoC MH_03: frame-gap 30 alone left ATE unchanged (2.46 m), while a few
    /// metres of required travel recovers the genuine long-range revisits.
    pub min_path_length: Option<f64>,
    /// Minimum VLAD cosine similarity for a frame pair to become a candidate.
    pub min_similarity: f32,
    /// Keep at most this many earlier frames per query frame as candidates
    /// (strongest similarity first).
    pub max_candidates_per_frame: usize,
    /// Optional global cap on how many candidates reach PnP verification, taken
    /// in descending appearance similarity. Bounds the cost of the dominant
    /// stage — per-pair brute-force descriptor matching is `O(N_kp² · dim)` — on
    /// long sequences where appearance alone proposes thousands of (mostly
    /// redundant) pairs. `None` verifies every candidate.
    pub max_verifications: Option<usize>,
    /// Lowe-ratio for the loop-pair descriptor matcher.
    pub match_ratio: Option<f32>,
    /// PnP loop-closure verifier thresholds.
    pub verifier: PnPLoopClosureVerifierConfig,
    /// PnP RANSAC backend used by the verifier.
    pub ransac: PnPRansac,
    /// Before PnP, optionally retain only correspondences that are also
    /// essential-matrix inliers under the same loop-pair match set. This is an
    /// opt-in diagnostic/policy lever for long-baseline loop candidates where
    /// 2D-2D geometry is strong but stereo-lifted 2D-3D correspondences are
    /// noisy. `false` keeps the historical PnP input unchanged.
    pub pnp_essential_inlier_filter: bool,
    /// Bias loop PnP RANSAC sampling by descriptor-match confidence when
    /// enough finite positive confidences are available and their spread is
    /// meaningful. `false` keeps historical uniform sampling.
    pub pnp_confidence_weighted_sampling: bool,
    /// SE(3) pose-graph solver configuration.
    pub se3: PoseGraphSe3Config,
    /// GNC robust-optimization configuration.
    pub gnc: GncConfig,
    /// Refine each verified loop's relative pose with a local two-view bundle
    /// adjustment *before* it enters the pose graph. See
    /// `refine_loop_relative_two_view` for the rationale: PnP minimises
    /// reprojection in the newer frame only while holding the older frame's
    /// stereo-depth points fixed, so their triangulation error biases the loop
    /// edge; a 2-view BA (older pose fixed, newer pose + shared landmarks free,
    /// the older stereo disparity a *soft* metric anchor) lets the points refine
    /// to satisfy reprojection in both frames and recovers a metrically better
    /// grounded relative pose. Strictly local — it touches only each loop's two
    /// frames, never the rest of the trajectory; the global drift distribution
    /// stays with the SE(3) PGO. `false` reproduces the PnP-only loop edges.
    pub refine_loops_two_view: bool,
    /// Give each loop-closure edge an anisotropic 6×6 information matrix `Ω`
    /// derived from the loop's own reprojection geometry, instead of the default
    /// isotropic scalar weight (`inlier_count`). PnP/2-view BA constrain a loop
    /// edge tightly in rotation and the lateral image directions but only weakly
    /// along the optical axis (depth), yet the scalar weight pulls all six DOF
    /// equally — so the SE(3) PGO smears each loop correction isotropically over
    /// the cycle rather than routing it into the directions the loop actually
    /// observes. `loop_edge_information` recovers `Ω` as the reprojection
    /// Hessian `Σ JᵀJ` (in the solver's `[ρ; ω]` SE(3)-tangent convention) and
    /// **trace-normalises it to the same total weight `inlier_count`**, so this
    /// changes *only* the directional distribution of each loop's pull, not the
    /// calibrated loop-vs-odometry ratio. This is the ORB-SLAM Essential-Graph
    /// per-edge information that the isotropic edges omit. `false` keeps the
    /// scalar-weight loop edges.
    pub loop_edge_information: bool,
    /// Per-axis noise of the sequential (odometry) edges. `None` keeps the
    /// historical identity information on every sequential edge, which
    /// prices one radian of rotation error the same as one metre of
    /// translation error. Frame-to-frame VO rotation is far more precise
    /// than that (≈1e-3 rad against ≈1e-2 m on KITTI), so an identity edge
    /// lets the optimizer absorb loop misclosure by bending headings, and
    /// small changes in the loop set swing the result. `Some` gives every
    /// sequential edge `Ω = diag(1/σ_t², 1/σ_t², 1/σ_t², 1/σ_r², 1/σ_r², 1/σ_r²)`
    /// (solver `[ρ; ω]` order).
    pub sequential_edge_sigmas: Option<SequentialEdgeSigmas>,
}

/// Standard deviations of a sequential pose-graph edge, see
/// [`VoLoopClosureConfig::sequential_edge_sigmas`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SequentialEdgeSigmas {
    /// Translation noise per axis, metres.
    pub translation_m: f64,
    /// Rotation noise per axis, radians.
    pub rotation_rad: f64,
}

impl SequentialEdgeSigmas {
    /// The diagonal information matrix `diag(1/σ_t² ×3, 1/σ_r² ×3)`, or `None`
    /// if either sigma is not a positive finite number.
    pub fn information(&self) -> Option<Matrix6<f64>> {
        let valid = |v: f64| v.is_finite() && v > 0.0;
        if !valid(self.translation_m) || !valid(self.rotation_rad) {
            return None;
        }
        let t = 1.0 / (self.translation_m * self.translation_m);
        let r = 1.0 / (self.rotation_rad * self.rotation_rad);
        Some(Matrix6::from_diagonal(&Vector6::new(t, t, t, r, r, r)))
    }
}

impl Default for VoLoopClosureConfig {
    fn default() -> Self {
        Self {
            vocab_k: 64,
            vocab_iterations: 10,
            vocab_seed: 0xC0FFEE,
            vocab_descriptor_stride: 4,
            vocab_max_pool: Some(60_000),
            min_frame_gap: 50,
            min_path_length: Some(5.0),
            min_similarity: 0.20,
            max_candidates_per_frame: 3,
            max_verifications: Some(400),
            match_ratio: Some(0.8),
            verifier: PnPLoopClosureVerifierConfig::default(),
            ransac: PnPRansac::default(),
            pnp_essential_inlier_filter: false,
            pnp_confidence_weighted_sampling: false,
            se3: PoseGraphSe3Config {
                robust_kernel: RobustKernel::None,
                linear_solver: LinearSolver::Sparse,
                ..PoseGraphSe3Config::default()
            },
            gnc: GncConfig {
                auto_scale: Some(AUTO_SCALE_K),
                ..GncConfig::default()
            },
            refine_loops_two_view: false,
            loop_edge_information: false,
            sequential_edge_sigmas: None,
        }
    }
}

/// An appearance-proposed loop candidate (older revisited frame ← newer query
/// frame), before geometric verification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoopCandidatePair {
    /// Earlier (revisited) frame index.
    pub older: usize,
    /// Later (query) frame index. Always `older + min_frame_gap <= newer`.
    pub newer: usize,
    /// VLAD cosine similarity that proposed the pair.
    pub similarity: f32,
}

/// Geometry-verification diagnostics for one appearance-proposed loop
/// candidate. This is intended for benchmark artifacts and failure analysis:
/// it records candidates that were never attempted because of
/// `max_verifications` as well as candidates rejected by PnP.
#[derive(Debug, Clone, PartialEq)]
pub struct LoopCandidateVerificationDiagnostic {
    /// Earlier (revisited) frame index.
    pub older: usize,
    /// Later (query) frame index.
    pub newer: usize,
    /// Appearance similarity that proposed the pair.
    pub similarity: f32,
    /// Whether the expensive descriptor-match + PnP verifier was run.
    pub attempted: bool,
    /// Raw left-descriptor match count between the newer and older frames.
    pub match_count: usize,
    /// Matcher source used for the row (`bruteforce`, `external`, or
    /// `not_run`).
    pub match_source: String,
    /// Matches that survived the older-frame stereo-depth lookup and were
    /// supplied to PnP as 2D-3D correspondences.
    pub pnp_correspondence_count: usize,
    /// Stereo-lifted 2D-3D correspondences before optional essential-inlier
    /// filtering.
    pub pnp_unfiltered_correspondence_count: usize,
    /// PnP input policy used (`none`, `essential_inliers`, or
    /// `essential_unverified`).
    pub pnp_filter: String,
    /// Whether PnP RANSAC used descriptor-match confidence for sampling.
    pub pnp_weighted_sampling: bool,
    /// Confidence-weight policy decision (`disabled`, `enabled`,
    /// `missing_confidence`, `insufficient_confidence`, or
    /// `low_confidence_spread`).
    pub pnp_weight_policy: String,
    /// Number of PnP correspondences with finite positive confidence values.
    pub pnp_weight_confidence_count: usize,
    /// Ratio `max(confidence) / min(confidence)` across valid confidence
    /// values. `0.0` when no finite positive confidences are present.
    pub pnp_weight_confidence_spread: f32,
    /// 2D-2D correspondences supplied to essential-matrix verification.
    pub essential_correspondence_count: usize,
    /// Whether the same match set passed essential-matrix verification.
    pub essential_verified: bool,
    /// Essential-matrix verifier rejection label.
    pub essential_failure_reason: Option<String>,
    /// Essential-matrix RANSAC inlier count.
    pub essential_inlier_count: usize,
    /// Essential-matrix RANSAC inlier ratio.
    pub essential_inlier_ratio: f64,
    /// Essential-matrix mean Sampson error in normalized image-plane units.
    pub essential_mean_sampson_error: f64,
    /// Essential-matrix verifier score.
    pub essential_score: f64,
    /// Whether essential-matrix verification recovered a relative pose.
    pub essential_has_relative_pose: bool,
    /// True only when the candidate produced a loop constraint consumed by PGO.
    pub verified: bool,
    /// Rejection label. Existing verifier failures use their enum debug name;
    /// VO-path-specific failures use short snake_case labels.
    pub failure_reason: Option<String>,
    /// PnP inlier count reported by the verifier.
    pub inlier_count: usize,
    /// PnP inlier ratio reported by the verifier.
    pub inlier_ratio: f64,
    /// Mean Sampson error from essential-matrix verifiers. For the current PnP
    /// path this is usually `0.0`; prefer `mean_reprojection_error_px`.
    pub mean_sampson_error: f64,
    /// Mean reprojection error in pixels for PnP verification.
    pub mean_reprojection_error_px: Option<f64>,
    /// Verifier score, useful for ranking accepted and near-miss candidates.
    pub score: f64,
    /// Whether the verifier recovered a relative pose at all.
    pub has_relative_pose: bool,
}

impl LoopCandidateVerificationDiagnostic {
    fn not_attempted(candidate: &LoopCandidatePair) -> Self {
        Self {
            older: candidate.older,
            newer: candidate.newer,
            similarity: candidate.similarity,
            attempted: false,
            match_count: 0,
            match_source: "not_run".to_string(),
            pnp_correspondence_count: 0,
            pnp_unfiltered_correspondence_count: 0,
            pnp_filter: "not_run".to_string(),
            pnp_weighted_sampling: false,
            pnp_weight_policy: "not_run".to_string(),
            pnp_weight_confidence_count: 0,
            pnp_weight_confidence_spread: 0.0,
            essential_correspondence_count: 0,
            essential_verified: false,
            essential_failure_reason: Some("not_attempted".to_string()),
            essential_inlier_count: 0,
            essential_inlier_ratio: 0.0,
            essential_mean_sampson_error: 0.0,
            essential_score: 0.0,
            essential_has_relative_pose: false,
            verified: false,
            failure_reason: Some("not_attempted".to_string()),
            inlier_count: 0,
            inlier_ratio: 0.0,
            mean_sampson_error: 0.0,
            mean_reprojection_error_px: None,
            score: 0.0,
            has_relative_pose: false,
        }
    }
}

/// Output of [`close_loops_on_vo_trajectory`].
#[derive(Debug, Clone)]
pub struct VoLoopClosureResult {
    /// Trajectory after loop-closure PGO, in input frame order. Equal to the
    /// input poses when no loop was verified.
    pub refined_poses: Vec<Pose>,
    /// Verified metric loop constraints fed into the pose graph.
    pub loop_constraints: Vec<LoopClosureConstraint>,
    /// Appearance-proposed loop candidates after temporal/path-length gates and
    /// before geometric verification. This is the retrieval-stage artifact used
    /// to measure recall@K independently of PnP/PGO.
    pub candidate_pairs: Vec<LoopCandidatePair>,
    /// Per-candidate geometry-verification diagnostics, ordered like
    /// `candidate_pairs`.
    pub verification_diagnostics: Vec<LoopCandidateVerificationDiagnostic>,
    /// Appearance-proposed candidate count (pre-verification).
    pub candidate_count: usize,
    /// GNC solver report. `None` when no loop was verified (PGO is skipped and
    /// the trajectory is returned unchanged).
    pub gnc: Option<PoseGraphGncResult>,
    /// Per-loop-edge information matrix `Ω` the pose graph used, aligned with
    /// `loop_constraints`. `None` entries fell back to the scalar inlier-count
    /// weight (always `None` unless `loop_edge_information` is enabled).
    pub loop_edge_informations: Vec<Option<Matrix6<f64>>>,
}

impl VoLoopClosureResult {
    /// Number of verified loop constraints.
    pub fn verified_count(&self) -> usize {
        self.loop_constraints.len()
    }
}

/// Error returned by [`close_loops_on_vo_trajectory`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VoLoopClosureError {
    /// `poses`, `left_features`, and `stereo_per_frame` disagree in length.
    InputLengthMismatch,
    /// Fewer than two frames — nothing to close.
    TooFewFrames(usize),
    /// k-means vocabulary construction failed (too few / zero-dim descriptors).
    VocabularyBuildFailed,
    /// The pose-graph solver failed.
    PoseGraph(PoseGraphError),
}

impl std::fmt::Display for VoLoopClosureError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InputLengthMismatch => write!(
                f,
                "poses, left_features, and stereo_per_frame must have equal length"
            ),
            Self::TooFewFrames(n) => write!(f, "need at least 2 frames, got {n}"),
            Self::VocabularyBuildFailed => write!(
                f,
                "VLAD vocabulary construction failed (too few or zero-dimension descriptors)"
            ),
            Self::PoseGraph(err) => write!(f, "pose-graph optimization failed: {err:?}"),
        }
    }
}

impl std::error::Error for VoLoopClosureError {}

impl From<PoseGraphError> for VoLoopClosureError {
    fn from(err: PoseGraphError) -> Self {
        Self::PoseGraph(err)
    }
}

/// Build a VLAD global descriptor per frame from a k-means vocabulary pooled
/// over (subsampled) left descriptors.
fn compute_frame_globals(
    left_features: &[FeatureSet],
    config: &VoLoopClosureConfig,
) -> Result<Vec<Vec<f32>>, VoLoopClosureError> {
    let stride = config.vocab_descriptor_stride.max(1);
    let mut pool: Vec<&[f32]> = Vec::new();
    for features in left_features {
        for descriptor in features.descriptors.iter().step_by(stride) {
            pool.push(descriptor.as_slice());
        }
    }
    // Cap the k-means pool independent of sequence length: k-means is
    // O(pool · k · dim · iters), so a multi-thousand-frame sequence would
    // otherwise spend tens of minutes here. Evenly sub-sample to the cap.
    if let Some(cap) = config.vocab_max_pool {
        if cap > 0 && pool.len() > cap {
            let step = pool.len() as f64 / cap as f64;
            pool = (0..cap).map(|i| pool[(i as f64 * step) as usize]).collect();
        }
    }
    let vocab = Vocabulary::build(
        &pool,
        config.vocab_k,
        config.vocab_iterations,
        config.vocab_seed,
    )
    .ok_or(VoLoopClosureError::VocabularyBuildFailed)?;

    // VLAD per frame is independent → parallelize (each is a full nearest-
    // centroid pass over that frame's descriptors). `collect` preserves order.
    Ok(left_features
        .par_iter()
        .map(|features| vlad(&features.descriptors, &vocab))
        .collect())
}

/// Propose loop candidates by gap-constrained appearance retrieval: for each
/// query frame, its strongest earlier matches beyond `min_frame_gap` whose
/// cosine similarity clears `min_similarity`.
///
/// Unlike a full mutual-NN over one set (which collapses to the identity
/// diagonal), this scans only the strictly-earlier prefix and leaves the
/// false-positive rejection to PnP verification + GNC, mirroring the standard
/// appearance-then-geometry loop-detection pipeline.
pub fn detect_loop_candidates(
    globals: &[Vec<f32>],
    min_frame_gap: usize,
    min_similarity: f32,
    max_candidates_per_frame: usize,
) -> Vec<LoopCandidatePair> {
    if min_frame_gap == 0 || max_candidates_per_frame == 0 {
        return Vec::new();
    }
    // Each query frame scans its earlier prefix independently — the O(N²·dim)
    // retrieval is the dominant cost on long sequences, so parallelize across
    // query frames. `flat_map_iter` over an indexed range keeps the output
    // order deterministic.
    (min_frame_gap..globals.len())
        .into_par_iter()
        .flat_map_iter(|newer| {
            let last_older = newer - min_frame_gap;
            let mut scored: Vec<(usize, f32)> = (0..=last_older)
                .map(|older| (older, cosine_similarity(&globals[newer], &globals[older])))
                .filter(|&(_, similarity)| similarity >= min_similarity)
                .collect();
            scored.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.0.cmp(&b.0))
            });
            scored
                .into_iter()
                .take(max_candidates_per_frame)
                .map(move |(older, similarity)| LoopCandidatePair {
                    older,
                    newer,
                    similarity,
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

/// One matched loop correspondence carried out of verification so a local
/// two-view bundle adjustment can re-grind the loop edge. All quantities are in
/// the *older* frame's camera coordinates (where that frame's stereo depth lives)
/// plus the newer frame's pixel observation:
/// - `older_xy` / `disparity`: the older left-image pixel and its rectified-stereo
///   disparity (`u_l - u_r`), the soft metric anchor on the landmark.
/// - `older_point_cam`: the landmark triangulated from that disparity, the BA's
///   initial 3D point (in older-camera coordinates).
/// - `newer_xy`: the same physical point's pixel in the newer frame, the cross-view
///   reprojection target that refines the relative pose.
#[derive(Debug, Clone, Copy)]
struct LoopBaCorrespondence {
    older_xy: Point2<f64>,
    older_point_cam: Point3<f64>,
    disparity: f64,
    newer_xy: Point2<f64>,
}

#[derive(Debug, Clone)]
struct PnpLoopCorrespondenceEntry {
    two_view_index: usize,
    correspondence: Correspondence2D3D,
    ba_correspondence: LoopBaCorrespondence,
}

#[derive(Debug, Clone)]
struct LoopCandidateVerificationOutcome {
    diagnostic: LoopCandidateVerificationDiagnostic,
    verified: Option<(LoopClosureConstraint, Vec<LoopBaCorrespondence>)>,
}

#[derive(Debug, Clone, PartialEq)]
struct PnpWeightPolicy {
    weights: Option<Vec<f32>>,
    label: &'static str,
    confidence_count: usize,
    confidence_spread: f32,
}

fn select_pnp_confidence_weights(
    requested: bool,
    entries: &[PnpLoopCorrespondenceEntry],
    min_confidence_count: usize,
) -> PnpWeightPolicy {
    if !requested {
        return PnpWeightPolicy {
            weights: None,
            label: "disabled",
            confidence_count: 0,
            confidence_spread: 0.0,
        };
    }

    let mut confidence_count = 0usize;
    let mut min_confidence = f32::INFINITY;
    let mut max_confidence = 0.0f32;
    for entry in entries {
        if let Some(confidence) = entry.correspondence.confidence {
            if confidence.is_finite() && confidence > 0.0 {
                confidence_count += 1;
                min_confidence = min_confidence.min(confidence);
                max_confidence = max_confidence.max(confidence);
            }
        }
    }
    if confidence_count == 0 {
        return PnpWeightPolicy {
            weights: None,
            label: "missing_confidence",
            confidence_count,
            confidence_spread: 0.0,
        };
    }

    let confidence_spread = if min_confidence.is_finite() && min_confidence > 0.0 {
        max_confidence / min_confidence
    } else {
        0.0
    };
    let required = min_confidence_count.max(4);
    if confidence_count < required {
        return PnpWeightPolicy {
            weights: None,
            label: "insufficient_confidence",
            confidence_count,
            confidence_spread,
        };
    }
    // Weighted sampling only helps when the matcher is actually expressing a
    // preference. Near-uniform scores add nondeterministic ordering pressure
    // without useful signal, so keep those candidates on the historical uniform
    // path.
    if confidence_spread < 1.05 {
        return PnpWeightPolicy {
            weights: None,
            label: "low_confidence_spread",
            confidence_count,
            confidence_spread,
        };
    }

    PnpWeightPolicy {
        weights: Some(
            entries
                .iter()
                .map(|entry| {
                    entry
                        .correspondence
                        .confidence
                        .filter(|value| value.is_finite() && *value > 0.0)
                        .unwrap_or(min_confidence)
                })
                .collect(),
        ),
        label: "enabled",
        confidence_count,
        confidence_spread,
    }
}

#[derive(Debug, Clone)]
struct EssentialLoopVerificationDiagnostic {
    correspondence_count: usize,
    verified: bool,
    failure_reason: Option<LoopClosureVerificationFailureReason>,
    inlier_count: usize,
    inlier_ratio: f64,
    mean_sampson_error: f64,
    score: f64,
    has_relative_pose: bool,
    inliers: Vec<usize>,
}

fn verify_loop_candidate_essential(
    verifier: &EssentialMatrixLoopClosureVerifier,
    correspondences: &[TwoViewCorrespondence],
    weights: Option<&[f32]>,
    camera: &Camera,
) -> EssentialLoopVerificationDiagnostic {
    let correspondence_count = correspondences.len();
    let minimum = verifier
        .estimator
        .ransac
        .estimator
        .min_correspondences
        .max(verifier.config.min_inliers);
    if correspondence_count < minimum {
        return EssentialLoopVerificationDiagnostic {
            correspondence_count,
            verified: false,
            failure_reason: Some(LoopClosureVerificationFailureReason::InsufficientCorrespondences),
            inlier_count: 0,
            inlier_ratio: 0.0,
            mean_sampson_error: f64::INFINITY,
            score: 0.0,
            has_relative_pose: false,
            inliers: Vec::new(),
        };
    }

    let relative_pose = match weights {
        Some(w) if w.len() == correspondences.len() => {
            verifier.estimator.estimate_with_scale_and_weights(
                correspondences,
                camera,
                verifier.config.default_translation_scale,
                w,
            )
        }
        _ => verifier.estimator.estimate_with_scale(
            correspondences,
            camera,
            verifier.config.default_translation_scale,
        ),
    };
    let Some(relative_pose) = relative_pose else {
        return EssentialLoopVerificationDiagnostic {
            correspondence_count,
            verified: false,
            failure_reason: Some(LoopClosureVerificationFailureReason::EssentialEstimationFailed),
            inlier_count: 0,
            inlier_ratio: 0.0,
            mean_sampson_error: f64::INFINITY,
            score: 0.0,
            has_relative_pose: false,
            inliers: Vec::new(),
        };
    };

    let inlier_count = relative_pose.inliers.len();
    let inlier_ratio = inlier_count as f64 / correspondence_count as f64;
    let mean_sampson = relative_pose.mean_sampson_error;
    let mut failure_reason = None;
    if inlier_count < verifier.config.min_inliers {
        failure_reason = Some(LoopClosureVerificationFailureReason::TooFewInliers);
    } else if inlier_ratio < verifier.config.min_inlier_ratio {
        failure_reason = Some(LoopClosureVerificationFailureReason::LowInlierRatio);
    } else if mean_sampson > verifier.config.max_mean_sampson_error {
        failure_reason = Some(LoopClosureVerificationFailureReason::HighSampsonError);
    }
    let inlier_volume = inlier_ratio * inlier_count as f64;
    let denominator = mean_sampson.max(1.0e-6);
    let score = if denominator.is_finite() {
        inlier_volume / denominator
    } else {
        inlier_volume
    };

    EssentialLoopVerificationDiagnostic {
        correspondence_count,
        verified: failure_reason.is_none(),
        failure_reason,
        inlier_count,
        inlier_ratio,
        mean_sampson_error: mean_sampson,
        score,
        has_relative_pose: true,
        inliers: relative_pose.inliers,
    }
}

fn verification_failure_label(reason: LoopClosureVerificationFailureReason) -> String {
    format!("{reason:?}")
}

/// Geometrically verify one candidate pair. Matches the newer frame's left
/// descriptors against the older frame's, lifts the older keypoints to world
/// 3D via the older frame's stereo depth and pose, and runs PnP. Returns a
/// metric loop constraint (`older -> newer`) when the verifier accepts it,
/// paired with the matched correspondences (in older-camera coordinates) for an
/// optional two-view refinement of the loop edge.
#[allow(clippy::too_many_arguments)]
fn verify_loop_candidate(
    camera: &Camera,
    poses: &[Pose],
    left_features: &[FeatureSet],
    stereo_per_frame: &[Vec<StereoFeature>],
    candidate: &LoopCandidatePair,
    matcher: &BruteForceMatcher,
    verifier: &PnPLoopClosureVerifier,
    essential_verifier: &EssentialMatrixLoopClosureVerifier,
    pnp_essential_inlier_filter: bool,
    pnp_confidence_weighted_sampling: bool,
    external_matches: Option<&[DescriptorMatch]>,
) -> LoopCandidateVerificationOutcome {
    let older = candidate.older;
    let newer = candidate.newer;
    let older_pose = &poses[older];
    let camera_to_world = older_pose.camera_to_world();

    // older left-keypoint index -> (camera-frame point, disparity) for keypoints
    // with a valid stereo depth. The camera-frame point lifts to world for PnP;
    // it is also kept in camera frame (with the disparity) so a two-view BA can
    // re-anchor the loop without re-deriving the stereo geometry.
    let mut stereo_by_index: HashMap<usize, (Point3<f64>, f64)> = HashMap::new();
    for stereo in &stereo_per_frame[older] {
        stereo_by_index.insert(stereo.left_index, (stereo.point_cam, stereo.disparity));
    }

    let owned_matches;
    let (matches, match_source): (&[DescriptorMatch], &str) = match external_matches {
        Some(matches) => (matches, "external"),
        None => {
            owned_matches = matcher.match_descriptors(
                &left_features[newer].descriptors,
                &left_features[older].descriptors,
            );
            (&owned_matches, "bruteforce")
        }
    };
    let mut pnp_entries = Vec::with_capacity(matches.len());
    let mut two_view_correspondences = Vec::with_capacity(matches.len());
    let mut weights = Vec::with_capacity(matches.len());
    let mut any_confidence = false;
    for descriptor_match in matches {
        let Some(&point2d) = left_features[newer]
            .keypoints
            .get(descriptor_match.query_index)
        else {
            continue;
        };
        let Some(&older_xy) = left_features[older]
            .keypoints
            .get(descriptor_match.train_index)
        else {
            continue;
        };
        let two_view_index = two_view_correspondences.len();
        two_view_correspondences.push(TwoViewCorrespondence {
            previous_xy: older_xy,
            current_xy: point2d,
        });
        if let Some(confidence) = descriptor_match.confidence {
            any_confidence = true;
            weights.push(confidence);
        } else {
            weights.push(1.0);
        }
        let Some(&(point_cam, disparity)) = stereo_by_index.get(&descriptor_match.train_index)
        else {
            continue;
        };
        pnp_entries.push(PnpLoopCorrespondenceEntry {
            two_view_index,
            correspondence: Correspondence2D3D {
                point2d,
                point3d: camera_to_world.transform_point(&point_cam),
                confidence: descriptor_match.confidence,
            },
            ba_correspondence: LoopBaCorrespondence {
                older_xy,
                older_point_cam: point_cam,
                disparity,
                newer_xy: point2d,
            },
        });
    }

    let weights_slice = if any_confidence {
        Some(weights.as_slice())
    } else {
        None
    };
    let essential_verification = verify_loop_candidate_essential(
        essential_verifier,
        &two_view_correspondences,
        weights_slice,
        camera,
    );
    let pnp_unfiltered_correspondence_count = pnp_entries.len();
    let (pnp_filter, filtered_entries): (&str, Vec<PnpLoopCorrespondenceEntry>) =
        if pnp_essential_inlier_filter {
            if essential_verification.verified {
                let inlier_set: HashSet<usize> =
                    essential_verification.inliers.iter().copied().collect();
                (
                    "essential_inliers",
                    pnp_entries
                        .iter()
                        .filter(|entry| inlier_set.contains(&entry.two_view_index))
                        .cloned()
                        .collect(),
                )
            } else {
                ("essential_unverified", pnp_entries)
            }
        } else {
            ("none", pnp_entries)
        };
    let correspondences: Vec<Correspondence2D3D> = filtered_entries
        .iter()
        .map(|entry| entry.correspondence.clone())
        .collect();
    let ba_correspondences: Vec<LoopBaCorrespondence> = filtered_entries
        .iter()
        .map(|entry| entry.ba_correspondence)
        .collect();
    let pnp_weight_policy = select_pnp_confidence_weights(
        pnp_confidence_weighted_sampling,
        &filtered_entries,
        verifier.config.min_inliers,
    );
    let verification = verifier.verify_with_weights(
        &correspondences,
        older_pose,
        camera,
        pnp_weight_policy.weights.as_deref(),
    );
    let has_relative_pose = verification.relative_pose.is_some();
    let mut diagnostic = LoopCandidateVerificationDiagnostic {
        older,
        newer,
        similarity: candidate.similarity,
        attempted: true,
        match_count: matches.len(),
        match_source: match_source.to_string(),
        pnp_correspondence_count: correspondences.len(),
        pnp_unfiltered_correspondence_count,
        pnp_filter: pnp_filter.to_string(),
        pnp_weighted_sampling: pnp_weight_policy.weights.is_some(),
        pnp_weight_policy: pnp_weight_policy.label.to_string(),
        pnp_weight_confidence_count: pnp_weight_policy.confidence_count,
        pnp_weight_confidence_spread: pnp_weight_policy.confidence_spread,
        essential_correspondence_count: essential_verification.correspondence_count,
        essential_verified: essential_verification.verified,
        essential_failure_reason: essential_verification
            .failure_reason
            .map(verification_failure_label),
        essential_inlier_count: essential_verification.inlier_count,
        essential_inlier_ratio: essential_verification.inlier_ratio,
        essential_mean_sampson_error: essential_verification.mean_sampson_error,
        essential_score: essential_verification.score,
        essential_has_relative_pose: essential_verification.has_relative_pose,
        verified: false,
        failure_reason: verification.failure_reason.map(verification_failure_label),
        inlier_count: verification.inlier_count,
        inlier_ratio: verification.inlier_ratio,
        mean_sampson_error: verification.mean_sampson_error,
        mean_reprojection_error_px: verification.mean_reprojection_error_px,
        score: verification.score,
        has_relative_pose,
    };
    if !verification.verified {
        return LoopCandidateVerificationOutcome {
            diagnostic,
            verified: None,
        };
    }
    let Some(relative_pose) = verification.relative_pose.clone() else {
        diagnostic.failure_reason = Some("missing_relative_pose".to_string());
        return LoopCandidateVerificationOutcome {
            diagnostic,
            verified: None,
        };
    };
    diagnostic.verified = true;
    diagnostic.failure_reason = None;
    LoopCandidateVerificationOutcome {
        diagnostic,
        verified: Some((
            LoopClosureConstraint {
                from_keyframe_id: older as u64,
                to_keyframe_id: newer as u64,
                relative_pose,
                inlier_count: verification.inlier_count,
                inlier_ratio: verification.inlier_ratio,
                mean_sampson_error: verification.mean_sampson_error,
                score: verification.score,
            },
            ba_correspondences,
        )),
    }
}

/// Re-grind one verified loop's relative pose with a local two-view bundle
/// adjustment, returning the refined `older -> newer` transform (or `None` to
/// keep the PnP estimate).
///
/// PnP estimates the loop edge by minimising reprojection in the *newer* frame
/// while holding the older frame's stereo-depth points fixed, so any error in
/// the older disparity triangulation passes straight into the edge. This sets up
/// a minimal BA in the older camera frame:
/// - the older pose is the fixed gauge (identity);
/// - the newer pose starts at the PnP relative pose and is free;
/// - each shared landmark starts at its older stereo point and is free, anchored
///   *softly* by an older rectified-stereo observation (so its depth can move to
///   satisfy the newer-frame reprojection instead of being frozen at the noisy
///   disparity), and observed by a newer monocular reprojection.
///
/// The older stereo residuals keep the metric scale well-posed, so the refined
/// relative pose stays metric. The optimisation is local to the two frames and
/// is rejected (returns `None`) if it wanders implausibly far from the PnP edge,
/// leaving the global drift distribution to the SE(3) PGO.
fn refine_loop_relative_two_view(
    camera: &Camera,
    relative_pose: &SE3,
    correspondences: &[LoopBaCorrespondence],
) -> Option<SE3> {
    const MIN_CORRESPONDENCES: usize = 8;
    // Drop a correspondence whose newer-frame reprojection under the PnP edge is
    // already grossly off — it is a descriptor-match outlier the verifier's
    // RANSAC rejected, and a free monocular residual would only bias the BA.
    const REPROJ_INLIER_PX: f64 = 4.0;
    // Reject a refinement that moved the loop edge implausibly far (the BA
    // diverged or latched onto a bad configuration); keep the PnP edge instead.
    const MAX_TRANSLATION_DELTA_M: f64 = 2.0;
    const MAX_ROTATION_DELTA_RAD: f64 = 0.30;

    let (fx, _, _, _) = camera.intrinsics()?;

    let mut ba = BundleAdjustment::new(camera.clone());
    ba.add_pose(0, Pose::identity());
    ba.fix_pose(0);
    ba.add_pose(
        1,
        Pose {
            world_to_camera: relative_pose.clone(),
        },
    );

    let mut baseline: Option<f64> = None;
    let mut used = 0usize;
    for corr in correspondences {
        if corr.disparity <= 0.0 || corr.older_point_cam.z <= 0.0 {
            continue;
        }
        // Reproject the older point into the newer frame under the PnP edge and
        // gate on the pixel error (outlier rejection consistent with the edge).
        let newer_cam = relative_pose.transform_point(&corr.older_point_cam);
        let Some(predicted) = camera.project(&newer_cam) else {
            continue;
        };
        if (predicted - corr.newer_xy).norm() > REPROJ_INLIER_PX {
            continue;
        }
        // All correspondences share one rectified-stereo baseline; recover it
        // from the disparity geometry (disparity = fx * baseline / z).
        baseline.get_or_insert(corr.disparity * corr.older_point_cam.z / fx);

        let id = used as u64;
        ba.add_landmark(id, corr.older_point_cam);
        ba.add_stereo_observation(BaStereoObservation {
            keyframe_id: 0,
            landmark_id: id,
            xy: corr.older_xy,
            u_right: corr.older_xy.x - corr.disparity,
        });
        ba.add_observation(BaObservation {
            keyframe_id: 1,
            landmark_id: id,
            xy: corr.newer_xy,
        });
        used += 1;
    }

    if used < MIN_CORRESPONDENCES {
        return None;
    }
    ba.set_stereo_baseline(baseline?);

    let config = BaConfig {
        max_iterations: 12,
        robust_kernel: RobustKernel::Huber { delta: 3.0 },
        linear_solver: LinearSolver::Dense,
        ..BaConfig::default()
    };
    ba.optimize(&config).ok()?;

    let refined = ba.poses.get(&1)?.world_to_camera.clone();

    // Sanity-gate the refinement against the PnP edge: a large jump means the BA
    // diverged, so fall back to the PnP estimate.
    let delta = refined.compose(&relative_pose.inverse());
    if delta.translation.norm() > MAX_TRANSLATION_DELTA_M
        || delta.rotation.angle() > MAX_ROTATION_DELTA_RAD
    {
        return None;
    }
    Some(refined)
}

/// Anisotropic 6×6 information matrix `Ω` for a verified loop edge, in the SE(3)
/// pose-graph's `[ρ; ω]` (translation-first) right-perturbation tangent — the
/// exact convention [`PoseGraph::assemble_se3_system`] folds into `rᵀ Ω r`.
///
/// `Ω` is the reprojection Hessian of the loop measurement: with the older
/// landmarks fixed (the PnP assumption), the cost that determined the
/// `older → newer` relative pose `T` is `C(T) = Σ ‖π(T · Xᵢ) − uᵢ‖²`, and its
/// Hessian at the estimate is the information of the estimate. Parameterising
/// `T(ξ) = T · exp(ξ)` (right perturbation, matching the PGO residual
/// `r = log(measurementᵀ · predicted) = ξ`), each correspondence contributes
/// `Jᵢᵀ Jᵢ` with `Jᵢ = ∂π(T · exp(ξ) · Xᵢ)/∂ξ |₀` (2×6, finite-differenced).
///
/// The raw Hessian's *scale* (∝ `fx²/σ_px² · #inliers`) would dwarf the
/// scalar-weighted odometry edges and over-pull the loop, so `Ω` is
/// **trace-normalised to `6 · inlier_count`** — its mean eigenvalue equals the
/// scalar weight [`PoseGraph::add_loop_closure_constraint`] would have used.
/// Only the *direction* of the loop's pull changes (the well-observed rotation /
/// lateral axes up, the weak depth axis down); the calibrated loop-vs-odometry
/// magnitude is preserved. A small ridge keeps `Ω` positive-definite when the
/// shared landmarks are near-degenerate (collinear / coplanar).
fn loop_edge_information(
    camera: &Camera,
    relative_pose: &SE3,
    correspondences: &[LoopBaCorrespondence],
    inlier_count: usize,
) -> Option<Matrix6<f64>> {
    // Same inlier gate as the two-view refinement: ignore descriptor-match
    // outliers whose reprojection is already grossly off under the loop edge.
    const REPROJ_INLIER_PX: f64 = 4.0;
    const EPS: f64 = 1e-4;
    const MIN_CORRESPONDENCES: usize = 8;

    let mut h = Matrix6::<f64>::zeros();
    let mut used = 0usize;
    for corr in correspondences {
        if corr.disparity <= 0.0 || corr.older_point_cam.z <= 0.0 {
            continue;
        }
        let base_cam = relative_pose.transform_point(&corr.older_point_cam);
        let Some(predicted) = camera.project(&base_cam) else {
            continue;
        };
        if (predicted - corr.newer_xy).norm() > REPROJ_INLIER_PX {
            continue;
        }
        // 2×6 reprojection Jacobian w.r.t. a right perturbation of the edge.
        let mut jac = nalgebra::Matrix2x6::<f64>::zeros();
        let mut ok = true;
        for k in 0..6 {
            let mut xi = Vector6::zeros();
            xi[k] = EPS;
            let perturbed = relative_pose.compose(&SE3::exp(&xi));
            let Some(proj) = camera.project(&perturbed.transform_point(&corr.older_point_cam))
            else {
                ok = false;
                break;
            };
            jac[(0, k)] = (proj.x - predicted.x) / EPS;
            jac[(1, k)] = (proj.y - predicted.y) / EPS;
        }
        if !ok {
            continue;
        }
        h += jac.transpose() * jac;
        used += 1;
    }

    if used < MIN_CORRESPONDENCES {
        return None;
    }
    let trace = h.diagonal().sum();
    if !trace.is_finite() || trace <= 0.0 {
        return None;
    }
    // Trace-normalise so mean(eigenvalues) == inlier_count (the scalar weight),
    // isolating anisotropy from the loop-vs-odometry magnitude.
    let weight = (inlier_count as f64).max(1.0);
    let mut omega = h * (6.0 * weight / trace);
    // Ridge for strict positive-definiteness on near-degenerate geometry.
    let ridge = 1e-3 * weight;
    for d in 0..6 {
        omega[(d, d)] += ridge;
    }
    Some(omega)
}

/// Accumulated trajectory length up to each frame: `cum[0] = 0`,
/// `cum[i] = cum[i-1] + ‖center_i − center_{i-1}‖`. The arc length between two
/// frames `a ≤ b` is `cum[b] − cum[a]`.
fn cumulative_path_length(poses: &[Pose]) -> Vec<f64> {
    let mut cum = vec![0.0; poses.len()];
    for i in 1..poses.len() {
        let step = (poses[i].camera_center_world().coords
            - poses[i - 1].camera_center_world().coords)
            .norm();
        cum[i] = cum[i - 1] + step;
    }
    cum
}

/// Close loops on an open stereo-VO trajectory and return the globally
/// consistent poses.
///
/// `poses[i]` is frame `i`'s `world_to_camera`; `left_features[i]` and
/// `stereo_per_frame[i]` are the same products the BA refiner consumes
/// ([`crate::refine_stereo_vo_with_ba`]). When no loop survives verification the
/// trajectory is returned unchanged (`gnc == None`).
pub fn close_loops_on_vo_trajectory(
    camera: &Camera,
    poses: &[Pose],
    left_features: &[FeatureSet],
    stereo_per_frame: &[Vec<StereoFeature>],
    config: &VoLoopClosureConfig,
) -> Result<VoLoopClosureResult, VoLoopClosureError> {
    let globals = compute_frame_globals(left_features, config)?;
    close_loops_on_vo_trajectory_with_globals(
        camera,
        poses,
        left_features,
        stereo_per_frame,
        &globals,
        config,
    )
}

/// Like [`close_loops_on_vo_trajectory`], but use caller-supplied descriptor
/// matches for selected loop candidates. The key is `(older, newer)` and the
/// match convention is `query_index = newer left feature`,
/// `train_index = older left feature`. Candidates without an entry fall back to
/// the built-in brute-force descriptor matcher.
pub fn close_loops_on_vo_trajectory_with_loop_matches(
    camera: &Camera,
    poses: &[Pose],
    left_features: &[FeatureSet],
    stereo_per_frame: &[Vec<StereoFeature>],
    loop_matches: &HashMap<(usize, usize), Vec<DescriptorMatch>>,
    config: &VoLoopClosureConfig,
) -> Result<VoLoopClosureResult, VoLoopClosureError> {
    let globals = compute_frame_globals(left_features, config)?;
    close_loops_on_vo_trajectory_with_globals_impl(
        camera,
        poses,
        left_features,
        stereo_per_frame,
        &globals,
        Some(loop_matches),
        config,
    )
}

/// Like [`close_loops_on_vo_trajectory`] but with the per-frame *global
/// descriptors* supplied by the caller instead of computed internally as a
/// k-means VLAD over the local SuperPoint descriptors.
///
/// Appearance retrieval only needs one L2-comparable vector per frame; its
/// *source* is orthogonal to the geometric verification + PGO that follow. This
/// entry point lets a caller drive retrieval with a **learned** global
/// descriptor — e.g. an EigenPlaces / CosPlace embedding from
/// `GlobalDescriptorOnnxExtractor` (in `visloc-vision`)
/// — which is the same "learned front-end is the lever" substitution that
/// SuperPoint and LightGlue applied to the local stages. `globals[i]` is frame
/// `i`'s descriptor (any fixed dimension, the same for every frame); they need
/// not be unit-norm (`cosine_similarity` normalises), though learned VPR heads
/// already emit L2-normalised vectors.
///
/// Everything downstream of candidate proposal — path-length gating, PnP
/// verification, optional two-view BA, GNC SE(3) PGO — is identical to the VLAD
/// path.
pub fn close_loops_on_vo_trajectory_with_globals(
    camera: &Camera,
    poses: &[Pose],
    left_features: &[FeatureSet],
    stereo_per_frame: &[Vec<StereoFeature>],
    globals: &[Vec<f32>],
    config: &VoLoopClosureConfig,
) -> Result<VoLoopClosureResult, VoLoopClosureError> {
    close_loops_on_vo_trajectory_with_globals_impl(
        camera,
        poses,
        left_features,
        stereo_per_frame,
        globals,
        None,
        config,
    )
}

/// Like [`close_loops_on_vo_trajectory_with_globals`], but use caller-supplied
/// descriptor matches for selected loop candidates. The key is `(older, newer)`
/// and the match convention is `query_index = newer left feature`,
/// `train_index = older left feature`. Candidates without an entry fall back to
/// the built-in brute-force descriptor matcher.
pub fn close_loops_on_vo_trajectory_with_globals_and_loop_matches(
    camera: &Camera,
    poses: &[Pose],
    left_features: &[FeatureSet],
    stereo_per_frame: &[Vec<StereoFeature>],
    globals: &[Vec<f32>],
    loop_matches: &HashMap<(usize, usize), Vec<DescriptorMatch>>,
    config: &VoLoopClosureConfig,
) -> Result<VoLoopClosureResult, VoLoopClosureError> {
    close_loops_on_vo_trajectory_with_globals_impl(
        camera,
        poses,
        left_features,
        stereo_per_frame,
        globals,
        Some(loop_matches),
        config,
    )
}

fn close_loops_on_vo_trajectory_with_globals_impl(
    camera: &Camera,
    poses: &[Pose],
    left_features: &[FeatureSet],
    stereo_per_frame: &[Vec<StereoFeature>],
    globals: &[Vec<f32>],
    loop_matches: Option<&HashMap<(usize, usize), Vec<DescriptorMatch>>>,
    config: &VoLoopClosureConfig,
) -> Result<VoLoopClosureResult, VoLoopClosureError> {
    let n = poses.len();
    if left_features.len() != n || stereo_per_frame.len() != n || globals.len() != n {
        return Err(VoLoopClosureError::InputLengthMismatch);
    }
    if n < 2 {
        return Err(VoLoopClosureError::TooFewFrames(n));
    }

    let mut candidates = detect_loop_candidates(
        globals,
        config.min_frame_gap,
        config.min_similarity,
        config.max_candidates_per_frame,
    );

    // Path-length gate: keep only candidates whose two frames are separated by
    // enough accumulated travel for drift to have built up. Speed-/frame-rate-
    // independent, so it needs no per-dataset frame-gap tuning.
    if let Some(min_path) = config.min_path_length {
        if min_path > 0.0 {
            let cum = cumulative_path_length(poses);
            candidates.retain(|c| cum[c.newer] - cum[c.older] >= min_path);
        }
    }

    let matcher = BruteForceMatcher {
        ratio: config.match_ratio,
    };
    let verifier = PnPLoopClosureVerifier::new(config.ransac, config.verifier);
    let essential_verifier = EssentialMatrixLoopClosureVerifier::default();

    // Verify in descending appearance similarity so a `max_verifications` cap
    // spends the (expensive) geometric stage on the most promising pairs first.
    let mut to_verify: Vec<&LoopCandidatePair> = candidates.iter().collect();
    to_verify.sort_by(|a, b| {
        b.similarity
            .partial_cmp(&a.similarity)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    if let Some(cap) = config.max_verifications {
        to_verify.truncate(cap);
    }

    // Each candidate's geometric check (a brute-force descriptor match +
    // PnP RANSAC, O(N_kp²·dim)) is independent and is the other dominant cost,
    // so verify in parallel. The PnP RANSAC seed is fixed, so results are
    // thread-count-independent; `collect` preserves the (similarity-sorted)
    // order so the pose graph's edge order is deterministic.
    let outcomes: Vec<LoopCandidateVerificationOutcome> = to_verify
        .par_iter()
        .map(|candidate| {
            verify_loop_candidate(
                camera,
                poses,
                left_features,
                stereo_per_frame,
                candidate,
                &matcher,
                &verifier,
                &essential_verifier,
                config.pnp_essential_inlier_filter,
                config.pnp_confidence_weighted_sampling,
                loop_matches
                    .and_then(|matches| matches.get(&(candidate.older, candidate.newer)))
                    .map(Vec::as_slice),
            )
        })
        .collect();
    let mut verified: Vec<(LoopClosureConstraint, Vec<LoopBaCorrespondence>)> = Vec::new();
    let mut diagnostics_by_pair: HashMap<(usize, usize), LoopCandidateVerificationDiagnostic> =
        HashMap::with_capacity(outcomes.len());
    for outcome in outcomes {
        let diagnostic = outcome.diagnostic;
        if let Some(verified_loop) = outcome.verified {
            verified.push(verified_loop);
        }
        diagnostics_by_pair.insert((diagnostic.older, diagnostic.newer), diagnostic);
    }
    let verification_diagnostics: Vec<LoopCandidateVerificationDiagnostic> = candidates
        .iter()
        .map(|candidate| {
            diagnostics_by_pair
                .remove(&(candidate.older, candidate.newer))
                .unwrap_or_else(|| LoopCandidateVerificationDiagnostic::not_attempted(candidate))
        })
        .collect();

    // Optionally re-grind each loop edge with a local two-view BA (older pose
    // fixed, newer pose + shared landmarks free) before it enters the pose
    // graph, and optionally derive its anisotropic information matrix `Ω` from
    // the loop's reprojection geometry. Independent per loop, so process in
    // parallel; the two-view refine falls back to the PnP edge when rejected,
    // and `Ω` is `None` when the lever is off or the geometry is degenerate.
    let refined: Vec<(LoopClosureConstraint, Option<Matrix6<f64>>)> = verified
        .par_iter()
        .map(|(constraint, corrs)| {
            let mut constraint = constraint.clone();
            if config.refine_loops_two_view {
                if let Some(refined) =
                    refine_loop_relative_two_view(camera, &constraint.relative_pose, corrs)
                {
                    constraint.relative_pose = refined;
                }
            }
            let information = if config.loop_edge_information {
                loop_edge_information(
                    camera,
                    &constraint.relative_pose,
                    corrs,
                    constraint.inlier_count,
                )
            } else {
                None
            };
            (constraint, information)
        })
        .collect();

    let loop_constraints: Vec<LoopClosureConstraint> =
        refined.iter().map(|(c, _)| c.clone()).collect();
    let loop_edge_informations: Vec<Option<Matrix6<f64>>> =
        refined.iter().map(|(_, omega)| *omega).collect();

    if loop_constraints.is_empty() {
        return Ok(VoLoopClosureResult {
            refined_poses: poses.to_vec(),
            loop_constraints,
            candidate_pairs: candidates.clone(),
            verification_diagnostics,
            candidate_count: candidates.len(),
            gnc: None,
            loop_edge_informations,
        });
    }

    let (refined_poses, gnc) =
        optimize_vo_loop_pose_graph(poses, &loop_constraints, &loop_edge_informations, config)?;

    Ok(VoLoopClosureResult {
        refined_poses,
        loop_constraints,
        candidate_pairs: candidates.clone(),
        verification_diagnostics,
        candidate_count: candidates.len(),
        gnc: Some(gnc),
        loop_edge_informations,
    })
}

/// The pose-graph stage of [`close_loops_on_vo_trajectory`] on its own:
/// anchor frame 0, chain every consecutive pair with its VO relative pose
/// (weighted per [`VoLoopClosureConfig::sequential_edge_sigmas`]), add each
/// loop constraint with its information matrix when given (else the scalar
/// inlier-count weight), and solve with GNC. `informations` is aligned with
/// `loop_constraints`; a shorter slice is treated as `None` for the rest.
/// Returns the refined poses, index-aligned with `poses`.
pub fn optimize_vo_loop_pose_graph(
    poses: &[Pose],
    loop_constraints: &[LoopClosureConstraint],
    informations: &[Option<Matrix6<f64>>],
    config: &VoLoopClosureConfig,
) -> Result<(Vec<Pose>, PoseGraphGncResult), VoLoopClosureError> {
    let n = poses.len();
    let mut graph = PoseGraph::new();
    for (index, pose) in poses.iter().enumerate() {
        graph.add_pose(index as u64, pose.clone());
    }
    graph.anchor(0);
    let sequential_information = config
        .sequential_edge_sigmas
        .and_then(|sigmas| sigmas.information());
    for index in 0..n.saturating_sub(1) {
        let measurement = relative_world_to_camera(&poses[index], &poses[index + 1]);
        match sequential_information {
            Some(omega) => graph.add_edge_with_information(
                index as u64,
                (index + 1) as u64,
                measurement,
                PoseGraphEdgeKind::Sequential,
                omega,
            ),
            None => graph.add_sequential_edge(index as u64, (index + 1) as u64, measurement),
        }
    }
    for (index, constraint) in loop_constraints.iter().enumerate() {
        match informations.get(index).copied().flatten() {
            Some(omega) => graph.add_edge_with_information(
                constraint.from_keyframe_id,
                constraint.to_keyframe_id,
                constraint.relative_pose.clone(),
                PoseGraphEdgeKind::LoopClosure,
                omega,
            ),
            None => graph.add_loop_closure_constraint(constraint),
        }
    }

    let gnc = graph.optimize_se3_gnc(&config.se3, &config.gnc)?;

    let refined_poses = (0..n)
        .map(|index| {
            graph
                .poses
                .get(&(index as u64))
                .cloned()
                .unwrap_or_else(|| poses[index].clone())
        })
        .collect();
    Ok((refined_poses, gnc))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Point2, UnitQuaternion, Vector3};
    use visloc_core::geometry::SE3;

    fn camera() -> Camera {
        Camera::pinhole(0, 1280, 480, 600.0, 600.0, 640.0, 240.0)
    }

    fn pnp_entry(confidence: Option<f32>) -> PnpLoopCorrespondenceEntry {
        let xy = Point2::new(10.0, 20.0);
        let point = Point3::new(0.1, 0.2, 3.0);
        PnpLoopCorrespondenceEntry {
            two_view_index: 0,
            correspondence: Correspondence2D3D {
                point2d: xy,
                point3d: point,
                confidence,
            },
            ba_correspondence: LoopBaCorrespondence {
                older_xy: xy,
                older_point_cam: point,
                disparity: 10.0,
                newer_xy: xy,
            },
        }
    }

    #[test]
    fn pnp_confidence_weight_policy_uses_weights_only_with_real_signal() {
        let strong = [0.2, 0.9, 0.4, 0.8, 0.3, 0.7, 0.5, 0.6]
            .into_iter()
            .map(|confidence| pnp_entry(Some(confidence)))
            .collect::<Vec<_>>();
        let policy = select_pnp_confidence_weights(true, &strong, 8);
        assert_eq!(policy.label, "enabled");
        assert_eq!(policy.confidence_count, 8);
        assert!(policy.confidence_spread > 4.0);
        assert_eq!(policy.weights.as_ref().map(Vec::len), Some(strong.len()));

        let uniform = vec![pnp_entry(Some(0.5)); 8];
        let policy = select_pnp_confidence_weights(true, &uniform, 8);
        assert_eq!(policy.label, "low_confidence_spread");
        assert!(policy.weights.is_none());

        let missing = vec![pnp_entry(None); 8];
        let policy = select_pnp_confidence_weights(true, &missing, 8);
        assert_eq!(policy.label, "missing_confidence");
        assert!(policy.weights.is_none());

        let insufficient = vec![
            pnp_entry(Some(0.1)),
            pnp_entry(Some(0.9)),
            pnp_entry(Some(0.4)),
        ];
        let policy = select_pnp_confidence_weights(true, &insufficient, 8);
        assert_eq!(policy.label, "insufficient_confidence");
        assert_eq!(policy.confidence_count, 3);
        assert!(policy.weights.is_none());

        let disabled = select_pnp_confidence_weights(false, &strong, 8);
        assert_eq!(disabled.label, "disabled");
        assert!(disabled.weights.is_none());
    }

    /// A landmark's descriptor: a deterministic, *continuous* per-id vector so
    /// the same physical point matches across frames, while no k-means centroid
    /// sits exactly on it (which would collapse the VLAD residual to zero, an
    /// artifact of sparse one-hot synthetic descriptors that real 256-d
    /// SuperPoint vectors never exhibit).
    fn descriptor_for(id: usize, dim: usize) -> Vec<f32> {
        let mut d = vec![0.0f32; dim];
        let phase = id as f32 * 0.618_034;
        for (j, slot) in d.iter_mut().enumerate() {
            *slot = ((phase + j as f32 * 0.27).sin() * 0.5 + 0.5)
                + ((id * 13 + j * 7) % 5) as f32 * 0.05;
        }
        let norm: f32 = d.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for slot in d.iter_mut() {
                *slot /= norm;
            }
        }
        d
    }

    /// Build a frame's `FeatureSet` + stereo depth by projecting the visible
    /// landmarks through the *true* pose, so PnP recovers the true geometry
    /// regardless of how drifted the VO estimate is.
    fn observe(
        camera: &Camera,
        true_pose: &Pose,
        landmarks: &[(usize, Point3<f64>)],
        desc_dim: usize,
    ) -> (FeatureSet, Vec<StereoFeature>) {
        let mut keypoints = Vec::new();
        let mut descriptors = Vec::new();
        let mut stereo = Vec::new();
        for (id, world) in landmarks {
            let point_cam = true_pose.transform_world_point(world);
            if point_cam.z <= 0.5 {
                continue;
            }
            let Some(pixel) = camera.project(&point_cam) else {
                continue;
            };
            if pixel.x < 0.0
                || pixel.x >= camera.width as f64
                || pixel.y < 0.0
                || pixel.y >= camera.height as f64
            {
                continue;
            }
            let index = keypoints.len();
            keypoints.push(Point2::new(pixel.x, pixel.y));
            descriptors.push(descriptor_for(*id, desc_dim));
            stereo.push(StereoFeature {
                left_index: index,
                right_index: index,
                disparity: 600.0 * 0.5 / point_cam.z,
                point_cam,
            });
        }
        (FeatureSet::new(keypoints, descriptors).unwrap(), stereo)
    }

    fn pose_at(translation: Vector3<f64>, yaw: f64) -> Pose {
        // world_to_camera: rotate then translate. Build from a camera-center +
        // orientation so the geometry is easy to reason about.
        let rotation = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), yaw);
        let world_to_camera_rot = rotation.inverse();
        let translation = world_to_camera_rot * (-translation);
        Pose::from_world_to_camera(world_to_camera_rot, translation)
    }

    fn ate_rmse(estimate: &[Pose], truth: &[Pose]) -> f64 {
        let sum: f64 = estimate
            .iter()
            .zip(truth)
            .map(|(e, t)| {
                (e.camera_center_world().coords - t.camera_center_world().coords).norm_squared()
            })
            .sum();
        (sum / estimate.len() as f64).sqrt()
    }

    #[test]
    fn closes_a_synthetic_square_loop() {
        let camera = camera();
        let desc_dim = 16;

        // A circular loop of 41 frames returning to the start; landmarks scattered
        // ahead so each frame sees a stable subset, and frame 0 / frame 40 (same
        // place) re-see the same landmarks for the loop match.
        let n = 41;
        let mut centers = Vec::with_capacity(n);
        let mut angles = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f64 / (n - 1) as f64; // 0..1 around the loop
            let angle = t * std::f64::consts::TAU;
            let radius = 6.0;
            centers.push(Vector3::new(
                radius * angle.sin(),
                0.0,
                radius * (1.0 - angle.cos()),
            ));
            angles.push(angle);
        }
        let true_poses: Vec<Pose> = centers
            .iter()
            .zip(&angles)
            .map(|(c, &a)| pose_at(*c, a))
            .collect();

        // Landmarks on a ring slightly outside the path so they stay in front of
        // the camera as it goes around.
        let mut landmarks = Vec::new();
        for k in 0..160 {
            let a = k as f64 / 160.0 * std::f64::consts::TAU;
            let r = 9.0;
            landmarks.push((
                k,
                Point3::new(
                    r * a.sin(),
                    (k % 5) as f64 * 0.3 - 0.6,
                    r * (1.0 - a.cos()) + 3.0,
                ),
            ));
        }

        let mut left_features = Vec::with_capacity(n);
        let mut stereo_per_frame = Vec::with_capacity(n);
        for true_pose in &true_poses {
            let (features, stereo) = observe(&camera, true_pose, &landmarks, desc_dim);
            left_features.push(features);
            stereo_per_frame.push(stereo);
        }

        // Drifted VO estimate: integrate the *true* frame-to-frame motions with a
        // small systematic per-step error (slight yaw + forward bias) injected
        // into each relative pose. Error accumulates, so the trajectory spirals
        // open and the endpoint no longer coincides with the start — exactly the
        // drift a loop closure removes (a linear position offset would not).
        let mut vo_poses = Vec::with_capacity(n);
        vo_poses.push(true_poses[0].clone());
        let delta = SE3 {
            rotation: UnitQuaternion::from_axis_angle(&Vector3::y_axis(), 0.012),
            translation: Vector3::new(0.0, 0.0, 0.03),
        };
        for i in 1..n {
            let true_rel = relative_world_to_camera(&true_poses[i - 1], &true_poses[i]);
            let drifted_rel = delta.compose(&true_rel);
            let prev = vo_poses[i - 1].world_to_camera.clone();
            vo_poses.push(Pose {
                world_to_camera: drifted_rel.compose(&prev),
            });
        }

        let config = VoLoopClosureConfig {
            min_frame_gap: 20,
            min_similarity: 0.1,
            max_candidates_per_frame: 5,
            vocab_k: 24,
            vocab_descriptor_stride: 1,
            ..VoLoopClosureConfig::default()
        };

        let result = close_loops_on_vo_trajectory(
            &camera,
            &vo_poses,
            &left_features,
            &stereo_per_frame,
            &config,
        )
        .expect("loop closure runs");

        assert!(
            result.verified_count() >= 1,
            "expected at least one verified loop, got {} (candidates {})",
            result.verified_count(),
            result.candidate_count
        );
        assert_eq!(result.candidate_pairs.len(), result.candidate_count);
        assert_eq!(
            result.verification_diagnostics.len(),
            result.candidate_count
        );
        assert_eq!(
            result
                .verification_diagnostics
                .iter()
                .filter(|diagnostic| diagnostic.verified)
                .count(),
            result.verified_count()
        );

        let before = ate_rmse(&vo_poses, &true_poses);
        let after = ate_rmse(&result.refined_poses, &true_poses);
        assert!(
            after < before,
            "PGO should reduce ATE: before {before:.3} m, after {after:.3} m"
        );
    }

    #[test]
    fn no_loop_returns_input_unchanged() {
        let camera = camera();
        let desc_dim = 16;
        let n = 10;
        let mut poses = Vec::new();
        let mut left_features = Vec::new();
        let mut stereo_per_frame = Vec::new();
        let landmarks: Vec<(usize, Point3<f64>)> = (0..40)
            .map(|k| {
                (
                    k,
                    Point3::new((k % 7) as f64 - 3.0, (k % 3) as f64 - 1.0, 8.0),
                )
            })
            .collect();
        for i in 0..n {
            let pose = pose_at(Vector3::new(0.0, 0.0, i as f64 * 2.0), 0.0);
            let (features, stereo) = observe(&camera, &pose, &landmarks, desc_dim);
            poses.push(pose);
            left_features.push(features);
            stereo_per_frame.push(stereo);
        }
        // Straight line, no revisits: huge min_gap so nothing is proposed.
        let config = VoLoopClosureConfig {
            min_frame_gap: 8,
            min_similarity: 0.99,
            vocab_k: 12,
            vocab_descriptor_stride: 1,
            ..VoLoopClosureConfig::default()
        };
        let result = close_loops_on_vo_trajectory(
            &camera,
            &poses,
            &left_features,
            &stereo_per_frame,
            &config,
        )
        .expect("runs");
        assert_eq!(result.verified_count(), 0);
        assert!(result.gnc.is_none());
        assert_eq!(result.refined_poses.len(), n);
        assert_eq!(result.candidate_pairs.len(), result.candidate_count);
        assert_eq!(
            result.verification_diagnostics.len(),
            result.candidate_count
        );
        assert!(result
            .verification_diagnostics
            .iter()
            .all(|diagnostic| !diagnostic.verified));
    }

    /// The two-view loop refinement recovers a loop edge biased by *noisy older
    /// stereo depth*. PnP holds the older points fixed at their (corrupted)
    /// disparity depth and fits the newer pose to them, so its edge inherits the
    /// depth error; the 2-view BA lets the points slide off the soft stereo
    /// anchor to satisfy the true newer-frame reprojection and drives the edge
    /// back toward ground truth.
    #[test]
    fn two_view_refinement_corrects_noisy_depth_loop_edge() {
        let camera = camera();
        let (fx, _, _, _) = camera.intrinsics().unwrap();
        let baseline = 0.5;

        // Ground-truth loop edge: a modest forward/lateral translation + yaw.
        let r_true = SE3 {
            rotation: UnitQuaternion::from_axis_angle(&Vector3::y_axis(), 0.05),
            translation: Vector3::new(0.4, 0.0, 0.3),
        };

        // A spread of landmarks in front of the older camera (its frame == world
        // here). Per-point unbiased depth noise corrupts the older stereo depth
        // (and hence the disparity), but the newer-frame pixel is the projection
        // of the TRUE point, so reprojection alone identifies the true geometry.
        let mut corrs = Vec::new();
        for k in 0..60usize {
            let gx = ((k % 7) as f64 - 3.0) * 0.8;
            let gy = ((k % 5) as f64 - 2.0) * 0.6;
            let gz = 4.0 + (k % 11) as f64 * 0.5;
            let true_point = Point3::new(gx, gy, gz);

            let Some(older_xy) = camera.project(&true_point) else {
                continue;
            };
            let newer_cam = r_true.transform_point(&true_point);
            let Some(newer_xy) = camera.project(&newer_cam) else {
                continue;
            };
            if older_xy.x < 0.0
                || older_xy.x >= camera.width as f64
                || newer_xy.x < 0.0
                || newer_xy.x >= camera.width as f64
            {
                continue;
            }

            // Deterministic per-point depth noise in ~[-12%, +12%]; scaling the
            // camera-frame point along its ray changes depth while keeping the
            // older pixel (and so the older stereo observation stays self-
            // consistent at the noisy depth, exactly as a real disparity error).
            let noise = ((k as f64 * 0.61803398).fract() - 0.5) * 0.24;
            let noisy_point = true_point * (1.0 + noise);
            let disparity = fx * baseline / noisy_point.z;

            corrs.push(LoopBaCorrespondence {
                older_xy,
                older_point_cam: noisy_point,
                disparity,
                newer_xy,
            });
        }
        assert!(corrs.len() >= 8, "need enough correspondences for the BA");

        // The PnP edge: minimise newer-frame reprojection holding the (noisy)
        // older points FIXED — exactly what PnP does — seeded from a slightly
        // perturbed truth. Its edge inherits the depth bias.
        let r_seed = SE3 {
            rotation: r_true.rotation * UnitQuaternion::from_axis_angle(&Vector3::y_axis(), 0.02),
            translation: r_true.translation + Vector3::new(0.04, 0.02, -0.03),
        };
        let mut pnp_ba = BundleAdjustment::new(camera.clone());
        pnp_ba.add_pose(0, Pose::identity());
        pnp_ba.fix_pose(0);
        pnp_ba.add_pose(
            1,
            Pose {
                world_to_camera: r_seed,
            },
        );
        for (id, corr) in corrs.iter().enumerate() {
            pnp_ba.add_landmark(id as u64, corr.older_point_cam);
            pnp_ba.fix_landmark(id as u64);
            pnp_ba.add_observation(BaObservation {
                keyframe_id: 1,
                landmark_id: id as u64,
                xy: corr.newer_xy,
            });
        }
        pnp_ba
            .optimize(&BaConfig {
                max_iterations: 20,
                ..BaConfig::default()
            })
            .expect("PnP-analog BA converges");
        let r_pnp = pnp_ba.poses.get(&1).unwrap().world_to_camera.clone();

        let edge_error = |edge: &SE3| -> f64 {
            let d = edge.compose(&r_true.inverse());
            d.translation.norm() + d.rotation.angle()
        };

        let refined = refine_loop_relative_two_view(&camera, &r_pnp, &corrs)
            .expect("two-view refinement succeeds");

        let before = edge_error(&r_pnp);
        let after = edge_error(&refined);
        assert!(
            after < before,
            "two-view BA should pull the loop edge toward truth: PnP {before:.4}, BA {after:.4}"
        );
    }

    /// With consistent (noise-free) geometry the refinement is a no-op-quality
    /// fixed point: it neither diverges nor degrades an already-correct edge.
    #[test]
    fn two_view_refinement_keeps_a_clean_loop_edge() {
        let camera = camera();
        let (fx, _, _, _) = camera.intrinsics().unwrap();
        let baseline = 0.5;
        let r_true = SE3 {
            rotation: UnitQuaternion::from_axis_angle(&Vector3::y_axis(), 0.03),
            translation: Vector3::new(0.3, 0.0, 0.2),
        };
        let mut corrs = Vec::new();
        for k in 0..60usize {
            let true_point = Point3::new(
                ((k % 7) as f64 - 3.0) * 0.8,
                ((k % 5) as f64 - 2.0) * 0.6,
                4.0 + (k % 11) as f64 * 0.5,
            );
            let (Some(older_xy), newer) = (
                camera.project(&true_point),
                camera.project(&r_true.transform_point(&true_point)),
            ) else {
                continue;
            };
            let Some(newer_xy) = newer else { continue };
            corrs.push(LoopBaCorrespondence {
                older_xy,
                older_point_cam: true_point,
                disparity: fx * baseline / true_point.z,
                newer_xy,
            });
        }
        let refined =
            refine_loop_relative_two_view(&camera, &r_true, &corrs).expect("refinement succeeds");
        let d = refined.compose(&r_true.inverse());
        assert!(
            d.translation.norm() < 0.02 && d.rotation.angle() < 0.01,
            "clean edge should stay put: dt {:.4} dr {:.4}",
            d.translation.norm(),
            d.rotation.angle()
        );
    }

    /// The loop-edge information matrix is symmetric positive-definite, calibrated
    /// to the same total weight the isotropic edge would have used (trace ≈
    /// 6·inlier_count), and *genuinely anisotropic* — a scaled identity would
    /// defeat the purpose, so the reprojection geometry must produce distinct
    /// eigenvalues (well-observed rotation/lateral axes up, weak depth axis down).
    #[test]
    fn loop_edge_information_is_spd_calibrated_and_anisotropic() {
        let camera = camera();
        let (fx, _, _, _) = camera.intrinsics().unwrap();
        let baseline = 0.5;
        let r_true = SE3 {
            rotation: UnitQuaternion::from_axis_angle(&Vector3::y_axis(), 0.05),
            translation: Vector3::new(0.4, 0.0, 0.3),
        };

        let mut corrs = Vec::new();
        for k in 0..60usize {
            let gx = ((k % 7) as f64 - 3.0) * 0.8;
            let gy = ((k % 5) as f64 - 2.0) * 0.6;
            let gz = 4.0 + (k % 11) as f64 * 0.5;
            let point = Point3::new(gx, gy, gz);
            let (Some(older_xy), newer) = (
                camera.project(&point),
                camera.project(&r_true.transform_point(&point)),
            ) else {
                continue;
            };
            let Some(newer_xy) = newer else { continue };
            if older_xy.x < 0.0
                || older_xy.x >= camera.width as f64
                || newer_xy.x < 0.0
                || newer_xy.x >= camera.width as f64
            {
                continue;
            }
            corrs.push(LoopBaCorrespondence {
                older_xy,
                older_point_cam: point,
                disparity: fx * baseline / point.z,
                newer_xy,
            });
        }
        assert!(corrs.len() >= 8, "need enough correspondences");

        let inlier_count = 137usize;
        let omega = loop_edge_information(&camera, &r_true, &corrs, inlier_count)
            .expect("information matrix");

        // Symmetric.
        let asym = (omega - omega.transpose()).amax();
        assert!(asym < 1e-9, "Omega must be symmetric, got asymmetry {asym}");

        // Trace-calibrated to ~6·inlier_count (a tiny PD ridge aside).
        let trace = omega.diagonal().sum();
        let target = 6.0 * inlier_count as f64;
        assert!(
            (trace - target).abs() < 0.01 * target,
            "trace {trace} should match 6·inlier_count {target}"
        );

        // Positive-definite, and genuinely anisotropic (not a scaled identity).
        let eigenvalues = omega.symmetric_eigenvalues();
        let min_eig = eigenvalues.min();
        let max_eig = eigenvalues.max();
        assert!(min_eig > 0.0, "Omega must be SPD, min eigenvalue {min_eig}");
        assert!(
            max_eig / min_eig > 1.5,
            "expected anisotropy, eigenvalue ratio {}",
            max_eig / min_eig
        );
    }

    #[test]
    fn sequential_edge_sigmas_information_is_diagonal_and_rejects_bad_sigmas() {
        let omega = SequentialEdgeSigmas {
            translation_m: 0.1,
            rotation_rad: 0.01,
        }
        .information()
        .expect("valid sigmas");
        for k in 0..3 {
            assert!((omega[(k, k)] - 100.0).abs() < 1e-9);
            assert!((omega[(k + 3, k + 3)] - 10_000.0).abs() < 1e-6);
        }
        assert!((omega - Matrix6::from_diagonal(&omega.diagonal())).norm() < 1e-12);
        for (t, r) in [
            (0.0, 0.01),
            (0.1, -1.0),
            (f64::NAN, 0.01),
            (0.1, f64::INFINITY),
        ] {
            let sigmas = SequentialEdgeSigmas {
                translation_m: t,
                rotation_rad: r,
            };
            assert!(sigmas.information().is_none(), "{t} {r} should be rejected");
        }
    }

    /// A circular drive whose VO over-measures distance on the second half
    /// (rotation exact): with identity odometry information the PGO absorbs
    /// the loop misclosure partly by bending headings, with rotation-tight
    /// sigmas it puts the correction into translation, where the error is.
    #[test]
    fn sequential_edge_sigmas_route_translation_drift_into_translation() {
        let n = 80;
        let step_yaw = std::f64::consts::TAU / n as f64;
        let gt_step = SE3::new(
            UnitQuaternion::from_axis_angle(&Vector3::y_axis(), step_yaw),
            Vector3::new(0.0, 0.0, -1.0),
        );
        let mut gt = vec![Pose::identity()];
        let mut vo = vec![Pose::identity()];
        for index in 1..n {
            let scale = if index > n / 2 { 1.06 } else { 1.0 };
            let vo_step = SE3::new(gt_step.rotation, gt_step.translation * scale);
            gt.push(Pose {
                world_to_camera: gt_step.compose(&gt[index - 1].world_to_camera),
            });
            vo.push(Pose {
                world_to_camera: vo_step.compose(&vo[index - 1].world_to_camera),
            });
        }
        let constraints: Vec<LoopClosureConstraint> = [(0, n - 1), (1, n - 2), (2, n - 1)]
            .iter()
            .map(|&(from, to)| LoopClosureConstraint {
                from_keyframe_id: from as u64,
                to_keyframe_id: to as u64,
                relative_pose: relative_world_to_camera(&gt[from], &gt[to]),
                inlier_count: 200,
                inlier_ratio: 0.8,
                mean_sampson_error: 0.5,
                score: 1.0,
            })
            .collect();
        // (max camera-centre error m, max heading error rad) against ground truth.
        let errors = |config: &VoLoopClosureConfig| {
            let (refined, _) = optimize_vo_loop_pose_graph(&vo, &constraints, &[], config)
                .expect("pose graph solves");
            refined
                .iter()
                .zip(&gt)
                .fold((0.0_f64, 0.0_f64), |acc, (a, b)| {
                    let centre = (a.camera_center_world() - b.camera_center_world()).norm();
                    let heading = a
                        .world_to_camera
                        .rotation
                        .angle_to(&b.world_to_camera.rotation);
                    (acc.0.max(centre), acc.1.max(heading))
                })
        };
        let identity = errors(&VoLoopClosureConfig::default());
        let sigmas = errors(&VoLoopClosureConfig {
            sequential_edge_sigmas: Some(SequentialEdgeSigmas {
                translation_m: 0.05,
                rotation_rad: 0.002,
            }),
            ..VoLoopClosureConfig::default()
        });
        assert!(
            sigmas.0 < 0.8 * identity.0,
            "rotation-tight odometry should cut the position error: {sigmas:?} vs {identity:?}"
        );
        assert!(
            sigmas.1 < 0.2 * identity.1,
            "rotation-tight odometry should keep headings: {sigmas:?} vs {identity:?}"
        );
    }
}
