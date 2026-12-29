//! Localize EuRoC camera images against a map saved by
//! `basalt_euroc_online_slam_demo --save-map`.
//!
//! Each image goes through the mapper's own keyframe frontend (Shi-Tomasi
//! corners, intensity-centroid orientation, 256-bit ORB descriptors), so the
//! query descriptors live in the same space as the map's. Query corners are
//! matched to the map's landmark descriptors by Hamming distance (mutual
//! best match is not required; a Lowe ratio and a distance cap are), then
//! P3P RANSAC with Gauss-Newton refinement estimates the camera pose. When
//! `--prior-radius-m` is set and the previous image localized, only the
//! landmarks within that radius of its camera centre are tried first, with
//! the whole map as the fallback. With `--retrieval-keyframes N`, the
//! map-wide search first matches only among the landmarks of the `N` map
//! keyframes that look most like the image
//! (`visloc_localization::KeyframeRetrieval`, `--retrieval-bits`-bit hashed
//! words, 16 by default), and falls back to the whole map when that does
//! not localize.
//!
//! For dense maps (hundreds of thousands of landmarks):
//! - `--fast-radius` matches the radius search's landmarks through the
//!   packed descriptor index, as the retrieval search does, instead of the
//!   generic candidate selector. The candidates are the same, and so is the
//!   ratio test among them.
//! - `--prior-hold N` keeps the last localized pose as that search's prior
//!   through up to N images that do not localize, instead of dropping it
//!   after one, which sent the next image to the map-wide search.
//! - `--threads N` runs the index searches on N threads.
//! - `--no-global-with-prior` skips the map-wide search while a prior is
//!   held: the radius search and retrieval have had their try.
//!
//! ```text
//! # 1. Map a sequence and save the map.
//! cargo run --release --example basalt_euroc_online_slam_demo -- \
//!   --euroc-dir /data/MH_01_easy \
//!   --calibration configs/basalt/variants/official_euroc_ds/euroc_ds_calib.json \
//!   --config configs/basalt/variants/official_euroc_ds/euroc_config.json \
//!   --out-dir target/mh01_slam --save-map target/mh01_map
//!
//! # 2. Localize another sequence of the same place against it.
//! cargo run --release --example basalt_euroc_localize_demo -- \
//!   --map target/mh01_map --euroc-dir /data/MH_02_easy --out-dir target/mh02_on_mh01
//! ```
//!
//! With `--vio --calibration FILE --config FILE`, the stereo-inertial Basalt
//! VIO also runs on the sequence, and every `--localize-every`-th image is
//! localized; until the correction is set, every `--initial-localize-every`-th
//! (1: every image), as two agreeing fixes are needed before any frame gets
//! a map pose. That holds within `--initial-window-s` (30) seconds of the
//! start or of the latest localization; after a longer stretch without one
//! the map likely does not cover the place, and every `--localize-every`-th
//! image is tried until one localizes again. A map-wide localization with
//! `--weak-min-inliers` (15) or more inliers but fewer than `--min-inliers`
//! is a weak fix (`OdomCorrection::add_weak_fix`): it helps only to set the
//! first correction, which then takes three agreeing fixes. With
//! `--weak-gate-cm N`, a weak fix (also one matched by projection) within N
//! cm of where the correction puts the odometry pose is used afterwards too,
//! for robots whose images rarely reach `--min-inliers` against the map.
//! With `--weak-reset-after N`, N consecutive weak or rejected fixes that
//! agree with each other replace the correction's offset, for an odometry
//! that drifted beyond any gate while only weak fixes came.
//! With `--settle-gate-per-m M`, right after the correction is set or
//! replaced its gate widens by M per metre of travel (instead of 5 cm) until
//! two fixes are accepted, for a monocular VIO whose scale drifted.
//! Accepted fixes correct the VIO into the map frame
//! (`visloc_localization::OdomCorrection`: a gravity-aligned yaw +
//! translation offset, gated against outliers), so every frame gets a
//! map-frame pose once the correction is set, including the frames the map
//! does not localize. From then on the corrected VIO predicts each image's
//! pose and every landmark is first matched only against the keypoints within
//! `--projection-radius-px` (20) pixels of its predicted projection, as
//! `visloc_map_localize_node` does; the map-wide search remains the fallback
//! (`--projection-radius-px 0` matches map-wide only).
//! A map saved with `--extra-descriptors` holds up to three more
//! descriptors per landmark, from its views that differ most from the main
//! one; with `--extra-descriptors N`, a keypoint matches a landmark at the
//! nearest of its main one and up to N of those (default 0: the main one).
//! The prediction is used only within `--projection-fresh-s` (5) seconds
//! and `--projection-fresh-m` (2) metres of odometry travel after the
//! correction's newest fix: a drifted prediction can steer the projection search
//! to a wrong pose that agrees with it. With `--stale-projection-min-inliers N`,
//! an older prediction is tried too, and its projection search counts only
//! with N inliers or more.
//!
//! ```text
//! cargo run --release --example basalt_euroc_localize_demo -- \
//!   --map target/mh01_map --euroc-dir /data/MH_03_medium --out-dir target/mh03_vio \
//!   --vio --calibration configs/basalt/variants/official_euroc_ds/euroc_ds_calib.json \
//!   --config configs/basalt/variants/official_euroc_ds/euroc_config.json
//! ```
//!
//! Coupling the map and other odometries into the estimate
//! (docs/odometry_fusion.md has the measurements):
//!
//! - `--vio-map-prior`: every fix the correction accepts also goes into the
//!   VIO's own sliding window as a pose prior (in the VIO frame, through the
//!   correction), so the map corrects the VIO's velocity and biases, not
//!   only its output.
//!   `--map-prior-sigma M,YAW_DEG,TILT_DEG` sets its 1-sigma (default
//!   0.03,1,1; with `--mono` and no `--vio-wheel-velocity`, 0.03,1,0: no
//!   roll/pitch prior).
//! - `--mono`: monocular-inertial VIO on cam0 + IMU instead of stereo
//!   (`docs/mono_inertial_vio.md`).
//! - `--vio-wheel-velocity` (with `--vio --odometry FILE --imu-from-body`):
//!   the body velocity of `FILE` (a wheel odometry) goes into the VIO window
//!   on every frame.
//! - `--vio-static-hold` (with `--vio`): from a static start, a zero velocity
//!   goes into the VIO window on every frame until the IMU first shows
//!   motion (`visloc_basalt::vio::StaticHold`). With `--vio-map-prior` and a
//!   monocular VIO without wheels, it stops the start-up run-away the map
//!   prior can cause while the robot stands still.
//! - `--vio-recover N` (with `--vio`): after N full fixes in a row are
//!   rejected, without agreeing among themselves (which would reset the
//!   correction instead), the VIO has left the map: it is rebuilt, levelled
//!   by the next frame's IMU, and the correction starts over.
//! - `--fusion`: the map pose comes from `visloc_localization::MapFusion`, a
//!   sliding-window pose graph over the odometries and the accepted fixes,
//!   instead of the single rigid correction. With `--vio --odometry FILE`
//!   both odometries are fused (`--odometry-noise wheel|legged` picks the
//!   second one's drift model), so the other carries the pose where one
//!   fails; `--drop-vio-s START:END` drops the VIO for a stretch to test it.
//!   With `--fusion-blind-masks DIR` (people's masks, as `--object-masks`),
//!   the VIO is dropped from the fusion on every frame whose mask covers at
//!   least `--fusion-blind-coverage` (0.9) of the image (people filling the
//!   view: the VIO has nothing static to track and is dragged along) and for
//!   `--fusion-blind-hold-s` (1) after it, once the fusion has a map pose.
//!   `--fusion-drop-vio-after-gap-s S` does the same without masks while the
//!   newest fix the fusion took is more than S s old: no fix for that long
//!   means the camera sees little of the map, people filling the view or not.
//!   It keeps the VIO out for at most `--fusion-drop-vio-max-s` (10) per gap:
//!   a longer gap is more likely the map's end than people, and off the map
//!   the VIO drifts less than wheels. Where a hold ends with no fix since it
//!   began (that cap, or the wheels turned suspect), the VIO's held edges
//!   are put back (`MapFusion::release`), as if it had never been left out.
//!   Neither drops the VIO while `--fusion-source-check-s` has the wheels
//!   suspect: the pose is never handed to wheels caught disagreeing with the
//!   fixes (slipping, or bumped off their heading).
//!
//! With `--min-inlier-cells K`, a localization whose inliers occupy fewer
//! than K cells of the `--diag-grid` (4) x 4 image grid is turned down as if
//! it had too few inliers: with `--vio` / `--odometry` it can still be a
//! weak fix. Inliers bunched on one patch (the rest of the view hidden by
//! people) give poorly conditioned poses (docs/dynamic_obstacle_localization.md).
//! `--min-inlier-ratio R` does the same below an inlier ratio (inliers over
//! correspondences) of R.
//!
//! Outputs, under `--out-dir`:
//!
//! - `localization.tum`: IMU poses of the localized images in the map's world
//!   frame, `timestamp tx ty tz qx qy qz qw` with the image timestamp, the
//!   convention of the SLAM demo's `trajectory_*.tum`.
//! - `per_frame.csv`: per localization attempt, success, matches, inliers,
//!   latency, with `--vio` what the correction did with the fix, and which
//!   search gave the result (`projection`, `radius`, `retrieval` or
//!   `global`).
//! - With `--vio`: `trajectory_map.tum`, the IMU pose in the map frame of
//!   every frame from the correction's start; `trajectory_map.csv`, the same
//!   poses with the time and VIO distance since the correction's newest fix
//!   (the fused error grows with
//!   them, so use them to judge a pose); `trajectory_vio.tum`, the raw VIO in
//!   its own frame.
//! - With `--odometry FILE` instead of `--vio`: `trajectory_map.tum` and
//!   `.csv` as above, and `trajectory_odometry.tum`, the odometry at the
//!   image stamps. `FILE` is a TUM trajectory of a body (e.g. a wheeled
//!   robot's `base_link` in its odometry frame), interpolated at each image
//!   stamp; `--imu-from-body tx,ty,tz,qx,qy,qz,qw` places the body in the
//!   map's IMU frame. The odometry frame must be gravity-aligned (z up), as
//!   planar wheel odometry on a level floor is.
//! - With `--dump-inliers FILE`: per accepted localization, one CSV row per
//!   PnP inlier, `timestamp_ns,x,y,landmark_id` (the query keypoint in
//!   pixels and the map landmark it matched), e.g. for drawing the matches.
//! - With `--diagnostics FILE`: per attempt, how the result sits in the map's
//!   view (measurement only; nothing else changes): the cells of a
//!   `--diag-grid` (4) x 4 image grid holding inliers, the landmarks the map's
//!   nearest keyframes saw from the predicted pose (or, without one, the
//!   solved pose), how many of them are inliers, and the cells where none
//!   is. With `--eval-mask-dir DIR` (`<timestamp_ns>.png`, non-zero = a
//!   moving thing), also the keypoints and inliers on the masks.
//! - With `--integrity-map-stddev-m M` (with `--vio` or `--odometry`):
//!   `fix_nis.csv`, per full fix, its predicted position stddev, NIS against
//!   the correction, what the correction did with it, the CUSUM, the
//!   innovation (position, and yaw of `map -> odom`), the odometry path since
//!   the last fix used, and the fix's covariance; the covariance also goes to
//!   the correction (no change without `--fix-chi2-gate`). Measured in
//!   docs/localization_integrity.md.
//! - With `--vio-health FILE` (with `--vio`): per frame, the tracks connected
//!   to the VIO window and new ones, its landmarks, how far the window
//!   optimization moved the IMU-propagated state, and the bias estimates;
//!   `scripts/evaluate_vio_health.py` flags faults from it.

#[path = "basalt_map/map_files.rs"]
mod map_files;

use std::collections::{HashMap, VecDeque};
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use nalgebra::{Point2, Quaternion, UnitQuaternion, Vector3, Vector6};
use visloc_basalt::euroc::{read_camera_image, read_camera_manifest};
use visloc_basalt::mapper::features::detect_keypoints_mapping_with;
use visloc_basalt::mapper::{
    compute_angles, compute_descriptors, localization_camera_id, orb_descriptor_to_f32,
};
use visloc_basalt::pyramid::RawU16Image;
use visloc_basalt::vio::{ExternalFactor, ExternalMeasurement};
use visloc_basalt::{BasaltVioEstimatorAdapter, EurocSensorDataset};
use visloc_core::geometry::{Pose, SE3};
use visloc_core::types::{Camera, LocalizationFailureReason, LocalizationResult, QueryImage};
use visloc_rs::localization::{
    apply_inlier_spread_gate, fixes_agree_under_a_source, fixes_move_as_one_source, pose_integrity,
    view_diagnostics, BinaryLandmarkIndex, BinaryMatchGates, ChiSquareCusum, ChiSquareCusumConfig,
    ExpectedVisibility, FixOutcome, ImageGrid, KeyframeRetrieval, MapFusion, MapFusionConfig,
    OdomCorrection, OdomCorrectionConfig, OdometryNoise, PoseIntegrity, PoseIntegrityConfig,
    ViewDiagnostics, VisibilityGates, VIEW_GRID_MAX,
};
use visloc_rs::vision::matching::HammingMatcher;
use visloc_rs::vision::pnp::{GaussNewtonPoseRefiner, P3PSolver, P3P};
use visloc_rs::{
    AllLandmarksSelector, LocalizationConfig, LocalizationPipeline, PnPRansac,
    RadiusLandmarkSelector,
};

type Pipeline = LocalizationPipeline<HammingMatcher, AllLandmarksSelector, PnPRansac<P3P>>;

#[derive(Debug, Clone, PartialEq)]
struct Args {
    map: PathBuf,
    euroc_dir: PathBuf,
    out_dir: PathBuf,
    camera: u16,
    max_frames: Option<usize>,
    stride: usize,
    max_points: Option<usize>,
    max_hamming: u32,
    ratio: Option<f32>,
    min_inliers: usize,
    reprojection_px: f64,
    ransac_iterations: usize,
    /// P3P solver inside RANSAC; Lambda Twist suits views of walls.
    p3p_solver: P3PSolver,
    /// `PnPRansac::inlier_refits`.
    inlier_refits: usize,
    prior_radius_m: Option<f64>,
    /// Match the radius search's landmarks through the packed index (as the
    /// retrieval search does) instead of the generic candidate selector.
    fast_radius: bool,
    /// Keep the last localized pose as the radius search's prior through up
    /// to this many images that do not localize (0: drop it at once).
    prior_hold: usize,
    /// Threads for the index searches (radius with `--fast-radius`,
    /// retrieval, map-wide).
    threads: usize,
    /// Skip the map-wide search while a prior is held (the robot is near
    /// its last fix; a match anywhere else in the map would be wrong).
    no_global_with_prior: bool,
    /// Map landmarks closer than this count as one point in the ratio test.
    duplicate_radius_m: Option<f64>,
    /// Extra descriptors per landmark to match (the map's
    /// `landmark_descriptors_extra.txt`), at most; 0 by default.
    extra_descriptors: usize,
    /// Match map-wide among the landmarks of the N retrieved keyframes first.
    retrieval_keyframes: Option<usize>,
    /// Bits of a retrieval visual word.
    retrieval_bits: u8,
    /// Run the Basalt VIO alongside and correct it into the map frame.
    vio: bool,
    calibration: Option<PathBuf>,
    config: Option<PathBuf>,
    /// Correct this odometry (TUM, a body's poses) instead of the VIO.
    odometry: Option<PathBuf>,
    /// With `--odometry`: the body's pose in the IMU frame, `T_imu_body`.
    imu_from_body: Option<SE3>,
    /// Fuse the odometries and the fixes in a sliding-window pose graph
    /// (`visloc_localization::MapFusion`) instead of one rigid correction;
    /// with both `--vio` and `--odometry`, both odometries are fused.
    fusion: bool,
    /// Drift model of `--odometry` in the fusion: wheel or legged.
    odometry_noise: OdometryNoise,
    /// Drop the VIO's poses between these two times (s from the first
    /// frame), to test a VIO outage: `START:END`.
    drop_vio_s: Option<(f64, f64)>,
    /// With `--fusion --odometry`: camera-0 masks of people, by which the VIO
    /// is dropped from the fusion on frames that they fill ...
    fusion_blind_masks: Option<PathBuf>,
    /// ... at least this share of the image (0.9) ...
    fusion_blind_coverage: f64,
    /// ... and for this long (s) after the last such frame.
    fusion_blind_hold_s: f64,
    /// With `--vio --fusion --odometry`: leave the VIO out of the fusion
    /// while the newest fix the fusion took is older than this (s; 0: off),
    /// unless the source check has the wheels suspect.
    fusion_drop_vio_after_gap_s: f64,
    /// ... for at most this long (s) per gap, then the VIO is fused again.
    fusion_drop_vio_max_s: f64,
    /// Feed each fix the correction accepts back into the VIO window as a
    /// pose prior (tight coupling of the map into the VIO).
    vio_map_prior: bool,
    /// Feed `--odometry`'s body velocity into the VIO window on every frame
    /// (wheel-inertial odometry).
    vio_wheel_velocity: bool,
    /// Zero velocity in the VIO window on every frame until the IMU first
    /// shows motion (a static start).
    vio_static_hold: bool,
    /// Rebuild the VIO and restart the correction after this many full
    /// fixes in a row are rejected (0: never).
    vio_recover: usize,
    /// 1-sigma of `--vio-map-prior`: position (m), yaw and roll/pitch (deg;
    /// 0 leaves roll/pitch to the IMU). By default 0.03 m, 1 deg, 1 deg, and
    /// no roll/pitch for `--mono` without `--vio-wheel-velocity`: there a
    /// roll/pitch prior that disagrees with the IMU's gravity by a degree
    /// can make the VIO's velocity run away (docs/odometry_fusion.md).
    map_prior_sigma: Option<(f64, f64, f64)>,
    /// With `--vio`: monocular-inertial VIO on cam0 + IMU
    /// (`docs/mono_inertial_vio.md`) instead of stereo.
    mono: bool,
    /// With `--vio` or `--odometry`, localize every N-th frame.
    localize_every: usize,
    /// ... and every N-th until the odometry has a map pose,
    initial_localize_every: usize,
    /// ... within this many seconds of the start or of the latest
    /// localization.
    initial_window_s: f64,
    /// With `--vio` or `--odometry`, a map-wide localization with this many
    /// inliers, but fewer than `--min-inliers`, is a weak fix: it helps only
    /// to set the first correction, which then takes three agreeing fixes.
    weak_min_inliers: usize,
    /// Once the correction is set, a weak fix (map-wide or by projection)
    /// this close to the corrected odometry is used too (0: never).
    weak_gate_m: f64,
    /// With `--weak-reset-after N`: N consecutive weak or rejected fixes
    /// that agree replace the correction's offset.
    weak_reset_after: usize,
    /// With `--settle-gate-per-m M`: the correction's gate after it is set
    /// or replaced, per metre of travel, until two fixes are accepted.
    settle_gate_per_m: f64,
    /// With `--vio` or `--odometry`, match by projection from the corrected
    /// odometry's prediction first, within this radius (20 px unless set;
    /// `0` turns it off).
    projection_radius_px: Option<f64>,
    /// Trust the prediction only this long and this far after the
    /// correction's newest fix.
    projection_fresh_s: f64,
    projection_fresh_m: f64,
    /// With N > 0, a prediction past the fresh limits is still tried, but
    /// its projection search is accepted only with at least N inliers.
    stale_projection_min_inliers: usize,
    /// Write each accepted localization's inliers here.
    dump_inliers: Option<PathBuf>,
    /// `--vio-health FILE` (with `--vio`): per frame, the VIO's own health:
    /// tracks connected to the window, new tracks, the window's landmarks,
    /// how far the optimization moved the IMU-propagated state (position,
    /// rotation, velocity) and the bias estimates. Measurement only.
    vio_health: Option<PathBuf>,
    /// Write per-attempt view diagnostics here (measurement only).
    diagnostics: Option<PathBuf>,
    /// Side of the diagnostics' image grid (4: 4 x 4 cells, at most 8).
    diag_grid: usize,
    /// Per-frame binary masks of moving things (`<timestamp_ns>.png`,
    /// non-zero = mover), to count the inliers on them. Evaluation only.
    eval_mask_dir: Option<PathBuf>,
    /// Turn down a localization whose inliers sit in fewer than this many
    /// cells of the `--diag-grid` grid to a weak one (0: off).
    min_inlier_cells: u32,
    /// Turn down a localization with a lower inlier ratio (inliers over
    /// correspondences) to a weak one (0: off).
    min_inlier_ratio: f64,
    /// `OdomCorrectionConfig::init_fixes` (agreeing fixes that set the first
    /// correction; 2 unless set; the weak count is at least this).
    init_fixes: Option<usize>,
    /// `OdomCorrectionConfig::reset_after` (3 unless set).
    reset_after: Option<usize>,
    /// `--reset-speed M_S`: `OdomCorrectionConfig::reset_speed_m_s` (0: off),
    /// rejected full fixes consistent at this speed by their map positions
    /// alone reset the offset, when the odometry between them was dragged.
    reset_speed_m_s: f64,
    /// `--speed-reset-after N`: `OdomCorrectionConfig::speed_reset_after`.
    speed_reset_after: Option<usize>,
    /// Until the correction is set, only fixes with this many inliers help
    /// start it (0: all).
    init_min_inliers: usize,
    /// `OdomCorrectionConfig::init_min_travel_m` / `init_min_turn_deg`: the
    /// fixes that start the correction must agree across this much odometry
    /// travel or turn (0: no span).
    init_min_travel_m: f64,
    init_min_turn_deg: f64,
    /// `OdomCorrectionConfig::init_warmup_s`: wait this long, then start the
    /// correction from the strongest fixes (by inliers) that agree (0: off).
    init_warmup_s: f64,
    /// `--map-pose-needs-full`: no map pose until a full fix has been used
    /// (by the correction or the fusion). A correction started from weak
    /// fixes still steers the localization meanwhile; weak fixes from views
    /// off the map's path can agree on a wrong pose.
    map_pose_needs_full: bool,
    /// With `--vio`: camera-0 boxes of possibly moving objects per frame
    /// (`visloc_basalt::dynamic_objects::read_object_boxes_csv`), for the
    /// VIO's moving-object filter. Off by default.
    object_boxes: Option<PathBuf>,
    /// With `--vio`: a directory of camera-0 masks, `<timestamp_ns>.png` (any
    /// non-zero pixel is an object, e.g. a person's silhouette): every VIO
    /// track on a masked pixel is left out of that frame. Off by default.
    object_masks: Option<PathBuf>,
    /// `--object-mask-dilate PX`: grow each mask by this many pixels (3).
    object_mask_dilate_px: usize,
    /// `--query-mask-boxes FILE`: boxes of people (or other moving things),
    /// in the `--object-boxes` CSV format, every box used: query keypoints
    /// inside them are dropped before matching against the map.
    query_mask_boxes: Option<PathBuf>,
    /// `--query-mask-refill`: with `--query-mask-boxes`, detect with the
    /// budget enlarged by the masked share of the image (up to 3x), so the
    /// rest of the image gets about the usual number of keypoints.
    query_mask_refill: bool,
    /// With `--vio`: `--moving-track-filter` (default thresholds) or
    /// `--moving-track-params PX,RATIO,STRIKES,QUANTILE,HOLD_S`, the VIO's
    /// box-free moving-track filter. Off by default.
    moving_tracks: Option<visloc_basalt::dynamic_objects::MovingTrackParams>,
    /// With `--fusion`: `MapFusionConfig::source_check_window_s` (0: off), so
    /// an odometry that disagrees with the fixes is left out while it does.
    fusion_source_check_s: f64,
    /// With `--fusion`: `MapFusionConfig::adaptive_noise_window_s` (0: off).
    fusion_adaptive_noise_s: f64,
    /// With `--fusion`: `MapFusionConfig::max_speed_m_s` (0: off), so an
    /// odometry moving faster than a robot can is left out at once.
    fusion_max_speed: f64,
    /// With `--fusion`: when the correction initializes or resets, start the
    /// fusion from the full fixes of the last this many seconds that agree
    /// with that fix under one odometry's motion, not that fix alone, so the
    /// source check has their history at once (0: off).
    fusion_seed_s: f64,
    /// `--integrity-map-stddev-m M`: each accepted fix's covariance
    /// (`visloc_localization::pose_integrity`, with the map's own error M
    /// added) goes into `fix_integrity.csv` and, with `--vio` or
    /// `--odometry`, to the correction with the fix
    /// (`OdomCorrection::add_fix_with_covariance`; the same result unless
    /// `--fix-chi2-gate`), which then logs each fix's NIS in `fix_nis.csv`.
    integrity_map_stddev_m: Option<f64>,
    /// `--integrity-max-stddev-cm CM`: a full fix whose predicted position
    /// stddev is larger is not used (0: off).
    integrity_max_stddev_m: f64,
    /// `--fix-chi2-gate P`: `OdomCorrectionConfig::chi2_gate_probability`
    /// (0: off): fixes gated by their NIS and the offset fit weighted by
    /// their covariance.
    fix_chi2_gate: f64,
    /// `--consistency`: a CUSUM (`ChiSquareCusum`, `nis4`) on the fixes'
    /// NIS; its alarms are counted and logged.
    consistency: bool,
    /// `--fix-chi2-sigma M,PER_M,YAW_DEG,YAW_PER_M_DEG`: the correction's
    /// own spread (`OdomCorrectionConfig::chi2_offset_stddev_m`,
    /// `chi2_drift_per_m`, `chi2_offset_yaw_stddev_deg`,
    /// `chi2_yaw_drift_per_m_deg`); the defaults unless set.
    fix_chi2_sigma: Option<[f64; 4]>,
}

impl Args {
    fn usage() -> String {
        "usage: basalt_euroc_localize_demo --map DIR --euroc-dir DIR [--out-dir DIR] \
         [--camera N] [--max-frames N] [--stride N] [--max-points N] [--max-hamming N] \
         [--ratio R|none] [--min-inliers N] [--reprojection-px PX] [--ransac-iterations N] \
         [--p3p-solver grunert|lambda-twist] [--inlier-refits N] \
         [--prior-radius-m M [--fast-radius] [--prior-hold N] [--no-global-with-prior]] [--threads N] \
         [--duplicate-radius-m M] [--extra-descriptors N] \
         [--retrieval-keyframes N [--retrieval-bits B]] \
         [--vio --calibration FILE --config FILE | --odometry FILE \
         [--imu-from-body tx,ty,tz,qx,qy,qz,qw]] [--fusion [--odometry-noise wheel|legged] \
         [--drop-vio-s START:END]] [--vio-map-prior [--map-prior-sigma M,YAW_DEG,TILT_DEG]] \
         [--vio-wheel-velocity] [--vio-static-hold] [--vio-recover N] [--mono] [--vio-health FILE] \
         [--localize-every N] \
         [--initial-localize-every N] [--initial-window-s S] [--weak-min-inliers N] \
         [--stale-projection-min-inliers N] \
         [--weak-gate-cm CM] [--weak-reset-after N] [--settle-gate-per-m M] \
         [--projection-radius-px PX [--projection-fresh-s S] [--projection-fresh-m M]] \
         [--dump-inliers FILE] [--diagnostics FILE [--eval-mask-dir DIR]] [--diag-grid N] [--min-inlier-cells K] [--min-inlier-ratio R] [--init-fixes N] [--reset-after N] [--reset-speed M_S [--speed-reset-after N]] [--init-min-inliers N] [--init-min-travel-cm CM] [--init-min-turn-deg DEG] [--init-warmup-s S] [--map-pose-needs-full] [--object-boxes FILE] [--object-masks DIR] [--object-mask-dilate PX] [--fusion-blind-masks DIR [--fusion-blind-coverage R] [--fusion-blind-hold-s S]] [--fusion-drop-vio-after-gap-s S [--fusion-drop-vio-max-s S]] [--query-mask-boxes FILE [--query-mask-refill]] [--moving-track-filter] [--moving-track-params PX,RATIO,STRIKES,QUANTILE,HOLD_S] [--fusion-source-check-s S] [--fusion-adaptive-noise-s S] [--fusion-seed-s S] [--fusion-max-speed M_S] [--integrity-map-stddev-m M [--integrity-max-stddev-cm CM] [--fix-chi2-gate P] [--fix-chi2-sigma M,PER_M,YAW_DEG,YAW_PER_M_DEG] [--consistency]]"
            .into()
    }

    fn parse<I>(arguments: I) -> Result<Self, String>
    where
        I: IntoIterator<Item = String>,
    {
        let mut map = None;
        let mut euroc_dir = None;
        let mut projection_radius_px = None::<f64>;
        let mut initial_window_s = None::<f64>;
        let mut weak_min_inliers = None::<usize>;
        let mut weak_gate_cm = None::<f64>;
        let mut weak_reset_after = None::<usize>;
        let mut settle_gate_per_m = None::<f64>;
        let mut args = Self {
            map: PathBuf::new(),
            euroc_dir: PathBuf::new(),
            out_dir: PathBuf::from("target/basalt_euroc_localize_demo"),
            camera: 0,
            max_frames: None,
            stride: 1,
            max_points: None,
            max_hamming: 70,
            ratio: Some(0.8),
            // Below 30 inliers wrong poses appear on EuRoC (25 cm to 3.6 m
            // off at 20); see docs/basalt_map_localization.md.
            min_inliers: 30,
            reprojection_px: 3.0,
            ransac_iterations: 1000,
            p3p_solver: P3PSolver::Grunert,
            inlier_refits: 0,
            prior_radius_m: None,
            fast_radius: false,
            prior_hold: 0,
            threads: 1,
            no_global_with_prior: false,
            duplicate_radius_m: None,
            extra_descriptors: 0,
            retrieval_keyframes: None,
            retrieval_bits: 16,
            vio: false,
            calibration: None,
            config: None,
            odometry: None,
            imu_from_body: None,
            fusion: false,
            odometry_noise: OdometryNoise::WHEEL,
            drop_vio_s: None,
            fusion_blind_masks: None,
            fusion_blind_coverage: 0.9,
            fusion_blind_hold_s: 1.0,
            fusion_drop_vio_after_gap_s: 0.0,
            fusion_drop_vio_max_s: 10.0,
            vio_map_prior: false,
            vio_wheel_velocity: false,
            vio_static_hold: false,
            vio_recover: 0,
            mono: false,
            map_prior_sigma: None,
            localize_every: 1,
            initial_localize_every: 1,
            initial_window_s: 30.0,
            weak_min_inliers: 15,
            weak_gate_m: 0.0,
            weak_reset_after: 0,
            settle_gate_per_m: 0.0,
            projection_radius_px: None,
            projection_fresh_s: 5.0,
            projection_fresh_m: 2.0,
            stale_projection_min_inliers: 0,
            dump_inliers: None,
            vio_health: None,
            diagnostics: None,
            diag_grid: 4,
            eval_mask_dir: None,
            min_inlier_cells: 0,
            min_inlier_ratio: 0.0,
            init_fixes: None,
            reset_after: None,
            reset_speed_m_s: 0.0,
            speed_reset_after: None,
            init_min_inliers: 0,
            init_min_travel_m: 0.0,
            init_min_turn_deg: 0.0,
            init_warmup_s: 0.0,
            map_pose_needs_full: false,
            object_boxes: None,
            object_masks: None,
            object_mask_dilate_px: 3,
            query_mask_boxes: None,
            query_mask_refill: false,
            moving_tracks: None,
            fusion_source_check_s: 0.0,
            fusion_adaptive_noise_s: 0.0,
            fusion_max_speed: 0.0,
            fusion_seed_s: 0.0,
            integrity_map_stddev_m: None,
            integrity_max_stddev_m: 0.0,
            fix_chi2_gate: 0.0,
            consistency: false,
            fix_chi2_sigma: None,
        };
        let mut arguments = arguments.into_iter();
        while let Some(option) = arguments.next() {
            let mut value = || {
                arguments
                    .next()
                    .ok_or_else(|| format!("{option} requires a value"))
            };
            fn number<T: std::str::FromStr>(option: &str, value: String) -> Result<T, String> {
                value
                    .parse()
                    .map_err(|_| format!("{option}: invalid value {value:?}"))
            }
            match option.as_str() {
                "--help" | "-h" => return Err(Self::usage()),
                "--map" => map = Some(PathBuf::from(value()?)),
                "--euroc-dir" => euroc_dir = Some(PathBuf::from(value()?)),
                "--out-dir" => args.out_dir = PathBuf::from(value()?),
                "--camera" => args.camera = number(&option, value()?)?,
                "--max-frames" => args.max_frames = Some(number(&option, value()?)?),
                "--stride" => args.stride = number(&option, value()?)?,
                "--max-points" => args.max_points = Some(number(&option, value()?)?),
                "--max-hamming" => args.max_hamming = number(&option, value()?)?,
                "--ratio" => {
                    let value = value()?;
                    args.ratio = if value == "none" {
                        None
                    } else {
                        Some(number(&option, value)?)
                    };
                }
                "--min-inliers" => args.min_inliers = number(&option, value()?)?,
                "--reprojection-px" => args.reprojection_px = number(&option, value()?)?,
                "--ransac-iterations" => args.ransac_iterations = number(&option, value()?)?,
                "--inlier-refits" => args.inlier_refits = number(&option, value()?)?,
                "--p3p-solver" => {
                    args.p3p_solver = value()?
                        .parse()
                        .map_err(|error| format!("--p3p-solver: {error}"))?;
                }
                "--prior-radius-m" => args.prior_radius_m = Some(number(&option, value()?)?),
                "--fast-radius" => args.fast_radius = true,
                "--prior-hold" => args.prior_hold = number(&option, value()?)?,
                "--threads" => args.threads = number(&option, value()?)?,
                "--no-global-with-prior" => args.no_global_with_prior = true,
                "--extra-descriptors" => {
                    args.extra_descriptors = value()?
                        .parse()
                        .map_err(|_| format!("{option}: expected a count"))?;
                }
                "--duplicate-radius-m" => {
                    args.duplicate_radius_m = Some(number(&option, value()?)?);
                }
                "--retrieval-keyframes" => {
                    args.retrieval_keyframes = Some(number(&option, value()?)?);
                }
                "--retrieval-bits" => args.retrieval_bits = number(&option, value()?)?,
                "--vio" => args.vio = true,
                "--calibration" => args.calibration = Some(PathBuf::from(value()?)),
                "--config" => args.config = Some(PathBuf::from(value()?)),
                "--odometry" => args.odometry = Some(PathBuf::from(value()?)),
                "--imu-from-body" => {
                    let value = value()?;
                    let numbers = value
                        .split(',')
                        .map(|field| number::<f64>(&option, field.trim().to_owned()))
                        .collect::<Result<Vec<_>, _>>()?;
                    let [tx, ty, tz, qx, qy, qz, qw] = numbers[..] else {
                        return Err(format!("{option}: expected tx,ty,tz,qx,qy,qz,qw"));
                    };
                    args.imu_from_body = Some(SE3::new(
                        UnitQuaternion::from_quaternion(Quaternion::new(qw, qx, qy, qz)),
                        Vector3::new(tx, ty, tz),
                    ));
                }
                "--fusion" => args.fusion = true,
                "--vio-map-prior" => args.vio_map_prior = true,
                "--vio-wheel-velocity" => args.vio_wheel_velocity = true,
                "--vio-static-hold" => args.vio_static_hold = true,
                "--vio-recover" => args.vio_recover = number(&option, value()?)?,
                "--mono" => args.mono = true,
                "--map-prior-sigma" => {
                    let text = value()?;
                    let parts = text
                        .split(',')
                        .map(|part| number::<f64>(&option, part.to_owned()))
                        .collect::<Result<Vec<_>, _>>()?;
                    let [m, yaw, tilt] = parts[..] else {
                        return Err("--map-prior-sigma: M,YAW_DEG,TILT_DEG".into());
                    };
                    if !(m > 0.0 && yaw > 0.0 && tilt >= 0.0) {
                        return Err("--map-prior-sigma: M and YAW_DEG > 0, TILT_DEG >= 0".into());
                    }
                    args.map_prior_sigma = Some((m, yaw, tilt));
                }
                "--odometry-noise" => {
                    args.odometry_noise = match value()?.as_str() {
                        "wheel" => OdometryNoise::WHEEL,
                        "legged" => OdometryNoise::LEGGED,
                        "vio" => OdometryNoise::VIO,
                        other => return Err(format!("--odometry-noise: unknown {other:?}")),
                    }
                }
                "--drop-vio-s" => {
                    let text = value()?;
                    let (start, end) = text
                        .split_once(':')
                        .ok_or_else(|| format!("--drop-vio-s: expected START:END, got {text:?}"))?;
                    args.drop_vio_s = Some((
                        number(&option, start.to_owned())?,
                        number(&option, end.to_owned())?,
                    ));
                }
                "--fusion-blind-masks" => args.fusion_blind_masks = Some(PathBuf::from(value()?)),
                "--fusion-blind-coverage" => {
                    args.fusion_blind_coverage = number(&option, value()?)?;
                }
                "--fusion-drop-vio-after-gap-s" => {
                    args.fusion_drop_vio_after_gap_s = number(&option, value()?)?
                }
                "--fusion-drop-vio-max-s" => {
                    args.fusion_drop_vio_max_s = number(&option, value()?)?
                }
                "--fusion-blind-hold-s" => args.fusion_blind_hold_s = number(&option, value()?)?,
                "--localize-every" => args.localize_every = number(&option, value()?)?,
                "--initial-localize-every" => {
                    args.initial_localize_every = number(&option, value()?)?;
                }
                "--initial-window-s" => initial_window_s = Some(number(&option, value()?)?),
                "--weak-min-inliers" => weak_min_inliers = Some(number(&option, value()?)?),
                "--weak-gate-cm" => weak_gate_cm = Some(number::<f64>(&option, value()?)?),
                "--weak-reset-after" => weak_reset_after = Some(number(&option, value()?)?),
                "--settle-gate-per-m" => {
                    settle_gate_per_m = Some(number::<f64>(&option, value()?)?)
                }
                "--projection-radius-px" => {
                    projection_radius_px = Some(number(&option, value()?)?);
                }
                "--projection-fresh-s" => args.projection_fresh_s = number(&option, value()?)?,
                "--projection-fresh-m" => args.projection_fresh_m = number(&option, value()?)?,
                "--stale-projection-min-inliers" => {
                    args.stale_projection_min_inliers = value()?
                        .parse()
                        .map_err(|_| format!("{option}: expected a count"))?;
                }
                "--dump-inliers" => args.dump_inliers = Some(PathBuf::from(value()?)),
                "--vio-health" => args.vio_health = Some(PathBuf::from(value()?)),
                "--diagnostics" => args.diagnostics = Some(PathBuf::from(value()?)),
                "--diag-grid" => args.diag_grid = number(&option, value()?)?,
                "--eval-mask-dir" => args.eval_mask_dir = Some(PathBuf::from(value()?)),
                "--min-inlier-cells" => args.min_inlier_cells = number(&option, value()?)?,
                "--min-inlier-ratio" => args.min_inlier_ratio = number(&option, value()?)?,
                "--init-fixes" => args.init_fixes = Some(number(&option, value()?)?),
                "--reset-after" => args.reset_after = Some(number(&option, value()?)?),
                "--reset-speed" => args.reset_speed_m_s = number(&option, value()?)?,
                "--speed-reset-after" => args.speed_reset_after = Some(number(&option, value()?)?),
                "--init-min-inliers" => args.init_min_inliers = number(&option, value()?)?,
                "--init-min-travel-cm" => {
                    args.init_min_travel_m = number::<f64>(&option, value()?)? / 100.0;
                }
                "--init-min-turn-deg" => args.init_min_turn_deg = number(&option, value()?)?,
                "--init-warmup-s" => args.init_warmup_s = number(&option, value()?)?,
                "--map-pose-needs-full" => args.map_pose_needs_full = true,
                "--object-boxes" => args.object_boxes = Some(PathBuf::from(value()?)),
                "--object-masks" => args.object_masks = Some(PathBuf::from(value()?)),
                "--object-mask-dilate" => {
                    args.object_mask_dilate_px = number(&option, value()?)?;
                }
                "--query-mask-boxes" => args.query_mask_boxes = Some(PathBuf::from(value()?)),
                "--query-mask-refill" => args.query_mask_refill = true,
                "--moving-track-filter" => args.moving_tracks = Some(Default::default()),
                "--moving-track-params" => {
                    args.moving_tracks = Some(
                        visloc_basalt::dynamic_objects::parse_moving_track_params(&value()?)?,
                    );
                }
                "--fusion-source-check-s" => {
                    args.fusion_source_check_s = number(&option, value()?)?;
                }
                "--fusion-adaptive-noise-s" => {
                    args.fusion_adaptive_noise_s = number(&option, value()?)?;
                }
                "--fusion-seed-s" => args.fusion_seed_s = number(&option, value()?)?,
                "--fusion-max-speed" => args.fusion_max_speed = number(&option, value()?)?,
                "--integrity-map-stddev-m" => {
                    args.integrity_map_stddev_m = Some(number(&option, value()?)?)
                }
                "--integrity-max-stddev-cm" => {
                    args.integrity_max_stddev_m = number::<f64>(&option, value()?)? / 100.0
                }
                "--fix-chi2-gate" => args.fix_chi2_gate = number(&option, value()?)?,
                "--consistency" => args.consistency = true,
                "--fix-chi2-sigma" => {
                    let value = value()?;
                    let parts = value
                        .split(',')
                        .map(|part| number::<f64>(&option, part.to_owned()))
                        .collect::<Result<Vec<_>, _>>()?;
                    args.fix_chi2_sigma = Some(
                        <[f64; 4]>::try_from(parts)
                            .ok()
                            .filter(|s| s.iter().all(|v| *v >= 0.0 && v.is_finite()))
                            .ok_or_else(|| {
                                format!("{option}: four non-negative numbers, not {value:?}")
                            })?,
                    );
                }
                other => return Err(format!("unknown option {other}\n\n{}", Self::usage())),
            }
        }
        args.map = map.ok_or_else(|| format!("--map is required\n\n{}", Self::usage()))?;
        args.euroc_dir =
            euroc_dir.ok_or_else(|| format!("--euroc-dir is required\n\n{}", Self::usage()))?;
        if args.stride == 0 {
            return Err("--stride must be positive".into());
        }
        if args.retrieval_keyframes == Some(0) || !(1..=32).contains(&args.retrieval_bits) {
            return Err("--retrieval-keyframes must be positive, --retrieval-bits 1..=32".into());
        }
        if args.vio && args.odometry.is_some() && !(args.fusion || args.vio_wheel_velocity) {
            return Err(
                "--vio and --odometry are alternatives, unless fused (--fusion) or the \
                 odometry's velocity goes into the VIO (--vio-wheel-velocity)"
                    .into(),
            );
        }
        if args.vio_wheel_velocity && !(args.vio && args.odometry.is_some()) {
            return Err("--vio-wheel-velocity needs --vio and --odometry".into());
        }
        if args.vio_static_hold && !args.vio {
            return Err("--vio-static-hold needs --vio".into());
        }
        if args.vio_recover > 0 && !args.vio {
            return Err("--vio-recover needs --vio".into());
        }
        if args.mono && !args.vio {
            return Err("--mono needs --vio".into());
        }
        if args.mono && args.camera != 0 {
            return Err("--mono runs on cam0; use --camera 0".into());
        }
        if args.vio_map_prior && !args.vio {
            return Err("--vio-map-prior needs --vio".into());
        }
        if args.fusion && !(args.vio || args.odometry.is_some()) {
            return Err("--fusion needs --vio or --odometry".into());
        }
        if args.drop_vio_s.is_some() && !(args.vio && args.fusion) {
            return Err("--drop-vio-s needs --vio and --fusion".into());
        }
        if args.vio != (args.calibration.is_some() && args.config.is_some())
            || args.calibration.is_some() != args.config.is_some()
        {
            return Err("--vio needs --calibration and --config, which need --vio".into());
        }
        if args.imu_from_body.is_some() && args.odometry.is_none() {
            return Err("--imu-from-body needs --odometry".into());
        }
        if args.moving_tracks.is_some() && !args.vio {
            return Err("--moving-track-filter needs --vio".into());
        }
        if args.object_boxes.is_some() && !args.vio {
            return Err("--object-boxes needs --vio".into());
        }
        if args.object_masks.is_some() && !args.vio {
            return Err("--object-masks needs --vio".into());
        }
        if !(args.fusion_drop_vio_max_s > 0.0
            && args.fusion_drop_vio_after_gap_s + args.fusion_drop_vio_max_s
                <= visloc_localization::MAX_HOLD_S)
        {
            return Err(format!(
                "--fusion-drop-vio-max-s must be positive, with --fusion-drop-vio-after-gap-s, \
                 at most {} s",
                visloc_localization::MAX_HOLD_S
            ));
        }
        if (args.fusion_blind_masks.is_some() || args.fusion_drop_vio_after_gap_s > 0.0)
            && !(args.vio && args.fusion && args.odometry.is_some())
        {
            return Err(
                "--fusion-blind-masks and --fusion-drop-vio-after-gap-s need \
                 --vio --fusion --odometry FILE"
                    .into(),
            );
        }
        if args.fusion_source_check_s != 0.0 && !args.fusion {
            return Err("--fusion-source-check-s needs --fusion".into());
        }
        if args.fusion_seed_s != 0.0 && !args.fusion {
            return Err("--fusion-seed-s needs --fusion".into());
        }
        if args.fusion_max_speed != 0.0 && !args.fusion {
            return Err("--fusion-max-speed needs --fusion".into());
        }
        if !(args.fusion_max_speed >= 0.0 && args.fusion_max_speed.is_finite()) {
            return Err("--fusion-max-speed must be a non-negative number".into());
        }
        if !(args.fusion_seed_s >= 0.0 && args.fusion_seed_s.is_finite()) {
            return Err("--fusion-seed-s must be a non-negative number".into());
        }
        if let Some(stddev) = args.integrity_map_stddev_m {
            if !(stddev >= 0.0 && stddev.is_finite()) {
                return Err("--integrity-map-stddev-m must be a non-negative number".into());
            }
        }
        if !(args.integrity_max_stddev_m >= 0.0 && args.integrity_max_stddev_m.is_finite()) {
            return Err("--integrity-max-stddev-cm must be a non-negative number".into());
        }
        if !(0.0..1.0).contains(&args.fix_chi2_gate) {
            return Err("--fix-chi2-gate must be in [0, 1)".into());
        }
        if args.integrity_map_stddev_m.is_none()
            && (args.integrity_max_stddev_m > 0.0
                || args.fix_chi2_gate > 0.0
                || args.consistency
                || args.fix_chi2_sigma.is_some())
        {
            return Err(
                "--integrity-max-stddev-cm, --fix-chi2-gate, --fix-chi2-sigma and --consistency \
                 need --integrity-map-stddev-m"
                    .into(),
            );
        }
        if !(args.vio || args.odometry.is_some()) && args.integrity_map_stddev_m.is_some() {
            return Err(
                "--integrity-map-stddev-m needs --vio or --odometry (examples/\
                 map_fix_integrity_eval.rs scores fixes without them)"
                    .into(),
            );
        }
        if args.vio_health.is_some() && !args.vio {
            return Err("--vio-health needs --vio".into());
        }
        if args.diagnostics.is_none() && args.eval_mask_dir.is_some() {
            return Err("--eval-mask-dir needs --diagnostics".into());
        }
        if !(1..=VIEW_GRID_MAX).contains(&args.diag_grid) {
            return Err("--diag-grid must be between 1 and 8".into());
        }
        if args.vio || args.odometry.is_some() {
            if args.stride != 1 {
                return Err(
                    "a --vio or --odometry run sees every frame; use --localize-every, not --stride"
                        .into(),
                );
            }
            if args.localize_every == 0 || args.initial_localize_every == 0 {
                return Err(
                    "--localize-every and --initial-localize-every must be positive".into(),
                );
            }
            if let Some(window) = initial_window_s {
                if !(window >= 0.0 && window.is_finite()) {
                    return Err("--initial-window-s must be a non-negative number".into());
                }
                args.initial_window_s = window;
            }
            if let Some(weak) = weak_min_inliers {
                args.weak_min_inliers = weak;
            }
            if let Some(n) = weak_reset_after {
                args.weak_reset_after = n;
            }
            if let Some(per_m) = settle_gate_per_m {
                if !(per_m >= 0.0 && per_m.is_finite()) {
                    return Err("--settle-gate-per-m must be a non-negative number".into());
                }
                args.settle_gate_per_m = per_m;
            }
            if let Some(gate) = weak_gate_cm {
                if !(gate >= 0.0 && gate.is_finite()) {
                    return Err("--weak-gate-cm must be a non-negative number".into());
                }
                args.weak_gate_m = gate / 100.0;
            }
        } else if args.localize_every != 1
            || args.initial_localize_every != 1
            || initial_window_s.is_some()
            || weak_min_inliers.is_some()
            || weak_gate_cm.is_some()
            || weak_reset_after.is_some()
            || settle_gate_per_m.is_some()
            || projection_radius_px.is_some()
        {
            return Err(
                "--localize-every, --initial-localize-every, --initial-window-s, \
                 --weak-min-inliers, --weak-gate-cm, --weak-reset-after, --settle-gate-per-m and \
                 --projection-radius-px need --vio \
                 or --odometry"
                    .into(),
            );
        }
        args.projection_radius_px = match projection_radius_px {
            Some(radius) => (radius > 0.0).then_some(radius),
            None => (args.vio || args.odometry.is_some()).then_some(20.0),
        };
        Ok(args)
    }
}

fn pipeline(args: &Args) -> Pipeline {
    let config = LocalizationConfig {
        ratio: args.ratio,
        ransac_iterations: args.ransac_iterations,
        reprojection_threshold: args.reprojection_px,
        min_inliers: args.min_inliers,
        min_inlier_ratio: args.min_inlier_ratio,
        ..LocalizationConfig::default()
    };
    let ransac = PnPRansac {
        pose_estimator: P3P::new(args.p3p_solver),
        pose_refiner: Some(GaussNewtonPoseRefiner::default()),
        iterations: args.ransac_iterations,
        reprojection_threshold: args.reprojection_px,
        seed: 7,
        early_stop_min_iterations: 0,
        early_stop_inlier_ratio: None,
        confidence: Some(0.999),
        inlier_refits: args.inlier_refits,
    };
    let matcher = HammingMatcher {
        max_distance: args.max_hamming,
        ratio: args.ratio,
    };
    LocalizationPipeline::with_pose_estimator(matcher, AllLandmarksSelector, ransac, config)
}

/// The mapper keyframe frontend, with descriptors unpacked like the map's,
/// on the image prepared and with the detector set like the map's keyframes.
fn query_image(
    image: &RawU16Image,
    camera: &Camera,
    max_points: usize,
    frontend: &map_files::Frontend,
    mask: Option<(&[[f64; 4]], bool)>,
) -> Result<QueryImage, Box<dyn std::error::Error>> {
    let image = &frontend.prepare(image);
    let inside = |p: &Point2<f64>, boxes: &[[f64; 4]]| {
        boxes
            .iter()
            .any(|b| p.x >= b[0] && p.x <= b[2] && p.y >= b[1] && p.y <= b[3])
    };
    let corners = match mask {
        Some((boxes, refill)) if !boxes.is_empty() => {
            let budget = if refill {
                // The masked share of the image, on a coarse grid.
                let (w, h) = (image.width() as f64, image.height() as f64);
                let mut masked = 0usize;
                for gy in 0..48 {
                    for gx in 0..64 {
                        let p =
                            Point2::new((gx as f64 + 0.5) * w / 64.0, (gy as f64 + 0.5) * h / 48.0);
                        masked += usize::from(inside(&p, boxes));
                    }
                }
                let free = (1.0 - masked as f64 / (64.0 * 48.0)).max(1.0 / 3.0);
                (max_points as f64 / free).round() as usize
            } else {
                max_points
            };
            detect_keypoints_mapping_with(image, budget, frontend.quality_level())
                .into_iter()
                .filter(|p| !inside(p, boxes))
                .collect()
        }
        _ => detect_keypoints_mapping_with(image, max_points, frontend.quality_level()),
    };
    let angles = compute_angles(image, &corners, true);
    let descriptors = compute_descriptors(image, &corners, &angles)?;
    Ok(QueryImage {
        camera: camera.clone(),
        keypoints: corners,
        descriptors: descriptors.iter().map(orb_descriptor_to_f32).collect(),
    })
}

fn accepted(result: &LocalizationResult) -> bool {
    result.success && result.pose.is_some()
}

fn outcome_name(outcome: FixOutcome) -> &'static str {
    match outcome {
        FixOutcome::Pending => "pending",
        FixOutcome::Initialized => "initialized",
        FixOutcome::Accepted => "accepted",
        FixOutcome::Rejected => "rejected",
        FixOutcome::Reset => "reset",
        FixOutcome::Unused => "unused",
    }
}

fn tum_line(timestamp_ns: i64, world_from_imu: &SE3) -> String {
    let t = world_from_imu.translation;
    let q = world_from_imu.rotation.quaternion();
    format!(
        "{:.9} {:.9} {:.9} {:.9} {:.9} {:.9} {:.9} {:.9}\n",
        timestamp_ns as f64 * 1e-9,
        t.x,
        t.y,
        t.z,
        q.i,
        q.j,
        q.k,
        q.w
    )
}

/// One localization attempt on one image.
struct Attempt {
    result: LocalizationResult,
    used_prior: bool,
    /// The search that gave `result`: `projection`, `radius`, `retrieval`
    /// or `global`.
    matching: &'static str,
    keypoints: usize,
    latency_ms: f64,
    /// The localized IMU pose in the map frame, when accepted.
    world_from_imu: Option<SE3>,
    /// The pose of a weak localization: map-wide (or, with `--weak-gate-cm`,
    /// by projection), with `weak_min_inliers` inliers or more but too few to
    /// be accepted.
    weak_world_from_imu: Option<SE3>,
    /// When accepted: each inlier's query keypoint and map landmark.
    inliers: Vec<(Point2<f64>, u64)>,
    /// With `--diagnostics`.
    diagnostics: Option<AttemptDiagnostics>,
    /// With `--integrity-map-stddev-m`, of an accepted localization.
    integrity: Option<PoseIntegrity>,
}

/// `--diagnostics` of one attempt. Computed after the attempt's latency is
/// taken, and changes nothing in it.
struct AttemptDiagnostics {
    /// The pose the expected landmarks are seen from: `predicted` (the
    /// corrected odometry's), `solved` (the accepted localization's) or `-`.
    view_pose: &'static str,
    view: ViewDiagnostics,
    /// The result's inlier keypoints, accepted or not (for the masks).
    inlier_pixels: Vec<Point2<f64>>,
    /// Every query keypoint (for the masks; empty without them).
    keypoints: Vec<Point2<f64>>,
    millis: f64,
}

/// The map indexed for `--diagnostics`.
struct DiagnosticsContext {
    visibility: ExpectedVisibility,
    grid: ImageGrid,
    with_keypoints: bool,
}

/// People's boxes per frame timestamp: `[x_min, y_min, x_max, y_max]`.
type PeopleBoxes = HashMap<i64, Vec<[f64; 4]>>;

/// The saved map plus everything needed to localize one image against it.
struct Localizer {
    /// `--query-mask-boxes`: people's boxes per frame, and `--query-mask-refill`.
    query_mask: Option<(PeopleBoxes, bool)>,
    map: map_files::SavedMap,
    camera: Camera,
    camera_from_imu: SE3,
    max_points: usize,
    pipeline: Pipeline,
    /// The map's descriptors packed for the map-wide search, which gives
    /// the pipeline's correspondences (tested in `visloc-localization`).
    index: BinaryLandmarkIndex,
    gates: BinaryMatchGates,
    prior_radius_m: Option<f64>,
    fast_radius: bool,
    prior_hold: usize,
    threads: usize,
    no_global_with_prior: bool,
    /// Images since `previous` last localized.
    previous_age: usize,
    projection_radius_px: Option<f64>,
    /// Keyframe retrieval, and how many keyframes' landmarks to match among.
    retrieval: Option<(KeyframeRetrieval, usize)>,
    /// With `--vio` or `--odometry`: the inliers of a weak localization.
    weak_min_inliers: Option<usize>,
    /// With `--weak-gate-cm`: a projection-matched localization can be weak
    /// too.
    weak_projected: bool,
    previous: Option<Pose>,
    diagnostics: Option<DiagnosticsContext>,
    /// `--min-inlier-cells` (0: off) on the `--diag-grid` grid.
    min_inlier_cells: u32,
    spread_grid: ImageGrid,
    /// `--integrity-map-stddev-m`.
    integrity: Option<PoseIntegrityConfig>,
}

impl Localizer {
    fn load(args: &Args) -> Result<Self, Box<dyn std::error::Error>> {
        let map = map_files::load(&args.map)?;
        let camera = map
            .map
            .cameras
            .get(&localization_camera_id(args.camera))
            .cloned()
            .ok_or_else(|| format!("camera {} is not in the map", args.camera))?;
        let imu_from_camera = map
            .imu_from_camera
            .get(usize::from(args.camera))
            .cloned()
            .ok_or_else(|| format!("map.json has no extrinsics for camera {}", args.camera))?;
        let index = BinaryLandmarkIndex::new(&map.map, &map.descriptors)
            .with_extra_descriptors(&map.extra_descriptors, args.extra_descriptors)
            .with_duplicate_radius(args.duplicate_radius_m.unwrap_or(0.0));
        eprintln!(
            "map: images={} landmarks={} descriptors={}{}{}",
            map.map.keyframes.len(),
            map.map.landmarks.len(),
            map.descriptors.len(),
            if index.extra_descriptor_count() > 0 {
                format!(" (+{} extra)", index.extra_descriptor_count())
            } else {
                String::new()
            },
            map.frontend
                .local_contrast
                .map(|c| format!(
                    ", local contrast equalized ({} tiles, clip {})",
                    c.tiles, c.clip_limit
                ))
                .unwrap_or_default()
                + &map
                    .frontend
                    .smoothing
                    .map(|s| format!(", blurred (sigma {})", s.sigma))
                    .unwrap_or_default()
                + &map
                    .frontend
                    .quality_level
                    .map(|q| format!(", detector quality {q}"))
                    .unwrap_or_default()
        );
        let retrieval = args.retrieval_keyframes.map(|top_k| {
            (
                KeyframeRetrieval::new(&map.map, &index, args.retrieval_bits),
                top_k,
            )
        });
        let diagnostics = args.diagnostics.as_ref().map(|_| DiagnosticsContext {
            visibility: ExpectedVisibility::new(&map.map),
            grid: ImageGrid::new(&camera, args.diag_grid),
            with_keypoints: args.eval_mask_dir.is_some(),
        });
        let camera_for_grid = camera.clone();
        let query_mask = match &args.query_mask_boxes {
            Some(path) => {
                let boxes = visloc_basalt::dynamic_objects::read_object_boxes_csv(path)?;
                let people: PeopleBoxes = boxes
                    .into_iter()
                    .map(|(t, frame)| {
                        (
                            t,
                            frame
                                .iter()
                                .map(|b| [b.x_min, b.y_min, b.x_max, b.y_max])
                                .collect(),
                        )
                    })
                    .collect();
                eprintln!(
                    "query mask: people's boxes in {} frames from {}",
                    people.len(),
                    path.display()
                );
                Some((people, args.query_mask_refill))
            }
            None => None,
        };
        Ok(Self {
            query_mask,
            max_points: args.max_points.unwrap_or(map.max_points),
            map,
            camera,
            camera_from_imu: imu_from_camera.inverse(),
            pipeline: pipeline(args),
            index,
            gates: BinaryMatchGates {
                max_distance: args.max_hamming,
                ratio: args.ratio,
            },
            prior_radius_m: args.prior_radius_m,
            fast_radius: args.fast_radius,
            prior_hold: args.prior_hold,
            threads: args.threads.max(1),
            no_global_with_prior: args.no_global_with_prior,
            previous_age: 0,
            projection_radius_px: args.projection_radius_px,
            weak_projected: args.weak_gate_m > 0.0,
            weak_min_inliers: (args.vio || args.odometry.is_some())
                .then_some(args.weak_min_inliers)
                .filter(|&weak| weak < args.min_inliers),
            retrieval,
            previous: None,
            diagnostics,
            min_inlier_cells: args.min_inlier_cells,
            spread_grid: ImageGrid::new(&camera_for_grid, args.diag_grid),
            integrity: args.integrity_map_stddev_m.map(|map_position_stddev_m| {
                PoseIntegrityConfig {
                    map_position_stddev_m,
                    ..PoseIntegrityConfig::default()
                }
            }),
        })
    }

    /// `--min-inlier-cells`: an accepted result with its inliers in fewer
    /// grid cells is turned down to a weak one (its pose kept).
    fn spread_gate(
        &self,
        mut result: LocalizationResult,
        keypoints: &[Point2<f64>],
    ) -> LocalizationResult {
        if self.min_inlier_cells > 0 {
            apply_inlier_spread_gate(
                &mut result,
                &self.spread_grid,
                keypoints,
                self.min_inlier_cells,
            );
        }
        result
    }

    /// Localizes one image. `predicted`, the map-frame IMU pose the corrected
    /// VIO predicts for it, enables the projection search; with
    /// `stale_min_inliers` (a prediction past the fresh limits), its result
    /// counts only with that many inliers.
    fn localize(
        &mut self,
        timestamp_ns: Option<i64>,
        image: &RawU16Image,
        predicted: Option<&SE3>,
        stale_min_inliers: Option<usize>,
    ) -> Result<Attempt, Box<dyn std::error::Error>> {
        let started = Instant::now();
        let mask = self
            .query_mask
            .as_ref()
            .and_then(|(boxes, refill)| Some((boxes.get(&timestamp_ns?)?.as_slice(), *refill)));
        let query = query_image(
            image,
            &self.camera,
            self.max_points,
            &self.map.frontend,
            mask,
        )?;
        let packed = self.index.pack_query(&query.descriptors);
        let projected_raw = predicted
            .zip(self.projection_radius_px)
            .map(|(map_from_imu, radius)| {
                let prior = Pose {
                    world_to_camera: self.camera_from_imu.compose(&map_from_imu.inverse()),
                };
                self.pipeline.localize_correspondences(
                    &self.camera,
                    self.index.match_projected(
                        &self.camera,
                        &prior,
                        &query.keypoints,
                        &packed,
                        radius,
                        self.gates,
                    ),
                )
            })
            .map(|result| self.spread_gate(result, &query.keypoints));
        let projected = projected_raw.clone().filter(|result| {
            accepted(result) && stale_min_inliers.is_none_or(|needed| result.inlier_count >= needed)
        });
        let prior_result = projected.or_else(|| {
            self.previous
                .as_ref()
                .zip(self.prior_radius_m)
                .map(|(pose, radius)| {
                    if self.fast_radius {
                        let landmarks = self
                            .index
                            .landmarks_within(&pose.camera_center_world(), radius);
                        self.pipeline.localize_correspondences(
                            &self.camera,
                            self.index.match_among_threaded(
                                &query.keypoints,
                                &packed,
                                self.gates,
                                &landmarks,
                                self.threads,
                            ),
                        )
                    } else {
                        self.pipeline
                            .localize_with_candidate_selector_and_descriptor_store(
                                &query,
                                &self.map.map,
                                &self.map.descriptors,
                                RadiusLandmarkSelector::new(pose.camera_center_world(), radius),
                            )
                    }
                })
                .map(|result| self.spread_gate(result, &query.keypoints))
        });
        let used_prior = prior_result.as_ref().is_some_and(accepted);
        let mut matching = if !used_prior {
            "global"
        } else if predicted.is_some() && self.projection_radius_px.is_some() {
            if stale_min_inliers.is_some() {
                "stale-projection"
            } else {
                "projection"
            }
        } else {
            "radius"
        };
        let result = match prior_result {
            Some(result) if used_prior => result,
            _ => {
                // The retrieved keyframes' landmarks first, then the whole map.
                let retrieved = self
                    .retrieval
                    .as_ref()
                    .map(|(retrieval, top_k)| {
                        let landmarks = retrieval.candidate_landmarks(&packed, *top_k);
                        self.pipeline.localize_correspondences(
                            &self.camera,
                            self.index.match_among_threaded(
                                &query.keypoints,
                                &packed,
                                self.gates,
                                &landmarks,
                                self.threads,
                            ),
                        )
                    })
                    .map(|result| self.spread_gate(result, &query.keypoints))
                    .filter(accepted);
                match retrieved {
                    Some(result) => {
                        matching = "retrieval";
                        result
                    }
                    // Near a held prior, the radius search has had its try.
                    None if self.no_global_with_prior && prior_result.is_some() => {
                        matching = "radius";
                        prior_result.clone().expect("checked")
                    }
                    None => self.spread_gate(
                        self.pipeline.localize_correspondences(
                            &self.camera,
                            self.index.match_all(
                                &query.keypoints,
                                &packed,
                                self.gates,
                                self.threads,
                            ),
                        ),
                        &query.keypoints,
                    ),
                }
            }
        };
        let latency_ms = started.elapsed().as_secs_f64() * 1e3;
        let success = accepted(&result);
        if success {
            self.previous = result.pose.clone();
            self.previous_age = 0;
        } else {
            // Without a fix the prior goes, or with --prior-hold N stays for
            // N more images (the robot cannot have gone far).
            self.previous_age += 1;
            if self.previous_age > self.prior_hold {
                self.previous = None;
            }
        }
        let world_from_imu = success
            .then_some(self.previous.as_ref())
            .flatten()
            .map(|pose| pose.camera_to_world().compose(&self.camera_from_imu));
        // Turned down only for too few inliers: a weak localization. With
        // --weak-gate-cm, the projection search's counts first.
        let is_weak = |result: &&LocalizationResult| {
            result.failure_reason == Some(LocalizationFailureReason::QualityGateFailed)
                && self
                    .weak_min_inliers
                    .is_some_and(|weak| result.inlier_count >= weak)
        };
        let weak_result = if success {
            None
        } else if self.weak_projected {
            // (Never a stale prediction's.)
            projected_raw
                .as_ref()
                .filter(|_| stale_min_inliers.is_none())
                .filter(is_weak)
                .or(Some(&result).filter(is_weak))
        } else {
            Some(&result).filter(is_weak)
        };
        let weak_world_from_imu = weak_result
            .and_then(|result| result.pose.as_ref())
            .map(|pose| pose.camera_to_world().compose(&self.camera_from_imu));
        let inliers = if world_from_imu.is_some() {
            result
                .inlier_query_indices
                .iter()
                .zip(&result.inlier_landmark_ids)
                .filter_map(|(&index, &landmark)| Some((*query.keypoints.get(index)?, landmark)))
                .collect()
        } else {
            Vec::new()
        };
        let diagnostics = self.diagnostics.as_ref().map(|context| {
            let started = Instant::now();
            // The predicted view when there is one: it is what an occluded
            // or failed attempt should have seen. Otherwise the solved one.
            let view = match (predicted, result.pose.as_ref().filter(|_| success)) {
                (Some(map_from_imu), _) => Some((
                    "predicted",
                    Pose {
                        world_to_camera: self.camera_from_imu.compose(&map_from_imu.inverse()),
                    },
                )),
                (None, Some(pose)) => Some(("solved", pose.clone())),
                (None, None) => None,
            };
            let inlier_pixels: Vec<Point2<f64>> = result
                .inlier_query_indices
                .iter()
                .filter_map(|&index| query.keypoints.get(index).copied())
                .collect();
            let expected = view
                .as_ref()
                .map(|(_, pose)| {
                    context
                        .visibility
                        .expected(&self.camera, pose, VisibilityGates::default())
                })
                .unwrap_or_default();
            let view_diagnostics = view_diagnostics(
                &context.grid,
                &inlier_pixels,
                &result.inlier_landmark_ids,
                &expected,
                3,
            );
            AttemptDiagnostics {
                view_pose: view.map_or("-", |(name, _)| name),
                view: view_diagnostics,
                inlier_pixels,
                keypoints: if context.with_keypoints {
                    query.keypoints.clone()
                } else {
                    Vec::new()
                },
                millis: started.elapsed().as_secs_f64() * 1e3,
            }
        });
        let integrity = self
            .integrity
            .as_ref()
            .zip(result.pose.as_ref().filter(|_| world_from_imu.is_some()))
            .and_then(|(config, pose)| {
                let observations: Vec<_> = inliers
                    .iter()
                    .filter_map(|(pixel, landmark)| {
                        Some((*pixel, self.map.map.landmarks.get(landmark)?.position))
                    })
                    .collect();
                pose_integrity(
                    &self.camera,
                    pose,
                    &observations,
                    &self.camera_from_imu.translation,
                    config,
                )
            });
        Ok(Attempt {
            diagnostics,
            integrity,
            inliers,
            keypoints: query.keypoints.len(),
            result,
            used_prior,
            matching,
            latency_ms,
            world_from_imu,
            weak_world_from_imu,
        })
    }
}

const CSV_HEADER: &str =
    "timestamp_ns,success,used_prior,keypoints,matches,inliers,inlier_ratio,latency_ms,correction,\
     matching\n";

fn csv_row(csv: &mut String, timestamp_ns: i64, attempt: &Attempt, correction: &str) {
    let _ = writeln!(
        csv,
        "{},{},{},{},{},{},{:.4},{:.2},{correction},{}",
        timestamp_ns,
        attempt.world_from_imu.is_some(),
        attempt.used_prior,
        attempt.keypoints,
        attempt.result.match_count,
        attempt.result.inlier_count,
        attempt.result.inlier_ratio,
        attempt.latency_ms,
        attempt.matching
    );
}

const INLIERS_HEADER: &str = "timestamp_ns,x,y,landmark_id\n";

fn inlier_rows(rows: &mut String, timestamp_ns: i64, attempt: &Attempt) {
    for (pixel, landmark) in &attempt.inliers {
        let _ = writeln!(
            rows,
            "{timestamp_ns},{:.2},{:.2},{landmark}",
            pixel.x, pixel.y
        );
    }
}

const DIAGNOSTICS_HEADER: &str =
    "timestamp_ns,success,inliers,view_pose,inlier_cells,expected,expected_inliers,\
     expected_cells,missing_cells,mask_keypoints,mask_inliers,diag_ms\n";

/// One `--diagnostics` row; the mask columns are empty without
/// `--eval-mask-dir` or without a mask for this frame.
fn diagnostics_row(
    rows: &mut String,
    timestamp_ns: i64,
    attempt: &Attempt,
    mask_dir: Option<&std::path::Path>,
) -> Result<(), Box<dyn std::error::Error>> {
    let Some(diagnostics) = &attempt.diagnostics else {
        return Ok(());
    };
    let mask = match mask_dir.map(|dir| dir.join(format!("{timestamp_ns}.png"))) {
        Some(path) if path.exists() => Some(read_camera_image(&path)?),
        _ => None,
    };
    let on_mask = |pixels: &[Point2<f64>]| {
        mask.as_ref().map(|mask| {
            pixels
                .iter()
                .filter(|pixel| {
                    let (x, y) = (pixel.x.round(), pixel.y.round());
                    x >= 0.0 && y >= 0.0 && mask.pixel(x as usize, y as usize).unwrap_or(0) > 0
                })
                .count()
                .to_string()
        })
    };
    let view = &diagnostics.view;
    writeln!(
        rows,
        "{timestamp_ns},{},{},{},{},{},{},{},{},{},{},{:.3}",
        attempt.world_from_imu.is_some(),
        attempt.result.inlier_count,
        diagnostics.view_pose,
        view.inlier_cells,
        view.expected,
        view.expected_inliers,
        view.expected_cells,
        view.missing_cells,
        on_mask(&diagnostics.keypoints).unwrap_or_default(),
        on_mask(&diagnostics.inlier_pixels).unwrap_or_default(),
        diagnostics.millis,
    )?;
    Ok(())
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values.get(values.len() / 2).copied().unwrap_or(0.0)
}

fn run(args: &Args) -> Result<(), Box<dyn std::error::Error>> {
    let mut localizer = Localizer::load(args)?;
    if args.vio {
        return run_vio(args, &mut localizer);
    }
    if let Some(path) = &args.odometry {
        return run_odometry(args, &mut localizer, path);
    }
    let camera_dir = args
        .euroc_dir
        .join("mav0")
        .join(format!("cam{}", args.camera));
    let images = read_camera_manifest(&camera_dir)?
        .into_iter()
        .step_by(args.stride)
        .take(args.max_frames.unwrap_or(usize::MAX))
        .collect::<Vec<_>>();

    let mut tum = String::from("# timestamp tx ty tz qx qy qz qw\n");
    let mut csv = String::from(CSV_HEADER);
    let mut inliers = String::from(INLIERS_HEADER);
    let mut diagnostics = String::from(DIAGNOSTICS_HEADER);
    let mut latencies = Vec::with_capacity(images.len());
    let mut localized = 0_usize;
    for entry in &images {
        let attempt = localizer.localize(None, &read_camera_image(&entry.path)?, None, None)?;
        latencies.push(attempt.latency_ms);
        if let Some(world_from_imu) = &attempt.world_from_imu {
            tum.push_str(&tum_line(entry.timestamp_ns, world_from_imu));
            localized += 1;
        }
        csv_row(&mut csv, entry.timestamp_ns, &attempt, "-");
        inlier_rows(&mut inliers, entry.timestamp_ns, &attempt);
        diagnostics_row(
            &mut diagnostics,
            entry.timestamp_ns,
            &attempt,
            args.eval_mask_dir.as_deref(),
        )?;
    }

    fs::create_dir_all(&args.out_dir)?;
    fs::write(args.out_dir.join("localization.tum"), tum)?;
    fs::write(args.out_dir.join("per_frame.csv"), csv)?;
    if let Some(path) = &args.dump_inliers {
        fs::write(path, inliers)?;
    }
    if let Some(path) = &args.diagnostics {
        fs::write(path, diagnostics)?;
    }
    println!(
        "localized {localized}/{} images (median {:.1} ms/image) -> {}",
        images.len(),
        median(latencies),
        args.out_dir.display()
    );
    Ok(())
}

/// `--fusion-seed-s`: how closely an earlier fix must agree with the one the
/// correction starts from, under one odometry's motion between them.
const SEED_AGREEMENT_M: f64 = 0.10;
const SEED_AGREEMENT_PER_M: f64 = 0.10;
const SEED_AGREEMENT_DEG: f64 = 3.0;
/// With `--fusion`: a full fix is used if it lies within this of the
/// fusion's prediction (as `visloc_map_localize_node`).
const FUSION_GATE_M: f64 = 0.15;
const FUSION_GATE_DEG: f64 = 3.0;
/// With `--map-pose-needs-full`: a first full fix this close to the
/// fusion's weak start confirms it (see `fuse`).
const WEAK_START_CONFIRM_M: f64 = 0.30;

/// Odometry corrected into the map frame, frame by frame: the fixes, the
/// correction and every output file of `--vio` / `--odometry`.
struct CorrectedRun {
    correction: OdomCorrection,
    /// With `--fusion`: the fused map pose. It starts (and restarts) with
    /// the correction, then gates full fixes on its own prediction, as
    /// `visloc_map_localize_node` does.
    fusion: Option<MapFusion>,
    /// Full fixes the fusion rejected in a row (stamp, map pose, odometry
    /// poses); `fusion_restart_after` of them that move as one odometry did
    /// restart it. Fixes agree within `fusion_agreement_m`.
    fusion_rejected: Vec<(i64, SE3, Vec<Option<SE3>>)>,
    /// `--fusion-blind-masks` / `--fusion-drop-vio-after-gap-s`: the primary
    /// odometry (the VIO) is held out of the fusion on this frame
    /// (`MapFusion::hold_out`); the correction still follows it.
    fusion_without_primary: bool,
    /// Where the hold ends: put the held VIO edges back
    /// (`MapFusion::release` with `restore`), no fix having come meanwhile.
    fusion_restore_primary: bool,
    fusion_restart_after: usize,
    fusion_agreement_m: f64,
    /// With `--fusion-seed-s`: that span, and the full fixes within it of the
    /// newest (stamp, map pose, odometry poses).
    fusion_seed_ns: i64,
    recent_fixes: VecDeque<(i64, SE3, Vec<Option<SE3>>)>,
    /// Fixes the correction accepted or initialized from, and the newest.
    fixes_used: usize,
    /// With `--map-pose-needs-full`: whether a full fix has been used yet,
    /// and whether that is required before a map pose is written.
    full_fix_used: bool,
    map_pose_needs_full: bool,
    last_used_fix: Option<(i64, SE3)>,
    /// Localize every `localize_every`-th frame once the odometry has a map
    /// pose, every `initial_every`-th before, within `initial_window_ns` of
    /// the first frame or of the latest localization.
    localize_every: usize,
    initial_every: usize,
    initial_window_ns: i64,
    first_ns: Option<i64>,
    last_localized_ns: Option<i64>,
    /// How long / far after the correction's newest fix its prediction is
    /// used.
    fresh_s: f64,
    fresh_m: f64,
    stale_min_inliers: usize,
    /// `--init-min-inliers`: inliers a fix needs to help start the correction.
    init_min_inliers: usize,
    fixes_tum: String,
    map_tum: String,
    odometry_tum: String,
    csv: String,
    inliers: String,
    diagnostics: String,
    /// `--eval-mask-dir`.
    mask_dir: Option<PathBuf>,
    map_csv: String,
    latencies: Vec<f64>,
    attempts: usize,
    localized: usize,
    map_poses: usize,
    frames: usize,
    outcomes: std::collections::BTreeMap<&'static str, usize>,
    /// The last localization attempt's outcome (`outcome_name`, "-" for none).
    last_outcome: Option<&'static str>,
    started: Instant,
    /// With `--integrity-map-stddev-m`: one row per full fix with a
    /// covariance (`fix_nis.csv`).
    fix_nis: Option<String>,
    /// `--integrity-max-stddev-cm`.
    integrity_max_stddev_m: f64,
    /// `--consistency`, and its alarms.
    consistency: Option<ChiSquareCusum>,
    consistency_alarms: usize,
    /// With `--integrity-map-stddev-m`: the odometry's path length, its
    /// newest position, and the path length at the last fix the correction
    /// used (for `fix_nis.csv`).
    odom_path_m: f64,
    last_odom_position: Option<nalgebra::Vector3<f64>>,
    path_at_fix_m: f64,
}

impl CorrectedRun {
    fn new(args: &Args) -> Self {
        let header = "# timestamp tx ty tz qx qy qz qw\n";
        Self {
            correction: OdomCorrection::new({
                let defaults = OdomCorrectionConfig::default();
                OdomCorrectionConfig {
                    weak_gate_m: args.weak_gate_m,
                    weak_reset_after: args.weak_reset_after,
                    settle_gate_per_m: args.settle_gate_per_m,
                    init_fixes: args.init_fixes.unwrap_or(defaults.init_fixes),
                    init_fixes_weak: args.init_fixes.map_or(defaults.init_fixes_weak, |n| {
                        n.max(defaults.init_fixes_weak)
                    }),
                    reset_after: args.reset_after.unwrap_or(defaults.reset_after),
                    reset_speed_m_s: args.reset_speed_m_s,
                    speed_reset_after: args.speed_reset_after.unwrap_or(defaults.speed_reset_after),
                    init_min_travel_m: args.init_min_travel_m,
                    init_min_turn_deg: args.init_min_turn_deg,
                    init_warmup_s: args.init_warmup_s,
                    chi2_gate_probability: args.fix_chi2_gate,
                    chi2_offset_stddev_m: args
                        .fix_chi2_sigma
                        .map_or(defaults.chi2_offset_stddev_m, |s| s[0]),
                    chi2_drift_per_m: args
                        .fix_chi2_sigma
                        .map_or(defaults.chi2_drift_per_m, |s| s[1]),
                    chi2_offset_yaw_stddev_deg: args
                        .fix_chi2_sigma
                        .map_or(defaults.chi2_offset_yaw_stddev_deg, |s| s[2]),
                    chi2_yaw_drift_per_m_deg: args
                        .fix_chi2_sigma
                        .map_or(defaults.chi2_yaw_drift_per_m_deg, |s| s[3]),
                    ..defaults
                }
            }),
            fixes_used: 0,
            full_fix_used: false,
            map_pose_needs_full: args.map_pose_needs_full,
            last_used_fix: None,
            fusion_rejected: Vec::new(),
            fusion_without_primary: false,
            fusion_restore_primary: false,
            fusion_restart_after: args
                .reset_after
                .unwrap_or(OdomCorrectionConfig::default().reset_after)
                .max(2),
            fusion_agreement_m: OdomCorrectionConfig::default().agreement_m,
            fusion_seed_ns: (args.fusion_seed_s * 1e9) as i64,
            recent_fixes: VecDeque::new(),
            fusion: args.fusion.then(|| {
                let mut sources = Vec::new();
                if args.vio {
                    sources.push(OdometryNoise::VIO);
                }
                if args.odometry.is_some() {
                    sources.push(args.odometry_noise);
                }
                MapFusion::new(MapFusionConfig {
                    sources,
                    source_check_window_s: args.fusion_source_check_s,
                    adaptive_noise_window_s: args.fusion_adaptive_noise_s,
                    max_speed_m_s: args.fusion_max_speed,
                    ..MapFusionConfig::default()
                })
            }),
            localize_every: args.localize_every,
            initial_every: args.initial_localize_every,
            initial_window_ns: (args.initial_window_s * 1e9) as i64,
            first_ns: None,
            last_localized_ns: None,
            fresh_s: args.projection_fresh_s,
            fresh_m: args.projection_fresh_m,
            stale_min_inliers: args.stale_projection_min_inliers,
            init_min_inliers: args.init_min_inliers,
            fixes_tum: header.to_owned(),
            map_tum: header.to_owned(),
            odometry_tum: header.to_owned(),
            csv: String::from(CSV_HEADER),
            inliers: String::from(INLIERS_HEADER),
            diagnostics: String::from(DIAGNOSTICS_HEADER),
            mask_dir: args.eval_mask_dir.clone(),
            map_csv: String::from(
                "timestamp_ns,tx,ty,tz,qx,qy,qz,qw,seconds_since_fix,metres_since_fix\n",
            ),
            latencies: Vec::new(),
            attempts: 0,
            localized: 0,
            map_poses: 0,
            frames: 0,
            outcomes: std::collections::BTreeMap::new(),
            last_outcome: None,
            started: Instant::now(),
            fix_nis: args.integrity_map_stddev_m.map(|_| {
                "timestamp_ns,inliers,stddev_m,nis,threshold,correction,cusum,alarm,\
                 dx,dy,dz,dyaw_deg,travel_m,cxx,cyy,czz,cxy,cxz,cyz,cyaw\n"
                    .to_owned()
            }),
            integrity_max_stddev_m: args.integrity_max_stddev_m,
            consistency: args
                .consistency
                .then(|| ChiSquareCusum::new(ChiSquareCusumConfig::nis4())),
            consistency_alarms: 0,
            odom_path_m: 0.0,
            last_odom_position: None,
            path_at_fix_m: 0.0,
        }
    }

    /// Whether to localize the `index`-th frame, stamped `timestamp_ns`.
    /// Until the correction is set, its first fixes are what gives the
    /// odometry a map pose at all, so every `initial_every`-th frame is
    /// tried. After `initial_window_ns` without a localization (from the
    /// first frame, or the latest localization), the map likely does not
    /// cover the place, and every `localize_every`-th is tried until one
    /// localizes; once the correction is set, every `localize_every`-th.
    fn localizes(&self, index: usize, timestamp_ns: i64) -> bool {
        let since = self
            .last_localized_ns
            .or(self.first_ns)
            .map_or(0, |start_ns| timestamp_ns - start_ns);
        let every = if self.correction.is_set() || since > self.initial_window_ns {
            self.localize_every
        } else {
            self.initial_every
        };
        index.is_multiple_of(every)
    }

    /// One frame: the odometry's IMU pose and, on a frame to localize, its
    /// image.
    /// Whether map poses are written: always, but with
    /// `--map-pose-needs-full` only once a full fix has been used. The map
    /// pose still steers the localization before.
    fn publishing(&self) -> bool {
        !self.map_pose_needs_full || self.full_fix_used
    }

    /// The map pose of the IMU now: the fusion's with `--fusion` once it has
    /// one, else the correction's.
    fn map_pose(&self, odom_from_imu: Option<&SE3>, sources: &[Option<SE3>]) -> Option<SE3> {
        // The fusion's pose once it has one; until then (it starts on a full
        // fix) the correction's, as `visloc_map_localize_node` publishes.
        match &self.fusion {
            Some(fusion) if fusion.is_set() => fusion.map_from_body(sources),
            _ => self.correction.map_from_body(odom_from_imu?),
        }
    }

    /// One frame: each odometry source's IMU pose (`sources`; the first,
    /// the primary, is the one the correction follows) and, on a frame to
    /// localize, its image.
    fn frame(
        &mut self,
        localizer: &mut Localizer,
        timestamp_ns: i64,
        sources: &[Option<SE3>],
        image: Option<&RawU16Image>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.frames += 1;
        self.first_ns.get_or_insert(timestamp_ns);
        let primary = sources.first().cloned().flatten();
        if let Some(fusion) = &mut self.fusion {
            if self.fusion_without_primary && sources.len() > 1 {
                fusion.hold_out(0);
            } else if fusion.held_out().first().copied().unwrap_or(false) {
                fusion.release(0, self.fusion_restore_primary);
            }
            fusion.observe(timestamp_ns, sources);
        }
        let Some(odom_from_imu) = primary.as_ref() else {
            return self.frame_without_primary(localizer, timestamp_ns, sources, image);
        };
        self.odometry_tum
            .push_str(&tum_line(timestamp_ns, odom_from_imu));
        self.correction
            .observe_odometry(timestamp_ns, odom_from_imu);
        if self.fix_nis.is_some() {
            if let Some(previous) = self.last_odom_position {
                self.odom_path_m += (odom_from_imu.translation - previous).norm();
            }
            self.last_odom_position = Some(odom_from_imu.translation);
        }
        // The correction as it stands before this image's fix predicts its pose,
        // while its newest fix is recent: after a long gap, a drifted
        // prediction can steer the projection search to a wrong pose that
        // agrees with it. With --stale-projection-min-inliers, an older one
        // is tried too, and must give that many inliers.
        let fresh = self
            .correction
            .last_fix()
            .is_some_and(|(fix_ns, fix_position)| {
                (timestamp_ns - fix_ns) as f64 * 1e-9 <= self.fresh_s
                    && (odom_from_imu.translation - fix_position).norm() <= self.fresh_m
            });
        let stale_min_inliers =
            (!fresh && self.stale_min_inliers > 0).then_some(self.stale_min_inliers);
        let predicted = (fresh || stale_min_inliers.is_some())
            .then(|| self.map_pose(Some(odom_from_imu), sources))
            .flatten();
        if let Some(image) = image {
            let attempt = localizer.localize(
                Some(timestamp_ns),
                image,
                predicted.as_ref(),
                stale_min_inliers,
            )?;
            self.attempts += 1;
            self.latencies.push(attempt.latency_ms);
            // --init-min-inliers: until the correction is set, a fix with
            // fewer inliers neither starts it nor counts toward starting it.
            let held_back =
                !self.correction.is_set() && attempt.result.inlier_count < self.init_min_inliers;
            let outcome = match (&attempt.world_from_imu, &attempt.weak_world_from_imu) {
                (Some(map_from_imu), _) if held_back => {
                    self.localized += 1;
                    self.last_localized_ns = Some(timestamp_ns);
                    self.fixes_tum
                        .push_str(&tum_line(timestamp_ns, map_from_imu));
                    "held-back"
                }
                (None, Some(_)) if held_back => "weak-held-back",
                (Some(_), _)
                    if self.integrity_max_stddev_m > 0.0
                        && attempt.integrity.as_ref().is_none_or(|integrity| {
                            integrity.position_stddev_m.is_nan()
                                || integrity.position_stddev_m > self.integrity_max_stddev_m
                        }) =>
                {
                    self.localized += 1;
                    "integrity-rejected"
                }
                (Some(map_from_imu), _) => {
                    self.localized += 1;
                    self.last_localized_ns = Some(timestamp_ns);
                    self.fixes_tum
                        .push_str(&tum_line(timestamp_ns, map_from_imu));
                    let score = attempt.result.inlier_count as f64;
                    let predicted = self
                        .fix_nis
                        .as_ref()
                        .and_then(|_| self.correction.map_from_body(odom_from_imu));
                    let outcome = match &attempt.integrity {
                        Some(integrity) => self.correction.add_fix_with_covariance(
                            timestamp_ns,
                            map_from_imu,
                            odom_from_imu,
                            score,
                            &integrity.covariance,
                        ),
                        None => self.correction.add_scored_fix(
                            timestamp_ns,
                            map_from_imu,
                            odom_from_imu,
                            score,
                        ),
                    };
                    self.check_consistency(
                        timestamp_ns,
                        &attempt,
                        outcome,
                        predicted.as_ref().map(|p| (p, map_from_imu, odom_from_imu)),
                    );
                    self.fuse(timestamp_ns, map_from_imu, sources, outcome, false);
                    outcome_name(outcome)
                }
                (None, Some(map_from_imu)) => {
                    self.last_localized_ns = Some(timestamp_ns);
                    let outcome = self.correction.add_scored_weak_fix(
                        timestamp_ns,
                        map_from_imu,
                        odom_from_imu,
                        attempt.result.inlier_count as f64,
                    );
                    self.fuse(timestamp_ns, map_from_imu, sources, outcome, true);
                    match outcome {
                        FixOutcome::Pending => "weak-pending",
                        FixOutcome::Initialized => "weak-initialized",
                        FixOutcome::Accepted => "weak-accepted",
                        FixOutcome::Reset => "weak-reset",
                        _ => "weak-unused",
                    }
                }
                (None, None) => "-",
            };
            *self.outcomes.entry(outcome).or_default() += 1;
            self.last_outcome = Some(outcome);
            csv_row(&mut self.csv, timestamp_ns, &attempt, outcome);
            inlier_rows(&mut self.inliers, timestamp_ns, &attempt);
            diagnostics_row(
                &mut self.diagnostics,
                timestamp_ns,
                &attempt,
                self.mask_dir.as_deref(),
            )?;
        }
        if let (Some(map_from_imu), Some((fix_ns, fix_position)), true) = (
            self.map_pose(Some(odom_from_imu), sources),
            self.correction.last_fix(),
            self.publishing(),
        ) {
            self.map_tum
                .push_str(&tum_line(timestamp_ns, &map_from_imu));
            let (t, q) = (map_from_imu.translation, map_from_imu.rotation.quaternion());
            writeln!(
                self.map_csv,
                "{timestamp_ns},{:.9},{:.9},{:.9},{:.9},{:.9},{:.9},{:.9},{:.3},{:.3}",
                t.x,
                t.y,
                t.z,
                q.i,
                q.j,
                q.k,
                q.w,
                (timestamp_ns - fix_ns) as f64 * 1e-9,
                (odom_from_imu.translation - fix_position).norm(),
            )?;
            self.map_poses += 1;
        }
        Ok(())
    }

    /// With `--integrity-map-stddev-m`: logs a full fix's NIS against the
    /// correction's prediction and, with `--consistency`, runs the CUSUM on
    /// it (restarted when the correction starts over), as
    /// `visloc_map_localize_node` does with `consistency`.
    /// `innovation`: the correction's prediction of the fix, the fix, and
    /// the odometry pose at it.
    fn check_consistency(
        &mut self,
        timestamp_ns: i64,
        attempt: &Attempt,
        outcome: FixOutcome,
        innovation: Option<(&SE3, &SE3, &SE3)>,
    ) {
        let travel_m = self.odom_path_m - self.path_at_fix_m;
        if !matches!(outcome, FixOutcome::Rejected | FixOutcome::Pending) {
            self.path_at_fix_m = self.odom_path_m;
        }
        let Some(rows) = self.fix_nis.as_mut() else {
            return;
        };
        let nis = self
            .correction
            .last_nis()
            .filter(|nis| nis.timestamp_ns == timestamp_ns);
        let mut alarm = false;
        if let Some(cusum) = self.consistency.as_mut() {
            if matches!(outcome, FixOutcome::Initialized | FixOutcome::Reset) {
                cusum.reset();
            } else if let Some(nis) = nis {
                alarm = cusum.update(nis.nis);
            }
        }
        if alarm {
            self.consistency_alarms += 1;
            eprintln!(
                "consistency: fixes inconsistent with the correction at {:.2} s",
                timestamp_ns as f64 * 1e-9
            );
        }
        let _ = write!(
            rows,
            "{timestamp_ns},{},{},{},{},{},{},{}",
            attempt.result.inlier_count,
            attempt
                .integrity
                .as_ref()
                .map_or(String::new(), |i| format!("{:.5}", i.position_stddev_m)),
            nis.map_or(String::new(), |n| format!("{:.4}", n.nis)),
            nis.map_or(String::new(), |n| format!("{:.3}", n.threshold)),
            outcome_name(outcome),
            self.consistency
                .as_ref()
                .map_or(String::new(), |c| format!("{:.3}", c.statistic())),
            u8::from(alarm),
        );
        let innovation = innovation.map(|(predicted, fix, odom)| {
            let d = fix.translation - predicted.translation;
            // The yaw of map_from_odom, as the correction takes it.
            let yaw = |pose: &SE3| {
                let m = (pose.rotation * odom.rotation.inverse()).to_rotation_matrix();
                m[(1, 0)].atan2(m[(0, 0)])
            };
            let dyaw = (yaw(fix) - yaw(predicted) + std::f64::consts::PI)
                .rem_euclid(std::f64::consts::TAU)
                - std::f64::consts::PI;
            format!("{:.5},{:.5},{:.5},{:.4}", d.x, d.y, d.z, dyaw.to_degrees())
        });
        let covariance = attempt.integrity.as_ref().map(|i| {
            let c = &i.covariance;
            format!(
                "{:.4e},{:.4e},{:.4e},{:.4e},{:.4e},{:.4e},{:.4e}",
                c[(0, 0)],
                c[(1, 1)],
                c[(2, 2)],
                c[(0, 1)],
                c[(0, 2)],
                c[(1, 2)],
                c[(5, 5)]
            )
        });
        let _ = writeln!(
            rows,
            ",{},{travel_m:.3},{}",
            innovation.unwrap_or_else(|| ",,,".into()),
            covariance.unwrap_or_else(|| ",,,,,,".into())
        );
    }

    /// Passes a full fix on to the fusion, as `visloc_map_localize_node`
    /// does. The fusion starts (and restarts) when the correction does, from
    /// this fix and, with `--fusion-seed-s`, the earlier ones that agree with
    /// it under some odometry. Once running, it takes a fix within 15 cm and
    /// 3 deg of its own prediction, not the correction's verdict, which a
    /// runaway first odometry turns against good fixes. Rejected fixes that
    /// move as one odometry did restart it. Weak fixes stay out, but for one
    /// that starts or restarts the correction.
    fn fuse(
        &mut self,
        timestamp_ns: i64,
        map_from_imu: &SE3,
        sources: &[Option<SE3>],
        outcome: FixOutcome,
        weak: bool,
    ) {
        if matches!(
            outcome,
            FixOutcome::Initialized | FixOutcome::Reset | FixOutcome::Accepted
        ) {
            self.fixes_used += 1;
            self.last_used_fix = Some((timestamp_ns, map_from_imu.clone()));
            self.full_fix_used |= !weak;
        }
        // A weak fix that starts (or restarts) the correction starts the
        // fusion too, so that a runaway odometry can be left out from the
        // first map pose on; other weak fixes stay out of it.
        if weak && !matches!(outcome, FixOutcome::Initialized | FixOutcome::Reset) {
            return;
        }
        let Some(fusion) = &mut self.fusion else {
            return;
        };
        if self.fusion_seed_ns > 0 && !weak {
            self.recent_fixes
                .retain(|(stamp, _, _)| timestamp_ns - stamp <= self.fusion_seed_ns);
            self.recent_fixes
                .push_back((timestamp_ns, map_from_imu.clone(), sources.to_vec()));
        }
        if matches!(outcome, FixOutcome::Initialized | FixOutcome::Reset)
            || (!fusion.is_set() && outcome == FixOutcome::Accepted)
        {
            fusion.reset();
            // The earlier fixes that agree with this one under some odometry,
            // oldest first, then this one.
            for (stamp, fix, fix_sources) in &self.recent_fixes {
                if *stamp < timestamp_ns
                    && fixes_agree_under_a_source(
                        fix,
                        fix_sources,
                        map_from_imu,
                        sources,
                        SEED_AGREEMENT_M,
                        SEED_AGREEMENT_PER_M,
                        SEED_AGREEMENT_DEG,
                    )
                {
                    fusion.add_fix(*stamp, fix, fix_sources);
                }
            }
            fusion.add_fix(timestamp_ns, map_from_imu, sources);
            self.fusion_rejected.clear();
        } else if fusion.is_set() || self.correction.map_from_odom().is_some() {
            let close = fusion.map_from_body(sources).is_some_and(|p| {
                (p.translation - map_from_imu.translation).norm() <= FUSION_GATE_M
                    && p.rotation.angle_to(&map_from_imu.rotation) <= FUSION_GATE_DEG.to_radians()
            });
            // With --map-pose-needs-full, before any full fix: the fusion
            // stands on a weak start only. A full fix near it (within
            // WEAK_START_CONFIRM_M) confirms that start from independent
            // evidence; the fusion moves onto the full fix and map poses
            // begin, without waiting for three agreeing full fixes.
            let confirms_weak_start = self.map_pose_needs_full
                && !self.full_fix_used
                && fusion.map_from_body(sources).is_some_and(|p| {
                    (p.translation - map_from_imu.translation).norm() <= WEAK_START_CONFIRM_M
                        && p.rotation.angle_to(&map_from_imu.rotation)
                            <= (2.0 * FUSION_GATE_DEG).to_radians()
                });
            if close {
                fusion.add_fix(timestamp_ns, map_from_imu, sources);
                self.fusion_rejected.clear();
                self.full_fix_used = true;
            } else if confirms_weak_start {
                fusion.reset();
                fusion.add_fix(timestamp_ns, map_from_imu, sources);
                self.fusion_rejected.clear();
                self.full_fix_used = true;
            } else {
                let needed = self.fusion_restart_after;
                self.fusion_rejected
                    .push((timestamp_ns, map_from_imu.clone(), sources.to_vec()));
                if self.fusion_rejected.len() > needed {
                    self.fusion_rejected
                        .drain(..self.fusion_rejected.len() - needed);
                }
                if self.fusion_rejected.len() == needed
                    && fixes_move_as_one_source(
                        &self.fusion_rejected,
                        self.fusion_agreement_m,
                        FUSION_GATE_DEG,
                    )
                {
                    fusion.reset();
                    for (stamp, fix, fix_sources) in self.fusion_rejected.drain(..) {
                        fusion.add_fix(stamp, &fix, &fix_sources);
                    }
                    self.full_fix_used = true;
                }
            }
        }
    }

    /// A frame without the primary odometry (a VIO outage, `--drop-vio-s`):
    /// the fusion carries the map pose on the other sources, and a fix is
    /// used if it lies within 15 cm and 3 deg of the fusion's prediction.
    fn frame_without_primary(
        &mut self,
        localizer: &mut Localizer,
        timestamp_ns: i64,
        sources: &[Option<SE3>],
        image: Option<&RawU16Image>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let predicted = self.map_pose(None, sources);
        if let (Some(image), Some(prediction)) = (image, predicted.as_ref()) {
            let attempt = localizer.localize(Some(timestamp_ns), image, Some(prediction), None)?;
            self.attempts += 1;
            self.latencies.push(attempt.latency_ms);
            let mut outcome = "-";
            if let Some(map_from_imu) = &attempt.world_from_imu {
                self.localized += 1;
                self.last_localized_ns = Some(timestamp_ns);
                self.fixes_tum
                    .push_str(&tum_line(timestamp_ns, map_from_imu));
                let close = (map_from_imu.translation - prediction.translation).norm() < 0.15
                    && map_from_imu.rotation.angle_to(&prediction.rotation) < 3f64.to_radians();
                outcome = if close {
                    if let Some(fusion) = &mut self.fusion {
                        fusion.add_fix(timestamp_ns, map_from_imu, sources);
                    }
                    "accepted-no-primary"
                } else {
                    "rejected-no-primary"
                };
            }
            *self.outcomes.entry(outcome).or_default() += 1;
            self.last_outcome = Some(outcome);
            csv_row(&mut self.csv, timestamp_ns, &attempt, outcome);
            diagnostics_row(
                &mut self.diagnostics,
                timestamp_ns,
                &attempt,
                self.mask_dir.as_deref(),
            )?;
        }
        if let (Some(map_from_imu), true) = (self.map_pose(None, sources), self.publishing()) {
            self.map_tum
                .push_str(&tum_line(timestamp_ns, &map_from_imu));
            self.map_poses += 1;
        }
        Ok(())
    }

    /// Writes the outputs; the odometry's own trajectory goes to
    /// `odometry_file`.
    fn finish(self, args: &Args, odometry_file: &str) -> Result<(), Box<dyn std::error::Error>> {
        let wall_s = self.started.elapsed().as_secs_f64();
        if let Some(fusion) = self
            .fusion
            .as_ref()
            .filter(|f| f.config().source_check_window_s > 0.0)
        {
            eprintln!(
                "fusion source check: edges left out per source {:?}",
                fusion.excluded_edges()
            );
        }
        if let Some(fusion) = self
            .fusion
            .as_ref()
            .filter(|f| f.config().adaptive_noise_window_s > 0.0)
        {
            eprintln!(
                "fusion measured drift per source (per metre: position, yaw deg): {:?}",
                fusion.measured_drift()
            );
        }
        fs::create_dir_all(&args.out_dir)?;
        fs::write(args.out_dir.join("localization.tum"), self.fixes_tum)?;
        fs::write(args.out_dir.join("trajectory_map.tum"), self.map_tum)?;
        fs::write(args.out_dir.join("trajectory_map.csv"), self.map_csv)?;
        fs::write(args.out_dir.join(odometry_file), self.odometry_tum)?;
        fs::write(args.out_dir.join("per_frame.csv"), self.csv)?;
        if let Some(path) = &args.dump_inliers {
            fs::write(path, self.inliers)?;
        }
        if let Some(path) = &args.diagnostics {
            fs::write(path, self.diagnostics)?;
        }
        if let Some(rows) = &self.fix_nis {
            fs::write(args.out_dir.join("fix_nis.csv"), rows)?;
        }
        if self.consistency.is_some() {
            println!("consistency alarms {}", self.consistency_alarms);
        }
        println!(
            "frames {}, localized {}/{} attempts (median {:.1} ms), map poses {}/{} frames, \
             fixes {:?}, {wall_s:.1} s -> {}",
            self.frames,
            self.localized,
            self.attempts,
            median(self.latencies),
            self.map_poses,
            self.frames,
            self.outcomes,
            args.out_dir.display()
        );
        Ok(())
    }
}

/// Runs the Basalt VIO on every frame and corrects it into the map frame with
/// the fixes from every `--localize-every`-th frame (every
/// `--initial-localize-every`-th until the odometry has a map pose).
const VIO_HEALTH_HEADER: &str = "timestamp_ns,connected,unconnected,landmarks,keyframe,\
     correction_m,correction_deg,correction_m_s,gyro_bias_rad_s,accel_bias_m_s2,\
     accel_bias_x,accel_bias_y,accel_bias_z,velocity_x,velocity_y,velocity_z\n";

/// One `--vio-health` row: what the window optimization did to the newest
/// frame's IMU-propagated state.
fn vio_health_row(
    rows: &mut String,
    timestamp_ns: i64,
    output: &visloc_basalt::vio::EstimatorOutput,
) {
    let predicted = &output.state_trace.predicted_state;
    let solved = &output.state_trace.post_opt_state;
    let position = (solved.imu_to_world.translation - predicted.imu_to_world.translation).norm();
    let rotation = predicted
        .imu_to_world
        .rotation
        .angle_to(&solved.imu_to_world.rotation)
        .to_degrees();
    let velocity = (solved.velocity_world_m_s - predicted.velocity_world_m_s).norm();
    let _ = writeln!(
        rows,
        "{timestamp_ns},{},{},{},{},{position:.6},{rotation:.5},{velocity:.5},{:.6},{:.5},\
         {:.5},{:.5},{:.5},{:.4},{:.4},{:.4}",
        output.connected_cam0,
        output.unconnected_cam0,
        output.window.landmark_count,
        u8::from(output.is_keyframe),
        solved.gyro_bias_rad_s.norm(),
        solved.accel_bias_m_s2.norm(),
        solved.accel_bias_m_s2.x,
        solved.accel_bias_m_s2.y,
        solved.accel_bias_m_s2.z,
        solved.velocity_world_m_s.x,
        solved.velocity_world_m_s.y,
        solved.velocity_world_m_s.z,
    );
}

fn run_vio(args: &Args, localizer: &mut Localizer) -> Result<(), Box<dyn std::error::Error>> {
    let calibration = args.calibration.as_ref().expect("checked by Args::parse");
    let config = args.config.as_ref().expect("checked by Args::parse");
    let dataset = if args.mono {
        EurocSensorDataset::open_monocular(&args.euroc_dir, calibration, config)?
    } else {
        EurocSensorDataset::open(&args.euroc_dir, calibration, config)?
    };
    let mut adapter =
        BasaltVioEstimatorAdapter::from_config(dataset.calibration(), dataset.config())?;
    adapter.estimator.set_lean_marg_data(true);
    let mut vio_health = args
        .vio_health
        .as_ref()
        .map(|_| VIO_HEALTH_HEADER.to_owned());
    if let Some(path) = &args.object_boxes {
        let boxes = visloc_basalt::dynamic_objects::read_object_boxes_csv(path)?;
        eprintln!(
            "object boxes: {} frames from {}",
            boxes.len(),
            path.display()
        );
        adapter
            .estimator
            .set_object_boxes(boxes, Default::default());
    }
    // --fusion-blind-masks: each masked frame's coverage, by timestamp.
    let mut mask_coverage = std::collections::BTreeMap::new();
    if let Some(dir) = &args.fusion_blind_masks {
        mask_coverage =
            visloc_basalt::dynamic_objects::read_object_masks_dir(dir, args.object_mask_dilate_px)?
                .iter()
                .map(|(t, mask)| (*t, mask.coverage()))
                .collect();
    }
    if let Some(dir) = &args.object_masks {
        let masks =
            visloc_basalt::dynamic_objects::read_object_masks_dir(dir, args.object_mask_dilate_px)?;
        eprintln!(
            "object masks: {} frames from {}",
            masks.len(),
            dir.display()
        );
        adapter.estimator.set_object_masks(masks);
    }
    let mut blind_until_ns = i64::MIN;
    let mut hold_since_ns: Option<i64> = None;
    let mut restored_holds = 0usize;
    let mut blind_frames = 0_usize;
    if let Some(params) = args.moving_tracks {
        adapter.estimator.set_moving_track_filter(params);
    }
    let frames = args
        .max_frames
        .unwrap_or(usize::MAX)
        .min(dataset.frame_count());

    // With --fusion --odometry: the external odometry as a second source.
    let odometry = args
        .odometry
        .as_ref()
        .map(|path| read_tum_ns(path))
        .transpose()?;
    let body_from_imu = args
        .imu_from_body
        .as_ref()
        .map_or_else(SE3::identity, SE3::inverse);
    let mut first_ns = None;

    let mut run = CorrectedRun::new(args);
    let mut static_hold = args
        .vio_static_hold
        .then(visloc_basalt::vio::StaticHold::default);
    let mut rejected_in_a_row = 0usize;
    let mut restart_vio = false;
    for index in 0..frames {
        let mut frame = dataset.frame(index)?;
        let timestamp_ns = frame.timestamp_ns;
        if restart_vio {
            // Map recovery: a fresh estimator, levelled by this frame's last
            // IMU sample.
            restart_vio = false;
            adapter =
                BasaltVioEstimatorAdapter::from_config(dataset.calibration(), dataset.config())?;
            adapter.estimator.set_lean_marg_data(true);
            frame.initialization_imu = frame.imu.last().copied();
        }
        let held = match static_hold.as_mut() {
            Some(hold) => {
                let was_holding = hold.moved_at_ns().is_none();
                let held = hold.observe(&frame.imu);
                if was_holding && !held {
                    let since_s = (timestamp_ns - first_ns.unwrap_or(timestamp_ns)) as f64 * 1e-9;
                    eprintln!("static hold: motion at {since_s:.2} s");
                }
                held
            }
            None => false,
        };
        let frame_imu_gyro_mean = if frame.imu.is_empty() {
            Vector3::zeros()
        } else {
            frame
                .imu
                .iter()
                .map(|sample| sample.gyro_rad_s)
                .sum::<Vector3<f64>>()
                / frame.imu.len() as f64
        };
        let image = if run.localizes(index, timestamp_ns) {
            let image = match args.camera {
                0 => Some(&frame.cam0),
                _ => frame.cam1.as_ref(),
            }
            .ok_or("this frame has no image for --camera")?;
            Some(image.clone())
        } else {
            None
        };
        let (odom_from_imu, gyro_bias) = {
            let output = adapter.process_without_marg_data_no_trace(frame)?;
            if let Some(rows) = vio_health.as_mut() {
                vio_health_row(rows, timestamp_ns, &output.estimator);
            }
            (
                output.estimator.state.imu_to_world.clone(),
                output.estimator.state.gyro_bias_rad_s,
            )
        };
        let since_s = (timestamp_ns - *first_ns.get_or_insert(timestamp_ns)) as f64 * 1e-9;
        if mask_coverage
            .get(&timestamp_ns)
            .is_some_and(|&coverage| coverage >= args.fusion_blind_coverage)
        {
            blind_until_ns = timestamp_ns + (args.fusion_blind_hold_s * 1e9) as i64;
        }
        // Only once the fusion runs: dropping the VIO before the first map
        // pose would hold the start back.
        // Not for longer than the cap: a long gap is more likely the map's
        // end, where the VIO drifts less than wheels, than people.
        let fix_gap = args.fusion_drop_vio_after_gap_s > 0.0
            && run.last_used_fix.as_ref().is_some_and(|(fix_ns, _)| {
                let gap_s = (timestamp_ns - fix_ns) as f64 * 1e-9;
                gap_s > args.fusion_drop_vio_after_gap_s
                    && gap_s <= args.fusion_drop_vio_after_gap_s + args.fusion_drop_vio_max_s
            });
        // Never hand the pose to wheels the source check caught lying: with
        // them suspect, a fix gap is as likely their doing (a prediction
        // that rejects right fixes) as the camera's.
        let blind = (timestamp_ns <= blind_until_ns || fix_gap)
            && run.fusion.as_ref().is_some_and(|fusion| {
                fusion.is_set() && !fusion.suspect_sources().get(1).copied().unwrap_or(false)
            });
        blind_frames += usize::from(blind);
        // Where the hold ends with no fix since it began (the cap, or the
        // wheels turned suspect), the guess was wrong: the VIO was not
        // blind, so its held edges go back in.
        if blind {
            hold_since_ns.get_or_insert(timestamp_ns);
        } else if let Some(since_ns) = hold_since_ns.take() {
            let fix_since = run
                .last_used_fix
                .as_ref()
                .is_some_and(|(fix_ns, _)| *fix_ns >= since_ns);
            run.fusion_restore_primary = !fix_since;
            restored_holds += usize::from(!fix_since);
        }
        run.fusion_without_primary = blind;
        let vio = match args.drop_vio_s {
            Some((start, end)) if (start..end).contains(&since_s) => None,
            _ => Some(odom_from_imu),
        };
        let mut sources = vec![vio];
        if let (Some(odometry), true) = (&odometry, args.fusion) {
            sources.push(
                interpolate_pose(odometry, timestamp_ns)
                    .map(|odom_from_body| odom_from_body.compose(&body_from_imu)),
            );
        }
        let fixes_before = run.fixes_used;
        run.last_outcome = None;
        run.frame(localizer, timestamp_ns, &sources, image.as_ref())?;
        if args.vio_recover > 0 {
            match run.last_outcome {
                Some("rejected") => rejected_in_a_row += 1,
                Some("accepted" | "initialized" | "reset" | "weak-reset" | "pending") => {
                    rejected_in_a_row = 0
                }
                _ => {}
            }
            if rejected_in_a_row >= args.vio_recover {
                eprintln!(
                    "VIO recovery at {since_s:.2} s: {rejected_in_a_row} fixes rejected in a row"
                );
                rejected_in_a_row = 0;
                restart_vio = true;
                run.correction = OdomCorrection::new(run.correction.config().clone());
            }
        }
        let frame_id = adapter
            .estimator
            .active_frames()
            .into_iter()
            .find(|(_, stamp)| *stamp == timestamp_ns)
            .map(|(frame_id, _)| frame_id);
        if let (true, Some(frame_id)) = (args.vio_map_prior, frame_id) {
            // A fix the correction just used: the IMU pose it implies in the
            // VIO's frame, through the correction as it stands.
            if let (true, Some((_, map_from_imu)), Some(map_from_odom)) = (
                run.fixes_used > fixes_before,
                run.last_used_fix.as_ref(),
                run.correction.map_from_odom(),
            ) {
                adapter.estimator.add_external_factor(ExternalFactor {
                    frame_id,
                    measurement: ExternalMeasurement::PosePrior {
                        world_from_imu: map_from_odom.inverse().compose(map_from_imu),
                        sqrt_information: map_prior_information(args.map_prior_sigma.unwrap_or(
                            if args.mono && !args.vio_wheel_velocity {
                                (0.03, 1.0, 0.0)
                            } else {
                                (0.03, 1.0, 1.0)
                            },
                        )),
                        huber: 2.0,
                    },
                });
            }
        }
        if let (Some(hold), true, Some(frame_id)) = (&static_hold, held, frame_id) {
            adapter.estimator.add_external_factor(hold.factor(frame_id));
        }
        if let (true, Some(frame_id), Some(odometry)) =
            (args.vio_wheel_velocity, frame_id, odometry.as_ref())
        {
            if let Some(body_velocity) = body_velocity(odometry, timestamp_ns, 0.05) {
                let imu_angular_velocity = frame_imu_gyro_mean - gyro_bias;
                let imu_from_body = body_from_imu.inverse();
                let sigma = |v: f64| 1.0 / (0.02 + 0.02 * v.abs());
                adapter.estimator.add_external_factor(ExternalFactor {
                    frame_id,
                    measurement: ExternalMeasurement::BodyVelocity {
                        imu_from_body,
                        imu_angular_velocity,
                        body_velocity,
                        sqrt_information: Vector3::new(
                            sigma(body_velocity.x),
                            sigma(body_velocity.x),
                            sigma(body_velocity.x),
                        ),
                    },
                });
            }
        }
    }
    if let Some(stats) = adapter.estimator.dynamic_object_stats() {
        eprintln!(
            "object boxes: {} frames with boxes, {} boxes, {} moving, {} undecided, \
             {} observations dropped",
            stats.frames_with_boxes,
            stats.boxes,
            stats.moving_boxes,
            stats.undecided_boxes,
            stats.dropped_observations
        );
    }
    if args.fusion_blind_masks.is_some() || args.fusion_drop_vio_after_gap_s > 0.0 {
        eprintln!(
            "fusion blind: VIO left out of the fusion on {blind_frames} frames, \
             {restored_holds} holds put back (no fix came)"
        );
    }
    if let Some(stats) = adapter.estimator.object_mask_stats() {
        eprintln!(
            "object masks: {} frames with a mask, mean coverage {:.0}%, {} observations dropped",
            stats.frames_with_mask,
            100.0 * stats.coverage_sum / stats.frames_with_mask.max(1) as f64,
            stats.dropped_observations
        );
    }
    if let (Some(path), Some(rows)) = (&args.vio_health, vio_health) {
        fs::write(path, rows)?;
    }
    run.finish(args, "trajectory_vio.tum")
}

/// Corrects an external odometry (`--odometry`, e.g. a robot's wheel
/// odometry) into the map frame instead of the VIO: each camera image takes the
/// odometry pose interpolated at its stamp, and every `--localize-every`-th
/// image is localized (every `--initial-localize-every`-th until the odometry
/// has a map pose).
fn run_odometry(
    args: &Args,
    localizer: &mut Localizer,
    path: &std::path::Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let odometry = read_tum_ns(path)?;
    let body_from_imu = args
        .imu_from_body
        .as_ref()
        .map_or_else(SE3::identity, SE3::inverse);
    let camera_dir = args
        .euroc_dir
        .join("mav0")
        .join(format!("cam{}", args.camera));
    let images = read_camera_manifest(&camera_dir)?
        .into_iter()
        .take(args.max_frames.unwrap_or(usize::MAX))
        .collect::<Vec<_>>();

    let mut run = CorrectedRun::new(args);
    for (index, entry) in images.iter().enumerate() {
        let Some(odom_from_body) = interpolate_pose(&odometry, entry.timestamp_ns) else {
            continue;
        };
        let odom_from_imu = odom_from_body.compose(&body_from_imu);
        let image = run
            .localizes(index, entry.timestamp_ns)
            .then(|| read_camera_image(&entry.path))
            .transpose()?;
        run.frame(
            localizer,
            entry.timestamp_ns,
            &[Some(odom_from_imu)],
            image.as_ref(),
        )?;
    }
    run.finish(args, "trajectory_odometry.tum")
}

/// A TUM trajectory (`timestamp tx ty tz qx qy qz qw`, seconds) with exact
/// nanosecond stamps.
fn read_tum_ns(path: &std::path::Path) -> Result<Vec<(i64, SE3)>, Box<dyn std::error::Error>> {
    let mut poses = Vec::new();
    for (line_index, line) in fs::read_to_string(path)?.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split_whitespace().collect();
        let bad = || format!("{}:{}: expected a TUM pose", path.display(), line_index + 1);
        if fields.len() < 8 {
            return Err(bad().into());
        }
        let (seconds, fraction) = fields[0].split_once('.').unwrap_or((fields[0], ""));
        let fraction = format!("{fraction:0<9}");
        let timestamp_ns = seconds.parse::<i64>().map_err(|_| bad())? * 1_000_000_000
            + fraction[..9].parse::<i64>().map_err(|_| bad())?;
        let values = fields[1..8]
            .iter()
            .map(|field| field.parse::<f64>().map_err(|_| bad()))
            .collect::<Result<Vec<_>, _>>()?;
        let rotation = UnitQuaternion::from_quaternion(Quaternion::new(
            values[6], values[3], values[4], values[5],
        ));
        poses.push((
            timestamp_ns,
            SE3::new(rotation, Vector3::new(values[0], values[1], values[2])),
        ));
    }
    poses.sort_by_key(|(timestamp_ns, _)| *timestamp_ns);
    Ok(poses)
}

/// Square-root information of a map pose prior on `world_from_imu`, on
/// Basalt's chart (position, then a left rotation increment in the world
/// frame): `sigma` is position (m), yaw and roll/pitch (deg). The rotation
/// rows are the world axes, so yaw is the z row and roll/pitch x and y.
fn map_prior_information(sigma: (f64, f64, f64)) -> Vector6<f64> {
    let (m, yaw, tilt) = sigma;
    let tilt = if tilt > 0.0 {
        1.0 / tilt.to_radians()
    } else {
        0.0
    };
    Vector6::new(
        1.0 / m,
        1.0 / m,
        1.0 / m,
        tilt,
        tilt,
        1.0 / yaw.to_radians(),
    )
}

/// A body's velocity in its own frame at `timestamp_ns`, from its poses
/// `half_window_s` before and after (central difference).
fn body_velocity(
    poses: &[(i64, SE3)],
    timestamp_ns: i64,
    half_window_s: f64,
) -> Option<Vector3<f64>> {
    let half_ns = (half_window_s * 1e9) as i64;
    let before = interpolate_pose(poses, timestamp_ns - half_ns)?;
    let after = interpolate_pose(poses, timestamp_ns + half_ns)?;
    let now = interpolate_pose(poses, timestamp_ns)?;
    let world_velocity = (after.translation - before.translation) / (2.0 * half_window_s);
    Some(now.rotation.inverse() * world_velocity)
}

/// The pose at `timestamp_ns`, interpolated between the two poses around
/// it (linear translation, slerp rotation); `None` outside the trajectory.
fn interpolate_pose(poses: &[(i64, SE3)], timestamp_ns: i64) -> Option<SE3> {
    let after = poses.partition_point(|(t, _)| *t < timestamp_ns);
    let (t1, pose1) = poses.get(after)?;
    if *t1 == timestamp_ns {
        return Some(pose1.clone());
    }
    let (t0, pose0) = poses.get(after.checked_sub(1)?)?;
    let s = (timestamp_ns - t0) as f64 / (t1 - t0) as f64;
    Some(SE3::new(
        pose0.rotation.slerp(&pose1.rotation, s),
        pose0.translation + (pose1.translation - pose0.translation) * s,
    ))
}

fn main() {
    let args = match Args::parse(std::env::args().skip(1)) {
        Ok(args) => args,
        Err(message) => {
            eprintln!("{message}");
            std::process::exit(2);
        }
    };
    if let Err(error) = run(&args) {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    use nalgebra::{Point2, Point3, UnitQuaternion, Vector3};
    use visloc_basalt::contrast::LocalContrast;
    use visloc_basalt::mapper::{
        MapperImageFeatures, MapperLandmark, MapperObservation, NfrMapper, NfrMapperLandmarkDb,
        TimeCamId,
    };
    use visloc_basalt::smoothing::GaussianSmoothing;
    use visloc_basalt::vio::landmarks::StereographicDirection;
    use visloc_basalt::{BasaltCalibration, DoubleSphereCamera};

    fn parse(arguments: &[&str]) -> Result<Args, String> {
        Args::parse(arguments.iter().map(|argument| argument.to_string()))
    }

    #[test]
    fn parser_requires_map_and_sequence() {
        assert!(parse(&["--map", "m"]).is_err());
        assert!(parse(&["--euroc-dir", "d"]).is_err());
        assert!(parse(&["--map", "m", "--euroc-dir", "d", "--stride", "0"]).is_err());
        assert!(parse(&["--map", "m", "--euroc-dir", "d", "--bogus"]).is_err());
        let args = parse(&[
            "--map",
            "m",
            "--euroc-dir",
            "d",
            "--ratio",
            "none",
            "--prior-radius-m",
            "4",
            "--camera",
            "1",
        ])
        .expect("parses");
        assert_eq!(args.ratio, None);
        assert_eq!(args.prior_radius_m, Some(4.0));
        assert_eq!(args.camera, 1);
        assert_eq!(args.min_inliers, 30);
        assert_eq!(args.p3p_solver, P3PSolver::Grunert);
        let base = ["--map", "m", "--euroc-dir", "d", "--p3p-solver"];
        let with = |solver: &str| parse(&[&base[..], &[solver]].concat());
        assert_eq!(
            with("lambda-twist").expect("parses").p3p_solver,
            P3PSolver::LambdaTwist
        );
        assert!(with("kneip").is_err());
    }

    #[test]
    fn parser_checks_the_vio_options() {
        let base = ["--map", "m", "--euroc-dir", "d"];
        let with = |extra: &[&str]| parse(&base.iter().chain(extra).copied().collect::<Vec<_>>());
        assert!(with(&["--vio"]).is_err());
        assert!(with(&["--vio", "--calibration", "c.json"]).is_err());
        assert!(with(&["--localize-every", "5"]).is_err());
        assert!(with(&["--calibration", "c.json"]).is_err());
        assert!(with(&["--projection-radius-px", "20"]).is_err());
        let vio = ["--vio", "--calibration", "c.json", "--config", "k.json"];
        assert!(with(&["--vio-static-hold"]).is_err());
        assert!(with(&["--vio-recover", "3"]).is_err());
        assert!(with(&["--vio-health", "h.csv"]).is_err());
        let args = with(&[&vio[..], &["--vio-static-hold", "--vio-recover", "3"]].concat())
            .expect("parses");
        assert!(args.vio_static_hold);
        assert_eq!(args.vio_recover, 3);
        assert_eq!(with(&vio).expect("parses").vio_recover, 0);
        assert!(with(&[&vio[..], &["--stride", "2"]].concat()).is_err());
        assert!(with(&[&vio[..], &["--localize-every", "0"]].concat()).is_err());
        assert!(with(&["--initial-localize-every", "1"]).is_ok());
        assert!(with(&["--initial-localize-every", "5"]).is_err());
        assert!(with(&[&vio[..], &["--initial-localize-every", "0"]].concat()).is_err());
        assert!(with(&["--initial-window-s", "30"]).is_err());
        assert!(with(&["--weak-min-inliers", "15"]).is_err());
        assert!(with(&["--weak-gate-cm", "5"]).is_err());
        assert!(with(&["--weak-reset-after", "3"]).is_err());
        assert!(with(&["--settle-gate-per-m", "0.15"]).is_err());
        assert!(with(&[&vio[..], &["--settle-gate-per-m", "-1"]].concat()).is_err());
        assert_eq!(
            with(&[&vio[..], &["--settle-gate-per-m", "0.15"]].concat())
                .expect("parses")
                .settle_gate_per_m,
            0.15
        );
        assert_eq!(
            with(&[&vio[..], &["--weak-reset-after", "3"]].concat())
                .expect("parses")
                .weak_reset_after,
            3
        );
        assert!(with(&[&vio[..], &["--weak-gate-cm", "-1"]].concat()).is_err());
        assert_eq!(
            with(&[&vio[..], &["--weak-gate-cm", "5"]].concat())
                .expect("parses")
                .weak_gate_m,
            0.05
        );
        assert_eq!(
            with(&[&vio[..], &["--weak-min-inliers", "20"]].concat())
                .expect("parses")
                .weak_min_inliers,
            20
        );
        assert!(with(&[&vio[..], &["--initial-window-s", "-1"]].concat()).is_err());
        assert!(with(&[&vio[..], &["--initial-window-s", "inf"]].concat()).is_err());
        let args = with(&[&vio[..], &["--localize-every", "5"]].concat()).expect("parses");
        assert!(args.vio);
        assert_eq!(args.localize_every, 5);
        assert_eq!(args.initial_localize_every, 1);
        let args = with(&[&vio[..], &["--initial-localize-every", "5"]].concat()).expect("parses");
        assert_eq!(args.initial_localize_every, 5);
        assert_eq!(args.initial_window_s, 30.0);
        assert_eq!(args.weak_min_inliers, 15);
        assert_eq!(args.weak_gate_m, 0.0);
        let args = with(&[&vio[..], &["--initial-window-s", "0"]].concat()).expect("parses");
        assert_eq!(args.initial_window_s, 0.0);
        assert_eq!(args.config, Some(PathBuf::from("k.json")));
        assert_eq!(args.projection_radius_px, Some(20.0));
        let args = with(&[&vio[..], &["--projection-radius-px", "12"]].concat()).expect("parses");
        assert_eq!(args.projection_radius_px, Some(12.0));
        let args = with(&[&vio[..], &["--projection-radius-px", "0"]].concat()).expect("parses");
        assert_eq!(args.projection_radius_px, None);
        assert_eq!(with(&[]).expect("parses").projection_radius_px, None);
        assert_eq!(with(&[]).expect("parses").localize_every, 1);
    }

    #[test]
    fn parser_checks_the_odometry_options() {
        let base = ["--map", "m", "--euroc-dir", "d"];
        let with = |extra: &[&str]| parse(&base.iter().chain(extra).copied().collect::<Vec<_>>());
        let args = with(&[
            "--odometry",
            "odom.tum",
            "--imu-from-body",
            "0.1,0,0.3,0,0,0.7071068,0.7071068",
            "--localize-every",
            "5",
            "--projection-radius-px",
            "20",
        ])
        .expect("parses");
        assert_eq!(args.odometry, Some(PathBuf::from("odom.tum")));
        let imu_from_body = args.imu_from_body.expect("extrinsics");
        assert!((imu_from_body.translation - Vector3::new(0.1, 0.0, 0.3)).norm() < 1e-12);
        assert!((imu_from_body.rotation.angle() - std::f64::consts::FRAC_PI_2).abs() < 1e-6);
        assert_eq!(args.localize_every, 5);
        assert!(with(&["--imu-from-body", "0,0,0,0,0,0,1"]).is_err());
        assert!(with(&["--odometry", "o.tum", "--imu-from-body", "1,2,3"]).is_err());
        assert!(with(&["--odometry", "o.tum", "--stride", "2"]).is_err());
        let vio = ["--vio", "--calibration", "c.json", "--config", "k.json"];
        assert!(with(&[&vio[..], &["--odometry", "o.tum"]].concat()).is_err());
    }

    #[test]
    fn parser_checks_the_integrity_options() {
        let base = ["--map", "m", "--euroc-dir", "d"];
        let with = |extra: &[&str]| parse(&base.iter().chain(extra).copied().collect::<Vec<_>>());
        let vio = ["--vio", "--calibration", "c.json", "--config", "k.json"];
        let on = [&vio[..], &["--integrity-map-stddev-m", "0.01"]].concat();
        // Off by default; needs --vio or --odometry.
        let args = with(&vio).expect("parses");
        assert_eq!(args.integrity_map_stddev_m, None);
        assert_eq!(args.fix_chi2_gate, 0.0);
        assert!(!args.consistency);
        assert!(with(&["--integrity-map-stddev-m", "0.01"]).is_err());
        assert!(with(&[&vio[..], &["--integrity-map-stddev-m", "-1"]].concat()).is_err());
        // The gates need the covariance.
        for extra in [
            &["--fix-chi2-gate", "0.999"][..],
            &["--consistency"][..],
            &["--integrity-max-stddev-cm", "2.5"][..],
        ] {
            assert!(with(&[&vio[..], extra].concat()).is_err());
            assert!(with(&[&on[..], extra].concat()).is_ok());
        }
        assert!(with(&[&on[..], &["--fix-chi2-gate", "1"]].concat()).is_err());
        assert!(with(&[&vio[..], &["--fix-chi2-sigma", "0.01,0.01,0.3,0.1"]].concat()).is_err());
        assert!(with(&[&on[..], &["--fix-chi2-sigma", "0.01,0.01,0.3"]].concat()).is_err());
        assert!(with(&[&on[..], &["--fix-chi2-sigma", "0.01,-1,0.3,0.1"]].concat()).is_err());
        assert_eq!(
            with(&[&on[..], &["--fix-chi2-sigma", "0.01,0.01,0.3,0.1"]].concat())
                .expect("parses")
                .fix_chi2_sigma,
            Some([0.01, 0.01, 0.3, 0.1])
        );
        assert!(with(&[&on[..], &["--integrity-max-stddev-cm", "-1"]].concat()).is_err());
        let args = with(
            &[
                &on[..],
                &[
                    "--fix-chi2-gate",
                    "0.999",
                    "--integrity-max-stddev-cm",
                    "2.5",
                ],
            ]
            .concat(),
        )
        .expect("parses");
        assert_eq!(args.integrity_map_stddev_m, Some(0.01));
        assert_eq!(args.fix_chi2_gate, 0.999);
        assert!((args.integrity_max_stddev_m - 0.025).abs() < 1e-12);
    }

    #[test]
    fn parser_checks_the_people_mask_options() {
        let vio = [
            "--map",
            "m",
            "--euroc-dir",
            "d",
            "--vio",
            "--calibration",
            "c.json",
            "--config",
            "k.json",
        ];
        let with = |extra: &[&str]| parse(&vio.iter().chain(extra).copied().collect::<Vec<_>>());
        let args = with(&["--object-masks", "masks", "--object-mask-dilate", "5"]).expect("parses");
        assert_eq!(args.object_masks, Some(PathBuf::from("masks")));
        assert_eq!(args.object_mask_dilate_px, 5);
        let fused = [
            "--fusion",
            "--odometry",
            "o.tum",
            "--imu-from-body",
            "0,0,0,0,0,0,1",
        ];
        let args =
            with(&[&fused[..], &["--fusion-blind-masks", "masks"]].concat()).expect("parses");
        assert_eq!(args.fusion_blind_coverage, 0.9);
        assert_eq!(args.fusion_blind_hold_s, 1.0);
        let args =
            with(&[&fused[..], &["--fusion-drop-vio-after-gap-s", "2"]].concat()).expect("parses");
        assert_eq!(args.fusion_drop_vio_after_gap_s, 2.0);
        assert_eq!(args.fusion_drop_vio_max_s, 10.0);
        // Both need a second odometry in the fusion to carry the pose.
        assert!(with(&["--fusion", "--fusion-blind-masks", "masks"]).is_err());
        assert!(with(&["--fusion", "--fusion-drop-vio-after-gap-s", "2"]).is_err());
        let base = ["--map", "m", "--euroc-dir", "d", "--object-masks", "masks"];
        assert!(parse(&base).is_err());
    }

    #[test]
    fn every_image_is_localized_until_the_first_map_pose() {
        let args = parse(&[
            "--map",
            "m",
            "--euroc-dir",
            "d",
            "--odometry",
            "o.tum",
            "--localize-every",
            "5",
        ])
        .expect("parses");
        let mut run = CorrectedRun::new(&args);
        let s = |seconds: f64| (seconds * 1e9) as i64;
        assert!((0..7).all(|index| run.localizes(index, 0)));
        // Within 30 s of the first frame every image; after that every 5th
        // until an image localizes, then every image for 30 s again.
        run.first_ns = Some(s(10.0));
        assert!((0..7).all(|index| run.localizes(index, s(40.0))));
        assert_eq!(
            (0..12)
                .filter(|&index| run.localizes(index, s(40.1)))
                .collect::<Vec<_>>(),
            [0, 5, 10]
        );
        run.last_localized_ns = Some(s(55.0));
        assert!((0..7).all(|index| run.localizes(index, s(85.0))));
        assert!(!run.localizes(1, s(85.1)));
        // Two agreeing fixes set the correction.
        for (x, timestamp_ns) in [(0.0, 0), (0.1, 100_000_000)] {
            let pose = SE3::new(UnitQuaternion::identity(), Vector3::new(x, 0.0, 0.0));
            run.correction.add_fix(timestamp_ns, &pose, &pose);
        }
        assert!(run.correction.is_set());
        let localized = (0..12)
            .filter(|&index| run.localizes(index, s(56.0)))
            .collect::<Vec<_>>();
        assert_eq!(localized, [0, 5, 10]);
    }

    #[test]
    fn odometry_is_read_exactly_and_interpolated() {
        let path = std::env::temp_dir().join(format!("visloc_odometry_{}.tum", std::process::id()));
        fs::write(
            &path,
            "# timestamp tx ty tz qx qy qz qw\n\
             1560000110.95848536 1 0 0 0 0 0 1\n\
             1560000111.00848532 2 0 0 0 0 0.7071067811865476 0.7071067811865476\n",
        )
        .expect("write");
        let poses = read_tum_ns(&path).expect("reads");
        fs::remove_file(&path).expect("cleanup");
        assert_eq!(poses[0].0, 1_560_000_110_958_485_360);
        assert_eq!(poses[1].0, 1_560_000_111_008_485_320);
        let middle = (poses[0].0 + poses[1].0) / 2;
        let pose = interpolate_pose(&poses, middle).expect("inside");
        assert!((pose.translation.x - 1.5).abs() < 1e-6);
        assert!((pose.rotation.angle() - std::f64::consts::FRAC_PI_4).abs() < 1e-6);
        assert!(interpolate_pose(&poses, poses[0].0 - 1).is_none());
        assert!(interpolate_pose(&poses, poses[1].0 + 1).is_none());
        assert_eq!(
            interpolate_pose(&poses, poses[1].0)
                .expect("end")
                .translation
                .x,
            2.0
        );
    }

    fn descriptor(seed: usize) -> [u8; 32] {
        // Deterministic, well-separated pseudo-random bits per landmark.
        let mut state = (seed as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        std::array::from_fn(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as u8
        })
    }

    fn euroc_calibration() -> BasaltCalibration {
        let camera = DoubleSphereCamera::new(
            461.2211371727118,
            459.87157074918844,
            367.22196700849764,
            248.4212673781908,
            5.486900730699193e-06,
            0.6571976377067552,
            752,
            480,
        )
        .expect("camera");
        BasaltCalibration {
            t_imu_cam: vec![SE3::new(
                UnitQuaternion::from_euler_angles(-1.5, 0.02, 1.55),
                Vector3::new(-0.02, -0.06, 0.01),
            )],
            cameras: vec![camera],
            resolutions: vec![(752, 480)],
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

    /// Mapper with two keyframes observing a grid of landmarks, each with
    /// its own descriptor.
    fn synthetic_mapper(points: &[Point3<f64>]) -> NfrMapper {
        let calibration = euroc_calibration();
        let camera = calibration.cameras[0];
        let imu_from_camera = calibration.t_imu_cam[0].clone();
        let poses = [
            SE3::identity(),
            SE3::new(
                UnitQuaternion::from_euler_angles(0.0, 0.0, 0.1),
                Vector3::new(0.0, 0.4, 0.0),
            ),
        ];
        let mut mapper = NfrMapper::default();
        let mut features = BTreeMap::<TimeCamId, MapperImageFeatures>::new();
        let mut landmarks = BTreeMap::new();
        for (track_id, point) in points.iter().enumerate() {
            let mut observations = Vec::new();
            for (frame_id, pose) in poses.iter().enumerate() {
                let image = TimeCamId::new(frame_id as u64, 0);
                let point_camera = pose
                    .compose(&imu_from_camera)
                    .inverse()
                    .transform_point(point);
                let pixel = camera.project(&point_camera).expect("visible");
                let entry = features
                    .entry(image)
                    .or_insert_with(|| MapperImageFeatures {
                        corners: Vec::new(),
                        corner_angles: Vec::new(),
                        descriptors: Vec::new(),
                        rays: Vec::new(),
                        hashes: Vec::new(),
                        bow_vector: Vec::new(),
                    });
                observations.push(MapperObservation {
                    image,
                    feature_id: entry.corners.len() as u64,
                    pixel,
                });
                entry.corners.push(pixel);
                entry.descriptors.push(descriptor(track_id));
            }
            let host_point = imu_from_camera.inverse().transform_point(point);
            landmarks.insert(
                track_id as u64,
                MapperLandmark {
                    track_id: track_id as u64,
                    host: TimeCamId::new(0, 0),
                    second: TimeCamId::new(1, 0),
                    direction: StereographicDirection::from_bearing(host_point.coords)
                        .expect("direction"),
                    inverse_distance: 1.0 / host_point.coords.norm(),
                    observations,
                },
            );
        }
        for (frame_id, pose) in poses.into_iter().enumerate() {
            mapper.frame_poses.insert(frame_id as u64, pose);
            mapper
                .frame_timestamps
                .insert(frame_id as u64, frame_id as i64);
        }
        mapper.calibration = Some(calibration);
        mapper.feature_corners = features;
        mapper.lmdb = NfrMapperLandmarkDb {
            landmarks,
            observations: BTreeMap::new(),
        };
        mapper.lmdb.rebuild_observation_index();
        mapper
    }

    /// Save a map, load it back and localize a query from a new viewpoint:
    /// exercises the camera model fit, pose conventions and descriptor
    /// packing across the on-disk format.
    #[test]
    fn saved_map_localizes_a_new_viewpoint() {
        let calibration = euroc_calibration();
        let imu_from_camera = calibration.t_imu_cam[0].clone();
        let world_from_camera0 = imu_from_camera.clone();
        let points = (0..120)
            .map(|index| {
                let x = -2.0 + 0.35 * (index % 12) as f64;
                let y = -1.2 + 0.3 * (index / 12) as f64;
                let z = 3.0 + 0.5 * ((index * 7) % 5) as f64;
                world_from_camera0.transform_point(&Point3::new(x, y, z))
            })
            .collect::<Vec<_>>();
        let mapper = synthetic_mapper(&points);
        let export = mapper.localization_map().expect("export");

        let map_dir = std::env::temp_dir().join(format!(
            "visloc_basalt_localize_demo_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&map_dir);
        map_files::save(
            &map_dir,
            &export,
            &calibration,
            800,
            &map_files::Frontend::default(),
            true,
        )
        .expect("save");
        let saved = map_files::load(&map_dir).expect("load");
        assert_eq!(saved.frontend, map_files::Frontend::default());
        // The extra descriptors round-trip; a map saved without them has none.
        assert_eq!(saved.extra_descriptors, export.extra_descriptors);
        let frontend = map_files::Frontend {
            local_contrast: Some(LocalContrast {
                tiles: 6,
                clip_limit: 3.0,
            }),
            smoothing: Some(GaussianSmoothing { sigma: 1.5 }),
            quality_level: Some(0.002),
        };
        map_files::save(&map_dir, &export, &calibration, 800, &frontend, false).expect("save");
        let resaved = map_files::load(&map_dir).expect("load");
        assert_eq!(resaved.frontend, frontend);
        assert!(resaved.extra_descriptors.is_empty());
        fs::remove_dir_all(&map_dir).expect("cleanup");
        assert_eq!(saved.map.landmarks.len(), points.len());
        // Each landmark's track is read back, so a map written again (as
        // basalt_map_merge does) keeps it.
        let track_length = |map: &visloc_core::types::VisualMap| {
            map.landmarks
                .values()
                .map(|landmark| landmark.observations.len())
                .sum::<usize>()
        };
        assert!(track_length(&export.map) > 0);
        assert_eq!(track_length(&saved.map), track_length(&export.map));
        assert_eq!(saved.max_points, 800);
        assert!(
            (saved.imu_from_camera[0].translation - imu_from_camera.translation).norm() < 1e-12
        );

        // Query IMU pose between and beside the two keyframes; every fifth
        // query keypoint is an outlier with a random descriptor.
        let world_from_imu = SE3::new(
            UnitQuaternion::from_euler_angles(0.05, -0.03, 0.06),
            Vector3::new(0.15, 0.2, -0.1),
        );
        let camera_from_world = world_from_imu.compose(&imu_from_camera).inverse();
        let camera = saved.map.cameras[&localization_camera_id(0)].clone();
        let double_sphere = calibration.cameras[0];
        let mut keypoints = Vec::new();
        let mut descriptors = Vec::new();
        for (index, point) in points.iter().enumerate() {
            let pixel = double_sphere
                .project(&camera_from_world.transform_point(point))
                .expect("visible");
            if index % 5 == 0 {
                keypoints.push(Point2::new(pixel.x + 37.0, pixel.y - 21.0));
                descriptors.push(orb_descriptor_to_f32(&descriptor(1000 + index)));
            } else {
                keypoints.push(pixel);
                descriptors.push(orb_descriptor_to_f32(&descriptor(index)));
            }
        }
        let query = QueryImage {
            camera,
            keypoints,
            descriptors,
        };
        let args = parse(&["--map", "m", "--euroc-dir", "d"]).expect("parses");
        let result =
            pipeline(&args).localize_with_descriptor_store(&query, &saved.map, &saved.descriptors);
        assert!(accepted(&result), "{:?}", result.failure_reason);
        assert!(result.inlier_count >= 90, "inliers {}", result.inlier_count);
        let estimated = result
            .pose
            .expect("pose")
            .camera_to_world()
            .compose(&imu_from_camera.inverse());
        assert!((estimated.translation - world_from_imu.translation).norm() < 1e-3);
        assert!(estimated.rotation.angle_to(&world_from_imu.rotation) < 1e-3);
    }
}
