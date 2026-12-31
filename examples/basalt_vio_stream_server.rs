//! Basalt stereo-inertial VIO and the online mapper, fed one frame at a time
//! over stdin, answering each frame with its pose on stdout: the visual SLAM
//! a simulated robot steers on (RobotNativeEngine example 164 `--visloc`).
//!
//! ```text
//! basalt_vio_stream_server --calibration CALIB.json --config CONFIG.json --out-dir DIR [--save-map DIR]
//!     [--optimize-every K] [--pose-graph] [--loop-depth M] [--loop-sigma M] [--loop-sigma-scale S] [--loop-tilt DEG] [--prior-sigma-scale S] [--loop-pointwise DEG] [--moving-tracks [--moving-px PX] [--moving-ratio R] [--moving-strikes N]] [--static-hold] [--periodic-iterations N] [--loop-factors] [--propagate-merge] [--match-depth M] [--match-inliers N] [--match-quality Q]
//! ```
//!
//! `--optimize-every K` (20): a background optimization every K keyframes
//! (the online demo's 100 corrects a robot's pose too seldom).
//! `--pose-graph`: correct the answers from a 4-DoF pose graph solved on every
//! accepted loop (below) instead of from the background optimizations.
//! `--loop-depth M` (8): the farthest stereo point a loop's rigid fit for
//! the pose graph uses; a drone over a street needs about 30.
//! `--loop-sigma M` (0.2): a loop's position noise in the pose graph (m);
//! a loop is dropped past three of it. Fits to points 10-30 m away are
//! looser than the room-scale default.
//! `--loop-sigma-scale S` (1): a loop is weighted in the pose graph as if
//! its position and yaw noise were S times that, and still dropped at the
//! same residuals. The loops of one keyframe are off in the same direction,
//! so at S = 1 a few of them can move the pose by most of their error.
//! `--prior-sigma-scale S` (1): a prior (`A`) is weighted in the pose graph
//! as if its sigmas were S times its own, and still dropped past three of
//! its own. The graph's VIO edges are tight (0.01 m) so it drops false
//! loops, which lets it drift only about 0.2 m over 500 keyframes: a prior
//! at its own noise corrects a metre of drift only partly, at 0.25 most of
//! it.
//! `--loop-tilt DEG` (off): leave out of the pose graph a loop whose rotation is
//! off the VIO's by more than this in roll and pitch. Gravity keeps those from
//! drifting, so the difference is the loop's error, and shows in its yaw and
//! position too.
//! `--loop-pointwise DEG`: fit a loop's relative pose for the pose graph to
//! the angles between stereo points and rays (inliers within DEG) instead of
//! rigidly to the points; for points tens of metres away.
//! `--moving-tracks`: leave out of each frame the tracks whose motion
//! disagrees with the pose the IMU predicts (the estimator's box-free
//! `MovingTrackFilter`): traffic in view. `--moving-px`, `--moving-ratio`
//! and `--moving-strikes` set its `min_residual_px` (3), `reference_ratio`
//! (4) and `strikes` (2).
//! `--static-hold`: the robot starts from rest: hold the VIO's velocity at zero
//! until the IMU first shows motion (`StaticHold`). The first window's velocity
//! is otherwise free, and the images alone can put it metres per second off.
//! `--periodic-iterations N`, `--loop-factors` and `--propagate-merge` set the
//! online mapper's `periodic_iterations`, `loop_closure_factors` and
//! `propagate_merge_correction`.
//!
//! stdin, one message a line:
//!
//! - `I t_ns gx gy gz ax ay az`: an IMU sample (rad/s, m/s^2, IMU frame).
//! - `F t_ns cam0.png cam1.png`: a stereo frame. Every IMU sample up to and
//!   including `t_ns` must have been sent before it. The first one levels the
//!   pose: with the newest sample, or, if the config sets
//!   `config.vio_init_accel_average_s`, with the mean over that many seconds
//!   up to the frame, sent while the robot stands still.
//! - `M query.png peer.png peer_depth.png [tx ty tz qx qy qz qw]`: where
//!   the query camera is in the peer camera's frame, for two robots seeing
//!   one place, optionally from a rough guess of it (below).
//! - `A t_ns sigma_m sigma_deg tx ty tz qx qy qz qw`: an absolute measurement
//!   of the IMU-to-world pose of the frame sent at `t_ns`, in this VIO world,
//!   with its position and yaw noise; with `--pose-graph` (below).
//! - `W t_ns`: where the frame sent at `t_ns` is now: its VIO pose moved
//!   with the newest pose graph solution's correction of the keyframe at or
//!   before it (a meeting or loop since corrects earlier frames too), in
//!   the same gauge as the `P` answers; with `--pose-graph`.
//! - `Q`: finish: run the mapper's final optimization, write the
//!   trajectories (and the map) and exit.
//!
//! stdout, one line per frame:
//! `P t_ns tx ty tz qx qy qz qw rx ry rz rqx rqy rqz rqw observations corrections`:
//! the IMU-to-world pose with the mapper's latest correction applied, then the
//! raw VIO pose, the frame's tracked observations and how many corrections
//! the mapper has made. The VIO world is gravity-aligned (z up) at the first
//! frame's IMU position, with its yaw. `M` is answered with
//! `M inliers tx ty tz qx qy qz qw` (or `M 0`), `A` with `A ok` (or
//! `A unknown` for a time no frame was sent at), `W` with
//! `W tx ty tz qx qy qz qw` (or `W unknown`).
//!
//! On `Q` the server writes to `DIR` the VIO (`trajectory_vio.tum`), the
//! answers as given (`trajectory_causal.tum`), the mapper's final
//! optimization (`trajectory_online.tum`, in its own gauge) and, with
//! `--pose-graph`, every frame where the last pose graph puts it
//! (`trajectory_final.tum`, as `W` would answer at the end).
//!
//! Several robots: each runs its own server, and the one driving them finds
//! when one robot sees what another saw. `M` matches the query image's ORB
//! corners (the mapper's keyframe frontend) to the peer image's corners
//! that have depth in `peer_depth.png` (16-bit millimetres, cam0's z depth,
//! up to `--match-depth`, 40 m); with a guess of `T_peer_query`, each peer
//! corner only to the query corners within 40 px of where the guess puts
//! it (a scale or viewpoint change leaves too few whole-image matches),
//! and P3P RANSAC gives `T_peer_query`, the
//! query camera in the peer camera's frame (`OpenCV` axes), from
//! `--match-inliers` (30) inliers within 2 px. Corners weaker than
//! `--match-quality` (0.01) of an image's strongest are not used: a lower
//! share keeps weak texture, such as paving under a bright skyline. It
//! needs pinhole cameras (`xi = alpha = 0`). With the peer's estimated
//! pose, that places this robot; `A` adds it to the pose graph as a prior
//! on the keyframe nearest that frame (moved there by the VIO's motion in
//! between, and kept for when that keyframe reaches the mapper), and the
//! graph is solved again as on a new loop.
//!
//! The correction: when a background optimization of the mapper is merged,
//! the newest keyframe it optimized gives `C = T_mapper(k) * T_vio(k)^-1`,
//! and every later VIO pose is reported as `C * T_vio`. Keyframes added
//! while the optimization ran keep their VIO pose in the mapper, so only the
//! optimized ones are used.
//!
//! Bundle adjustment leaves the gauge free (as upstream Basalt does): the
//! whole map can move in position and yaw away from the VIO world. The online
//! mapper puts it back at its first keyframe after every optimization, and
//! the correction is taken back to the VIO world there too: with
//! `G` the yaw and translation of `T_vio(0) * T_mapper(0)^-1` (gravity is
//! observable, so roll and pitch are left to the mapper), the answer is
//! `G * C * T_vio`.
//!
//! The background optimization corrects late: in RNE example 165 (a drone
//! in a ReplicaCAD apartment, about 1000 keyframes) one took 50-60 s on its
//! single thread, so a loop closed at 184 s reached the answers at 235 s.
//! With `--pose-graph` every accepted loop instead adds the relative pose of
//! a rigid fit of the two keyframes' stereo points to a 4-DoF pose graph
//! over the keyframes' VIO poses (`mapper_pose_graph`, about 10 ms for 1000
//! keyframes), and `C` comes from its newest keyframe. Replaying that
//! flight, the answers' error fell from 0.23 m mean, 0.85 m max to 0.09 m
//! mean, 0.30 m max (no alignment).

#[path = "basalt_map/map_files.rs"]
mod map_files;

use std::{
    collections::BTreeMap,
    env, fs,
    io::{self, BufRead, BufWriter, Write},
    path::{Path, PathBuf},
    sync::{mpsc, Arc, Mutex},
    thread,
};

use nalgebra::{Point3, Quaternion, UnitQuaternion, Vector3};
use serde_json::json;
use visloc_basalt::{
    config::BasaltConfig,
    euroc::read_camera_image,
    mapper::features::{detect_keypoints_mapping_with, MAPPING_QUALITY_LEVEL},
    mapper::{compute_angles, compute_descriptors, orb_descriptor_to_f32},
    mapper_correction::{propagate_interpolated, tum_string},
    mapper_online::{OnlineMapperConfig, OnlineNfrMapper, SentImageFilter},
    mapper_pose_graph::{PoseGraphConfig, PosePrior},
    pyramid::RawU16Image,
    vio::{MargData, StaticHold},
    BasaltCalibration, BasaltVioEstimatorAdapter, DoubleSphereCamera, EurocSensorFrame, ImuSample,
};
use visloc_core::geometry::SE3;
use visloc_core::types::{Camera, CameraModel};
use visloc_rs::vision::matching::{HammingMatcher, Matcher};
use visloc_rs::vision::pnp::{Correspondence2D3D, GaussNewtonPoseRefiner, P3PSolver, P3P};
use visloc_rs::{PnPRansac, RobustPoseEstimator};

/// The last merged optimization: its newest keyframe and that keyframe's
/// pose, its first keyframe and that keyframe's pose, and the merge count.
type Anchor = Arc<Mutex<Option<MergedAnchor>>>;

struct MergedAnchor {
    newest: (u64, SE3),
    first: (u64, SE3),
    merges: usize,
}

/// The newest pose graph solution: each keyframe's pose by frame id.
type Solution = Arc<Mutex<BTreeMap<u64, SE3>>>;

/// Where frame `frame` (VIO pose `vio`) is by `solution`: moved by the
/// correction of the keyframe at or before it, in the gauge of the `P`
/// answers (the first keyframe's yaw and position held at its VIO pose).
fn corrected_frame(
    solution: &BTreeMap<u64, SE3>,
    vio_trajectory: &BTreeMap<u64, (i64, SE3)>,
    frame: u64,
    vio: &SE3,
) -> SE3 {
    let (Some((&key, key_pose)), Some((&first, first_pose))) =
        (solution.range(..=frame).next_back(), solution.iter().next())
    else {
        return vio.clone();
    };
    match (vio_trajectory.get(&key), vio_trajectory.get(&first)) {
        (Some((_, vio_at_key)), Some((_, vio_at_first))) => {
            yaw_and_translation(&vio_at_first.compose(&first_pose.inverse()))
                .compose(key_pose)
                .compose(&vio_at_key.inverse())
                .compose(vio)
        }
        _ => vio.clone(),
    }
}

/// An `A` measurement: the frame, the measured pose, the VIO's pose of the
/// frame, and the position (m) and yaw (rad) noise.
struct FramePrior {
    frame: u64,
    pose: SE3,
    vio: SE3,
    position_sigma: f64,
    yaw_sigma: f64,
}

/// A prior waits for a keyframe at most this many frames from its frame.
const PRIOR_KEYFRAME_GAP: u64 = 40;

/// The priors on keyframes the mapper holds: each frame's on the nearest
/// keyframe, moved there by the VIO's motion in between.
fn keyframe_priors(priors: &[FramePrior], keyframes: &BTreeMap<u64, SE3>) -> Vec<PosePrior> {
    priors
        .iter()
        .filter_map(|prior| {
            let before = keyframes.range(..=prior.frame).next_back();
            let after = keyframes.range(prior.frame..).next();
            let (&key, pose) = [before, after]
                .into_iter()
                .flatten()
                .min_by_key(|(&id, _)| id.abs_diff(prior.frame))?;
            (key.abs_diff(prior.frame) <= PRIOR_KEYFRAME_GAP).then(|| PosePrior {
                keyframe: key,
                pose: prior.pose.compose(&prior.vio.inverse()).compose(pose),
                position_sigma: prior.position_sigma,
                yaw_sigma: prior.yaw_sigma,
            })
        })
        .collect()
}

/// Corners `M` matches with.
const MATCH_POINTS: usize = 1500;
/// `M`'s RANSAC inlier threshold (px) and, by default, the inliers it needs.
const MATCH_THRESHOLD_PX: f64 = 2.0;
const MATCH_MIN_INLIERS: usize = 30;

/// With a prior, a peer point is matched among the query corners within
/// this radius (px) of where the prior projects it, up to this Hamming
/// distance and below this ratio to the second best there.
const GUIDED_RADIUS_PX: f64 = 40.0;
const GUIDED_MAX_DISTANCE: u32 = 80;
const GUIDED_RATIO: f64 = 0.9;

/// An image's corners and their ORB descriptors.
type Features = (Vec<nalgebra::Point2<f64>>, Vec<[u8; 32]>);

/// The mapper frontend's ORB corners, down to `quality` of the strongest
/// one's response, and descriptors of an image.
fn orb(image: &RawU16Image, quality: f32) -> Result<Features, String> {
    let corners = detect_keypoints_mapping_with(image, MATCH_POINTS, quality);
    let angles = compute_angles(image, &corners, true);
    let descriptors =
        compute_descriptors(image, &corners, &angles).map_err(|error| error.to_string())?;
    Ok((corners, descriptors))
}

fn hamming(a: &[u8; 32], b: &[u8; 32]) -> u32 {
    a.iter().zip(b).map(|(x, y)| (x ^ y).count_ones()).sum()
}

/// Each peer point to the query corner most like it near where `prior`
/// (`T_peer_query`) projects it; one peer point a corner, the closest.
fn guided_matches(
    camera: &DoubleSphereCamera,
    prior: &SE3,
    points: &[Point3<f64>],
    train: &[[u8; 32]],
    corners: &[nalgebra::Point2<f64>],
    descriptors: &[[u8; 32]],
) -> Vec<(usize, usize)> {
    let to_query = prior.inverse();
    let mut best_for_corner: BTreeMap<usize, (u32, usize)> = BTreeMap::new();
    for (k, (point, descriptor)) in points.iter().zip(train).enumerate() {
        let x = to_query.rotation * point.coords + to_query.translation;
        if x.z < 0.1 {
            continue;
        }
        let (u, v) = (
            camera.fx * x.x / x.z + camera.cx,
            camera.fy * x.y / x.z + camera.cy,
        );
        let (mut best, mut second) = ((u32::MAX, 0), u32::MAX);
        for (q, corner) in corners.iter().enumerate() {
            if (corner.x - u).hypot(corner.y - v) > GUIDED_RADIUS_PX {
                continue;
            }
            let d = hamming(descriptor, &descriptors[q]);
            if d < best.0 {
                second = best.0;
                best = (d, q);
            } else if d < second {
                second = d;
            }
        }
        let (d, q) = best;
        if d > GUIDED_MAX_DISTANCE
            || (second != u32::MAX && f64::from(d) >= GUIDED_RATIO * f64::from(second))
        {
            continue;
        }
        let entry = best_for_corner.entry(q).or_insert((d, k));
        if d < entry.0 {
            *entry = (d, k);
        }
    }
    best_for_corner
        .into_iter()
        .map(|(q, (_, k))| (q, k))
        .collect()
}

/// What `M` matches with.
#[derive(Clone, Copy, Debug, PartialEq)]
struct MatchLimits {
    /// The farthest a peer corner may be (m).
    max_depth_m: f64,
    /// The inliers a match needs.
    min_inliers: usize,
    /// The weakest corner used, as a share of the strongest one's response.
    quality: f32,
}

impl Default for MatchLimits {
    fn default() -> Self {
        Self {
            max_depth_m: 40.0,
            min_inliers: MATCH_MIN_INLIERS,
            quality: MAPPING_QUALITY_LEVEL,
        }
    }
}

/// A `--match-quality`: a share of the strongest corner's response.
fn match_quality(text: &str) -> Result<f32, &'static str> {
    text.parse()
        .ok()
        .filter(|q| *q > 0.0 && *q < 1.0)
        .ok_or("--match-quality takes a share between 0 and 1")
}

/// `M`: `T_peer_query` and its inlier count, or `None` when fewer than
/// `limits.min_inliers` agree.
fn match_peer(
    camera: &DoubleSphereCamera,
    query: &Path,
    peer: &Path,
    peer_depth: &Path,
    limits: MatchLimits,
    prior: Option<&SE3>,
) -> Result<Option<(SE3, usize)>, Box<dyn std::error::Error>> {
    if camera.xi != 0.0 || camera.alpha != 0.0 {
        return Err("M needs a pinhole camera (xi = alpha = 0)".into());
    }
    let (query_corners, query_descriptors) = orb(&read_camera_image(query)?, limits.quality)?;
    let (peer_corners, peer_descriptors) = orb(&read_camera_image(peer)?, limits.quality)?;
    let depth = read_camera_image(peer_depth)?;
    let (width, height) = (depth.width(), depth.height());
    // The peer's corners with depth, as points in its camera frame.
    let mut points = Vec::new();
    let mut train = Vec::new();
    for (corner, descriptor) in peer_corners.iter().zip(peer_descriptors) {
        let (u, v) = (corner.x.round(), corner.y.round());
        if u < 0.0 || v < 0.0 || u as usize >= width || v as usize >= height {
            continue;
        }
        let z = f64::from(depth.pixels()[v as usize * width + u as usize]) * 1e-3;
        if z <= 0.0 || z > limits.max_depth_m {
            continue;
        }
        points.push(Point3::new(
            (corner.x - camera.cx) / camera.fx * z,
            (corner.y - camera.cy) / camera.fy * z,
            z,
        ));
        train.push(descriptor);
    }
    let pairs: Vec<(usize, usize)> = match prior {
        Some(prior) => guided_matches(
            camera,
            prior,
            &points,
            &train,
            &query_corners,
            &query_descriptors,
        ),
        None => {
            let unpack = |d: &[[u8; 32]]| d.iter().map(orb_descriptor_to_f32).collect::<Vec<_>>();
            HammingMatcher {
                max_distance: 64,
                ratio: Some(0.8),
            }
            .match_descriptors(&unpack(&query_descriptors), &unpack(&train))
            .iter()
            .map(|m| (m.query_index, m.train_index))
            .collect()
        }
    };
    let correspondences: Vec<Correspondence2D3D> = pairs
        .iter()
        .map(|&(q, k)| Correspondence2D3D {
            point2d: query_corners[q],
            point3d: points[k],
            confidence: None,
        })
        .collect();
    let pinhole = Camera {
        id: 0,
        model: CameraModel::Pinhole,
        width: camera.width,
        height: camera.height,
        params: vec![camera.fx, camera.fy, camera.cx, camera.cy],
    };
    let ransac = PnPRansac {
        pose_estimator: P3P::new(P3PSolver::Grunert),
        pose_refiner: Some(GaussNewtonPoseRefiner::default()),
        iterations: 500,
        reprojection_threshold: MATCH_THRESHOLD_PX,
        seed: 7,
        early_stop_min_iterations: 0,
        early_stop_inlier_ratio: None,
        confidence: Some(0.999),
        inlier_refits: 1,
    };
    let found = ransac
        .estimate(&correspondences, &pinhole)
        .filter(|report| report.inliers.len() >= limits.min_inliers);
    eprintln!(
        "peer match{}: {} corners, {} with depth, {} matches, {} inliers",
        if prior.is_some() { " (guided)" } else { "" },
        query_corners.len(),
        points.len(),
        correspondences.len(),
        found.as_ref().map_or(0, |report| report.inliers.len())
    );
    // The PnP pose maps the peer camera's frame into the query camera's.
    Ok(found.map(|report| (report.pose.world_to_camera.inverse(), report.inliers.len())))
}

/// The yaw (about the gravity-aligned z axis) and translation of `pose`.
fn yaw_and_translation(pose: &SE3) -> SE3 {
    let (_, _, yaw) = pose.rotation.euler_angles();
    SE3 {
        rotation: UnitQuaternion::from_axis_angle(&Vector3::z_axis(), yaw),
        translation: pose.translation,
    }
}

struct Args {
    calibration: PathBuf,
    config: PathBuf,
    out_dir: PathBuf,
    save_map: Option<PathBuf>,
    optimize_every_k: usize,
    periodic_iterations: Option<usize>,
    loop_factors: bool,
    propagate: bool,
    pose_graph: bool,
    loop_depth: Option<f64>,
    loop_sigma: Option<f64>,
    loop_sigma_scale: Option<f64>,
    loop_tilt: Option<f64>,
    prior_sigma_scale: Option<f64>,
    loop_pointwise: Option<f64>,
    moving_tracks: bool,
    static_hold: bool,
    moving: visloc_basalt::dynamic_objects::MovingTrackParams,
    match_limits: MatchLimits,
}

fn parse_args() -> Result<Args, String> {
    let mut calibration = None;
    let mut config = None;
    let mut out_dir = None;
    let mut save_map = None;
    let mut optimize_every_k = 20;
    let mut periodic_iterations = None;
    let mut loop_factors = false;
    let mut propagate = false;
    let mut pose_graph = false;
    let mut loop_depth = None;
    let mut loop_sigma = None;
    let mut loop_sigma_scale = None;
    let mut loop_tilt = None;
    let mut prior_sigma_scale = None;
    let mut loop_pointwise = None;
    let mut moving_tracks = false;
    let mut static_hold = false;
    let mut moving = visloc_basalt::dynamic_objects::MovingTrackParams::default();
    let mut match_limits = MatchLimits::default();
    let mut arguments = env::args().skip(1);
    while let Some(option) = arguments.next() {
        let mut value = || {
            arguments
                .next()
                .ok_or_else(|| format!("{option} needs a value"))
        };
        match option.as_str() {
            "--calibration" => calibration = Some(PathBuf::from(value()?)),
            "--config" => config = Some(PathBuf::from(value()?)),
            "--out-dir" => out_dir = Some(PathBuf::from(value()?)),
            "--save-map" => save_map = Some(PathBuf::from(value()?)),
            "--optimize-every" => {
                optimize_every_k = value()?
                    .parse()
                    .map_err(|_| "--optimize-every takes a keyframe count")?;
            }
            "--periodic-iterations" => {
                periodic_iterations = Some(
                    value()?
                        .parse()
                        .map_err(|_| "--periodic-iterations takes a count")?,
                );
            }
            "--loop-factors" => loop_factors = true,
            "--propagate-merge" => propagate = true,
            "--pose-graph" => pose_graph = true,
            "--moving-tracks" => moving_tracks = true,
            "--static-hold" => static_hold = true,
            "--moving-px" => {
                moving.min_residual_px =
                    value()?.parse().map_err(|_| "--moving-px takes pixels")?;
            }
            "--moving-ratio" => {
                moving.reference_ratio = value()?
                    .parse()
                    .map_err(|_| "--moving-ratio takes a ratio")?;
            }
            "--moving-strikes" => {
                moving.strikes = value()?
                    .parse()
                    .map_err(|_| "--moving-strikes takes a count")?;
            }
            "--loop-pointwise" => {
                loop_pointwise = Some(
                    value()?
                        .parse()
                        .map_err(|_| "--loop-pointwise takes degrees")?,
                );
            }
            "--loop-sigma" => {
                loop_sigma = Some(value()?.parse().map_err(|_| "--loop-sigma takes metres")?);
            }
            "--loop-sigma-scale" => {
                let scale: f64 = value()?
                    .parse()
                    .map_err(|_| "--loop-sigma-scale takes a factor")?;
                if !(scale.is_finite() && scale > 0.0) {
                    return Err("--loop-sigma-scale takes a factor above 0".into());
                }
                loop_sigma_scale = Some(scale);
            }
            "--loop-tilt" => {
                let degrees: f64 = value()?
                    .parse()
                    .map_err(|_| "--loop-tilt takes an angle in degrees")?;
                if !(degrees.is_finite() && degrees > 0.0) {
                    return Err("--loop-tilt takes an angle above 0".into());
                }
                loop_tilt = Some(degrees);
            }
            "--prior-sigma-scale" => {
                prior_sigma_scale = Some(
                    value()?
                        .parse()
                        .map_err(|_| "--prior-sigma-scale takes a factor")?,
                );
            }
            "--loop-depth" => {
                loop_depth = Some(value()?.parse().map_err(|_| "--loop-depth takes metres")?);
            }
            "--match-inliers" => {
                match_limits.min_inliers = value()?
                    .parse()
                    .map_err(|_| "--match-inliers takes a number")?;
            }
            "--match-depth" => {
                match_limits.max_depth_m =
                    value()?.parse().map_err(|_| "--match-depth takes metres")?;
            }
            "--match-quality" => match_limits.quality = match_quality(&value()?)?,
            other => return Err(format!("unknown option {other}")),
        }
    }
    Ok(Args {
        calibration: calibration.ok_or("--calibration is required")?,
        config: config.ok_or("--config is required")?,
        out_dir: out_dir.ok_or("--out-dir is required")?,
        save_map,
        optimize_every_k,
        periodic_iterations,
        loop_factors,
        propagate,
        pose_graph,
        loop_depth,
        loop_sigma,
        loop_sigma_scale,
        loop_tilt,
        prior_sigma_scale,
        loop_pointwise,
        moving_tracks,
        static_hold,
        moving,
        match_limits,
    })
}

/// The IMU sample that levels the first pose, for a frame at `t_ns`: the
/// newest one up to it, or with `span_s` the mean of those in that many
/// seconds up to it, over which the platform must be at rest.
fn levelling_sample(imu: &[ImuSample], t_ns: i64, span_s: Option<f64>) -> Option<ImuSample> {
    let newest = *imu.iter().rev().find(|s| s.timestamp_ns <= t_ns)?;
    let Some(span_s) = span_s else {
        return Some(newest);
    };
    let from_ns = t_ns - (span_s * 1e9).round() as i64;
    let span: Vec<&ImuSample> = imu
        .iter()
        .filter(|s| (from_ns..=t_ns).contains(&s.timestamp_ns))
        .collect();
    if span.is_empty() {
        return Some(newest);
    }
    let n = span.len() as f64;
    Some(ImuSample::new(
        newest.timestamp_ns,
        span.iter().map(|s| s.gyro_rad_s).sum::<Vector3<f64>>() / n,
        span.iter().map(|s| s.accel_m_s2).sum::<Vector3<f64>>() / n,
    ))
}

fn main() {
    if let Err(error) = run() {
        eprintln!("basalt_vio_stream_server: {error}");
        std::process::exit(1);
    }
}

fn numbers(fields: &[&str]) -> Result<Vec<f64>, String> {
    fields
        .iter()
        .map(|f| f.parse::<f64>().map_err(|_| format!("bad number {f:?}")))
        .collect()
}

fn pose_fields(pose: &SE3) -> String {
    let t = pose.translation;
    let q = pose.rotation.quaternion();
    format!(
        "{:.6} {:.6} {:.6} {:.8} {:.8} {:.8} {:.8}",
        t.x, t.y, t.z, q.i, q.j, q.k, q.w
    )
}

#[allow(clippy::too_many_lines)]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args = parse_args()?;
    fs::create_dir_all(&args.out_dir)?;
    let calibration = BasaltCalibration::from_path(&args.calibration)?;
    let mut config = BasaltConfig::from_json(&fs::read_to_string(&args.config)?)?;
    // As in basalt_euroc_online_slam_demo: urgent keyframes on.
    for (key, value) in [
        ("config.vio_urgent_kf_keypoints_thresh", json!(0.5)),
        ("config.vio_urgent_min_frames_after_kf", json!(2)),
    ] {
        config.values.entry(key.to_string()).or_insert(value);
    }
    let level_over_s = config.init_accel_average_s()?;
    let mut adapter = BasaltVioEstimatorAdapter::from_config(&calibration, &config)?;
    adapter.estimator.set_lean_marg_data(true);
    if args.moving_tracks {
        adapter.estimator.set_moving_track_filter(args.moving);
    }

    let online_mapper = OnlineNfrMapper::new(
        config.mapper_config()?,
        calibration.clone(),
        config.offline_mapper_config()?,
        config.mapper_global_ba_config()?,
        OnlineMapperConfig {
            imu_samples: Arc::from([]),
            optimize_every_k: args.optimize_every_k,
            periodic_iterations: args
                .periodic_iterations
                .unwrap_or(OnlineMapperConfig::default().periodic_iterations),
            loop_closure_factors: args.loop_factors,
            propagate_merge_correction: args.propagate,
            pose_graph_loops: args.pose_graph,
            pose_graph_max_depth_m: args
                .loop_depth
                .unwrap_or(OnlineMapperConfig::default().pose_graph_max_depth_m),
            pose_graph_pointwise_deg: args.loop_pointwise.unwrap_or(0.0),
            ..OnlineMapperConfig::default()
        },
    );

    let (sender, receiver) = mpsc::sync_channel::<MargData>(64);
    let anchor: Anchor = Arc::new(Mutex::new(None));
    let anchor_for_mapper = Arc::clone(&anchor);
    let solved: Solution = Arc::new(Mutex::new(BTreeMap::new()));
    let solved_for_mapper = Arc::clone(&solved);
    let priors: Arc<Mutex<Vec<FramePrior>>> = Arc::new(Mutex::new(Vec::new()));
    let priors_for_mapper = Arc::clone(&priors);
    let pose_graph = args.pose_graph;
    let mut pose_graph_config = PoseGraphConfig::default();
    if let Some(scale) = args.prior_sigma_scale {
        pose_graph_config.prior_sigma_scale = scale;
    }
    if let Some(scale) = args.loop_sigma_scale {
        pose_graph_config.loop_sigma_scale = scale;
    }
    if let Some(degrees) = args.loop_tilt {
        pose_graph_config.max_loop_tilt = degrees.to_radians();
    }
    if let Some(sigma) = args.loop_sigma {
        pose_graph_config.loop_position_sigma = sigma;
        pose_graph_config.max_loop_position_residual = 3.0 * sigma;
    }
    let mapper_handle = thread::spawn(move || {
        let mut mapper = online_mapper;
        let mut pose_graph_loops = 0usize;
        let mut pose_graph_priors = 0usize;
        let mut pending: Option<u64> = None;
        let mut merges = 0usize;
        let mut errors = Vec::new();
        while let Ok(mut packet) = receiver.recv() {
            match mapper.ingest_packet(&mut packet, None) {
                Ok(report) => {
                    let keyframe_priors = keyframe_priors(
                        &priors_for_mapper.lock().expect("lock"),
                        mapper.pose_graph_keyframes(),
                    );
                    if pose_graph
                        && (mapper.pose_graph_edges().len() > pose_graph_loops
                            || keyframe_priors.len() > pose_graph_priors)
                    {
                        // A new loop or prior: solve the 4-DoF pose graph and
                        // answer from its newest keyframe (the first keyframe
                        // is held at its VIO pose, so the gauge is the VIO's).
                        pose_graph_loops = mapper.pose_graph_edges().len();
                        pose_graph_priors = keyframe_priors.len();
                        let started = std::time::Instant::now();
                        let solution = mapper
                            .solve_pose_graph_with_priors(&pose_graph_config, &keyframe_priors);
                        if let (Some((&key, pose)), Some((&first, first_pose))) = (
                            solution.poses.iter().next_back(),
                            solution.poses.iter().next(),
                        ) {
                            merges += 1;
                            *anchor_for_mapper.lock().expect("lock") = Some(MergedAnchor {
                                newest: (key, pose.clone()),
                                first: (first, first_pose.clone()),
                                merges,
                            });
                        }
                        (*solved_for_mapper.lock().expect("lock")).clone_from(&solution.poses);
                        eprintln!(
                            "pose graph: {} keyframes, {} loops used, {} dropped, {} priors used, {} dropped, {:.1} ms",
                            solution.poses.len(),
                            solution.loops_used,
                            solution.loops_dropped,
                            solution.priors_used,
                            solution.priors_dropped,
                            started.elapsed().as_secs_f64() * 1e3
                        );
                    }
                    if report.optimize_merge.is_some() && !pose_graph {
                        if let Some(key) = pending.take() {
                            let poses = &mapper.inner().frame_poses;
                            if let (Some(pose), Some((first, first_pose))) =
                                (poses.get(&key), poses.iter().next())
                            {
                                merges += 1;
                                *anchor_for_mapper.lock().expect("lock") = Some(MergedAnchor {
                                    newest: (key, pose.clone()),
                                    first: (*first, first_pose.clone()),
                                    merges,
                                });
                            }
                        }
                    }
                    if report.optimize_triggered {
                        pending = mapper.inner().frame_poses.keys().next_back().copied();
                    }
                    if report.accepted_loop_pair_count > 0 {
                        eprintln!(
                            "mapper: {} loop pairs accepted",
                            report.accepted_loop_pair_count
                        );
                    }
                }
                Err(error) => errors.push(error.to_string()),
            }
        }
        (mapper, errors)
    });

    let mut imu: Vec<ImuSample> = Vec::new();
    let mut frame_id: u64 = 0;
    let mut last_frame_ns: Option<i64> = None;
    let mut sent_images = SentImageFilter::new();
    let mut vio_trajectory: BTreeMap<u64, (i64, SE3)> = BTreeMap::new();
    let mut frame_at: BTreeMap<i64, u64> = BTreeMap::new();
    let camera = *calibration.camera(0).ok_or("no cam0 in the calibration")?;
    let mut causal: Vec<(i64, SE3)> = Vec::new();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    let mut hold = args.static_hold.then(StaticHold::default);

    for line in io::stdin().lock().lines() {
        let line = line?;
        let fields: Vec<&str> = line.split_whitespace().collect();
        match fields.first().copied() {
            Some("I") if fields.len() == 8 => {
                let v = numbers(&fields[2..])?;
                imu.push(ImuSample::new(
                    fields[1].parse()?,
                    Vector3::new(v[0], v[1], v[2]),
                    Vector3::new(v[3], v[4], v[5]),
                ));
            }
            Some("F") if fields.len() == 4 => {
                let t_ns: i64 = fields[1].parse()?;
                let cam0 = read_camera_image(fields[2])?;
                let cam1 = read_camera_image(fields[3])?;
                // As EurocSensorDataset::frame: the samples after the last
                // frame through this one; frame zero also levels its pose,
                // with the newest sample or the mean over
                // `config.vio_init_accel_average_s`.
                let interval: Vec<ImuSample> = imu
                    .iter()
                    .filter(|s| last_frame_ns.is_none_or(|p| s.timestamp_ns > p))
                    .filter(|s| s.timestamp_ns <= t_ns)
                    .copied()
                    .collect();
                let initialization_imu = (frame_id == 0)
                    .then(|| levelling_sample(&imu, t_ns, level_over_s))
                    .flatten();
                imu.retain(|s| s.timestamp_ns > t_ns);
                if let Some(hold) = hold.as_mut() {
                    if hold.observe(&interval) {
                        adapter.estimator.add_external_factor(hold.factor(frame_id));
                    }
                }
                let frame = EurocSensorFrame {
                    frame_id,
                    timestamp_ns: t_ns,
                    cam0,
                    cam1: Some(cam1),
                    cam0_path: PathBuf::from(fields[2]),
                    cam1_path: Some(PathBuf::from(fields[3])),
                    imu: interval,
                    initialization_imu,
                };
                let output = adapter.process(frame)?;
                let vio = output.estimator.state.imu_to_world.clone();
                vio_trajectory.insert(frame_id, (t_ns, vio.clone()));
                frame_at.insert(t_ns, frame_id);
                if output.estimator.marg_data.is_mapper_packet() {
                    let mut marg = output.estimator.marg_data;
                    sent_images.strip_sent(&mut marg);
                    sender.send(marg).map_err(|_| "the mapper thread ended")?;
                }
                let (corrected, corrections) = match &*anchor.lock().expect("lock") {
                    Some(merged) => match (
                        vio_trajectory.get(&merged.newest.0),
                        vio_trajectory.get(&merged.first.0),
                    ) {
                        (Some((_, vio_at_key)), Some((_, vio_at_first))) => {
                            let gauge = yaw_and_translation(
                                &vio_at_first.compose(&merged.first.1.inverse()),
                            );
                            (
                                gauge
                                    .compose(&merged.newest.1)
                                    .compose(&vio_at_key.inverse())
                                    .compose(&vio),
                                merged.merges,
                            )
                        }
                        _ => (vio.clone(), 0),
                    },
                    None => (vio.clone(), 0),
                };
                writeln!(
                    out,
                    "P {t_ns} {} {} {} {corrections}",
                    pose_fields(&corrected),
                    pose_fields(&vio),
                    output.tracks.observations.len(),
                )?;
                out.flush()?;
                causal.push((t_ns, corrected));
                last_frame_ns = Some(t_ns);
                frame_id += 1;
            }
            Some("M") if fields.len() == 4 || fields.len() == 11 => {
                let prior = if fields.len() == 11 {
                    let v = numbers(&fields[4..])?;
                    Some(SE3 {
                        rotation: UnitQuaternion::from_quaternion(Quaternion::new(
                            v[6], v[3], v[4], v[5],
                        )),
                        translation: Vector3::new(v[0], v[1], v[2]),
                    })
                } else {
                    None
                };
                match match_peer(
                    &camera,
                    Path::new(fields[1]),
                    Path::new(fields[2]),
                    Path::new(fields[3]),
                    args.match_limits,
                    prior.as_ref(),
                )? {
                    Some((pose, inliers)) => writeln!(out, "M {inliers} {}", pose_fields(&pose))?,
                    None => writeln!(out, "M 0")?,
                }
                out.flush()?;
            }
            Some("A") if fields.len() == 11 => {
                let t_ns: i64 = fields[1].parse()?;
                let v = numbers(&fields[2..])?;
                let pose = SE3 {
                    rotation: UnitQuaternion::from_quaternion(Quaternion::new(
                        v[8], v[5], v[6], v[7],
                    )),
                    translation: Vector3::new(v[2], v[3], v[4]),
                };
                match frame_at
                    .get(&t_ns)
                    .and_then(|id| Some((*id, vio_trajectory.get(id)?.1.clone())))
                {
                    Some((frame, vio)) => {
                        priors.lock().expect("lock").push(FramePrior {
                            frame,
                            pose,
                            vio,
                            position_sigma: v[0],
                            yaw_sigma: v[1].to_radians(),
                        });
                        writeln!(out, "A ok")?;
                    }
                    None => writeln!(out, "A unknown")?,
                }
                out.flush()?;
            }
            Some("W") if fields.len() == 2 => {
                let t_ns: i64 = fields[1].parse()?;
                match frame_at
                    .get(&t_ns)
                    .and_then(|id| Some((*id, &vio_trajectory.get(id)?.1)))
                {
                    Some((frame, vio)) => {
                        let pose = corrected_frame(
                            &solved.lock().expect("lock"),
                            &vio_trajectory,
                            frame,
                            vio,
                        );
                        writeln!(out, "W {}", pose_fields(&pose))?;
                    }
                    None => writeln!(out, "W unknown")?,
                }
                out.flush()?;
            }
            Some("Q") => break,
            Some(_) => return Err(format!("bad line {line:?}").into()),
            None => {}
        }
    }
    drop(sender);
    let (mut mapper, errors) = mapper_handle.join().map_err(|_| "mapper thread panicked")?;
    if let Some(error) = errors.first() {
        return Err(format!("mapper: {error}").into());
    }
    if vio_trajectory.is_empty() {
        return Ok(());
    }
    let report = mapper.finalize()?;
    let mapper_poses = visloc_basalt::mapper_correction::result_keyframe_poses(&report.result);
    let interpolated = propagate_interpolated(&vio_trajectory, &mapper_poses)?;
    fs::write(
        args.out_dir.join("trajectory_online.tum"),
        tum_string(&interpolated),
    )?;
    let vio: Vec<(i64, SE3)> = vio_trajectory.values().cloned().collect();
    fs::write(args.out_dir.join("trajectory_vio.tum"), tum_string(&vio))?;
    if args.pose_graph {
        // Every frame where the last pose graph puts it, loops and priors
        // included: what a map is best rebuilt on after the flight.
        let solution = solved.lock().expect("lock");
        let last: Vec<(i64, SE3)> = vio_trajectory
            .iter()
            .map(|(frame, (t, vio))| (*t, corrected_frame(&solution, &vio_trajectory, *frame, vio)))
            .collect();
        fs::write(args.out_dir.join("trajectory_final.tum"), tum_string(&last))?;
    }
    fs::write(
        args.out_dir.join("trajectory_causal.tum"),
        tum_string(&causal),
    )?;
    fs::write(
        args.out_dir.join("trajectory_online_kf.tum"),
        &report.trajectory_tum,
    )?;
    if let Some(map_dir) = &args.save_map {
        let inner = mapper.inner();
        let export = inner.localization_map()?;
        let saved = map_files::save(
            map_dir,
            &export,
            &calibration,
            inner.feature_config.max_points,
            &map_files::Frontend {
                local_contrast: None,
                smoothing: None,
                quality_level: None,
            },
            false,
        )?;
        eprintln!(
            "saved map: images={} landmarks={} -> {}",
            saved["images"],
            saved["landmarks"],
            map_dir.display()
        );
    }
    eprintln!(
        "frames={} out={}",
        vio_trajectory.len(),
        args.out_dir.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(x: f64, y: f64, yaw: f64) -> SE3 {
        SE3 {
            rotation: UnitQuaternion::from_axis_angle(&Vector3::z_axis(), yaw),
            translation: Vector3::new(x, y, 0.0),
        }
    }

    #[test]
    fn a_frame_moves_with_the_keyframe_before_it() {
        // Frames 0..4 along x on the VIO; the graph holds keyframe 0 and
        // moves keyframe 2 half a metre sideways.
        let vio: BTreeMap<u64, (i64, SE3)> = (0..5)
            .map(|i| (i, (i as i64, at(i as f64, 0.0, 0.0))))
            .collect();
        let solution: BTreeMap<u64, SE3> = [(0, at(0.0, 0.0, 0.0)), (2, at(2.0, 0.5, 0.0))]
            .into_iter()
            .collect();
        let before = corrected_frame(&solution, &vio, 1, &vio[&1].1);
        let after = corrected_frame(&solution, &vio, 3, &vio[&3].1);
        assert!((before.translation - Vector3::new(1.0, 0.0, 0.0)).norm() < 1e-9);
        assert!((after.translation - Vector3::new(3.0, 0.5, 0.0)).norm() < 1e-9);
    }

    #[test]
    fn the_first_pose_levels_with_the_mean_over_the_rest() {
        let sample = |k: i64| {
            let sway = if k % 2 == 0 { 0.2 } else { -0.2 };
            ImuSample::new(
                k * 5_000_000,
                Vector3::zeros(),
                Vector3::new(sway, 0.0, 9.81),
            )
        };
        // Shaken hard before the span, swaying evenly over it.
        let mut imu: Vec<ImuSample> = (0..=119).map(sample).collect();
        for s in &mut imu[..10] {
            s.accel_m_s2.x = 50.0;
        }
        let t_ns = 119 * 5_000_000;
        let one = levelling_sample(&imu, t_ns, None).unwrap();
        assert_eq!(one.accel_m_s2.x, -0.2);
        let mean = levelling_sample(&imu, t_ns, Some(0.495)).unwrap();
        assert!(mean.accel_m_s2.x.abs() < 1e-12, "{:?}", mean.accel_m_s2);
        assert_eq!(mean.timestamp_ns, t_ns);
        // Nothing within the span: the newest sample.
        let late = levelling_sample(&imu, 10_000_000_000, Some(0.5)).unwrap();
        assert_eq!(late.accel_m_s2.x, -0.2);
        assert!(levelling_sample(&imu, -1, Some(0.5)).is_none());
    }

    #[test]
    fn a_lower_quality_keeps_weak_texture_under_strong_corners() {
        // A checkerboard of full contrast above, one of a tenth below: the
        // corner response goes with the contrast (its least eigenvalue).
        let (width, height) = (160, 160);
        let mut pixels = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                let odd = (x / 16 + y / 16) % 2 == 1;
                let level = match (y < 80, odd) {
                    (true, true) => 250,
                    (true, false) => 0,
                    (false, true) => 60,
                    (false, false) => 50,
                };
                pixels.push(level << 8);
            }
        }
        let image = RawU16Image::new(width, height, pixels).unwrap();
        let below = |quality| {
            let (corners, _) = orb(&image, quality).unwrap();
            corners.iter().filter(|c| c.y > 100.0).count()
        };
        assert_eq!(below(MatchLimits::default().quality), 0);
        assert!(below(0.0005) > 5);
    }

    #[test]
    fn a_match_quality_is_a_share() {
        assert_eq!(match_quality("0.003"), Ok(0.003));
        for wrong in ["0", "1", "-0.1", "NaN", "low"] {
            assert!(match_quality(wrong).is_err(), "{wrong}");
        }
    }

    #[test]
    fn without_a_solution_a_frame_stays_at_its_vio_pose() {
        let vio: BTreeMap<u64, (i64, SE3)> = [(0, (0, at(1.0, 2.0, 0.3)))].into_iter().collect();
        let pose = corrected_frame(&BTreeMap::new(), &vio, 0, &vio[&0].1);
        assert!((pose.translation - Vector3::new(1.0, 2.0, 0.0)).norm() < 1e-9);
    }
}
