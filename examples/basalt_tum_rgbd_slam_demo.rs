//! RGB-D odometry and SLAM on a TUM RGB-D sequence with the Basalt port.
//!
//! The RGB image is tracked by a dense pyramidal LK tracker
//! (`visloc_basalt::dense_lk`; `--frontend basalt` uses Basalt's patch KLT
//! instead). The depth map enters as a *virtual right camera*: every cam0
//! observation with a valid depth `d` gets a cam1 observation at
//! `u - b * fx / d` (the pixel a rectified right camera `b` metres to the
//! right would see), as ORB-SLAM2 does for RGB-D. The estimator runs in stereo
//! visual-only mode (`config.vio_visual_only` with two cameras): no IMU,
//! metric scale from the depth. With `--mapper` the online mapper adds keyframe
//! loop closure and global bundle adjustment, as on EuRoC.
//!
//! ```text
//! cargo run --release --example basalt_tum_rgbd_slam_demo -- \
//!   --tum-dir /path/to/rgbd_dataset_freiburg1_desk \
//!   --config configs/basalt/tum_rgbd/tum_rgbd_config.json \
//!   --out-dir target/tum_rgbd_fr1_desk --mapper
//! ```
//!
//! Writes `trajectory.tum` (each frame's pose when it was processed) and,
//! with `--mapper`, `trajectory_online.tum` (every frame corrected by the
//! mapper's keyframe poses). The settings measured against RTAB-Map are in
//! `docs/tum_rgbd_vs_rtabmap.md`.

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use nalgebra::{UnitQuaternion, Vector2, Vector3};
use serde_json::json;
use visloc_basalt::config::BasaltConfig;
use visloc_basalt::dense_lk::{DenseLkConfig, DenseLkTracker};
use visloc_basalt::mapper::GlobalBaConfig;
use visloc_basalt::mapper_correction::{propagate_interpolated, tum_string};
use visloc_basalt::mapper_online::{
    MapperDepthImage, OnlineMapperConfig, OnlineNfrMapper, SentImageFilter,
};
use visloc_basalt::types::{ImuSample, TrackObservation};
use visloc_basalt::vio::OfImageData;
use visloc_basalt::{
    BasaltCalibration, BasaltVioEstimatorAdapter, RawU16Image, StereoFrame, TimingBreakdown,
};
use visloc_core::geometry::SE3;

#[derive(Debug)]
struct Args {
    tum_dir: PathBuf,
    config: PathBuf,
    out_dir: PathBuf,
    /// Intrinsics and distortion; default: the Freiburg 1/2/3 values picked
    /// by the directory name.
    camera: Option<RadTan>,
    /// Virtual stereo baseline in metres.
    baseline: f64,
    depth_scale: f64,
    min_depth: f64,
    max_depth: f64,
    max_frames: Option<usize>,
    no_rotation_seed: bool,
    frontend: Frontend,
    /// Run the online mapper (keyframe loop closure and global BA).
    mapper: bool,
    match_top_k: usize,
    loop_gap_keyframes: u64,
    feature_quality: Option<f32>,
    /// Dense LK settings (`--lk-fb-threshold`, `--lk-levels`).
    lk: DenseLkConfig,
    /// Mapper relative-pose factors: one joint factor per marginalized
    /// keyframe (`--mapper-joint-factors`) and their weight
    /// (`--mapper-relative-pose-weight`).
    mapper_joint_factors: bool,
    mapper_relative_pose_weight: Option<f64>,
    /// Older keyframes tried as loop candidates per keyframe
    /// (`--loop-candidates`, `OnlineMapperConfig::loop_candidates_top_k`).
    loop_candidates: usize,
    /// Mapper feature pyramid (`--mapper-pyramid-levels`,
    /// `--mapper-pyramid-scale`; `OnlineMapperConfig::feature_pyramid_levels`).
    pyramid_levels: usize,
    pyramid_scale: f64,
    /// Inverse-depth standard deviation (1/m) of the depth residuals in the
    /// mapper's global BA (`--mapper-depth-std`,
    /// `GlobalBaConfig::depth_inverse_std`); `None` keeps the BA bearing-only.
    mapper_depth_std: Option<f64>,
    /// Drop the tracks whose 3D motion between consecutive depth frames
    /// disagrees with a RANSAC rigid motion (`--rigid-track-check`).
    rigid_track_check: bool,
    /// `OnlineMapperConfig::match_distinct_radius_px`
    /// (`--mapper-match-distinct-px`).
    match_distinct_px: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Frontend {
    /// The dense pyramidal LK tracker (`visloc_basalt::dense_lk`).
    DenseLk,
    /// Basalt's own patch KLT.
    Basalt,
}

impl Args {
    fn usage() -> &'static str {
        "usage: basalt_tum_rgbd_slam_demo --tum-dir DIR --config JSON --out-dir DIR \
         [--intrinsics fx,fy,cx,cy[,k1,k2,p1,p2,k3]] [--baseline M] [--depth-scale S] [--min-depth M] \
         [--max-depth M] [--max-frames N] [--frontend lk|basalt] [--no-rotation-seed] [--mapper] \
         [--match-top-k N] [--loop-gap-keyframes N] [--feature-quality Q] [--lk-fb-threshold PX] [--lk-levels N] \
         [--mapper-joint-factors] [--mapper-relative-pose-weight W] \
         [--loop-candidates N] [--mapper-pyramid-levels N] [--mapper-pyramid-scale S] \
         [--mapper-depth-std S] [--rigid-track-check] [--mapper-match-distinct-px PX]"
    }

    fn parse() -> Result<Self, String> {
        let mut tum_dir = None;
        let mut config = None;
        let mut out_dir = None;
        let mut camera = None;
        let mut baseline = 0.08;
        let mut depth_scale = 5000.0;
        let mut min_depth = 0.3;
        let mut max_depth = 4.0;
        let mut max_frames = None;
        let mut no_rotation_seed = false;
        let mut frontend = Frontend::DenseLk;
        let mut mapper = false;
        let mut match_top_k = OnlineMapperConfig::default().match_top_k;
        let mut loop_gap_keyframes = OnlineMapperConfig::default().loop_gap_keyframes;
        let mut feature_quality = None;
        let mut lk = DenseLkConfig::default();
        let mut mapper_joint_factors = false;
        let mut mapper_relative_pose_weight = None;
        let mut loop_candidates = 0;
        let mut pyramid_levels = OnlineMapperConfig::default().feature_pyramid_levels;
        let mut pyramid_scale = OnlineMapperConfig::default().feature_pyramid_scale;
        let mut mapper_depth_std = None;
        let mut rigid_track_check = false;
        let mut match_distinct_px = 0.0;
        let mut arguments = std::env::args().skip(1);
        fn number(option: &str, value: Option<String>) -> Result<f64, String> {
            value
                .ok_or_else(|| format!("{option} needs a value"))?
                .parse()
                .map_err(|error| format!("{option}: {error}"))
        }
        while let Some(argument) = arguments.next() {
            match argument.as_str() {
                "--tum-dir" => tum_dir = arguments.next().map(PathBuf::from),
                "--config" => config = arguments.next().map(PathBuf::from),
                "--out-dir" => out_dir = arguments.next().map(PathBuf::from),
                "--intrinsics" => {
                    let value = arguments.next().ok_or("--intrinsics needs a value")?;
                    let parts = value
                        .split(',')
                        .map(|part| part.trim().parse::<f64>())
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(|error| format!("--intrinsics: {error}"))?;
                    if parts.len() != 4 && parts.len() != 9 {
                        return Err("--intrinsics takes fx,fy,cx,cy[,k1,k2,p1,p2,k3]".into());
                    }
                    let mut d = [0.0; 5];
                    if parts.len() == 9 {
                        d.copy_from_slice(&parts[4..]);
                    }
                    camera = Some(RadTan {
                        k: [parts[0], parts[1], parts[2], parts[3]],
                        d,
                    });
                }
                "--baseline" => baseline = number(&argument, arguments.next())?,
                "--depth-scale" => depth_scale = number(&argument, arguments.next())?,
                "--min-depth" => min_depth = number(&argument, arguments.next())?,
                "--max-depth" => max_depth = number(&argument, arguments.next())?,
                "--max-frames" => max_frames = Some(number(&argument, arguments.next())? as usize),
                "--no-rotation-seed" => no_rotation_seed = true,
                "--mapper" => mapper = true,
                "--match-top-k" => match_top_k = number(&argument, arguments.next())? as usize,
                "--loop-gap-keyframes" => {
                    loop_gap_keyframes = number(&argument, arguments.next())? as u64
                }
                "--feature-quality" => {
                    feature_quality = Some(number(&argument, arguments.next())? as f32)
                }
                "--lk-fb-threshold" => {
                    lk.fb_threshold = number(&argument, arguments.next())? as f32
                }
                "--mapper-joint-factors" => mapper_joint_factors = true,
                "--loop-candidates" => {
                    loop_candidates = number(&argument, arguments.next())? as usize
                }
                "--mapper-relative-pose-weight" => {
                    mapper_relative_pose_weight = Some(number(&argument, arguments.next())?)
                }
                "--mapper-pyramid-levels" => {
                    pyramid_levels = number(&argument, arguments.next())? as usize
                }
                "--mapper-pyramid-scale" => pyramid_scale = number(&argument, arguments.next())?,
                "--mapper-depth-std" => {
                    mapper_depth_std = Some(number(&argument, arguments.next())?)
                }
                "--rigid-track-check" => rigid_track_check = true,
                "--mapper-match-distinct-px" => {
                    match_distinct_px = number(&argument, arguments.next())?
                }
                "--lk-levels" => lk.levels = number(&argument, arguments.next())? as usize,
                "--frontend" => {
                    frontend = match arguments.next().as_deref() {
                        Some("lk") => Frontend::DenseLk,
                        Some("basalt") => Frontend::Basalt,
                        other => return Err(format!("--frontend lk|basalt, got {other:?}")),
                    }
                }
                "-h" | "--help" => return Err(Self::usage().into()),
                other => return Err(format!("unknown argument {other}\n{}", Self::usage())),
            }
        }
        Ok(Self {
            tum_dir: tum_dir.ok_or_else(|| Self::usage().to_string())?,
            config: config.ok_or_else(|| Self::usage().to_string())?,
            out_dir: out_dir.ok_or_else(|| Self::usage().to_string())?,
            camera,
            baseline,
            depth_scale,
            min_depth,
            max_depth,
            max_frames,
            no_rotation_seed,
            frontend,
            mapper,
            match_top_k,
            loop_gap_keyframes,
            feature_quality,
            lk,
            mapper_joint_factors,
            mapper_relative_pose_weight,
            loop_candidates,
            pyramid_levels,
            pyramid_scale,
            mapper_depth_std,
            rigid_track_check,
            match_distinct_px,
        })
    }
}

/// A pinhole camera with radial-tangential distortion (OpenCV's
/// `k1 k2 p1 p2 k3`), as the TUM RGB-D benchmark calibrates its Kinects.
#[derive(Debug, Clone, Copy)]
struct RadTan {
    k: [f64; 4],
    d: [f64; 5],
}

impl RadTan {
    /// Undistorted pixel (same `fx fy cx cy`) of a distorted one: the inverse
    /// of the distortion by fixed-point iteration, as OpenCV's
    /// `undistortPoints`.
    fn undistort(&self, u: f64, v: f64) -> (f64, f64) {
        let [fx, fy, cx, cy] = self.k;
        let [k1, k2, p1, p2, k3] = self.d;
        let (xd, yd) = ((u - cx) / fx, (v - cy) / fy);
        let (mut x, mut y) = (xd, yd);
        for _ in 0..20 {
            let r2 = x * x + y * y;
            let radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
            let dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
            let dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
            x = (xd - dx) / radial;
            y = (yd - dy) / radial;
        }
        (fx * x + cx, fy * y + cy)
    }

    /// Distorted pixel of a normalized image point.
    fn distort(&self, x: f64, y: f64) -> (f64, f64) {
        let [fx, fy, cx, cy] = self.k;
        let [k1, k2, p1, p2, k3] = self.d;
        let r2 = x * x + y * y;
        let radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
        let xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
        let yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
        (fx * xd + cx, fy * yd + cy)
    }
}

/// TUM RGB-D calibration by Freiburg sensor (the benchmark's
/// "Calibration of the color camera"); Freiburg 3's images are already
/// undistorted.
fn freiburg_calibration(dir: &Path) -> Option<RadTan> {
    let name = dir.file_name()?.to_string_lossy().to_string();
    if name.contains("freiburg1") {
        Some(RadTan {
            k: [517.306408, 516.469215, 318.643040, 255.313989],
            d: [0.262383, -0.953104, -0.005358, 0.002628, 1.163314],
        })
    } else if name.contains("freiburg2") {
        Some(RadTan {
            k: [520.908620, 521.007327, 325.141442, 249.701764],
            d: [0.231222, -0.784899, -0.003257, -0.000105, 0.917205],
        })
    } else if name.contains("freiburg3") {
        Some(RadTan {
            k: [535.4, 539.2, 320.1, 247.6],
            d: [0.0; 5],
        })
    } else {
        None
    }
}

fn read_list(path: &Path) -> Result<Vec<(f64, String)>, String> {
    let text = fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()))?;
    Ok(text
        .lines()
        .filter(|line| !line.starts_with('#'))
        .filter_map(|line| {
            let mut parts = line.split_whitespace();
            let stamp = parts.next()?.parse().ok()?;
            Some((stamp, parts.next()?.to_string()))
        })
        .collect())
}

/// RGB/depth pairs, associated as TUM's `associate.py` does: greedy by the
/// smallest time difference, at most 20 ms apart.
fn associate(rgb: &[(f64, String)], depth: &[(f64, String)]) -> Vec<(f64, String, String)> {
    let mut candidates = Vec::new();
    for (i, (a, _)) in rgb.iter().enumerate() {
        let start = depth.partition_point(|(b, _)| *b < a - 0.02);
        for (j, (b, _)) in depth.iter().enumerate().skip(start) {
            if *b > a + 0.02 {
                break;
            }
            candidates.push(((a - b).abs(), i, j));
        }
    }
    candidates.sort_by(|x, y| x.partial_cmp(y).expect("finite"));
    let (mut used_rgb, mut used_depth) = (vec![false; rgb.len()], vec![false; depth.len()]);
    let mut pairs = Vec::new();
    for (_, i, j) in candidates {
        if used_rgb[i] || used_depth[j] {
            continue;
        }
        used_rgb[i] = true;
        used_depth[j] = true;
        pairs.push((i, j));
    }
    pairs.sort_unstable();
    pairs
        .into_iter()
        .map(|(i, j)| (rgb[i].0, rgb[i].1.clone(), depth[j].1.clone()))
        .collect()
}

fn grey_image(path: &Path) -> Result<RawU16Image, String> {
    let image = image::open(path)
        .map_err(|error| format!("{}: {error}", path.display()))?
        .to_luma8();
    let (width, height) = (image.width() as usize, image.height() as usize);
    let pixels = image
        .into_raw()
        .into_iter()
        .map(|v| u16::from(v) << 8)
        .collect();
    RawU16Image::new(width, height, pixels)
        .map_err(|error| format!("{}: {error:?}", path.display()))
}

struct DepthImage {
    width: usize,
    height: usize,
    metres: Vec<f32>,
}

impl DepthImage {
    fn open(path: &Path, scale: f64) -> Result<Self, String> {
        let image = image::open(path)
            .map_err(|error| format!("{}: {error}", path.display()))?
            .to_luma16();
        let (width, height) = (image.width() as usize, image.height() as usize);
        let metres = image
            .into_raw()
            .into_iter()
            .map(|v| (f64::from(v) / scale) as f32)
            .collect();
        Ok(Self {
            width,
            height,
            metres,
        })
    }

    /// Depth at the nearest pixel, if it and its 3x3 neighbourhood are valid
    /// and agree (no depth edge: a keypoint on an occlusion boundary would
    /// get the depth of either side).
    fn at(&self, u: f64, v: f64, min_depth: f64, max_depth: f64) -> Option<f64> {
        let (x, y) = (u.round() as isize, v.round() as isize);
        if x < 1 || y < 1 || x + 1 >= self.width as isize || y + 1 >= self.height as isize {
            return None;
        }
        let centre = f64::from(self.metres[y as usize * self.width + x as usize]);
        if !(min_depth..=max_depth).contains(&centre) {
            return None;
        }
        for dy in -1..=1 {
            for dx in -1..=1 {
                let d = f64::from(self.metres[(y + dy) as usize * self.width + (x + dx) as usize]);
                if d <= 0.0 || (d - centre).abs() > 0.01 + 0.03 * centre {
                    return None;
                }
            }
        }
        Some(centre)
    }
}

/// Two pinhole cameras (double sphere with xi = alpha = 0 is the pinhole
/// model): cam0 the RGB camera, cam1 the virtual right camera `baseline`
/// metres along its x axis. The body frame is cam0.
fn virtual_stereo_calibration(
    k: [f64; 4],
    baseline: f64,
    width: usize,
    height: usize,
) -> Result<BasaltCalibration, String> {
    let camera = json!({
        "camera_type": "ds",
        "intrinsics": {"fx": k[0], "fy": k[1], "cx": k[2], "cy": k[3], "xi": 0.0, "alpha": 0.0}
    });
    let pose = |px: f64| json!({"px": px, "py": 0.0, "pz": 0.0, "qx": 0.0, "qy": 0.0, "qz": 0.0, "qw": 1.0});
    let calibration = json!({
        "value0": {
            "T_imu_cam": [pose(0.0), pose(baseline)],
            "intrinsics": [camera.clone(), camera],
            "resolution": [[width, height], [width, height]],
            "calib_accel_bias": vec![0.0; 9],
            "calib_gyro_bias": vec![0.0; 12],
            "imu_update_rate": 200.0,
            "accel_noise_std": [0.016, 0.016, 0.016],
            "gyro_noise_std": [0.000282, 0.000282, 0.000282],
            "accel_bias_std": [0.001, 0.001, 0.001],
            "gyro_bias_std": [0.0001, 0.0001, 0.0001],
            "T_mocap_world": pose(0.0),
            "T_imu_marker": pose(0.0),
            "mocap_time_offset_ns": 0,
            "mocap_to_imu_offset_ns": 0,
            "cam_time_offset_ns": 0
        }
    });
    BasaltCalibration::from_json_str(&calibration.to_string()).map_err(|error| format!("{error:?}"))
}

/// Undistorts the cam0 observations (the frontend tracks on the raw image)
/// and adds a cam1 observation from depth for each one. Depth is registered to
/// the raw RGB image, so it is read at the distorted pixel.
fn add_virtual_right(
    observations: &mut Vec<TrackObservation>,
    depth: &DepthImage,
    camera: &RadTan,
    args: &Args,
) -> usize {
    let mut added = Vec::new();
    for observation in observations.iter_mut().filter(|o| o.camera_id == 0) {
        let depth_at = depth.at(
            observation.pixel.x,
            observation.pixel.y,
            args.min_depth,
            args.max_depth,
        );
        let (u, v) = camera.undistort(observation.pixel.x, observation.pixel.y);
        observation.pixel.x = u;
        observation.pixel.y = v;
        let Some(d) = depth_at else {
            continue;
        };
        let u_right = u - args.baseline * camera.k[0] / d;
        if u_right < 0.0 {
            continue;
        }
        let mut right = observation.clone();
        right.camera_id = 1;
        right.pixel.x = u_right;
        added.push(right);
    }
    let count = added.len();
    observations.retain(|o| o.camera_id == 0);
    observations.extend(added);
    observations.sort_by_key(|o| (o.track_id, o.camera_id));
    count
}

/// The body rotation from the last frame to `timestamp_ns` under constant
/// angular velocity: the last interval's rotation, scaled to this one.
fn predicted_rotation(last_two: &[(i64, SE3)], timestamp_ns: i64) -> Option<UnitQuaternion<f64>> {
    let [(t0, pose0), (t1, pose1)] = last_two else {
        return None;
    };
    let (dt_previous, dt) = ((t1 - t0) as f64, (timestamp_ns - t1) as f64);
    if dt_previous <= 0.0 || dt <= 0.0 {
        return None;
    }
    let relative = pose0.rotation.inverse() * pose1.rotation;
    Some(UnitQuaternion::from_scaled_axis(
        relative.scaled_axis() * (dt / dt_previous),
    ))
}

/// Two gyro samples spanning `(t_last, timestamp_ns]` whose integral is
/// `rotation`, for the Basalt KLT's gyro seed.
fn pseudo_gyro(
    rotation: &UnitQuaternion<f64>,
    last_two: &[(i64, SE3)],
    timestamp_ns: i64,
) -> Vec<ImuSample> {
    let Some((t1, _)) = last_two.last() else {
        return Vec::new();
    };
    let rate = rotation.scaled_axis() / ((timestamp_ns - t1) as f64 * 1e-9);
    vec![
        ImuSample::new(*t1, rate, Vector3::zeros()),
        ImuSample::new(timestamp_ns, rate, Vector3::zeros()),
    ]
}

/// Bilinear lookup table that removes the lens distortion of an image
/// (OpenCV's `initUndistortRectifyMap` + `remap` with the same intrinsics).
struct UndistortMap {
    width: usize,
    height: usize,
    /// Source position (distorted image) of each output pixel.
    source: Vec<(f32, f32)>,
}

impl UndistortMap {
    fn new(camera: &RadTan, width: usize, height: usize) -> Self {
        let [fx, fy, cx, cy] = camera.k;
        let source = (0..height)
            .flat_map(|v| (0..width).map(move |u| (u, v)))
            .map(|(u, v)| {
                let (x, y) = camera.distort((u as f64 - cx) / fx, (v as f64 - cy) / fy);
                (x as f32, y as f32)
            })
            .collect();
        Self {
            width,
            height,
            source,
        }
    }

    /// The depth map in the undistorted image, nearest source pixel (a
    /// blend across a depth edge would invent a surface); zero outside
    /// `[min_depth, max_depth]`.
    fn apply_depth(&self, depth: &DepthImage, min_depth: f64, max_depth: f64) -> Vec<f32> {
        let range = min_depth as f32..=max_depth as f32;
        self.source
            .iter()
            .map(|&(x, y)| {
                let (x, y) = (x.round(), y.round());
                if !(x >= 0.0 && y >= 0.0) {
                    return 0.0;
                }
                let (x, y) = (x as usize, y as usize);
                if x >= depth.width || y >= depth.height {
                    return 0.0;
                }
                let value = depth.metres[y * depth.width + x];
                if range.contains(&value) {
                    value
                } else {
                    0.0
                }
            })
            .collect()
    }

    fn apply(&self, image: &RawU16Image) -> Vec<u16> {
        let pixels = image.pixels();
        self.source
            .iter()
            .map(|&(x, y)| {
                if !(x >= 0.0 && y >= 0.0) {
                    return 0;
                }
                let (x0, y0) = (x as usize, y as usize);
                if x0 + 1 >= self.width || y0 + 1 >= self.height {
                    return 0;
                }
                let (ax, ay) = (x - x0 as f32, y - y0 as f32);
                let at = |xx: usize, yy: usize| f32::from(pixels[yy * self.width + xx]);
                let top = at(x0, y0) * (1.0 - ax) + at(x0 + 1, y0) * ax;
                let bottom = at(x0, y0 + 1) * (1.0 - ax) + at(x0 + 1, y0 + 1) * ax;
                (top * (1.0 - ay) + bottom * ay).round() as u16
            })
            .collect()
    }
}

fn write_tum(path: &Path, poses: &BTreeMap<i64, SE3>) -> std::io::Result<()> {
    let mut file = std::io::BufWriter::new(fs::File::create(path)?);
    for (timestamp_ns, pose) in poses {
        let q: &UnitQuaternion<f64> = &pose.rotation;
        let t: &Vector3<f64> = &pose.translation;
        writeln!(
            file,
            "{:.6} {:.9} {:.9} {:.9} {:.9} {:.9} {:.9} {:.9}",
            *timestamp_ns as f64 * 1e-9,
            t.x,
            t.y,
            t.z,
            q.i,
            q.j,
            q.k,
            q.w
        )?;
    }
    Ok(())
}

fn drop_contains(ids: &[u64], id: u64) -> bool {
    ids.contains(&id)
}

/// The camera-frame 3D point of each cam0 track with a valid depth.
fn track_points(
    observations: &[TrackObservation],
    depth: &DepthImage,
    camera: &RadTan,
    args: &Args,
) -> BTreeMap<u64, Vector3<f64>> {
    observations
        .iter()
        .filter(|o| o.camera_id == 0)
        .filter_map(|o| {
            let d = depth.at(o.pixel.x, o.pixel.y, args.min_depth, args.max_depth)?;
            let (u, v) = camera.undistort(o.pixel.x, o.pixel.y);
            let [fx, fy, cx, cy] = camera.k;
            Some((
                o.track_id,
                Vector3::new((u - cx) / fx * d, (v - cy) / fy * d, d),
            ))
        })
        .collect()
}

/// The rigid motion `q = R p + t` through three point pairs (Kabsch).
fn kabsch(
    p: &[Vector3<f64>],
    q: &[Vector3<f64>],
) -> Option<(nalgebra::Matrix3<f64>, Vector3<f64>)> {
    let n = p.len() as f64;
    let (mp, mq) = (
        p.iter().sum::<Vector3<f64>>() / n,
        q.iter().sum::<Vector3<f64>>() / n,
    );
    let mut h = nalgebra::Matrix3::zeros();
    for (a, b) in p.iter().zip(q) {
        h += (a - mp) * (b - mq).transpose();
    }
    let svd = h.svd(true, true);
    let (u, v_t) = (svd.u?, svd.v_t?);
    let mut d = nalgebra::Matrix3::identity();
    if (v_t.transpose() * u.transpose()).determinant() < 0.0 {
        d[(2, 2)] = -1.0;
    }
    let r = v_t.transpose() * d * u.transpose();
    Some((r, mq - r * mp))
}

/// Tracks whose depth points in the previous and this frame disagree with
/// the best rigid motion of a deterministic RANSAC (the tolerance grows
/// with depth as Kinect noise does). Empty when too few tracks have depth
/// in both frames or no motion gathers a clear consensus.
fn rigid_outliers(
    previous: &BTreeMap<u64, Vector3<f64>>,
    current: &BTreeMap<u64, Vector3<f64>>,
    seed: u64,
) -> Vec<u64> {
    const MIN_PAIRS: usize = 10;
    const ITERATIONS: usize = 300;
    let pairs: Vec<(u64, Vector3<f64>, Vector3<f64>)> = current
        .iter()
        .filter_map(|(id, q)| previous.get(id).map(|p| (*id, *p, *q)))
        .collect();
    if pairs.len() < MIN_PAIRS {
        return Vec::new();
    }
    let tolerance = |q: &Vector3<f64>| 0.02 + 0.005 * q.z * q.z;
    let inliers_of = |r: &nalgebra::Matrix3<f64>, t: &Vector3<f64>| -> Vec<bool> {
        pairs
            .iter()
            .map(|(_, p, q)| (r * p + t - q).norm() <= tolerance(q))
            .collect()
    };
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let mut next = |n: usize| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as usize) % n
    };
    let mut best: Option<Vec<bool>> = None;
    let mut best_count = 0;
    for _ in 0..ITERATIONS {
        let (a, b, c) = (next(pairs.len()), next(pairs.len()), next(pairs.len()));
        if a == b || b == c || a == c {
            continue;
        }
        let p = [pairs[a].1, pairs[b].1, pairs[c].1];
        let q = [pairs[a].2, pairs[b].2, pairs[c].2];
        let Some((r, t)) = kabsch(&p, &q) else {
            continue;
        };
        let inliers = inliers_of(&r, &t);
        let count = inliers.iter().filter(|&&x| x).count();
        if count > best_count {
            best_count = count;
            best = Some(inliers);
        }
    }
    let Some(best) = best else {
        return Vec::new();
    };
    // Refit on the consensus and classify again.
    let (p, q): (Vec<_>, Vec<_>) = pairs
        .iter()
        .zip(&best)
        .filter(|(_, inlier)| **inlier)
        .map(|((_, p, q), _)| (*p, *q))
        .unzip();
    let Some((r, t)) = kabsch(&p, &q) else {
        return Vec::new();
    };
    let inliers = inliers_of(&r, &t);
    let count = inliers.iter().filter(|&&x| x).count();
    if count < 6 || count * 2 < pairs.len() {
        return Vec::new();
    }
    pairs
        .iter()
        .zip(inliers)
        .filter(|(_, inlier)| !*inlier)
        .map(|((id, _, _), _)| *id)
        .collect()
}

/// One frame read ahead of the odometry.
struct PreparedFrame {
    timestamp_ns: i64,
    cam0: RawU16Image,
    depth: DepthImage,
    /// The undistorted depth for the mapper's depth residuals.
    mapper_depth: Option<MapperDepthImage>,
    /// The undistorted image for the mapper's keyframe features.
    of_images: Option<Vec<OfImageData>>,
}

enum MapperMessage {
    Depth(i64, MapperDepthImage),
    Packet(Box<visloc_basalt::vio::MargData>),
}

fn prepare_frame(
    args: &Args,
    undistort_map: Option<&UndistortMap>,
    index: usize,
    stamp: f64,
    rgb_name: &str,
    depth_name: &str,
) -> Result<PreparedFrame, String> {
    let timestamp_ns = (stamp * 1e9).round() as i64;
    let cam0 = grey_image(&args.tum_dir.join(rgb_name))?;
    let depth = DepthImage::open(&args.tum_dir.join(depth_name), args.depth_scale)?;
    let mapper_depth = match (undistort_map, args.mapper_depth_std.is_some()) {
        (Some(map), true) => Some(MapperDepthImage {
            width: map.width,
            height: map.height,
            depth: map
                .apply_depth(&depth, args.min_depth, args.max_depth)
                .into(),
        }),
        _ => None,
    };
    // The mapper detects and matches keyframe features under the pinhole
    // model, so it gets the undistorted image.
    let of_images = match undistort_map {
        Some(map) => Some(vec![OfImageData::new(
            index as u64,
            timestamp_ns,
            0,
            cam0.width(),
            cam0.height(),
            map.apply(&cam0),
        )
        .ok_or("invalid image for the mapper")?]),
        None => None,
    };
    Ok(PreparedFrame {
        timestamp_ns,
        cam0,
        depth,
        mapper_depth,
        of_images,
    })
}

fn run(args: &Args) -> Result<(), Box<dyn std::error::Error>> {
    fs::create_dir_all(&args.out_dir)?;
    let camera = args
        .camera
        .or_else(|| freiburg_calibration(&args.tum_dir))
        .ok_or("pass --intrinsics for a directory that is not a Freiburg sequence")?;
    let k = camera.k;
    let pairs = associate(
        &read_list(&args.tum_dir.join("rgb.txt"))?,
        &read_list(&args.tum_dir.join("depth.txt"))?,
    );
    let frame_count = args.max_frames.unwrap_or(pairs.len()).min(pairs.len());
    let first = grey_image(&args.tum_dir.join(&pairs[0].1))?;
    let calibration = virtual_stereo_calibration(k, args.baseline, first.width(), first.height())?;
    let mut config = BasaltConfig::from_json(&fs::read_to_string(&args.config)?)
        .map_err(|error| format!("{}: {error:?}", args.config.display()))?;
    config
        .values
        .insert("config.vio_visual_only".into(), json!(true));
    // The KLT search of each track starts where the constant-velocity
    // rotation puts it (the frontend's gyro seed, fed with the rotation of
    // the last frame interval as a pseudo gyro; the estimator ignores IMU
    // input in visual-only mode).
    if !args.no_rotation_seed {
        config
            .values
            .insert("config.optical_flow_imu_seed_rotation".into(), json!(true));
    }
    let mut adapter = BasaltVioEstimatorAdapter::from_config(&calibration, &config)?;
    // The mapper needs MargData's post-solve factors, not the diagnostic LM
    // payloads: the lean path gives the same trajectory without
    // re-factorizing every landmark per LM trial.
    adapter.estimator.set_lean_marg_data(true);
    let mut mapper = if args.mapper {
        let mut mapper_config = config.mapper_config()?;
        mapper_config.joint_relative_pose = args.mapper_joint_factors;
        if let Some(weight) = args.mapper_relative_pose_weight {
            mapper_config.relative_pose_weight = weight;
        }
        Some(OnlineNfrMapper::new(
            mapper_config,
            calibration.clone(),
            config.offline_mapper_config()?,
            GlobalBaConfig {
                depth_inverse_std: args.mapper_depth_std.unwrap_or(0.0),
                ..config.mapper_global_ba_config()?
            },
            OnlineMapperConfig {
                // The virtual right camera has no image.
                cam0_only: true,
                deterministic: true,
                match_top_k: args.match_top_k,
                loop_candidates_top_k: args.loop_candidates,
                loop_gap_keyframes: args.loop_gap_keyframes,
                feature_quality_level: args.feature_quality,
                feature_pyramid_levels: args.pyramid_levels,
                feature_pyramid_scale: args.pyramid_scale,
                match_distinct_radius_px: args.match_distinct_px,
                ..OnlineMapperConfig::default()
            },
        ))
    } else {
        None
    };
    let undistort_map = mapper
        .is_some()
        .then(|| UndistortMap::new(&camera, first.width(), first.height()));
    let mut vio_trajectory: BTreeMap<u64, (i64, SE3)> = BTreeMap::new();
    let mut tracker = (args.frontend == Frontend::DenseLk).then(|| DenseLkTracker::new(args.lk));

    let mut trajectory = BTreeMap::new();
    let mut last_two: Vec<(i64, SE3)> = Vec::new();
    let mut depth_observations = 0usize;
    let (mut retained_total, mut previous_total) = (0usize, 0usize);
    let mut previous_tracks = 0usize;
    let started = Instant::now();
    // Main-thread seconds per stage: waiting for the next read-ahead frame,
    // tracking, the estimator, handing packets to the mapper thread.
    let mut stage = [0f64; 4];
    let mut previous_points: BTreeMap<u64, Vector3<f64>> = BTreeMap::new();
    let mut rigid_rejected = 0usize;
    // Image decoding and the mapper's undistorted copies are read ahead on
    // one thread, and the mapper ingests its packets on another, in frame
    // order: neither feeds back into the odometry, so the outputs are the
    // same as in one thread.
    let (frame_sender, frames) = std::sync::mpsc::sync_channel::<Result<PreparedFrame, String>>(4);
    let (mapper_sender, mapper_receiver) = std::sync::mpsc::channel::<MapperMessage>();
    let outcome = std::thread::scope(|scope| -> Result<_, Box<dyn std::error::Error>> {
        let undistort_map = undistort_map.as_ref();
        let pairs = &pairs;
        scope.spawn(move || {
            for (index, (stamp, rgb_name, depth_name)) in pairs.iter().take(frame_count).enumerate()
            {
                let frame = prepare_frame(args, undistort_map, index, *stamp, rgb_name, depth_name);
                let failed = frame.is_err();
                if frame_sender.send(frame).is_err() || failed {
                    break;
                }
            }
        });
        let mapper_thread = mapper.take().map(|mut mapper| {
            scope.spawn(move || -> Result<_, String> {
                let mut sent_images = SentImageFilter::new();
                let (mut packets, mut temporal_pairs, mut loop_pairs) = (0usize, 0usize, 0usize);
                for message in mapper_receiver {
                    match message {
                        MapperMessage::Depth(timestamp_ns, image) => {
                            mapper.add_depth_image(timestamp_ns, image)
                        }
                        MapperMessage::Packet(mut marg_data) => {
                            sent_images.strip_sent(&mut marg_data);
                            let report = mapper
                                .ingest_packet(&mut marg_data, None)
                                .map_err(|error| format!("{error:?}"))?;
                            packets += 1;
                            temporal_pairs += report.accepted_temporal_pair_count;
                            loop_pairs += report.accepted_loop_pair_count;
                        }
                    }
                }
                Ok((mapper, packets, temporal_pairs, loop_pairs))
            })
        });
        let mapper_sender = mapper_thread.is_some().then_some(mapper_sender);
        for index in 0..frame_count {
            let t0 = Instant::now();
            let PreparedFrame {
                timestamp_ns,
                cam0,
                depth,
                mapper_depth,
                of_images,
            } = frames.recv().map_err(|_| "frame reader stopped")??;
            if let (Some(sender), Some(image)) = (mapper_sender.as_ref(), mapper_depth) {
                sender
                    .send(MapperMessage::Depth(timestamp_ns, image))
                    .map_err(|_| "mapper stopped")?;
            }
            stage[0] += t0.elapsed().as_secs_f64();
            let t0 = Instant::now();
            let rotation = (!args.no_rotation_seed)
                .then(|| predicted_rotation(&last_two, timestamp_ns))
                .flatten();
            let mut tracks = match tracker.as_mut() {
                Some(tracker) => {
                    // Where the rotation since the last frame moves each pixel:
                    // undistort, rotate the bearing, distort again.
                    let predict = rotation.map(|rotation| {
                        let inverse = rotation.inverse().cast::<f32>();
                        move |pixel: Vector2<f32>| -> Vector2<f32> {
                            let (u, v) = camera.undistort(f64::from(pixel.x), f64::from(pixel.y));
                            let [fx, fy, cx, cy] = camera.k;
                            let bearing =
                                Vector3::new(((u - cx) / fx) as f32, ((v - cy) / fy) as f32, 1.0);
                            let rotated = inverse * bearing;
                            if rotated.z <= 1e-3 {
                                return pixel;
                            }
                            let (x, y) = camera.distort(
                                f64::from(rotated.x / rotated.z),
                                f64::from(rotated.y / rotated.z),
                            );
                            Vector2::new(x as f32, y as f32)
                        }
                    });
                    tracker.process(
                        index as u64,
                        timestamp_ns,
                        &cam0,
                        predict
                            .as_ref()
                            .map(|f| f as &(dyn Fn(Vector2<f32>) -> Vector2<f32> + Sync)),
                    )
                }
                None => adapter.frontend.process_frame_with_timing_imu(
                    StereoFrame::new(index as u64, timestamp_ns, cam0, None),
                    &rotation
                        .map(|r| pseudo_gyro(&r, &last_two, timestamp_ns))
                        .unwrap_or_default(),
                    Vector3::zeros(),
                    &mut TimingBreakdown::default(),
                )?,
            };
            if args.rigid_track_check {
                let points = track_points(&tracks.observations, &depth, &camera, args);
                let outliers = rigid_outliers(&previous_points, &points, index as u64);
                if !outliers.is_empty() {
                    rigid_rejected += outliers.len();
                    let drop: std::collections::BTreeSet<u64> = outliers.iter().copied().collect();
                    tracks.observations.retain(|o| !drop.contains(&o.track_id));
                    tracks.retained_track_ids.retain(|id| !drop.contains(id));
                    tracks.rejected_track_ids.extend(outliers.iter().copied());
                    if let Some(tracker) = tracker.as_mut() {
                        tracker.drop_tracks(&outliers);
                    }
                }
                previous_points = points
                    .into_iter()
                    .filter(|(id, _)| !drop_contains(&outliers, *id))
                    .collect();
            }
            stage[1] += t0.elapsed().as_secs_f64();
            let cam0_observations = tracks.observations.len();
            retained_total += tracks.retained_track_ids.len();
            previous_total += previous_tracks;
            previous_tracks = cam0_observations;
            let tracking = format!(
                "created={} retained={} rejected={}",
                tracks.created_track_ids.len(),
                tracks.retained_track_ids.len(),
                tracks.rejected_track_ids.len(),
            );
            let right = add_virtual_right(&mut tracks.observations, &depth, &camera, args);
            depth_observations += right;
            let t0 = Instant::now();
            let output = adapter.process_tracks(tracks, &[], None, of_images)?;
            stage[2] += t0.elapsed().as_secs_f64();
            let t0 = Instant::now();
            // Each frame's last in-window pose: a frame keeps being refined
            // while it is in the window, and its pose when it leaves is the one
            // the mapper receives for a keyframe.
            vio_trajectory.insert(
                index as u64,
                (timestamp_ns, output.estimator.state.imu_to_world.clone()),
            );
            for frame in &output.estimator.window_frames {
                vio_trajectory.insert(
                    frame.frame_id,
                    (frame.timestamp_ns, frame.imu_to_world.clone()),
                );
            }
            if let Some(sender) = mapper_sender.as_ref() {
                if output.estimator.marg_data.is_mapper_packet() {
                    sender
                        .send(MapperMessage::Packet(Box::new(
                            output.estimator.marg_data.clone(),
                        )))
                        .map_err(|_| "mapper stopped")?;
                }
            }
            stage[3] += t0.elapsed().as_secs_f64();
            if std::env::var_os("TUM_RGBD_DEBUG").is_some() {
                eprintln!(
                "dbg {index} cam0={cam0_observations} cam1={right} kf={} connected={} unconnected={} lms={} {tracking} status={} failure={:?} visual_cost={:.1} lm={:?}",
                output.estimator.is_keyframe,
                output.estimator.connected_cam0,
                output.estimator.unconnected_cam0,
                output.estimator.window.landmark_count,
                output.estimator.window.status,
                output.estimator.window.failure,
                output.estimator.window.visual_cost,
                output.estimator.window.lm.iter().map(|r| format!("{r:?}").chars().take(200).collect::<String>()).collect::<Vec<_>>(),
            );
            }
            trajectory.insert(timestamp_ns, output.estimator.state.imu_to_world.clone());
            last_two.push((timestamp_ns, output.estimator.state.imu_to_world.clone()));
            if last_two.len() > 2 {
                last_two.remove(0);
            }
            if index % 100 == 0 {
                eprintln!(
                    "frame {index}/{frame_count} depth_obs/frame={:.0}",
                    depth_observations as f64 / (index + 1) as f64
                );
            }
        }
        drop(mapper_sender);
        let mapper = match mapper_thread {
            Some(thread) => Some(thread.join().map_err(|_| "mapper thread panicked")??),
            None => None,
        };
        Ok(mapper)
    });
    let (mapper, mapper_packets, temporal_pairs, loop_pairs) = match outcome? {
        Some((mapper, packets, temporal, loops)) => (Some(mapper), packets, temporal, loops),
        None => (None, 0, 0, 0),
    };
    let vo_seconds = started.elapsed().as_secs_f64();
    if let Some(path) = std::env::var_os("TUM_RGBD_TIMING_JSON") {
        adapter.timing_breakdown_with_estimator().write_json(path)?;
    }
    write_tum(&args.out_dir.join("trajectory.tum"), &trajectory)?;
    let refined: Vec<(i64, SE3)> = vio_trajectory.values().cloned().collect();
    fs::write(
        args.out_dir.join("trajectory_refined.tum"),
        tum_string(&refined),
    )?;
    let mut keyframes = 0usize;
    if let Some(mut mapper) = mapper {
        let report = mapper.finalize()?;
        let mapper_poses: BTreeMap<u64, SE3> = report
            .result
            .poses
            .iter()
            .map(|record| {
                let [qw, qx, qy, qz] = record.quaternion_wxyz;
                let pose = SE3::new(
                    UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(qw, qx, qy, qz)),
                    Vector3::new(
                        record.translation[0],
                        record.translation[1],
                        record.translation[2],
                    ),
                );
                (record.frame_id, pose)
            })
            .collect();
        keyframes = mapper_poses.len();
        let online = propagate_interpolated(&vio_trajectory, &mapper_poses)?;
        fs::write(
            args.out_dir.join("trajectory_online.tum"),
            tum_string(&online),
        )?;
        fs::write(
            args.out_dir.join("trajectory_online_kf.tum"),
            &report.trajectory_tum,
        )?;
    }
    let seconds = started.elapsed().as_secs_f64();
    let summary = json!({
        "frames": frame_count,
        "wall_seconds": seconds,
        "vo_wall_seconds": vo_seconds,
        "mapper_packets": mapper_packets,
        "mapper_keyframes": keyframes,
        "mapper_temporal_pairs": temporal_pairs,
        "mapper_loop_pairs": loop_pairs,
        "stage_seconds": {
            "frame_wait": stage[0],
            "tracking": stage[1],
            "estimator": stage[2],
            "mapper_handoff": stage[3],
        },
        "ms_per_frame": 1e3 * seconds / frame_count as f64,
        "depth_observations_per_frame": depth_observations as f64 / frame_count as f64,
        "rigid_rejected_tracks": rigid_rejected,
        "track_survival": retained_total as f64 / previous_total.max(1) as f64,
    });
    fs::write(
        args.out_dir.join("summary.json"),
        serde_json::to_string_pretty(&summary)?,
    )?;
    eprintln!("{summary}");
    Ok(())
}

fn main() {
    let args = match Args::parse() {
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

    #[test]
    fn rigid_check_rejects_only_the_tracks_that_moved_against_the_motion() {
        let rotation = UnitQuaternion::from_euler_angles(0.02, -0.03, 0.01);
        let translation = Vector3::new(0.03, -0.01, 0.02);
        let mut previous = BTreeMap::new();
        let mut current = BTreeMap::new();
        for id in 0..30_u64 {
            let f = id as f64;
            let p = Vector3::new(
                (f * 0.37).sin(),
                (f * 0.53).cos() * 0.6,
                1.0 + (f * 0.29).sin().abs() * 2.0,
            );
            let mut q = rotation * p + translation;
            if id % 10 == 3 {
                // A track that slid along an edge: 15 cm off.
                q.x += 0.15;
            }
            previous.insert(id, p);
            current.insert(id, q);
        }
        assert_eq!(rigid_outliers(&previous, &current, 7), vec![3, 13, 23]);
        // Too few tracks with depth in both frames: no decision.
        let few: BTreeMap<u64, Vector3<f64>> =
            current.iter().take(5).map(|(id, q)| (*id, *q)).collect();
        assert!(rigid_outliers(&previous, &few, 7).is_empty());
    }
}
