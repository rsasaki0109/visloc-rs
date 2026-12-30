//! Integrity of every accepted localization of a `basalt_euroc_localize_demo`
//! run, for scoring against ground truth (`scripts/evaluate_fix_integrity.py`).
//!
//! Reads the run's localized poses (`localization.tum`, body = IMU poses in
//! the map frame) and its `--dump-inliers` CSV (`timestamp_ns,x,y,landmark_id`),
//! and the map they were localized in; writes one CSV row per localization
//! with `visloc_localization::pose_integrity` evaluated at `pixel_sigma = 1`
//! without residual scaling, so the scoring script can rescale to any sigma:
//! covariances scale with sigma², the residual statistic with 1 / sigma², the
//! protection level with sigma.
//!
//! With `--map-stddev-m M` the map-error term is included (score with
//! `--sigmas 1` then: it does not rescale with the keypoint sigma).
//!
//! ```text
//! cargo run --release --example map_fix_integrity_eval -- \
//!   --map runs/mh01_map --run runs/mh02_in_mh01 [--camera 0] --out integrity.csv
//! ```

#[path = "basalt_map/map_files.rs"]
mod map_files;

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

use nalgebra::{Point2, Quaternion, UnitQuaternion, Vector3};
use visloc_basalt::mapper::localization_camera_id;
use visloc_core::geometry::{Pose, SE3};
use visloc_localization::{pose_integrity, PoseIntegrityConfig};

struct Args {
    map: PathBuf,
    run: PathBuf,
    camera: u16,
    out: PathBuf,
    map_stddev_m: f64,
}

fn parse_args() -> Result<Args, String> {
    let mut map = None;
    let mut run = None;
    let mut out = None;
    let mut camera = 0u16;
    let mut map_stddev_m = 0.0;
    let mut iter = std::env::args().skip(1);
    while let Some(flag) = iter.next() {
        let mut value = || iter.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--map" => map = Some(PathBuf::from(value()?)),
            "--run" => run = Some(PathBuf::from(value()?)),
            "--out" => out = Some(PathBuf::from(value()?)),
            "--camera" => camera = value()?.parse().map_err(|e| format!("--camera: {e}"))?,
            "--map-stddev-m" => {
                map_stddev_m = value()?
                    .parse()
                    .map_err(|e| format!("--map-stddev-m: {e}"))?
            }
            "--help" | "-h" => {
                return Err(
                    "usage: map_fix_integrity_eval --map DIR --run DIR [--camera N] [--map-stddev-m M] \
                            --out FILE.csv"
                        .into(),
                )
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    Ok(Args {
        map: map.ok_or("--map is required")?,
        run: run.ok_or("--run is required")?,
        camera,
        out: out.ok_or("--out is required")?,
        map_stddev_m,
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = parse_args()?;
    let saved = map_files::load(&args.map)?;
    let camera = saved
        .map
        .cameras
        .get(&localization_camera_id(args.camera))
        .cloned()
        .ok_or("camera not in the map")?;
    let imu_from_camera = saved
        .imu_from_camera
        .get(usize::from(args.camera))
        .cloned()
        .ok_or("no extrinsics for the camera")?;
    let camera_from_imu = imu_from_camera.inverse();

    let mut poses: HashMap<i64, SE3> = HashMap::new();
    for line in fs::read_to_string(args.run.join("localization.tum"))?.lines() {
        let f: Vec<f64> = line
            .split_whitespace()
            .filter_map(|v| v.parse().ok())
            .collect();
        if line.starts_with('#') || f.len() != 8 {
            continue;
        }
        let stamp = (f[0] * 1e9).round() as i64;
        let rotation = UnitQuaternion::from_quaternion(Quaternion::new(f[7], f[4], f[5], f[6]));
        poses.insert(stamp, SE3::new(rotation, Vector3::new(f[1], f[2], f[3])));
    }
    let mut inliers: HashMap<i64, Vec<(Point2<f64>, u64)>> = HashMap::new();
    let dump = args.run.join("inliers.csv");
    for line in fs::read_to_string(&dump)
        .map_err(|e| format!("{}: {e} (run the demo with --dump-inliers)", dump.display()))?
        .lines()
        .skip(1)
    {
        let f: Vec<&str> = line.split(',').collect();
        if f.len() != 4 {
            continue;
        }
        inliers
            .entry(f[0].parse()?)
            .or_default()
            .push((Point2::new(f[1].parse()?, f[2].parse()?), f[3].parse()?));
    }

    let config = PoseIntegrityConfig {
        pixel_sigma: 1.0,
        scale_by_residuals: false,
        map_position_stddev_m: args.map_stddev_m,
        ..PoseIntegrityConfig::default()
    };
    let mut csv = String::from(
        "timestamp_ns,inliers,dof,x,y,z,cxx,cxy,cxz,cyy,cyz,czz,rot_stddev_rad,\
         residual_chi2,max_normalized_residual,weakest_stddev_m,pl_h\n",
    );
    let mut stamps: Vec<_> = poses.keys().copied().collect();
    stamps.sort_unstable();
    let mut written = 0;
    for stamp in stamps {
        // Poses are written in seconds: match the inlier dump by the nearest
        // stamp within 1 µs.
        let Some(observed) = inliers
            .get(&stamp)
            .or_else(|| (-1000..=1000).find_map(|d| inliers.get(&(stamp + d))))
        else {
            continue;
        };
        let map_from_imu = &poses[&stamp];
        let pose = Pose {
            world_to_camera: map_from_imu.compose(&imu_from_camera).inverse(),
        };
        let observations: Vec<_> = observed
            .iter()
            .filter_map(|(pixel, id)| Some((*pixel, saved.map.landmarks.get(id)?.position)))
            .collect();
        let Some(integrity) = pose_integrity(
            &camera,
            &pose,
            &observations,
            &camera_from_imu.translation,
            &config,
        ) else {
            continue;
        };
        let c = &integrity.covariance;
        let p = map_from_imu.translation;
        writeln!(
            csv,
            "{stamp},{},{},{:.6},{:.6},{:.6},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.4},{:.4},{:.6},{:.6}",
            integrity.observations,
            integrity.degrees_of_freedom,
            p.x,
            p.y,
            p.z,
            c[(0, 0)],
            c[(0, 1)],
            c[(0, 2)],
            c[(1, 1)],
            c[(1, 2)],
            c[(2, 2)],
            integrity.rotation_stddev_rad,
            integrity.residual_statistic,
            integrity.max_normalized_residual,
            integrity.weakest_direction_stddev_m(),
            integrity.horizontal_protection_level_m,
        )?;
        written += 1;
    }
    fs::write(&args.out, csv)?;
    eprintln!(
        "map_fix_integrity_eval: {written} of {} localizations -> {}",
        poses.len(),
        args.out.display()
    );
    Ok(())
}
