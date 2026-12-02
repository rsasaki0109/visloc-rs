//! Diagnostic: the online mapper's two-view RANSAC rotation against a VIO
//! trajectory, on image pairs of one EuRoC-format sequence.
//!
//! For frame pairs (i, i + gap) it extracts the mapper's features from cam0,
//! runs the mapper's mutual matching + OpenGV RANSAC (seeded), and compares
//! the RANSAC rotation `R_cl_cr` with the camera-frame relative rotation from
//! the trajectory (`T_w_i` per timestamp, e.g. `trajectory_vio.tum`).
//!
//! ```text
//! mapper_ransac_probe --euroc-dir SEQ --calibration CALIB --config CFG \
//!     --trajectory trajectory_vio.tum [--gaps 2,5,10] [--step 50] [--max-pairs 40]
//!     [--mask-bottom ROWS]   # blank the bottom rows (e.g. the car's own hood)
//! ```

use std::collections::BTreeMap;
use std::path::PathBuf;

use nalgebra::{Matrix3, Quaternion, Rotation3, UnitQuaternion};
use visloc_basalt::euroc::EurocSensorDataset;
use visloc_basalt::mapper::features::{
    extract_mapper_features_with, match_temporal_ransac_seeded, MAPPING_QUALITY_LEVEL,
};

fn angle_deg(rotation: &Matrix3<f64>) -> f64 {
    ((rotation.trace() - 1.0) / 2.0)
        .clamp(-1.0, 1.0)
        .acos()
        .to_degrees()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut euroc_dir = None;
    let mut calibration = None;
    let mut config = None;
    let mut trajectory = None;
    let mut gaps = vec![2_usize, 5, 10];
    let mut step = 50_usize;
    let mut max_pairs = 40_usize;
    let mut mask_bottom = 0_usize;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        match arg.as_str() {
            "--euroc-dir" => euroc_dir = Some(PathBuf::from(value()?)),
            "--calibration" => calibration = Some(PathBuf::from(value()?)),
            "--config" => config = Some(PathBuf::from(value()?)),
            "--trajectory" => trajectory = Some(PathBuf::from(value()?)),
            "--gaps" => {
                gaps = value()?
                    .split(',')
                    .map(str::parse)
                    .collect::<Result<_, _>>()?
            }
            "--step" => step = value()?.parse()?,
            "--max-pairs" => max_pairs = value()?.parse()?,
            "--mask-bottom" => mask_bottom = value()?.parse()?,
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    let (euroc_dir, calibration, config, trajectory) = (
        euroc_dir.ok_or("--euroc-dir")?,
        calibration.ok_or("--calibration")?,
        config.ok_or("--config")?,
        trajectory.ok_or("--trajectory")?,
    );
    let dataset = EurocSensorDataset::open(&euroc_dir, &calibration, &config)?;
    let mut match_config = dataset.config().offline_mapper_config()?;
    // The online mapper's loop/temporal matching thresholds.
    match_config.max_hamming = 70;
    match_config.second_best_ratio = 1.2;
    let camera = *dataset.calibration().camera(0).ok_or("no cam0")?;
    let r_i_c = dataset
        .calibration()
        .camera_to_imu(0)
        .ok_or("no cam0 extrinsic")?
        .rotation
        .to_rotation_matrix()
        .into_inner();

    // T_w_i rotations by timestamp (ns).
    let mut poses = BTreeMap::new();
    for line in std::fs::read_to_string(&trajectory)?.lines() {
        let v: Vec<f64> = line
            .split_whitespace()
            .filter_map(|t| t.parse().ok())
            .collect();
        if v.len() < 8 || line.starts_with('#') {
            continue;
        }
        let q = UnitQuaternion::from_quaternion(Quaternion::new(v[7], v[4], v[5], v[6]));
        poses.insert(
            (v[0] * 1e9).round() as i64,
            q.to_rotation_matrix().into_inner(),
        );
    }
    let nearest = |ts: i64| {
        let after = poses.range(ts..).next();
        let before = poses.range(..ts).next_back();
        [after, before]
            .into_iter()
            .flatten()
            .min_by_key(|(t, _)| (**t - ts).abs())
            .filter(|(t, _)| (**t - ts).abs() < 2_000_000)
            .map(|(_, r)| *r)
    };

    println!("gap frame inliers raw rel_rot_deg err_deg err_if_transposed_deg err_x err_y err_z t_x t_y t_z");
    for &gap in &gaps {
        let mut done = 0;
        let mut index = step;
        while index + gap < dataset.frame_count() && done < max_pairs {
            let (a, b) = (dataset.frame(index)?, dataset.frame(index + gap)?);
            let (Some(r_wa), Some(r_wb)) = (nearest(a.timestamp_ns), nearest(b.timestamp_ns))
            else {
                index += step;
                continue;
            };
            let masked = |image: &visloc_basalt::pyramid::RawU16Image| {
                let (w, h) = (image.width(), image.height());
                visloc_basalt::pyramid::RawU16Image::from_fn(w, h, |x, y| {
                    if y + mask_bottom >= h {
                        0
                    } else {
                        image.pixel(x, y).unwrap_or(0)
                    }
                })
            };
            let fa = extract_mapper_features_with(
                &masked(&a.cam0)?,
                &camera,
                match_config,
                MAPPING_QUALITY_LEVEL,
            )?;
            let fb = extract_mapper_features_with(
                &masked(&b.cam0)?,
                &camera,
                match_config,
                MAPPING_QUALITY_LEVEL,
            )?;
            let result = match_temporal_ransac_seeded(&fa, &fb, match_config, 1);
            if result.accepted {
                let r_ransac = Matrix3::from_fn(|r, c| result.refined_model_rotation[r][c]);
                // Camera-frame relative rotation R_cl_cr from the trajectory.
                let r_vio = (r_wa * r_i_c).transpose() * (r_wb * r_i_c);
                let err = angle_deg(&(r_vio.transpose() * r_ransac));
                let err_t = angle_deg(&(r_vio.transpose() * r_ransac.transpose()));
                // Error rotation's axis-angle in the camera frame (x right, y down, z forward).
                let e =
                    Rotation3::from_matrix_unchecked(r_vio.transpose() * r_ransac).scaled_axis();
                let t = result.refined_model_translation;
                println!(
                    "{gap} {index} {} {} {:.2} {:.2} {:.2} {:.2} {:.2} {:.2} {:.3} {:.3} {:.3}",
                    result.refined_inlier_ids.len(),
                    fa.descriptors.len().min(fb.descriptors.len()),
                    angle_deg(&r_vio),
                    err,
                    err_t,
                    e.x.to_degrees(),
                    e.y.to_degrees(),
                    e.z.to_degrees(),
                    t[0],
                    t[1],
                    t[2],
                );
                done += 1;
            }
            index += step;
        }
    }
    Ok(())
}
