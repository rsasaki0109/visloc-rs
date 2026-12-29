//! Object candidates without a detector, frame by frame, from a rectified
//! stereo pair (`visloc_objects::obstacles`; docs/object_pipeline_plan.md).
//!
//! ```text
//! cargo run --release --example obstacles_offline -- --mav0 SEQ/mav0 \
//!   --calibration CALIB --trajectory gt_imu.tum --out obstacles.csv [--every 2] \
//!   [--boxes boxes.csv] [--trunk-scan trunks.csv] [--scan-candidates] \
//!   [--width-profile] [--crop-classifier WEIGHTS] [--verifier FILE]...
//!   [--map FILE [--map-static] [--map-min-sightings 3] [--map-merge 1.0]]
//! ```
//!
//! For every `--every`-th frame, the cam0/cam1 pair (`<timestamp_ns>.png`)
//! is matched on a grid. The points are placed in the world with the
//! trajectory (IMU poses, `T_w_i`, as `basalt_euroc_vio_demo` writes them,
//! and the calibration's `T_imu_cam`). The ground plane is fitted under the
//! camera, and what stands on it is clustered into upright boxes. Writes
//! one row per box: `timestamp_ns,x,y,z,length,width,height,yaw,points,
//! camera_x,camera_y,camera_z,detector_iou,detector_score,detector_class,
//! track_id,u_min,v_min,u_max,v_max,canopy_points,canopy_top,canopy_radius,
//! trunk_width,look_gradient_x,look_gradient_y,look_vertical,look_columns,
//! look_mean,look_std,source,rises,hog_0..hog_63`.
//! `u_min`..`v_max` is the box in camera 0's image, empty when a corner is
//! behind the camera; the `canopy_*` columns sum up the stereo points 3–12 m
//! above the ground over the box (`visloc_objects::canopy`), `trunk_width`
//! is the trunk's width at breast height (`visloc_objects::trunk_width`,
//! empty when none was found), and the `look_*` columns are the grey-level
//! statistics of the box in camera 0's image (`visloc_objects::appearance`,
//! empty when the box is not in it); `hog_*` is the box's histogram of
//! oriented gradients there (`visloc_objects::oriented_gradients`, 2 x 4
//! cells of 8 bins). Boxes are
//! linked from frame to frame on the ground (`track_obstacles`), and
//! `track_id` names the track a box belongs to.
//!
//! With `--boxes` (a detector's boxes, as `yolox_track_demo --boxes-csv`
//! writes them), each box is projected into camera 0 and the detector's
//! box that overlaps it most is recorded: its IoU, score and class (0, 0
//! and -1 for none). A verifier can then weigh what the detector saw.
//!
//! With `--trunk-scan FILE`, each frame is also scanned at breast height
//! (`visloc_objects::scan`): the trunks found there, without the
//! clustering, go to FILE as `timestamp_ns,x,y,z,width,depth,u_min,u_max,
//! row,rises,camera_x,camera_y`. `rises` is the share of a trunk's columns
//! where something stands at its depth 2-3 m above the ground: a trunk or
//! a pole goes on up, a car does not. It costs about 450 ms a frame.
//!
//! With `--scan-candidates`, the scan's trunks within 20 m also join the
//! candidates, as upright boxes as wide as the trunk and 1.6 m tall: the
//! `source` column is 1 for them (0 for the clustered boxes) and `rises`
//! their share that goes on up.
//!
//! With `--width-profile`, the width is also measured as at breast height
//! but 0.3-0.8, 1.8-2.4 and 2.6-3.2 m above the ground, in the last columns
//! `width_low,width_upper,width_top` (empty when not found, or when the box
//! is under 0.8 m for the lowest, 1.6 m for the others): a pole stays as
//! thin, a wall or a crown does not.
//!
//! With `--crop-classifier WEIGHTS` (`train_crop_classifier.py
//! --save-weights`), each box's crop in camera 0 goes through the CNN
//! (`visloc_objects::CropClassifier`), and its class probabilities follow
//! in the last columns, `crop_<class>` (empty when the box is not in the
//! image), which `objects_verifier_eval --obstacles` takes as features.
//!
//! With `--verifier FILE` (`objects_verifier_eval --obstacles --save`;
//! repeat it for several), each row goes through the verifier
//! (`visloc_objects::ObstacleVerifier`), and two columns follow for each:
//! `<type>_probability` and `<type>_accepted` (1 at the verifier's
//! threshold or above), e.g. `tree_probability,tree_accepted`. The
//! verifier reads the row's own columns as written, so it must have been
//! trained on columns this run writes (the same flags). A causal verifier
//! sees the track up to the row's frame, an offline one the whole track.
//!
//! With `--map FILE`, what the verifiers accepted becomes a map of
//! landmarks (`visloc_objects::landmark_map`): each track accepted at least
//! `--map-min-sightings` times is one landmark at the median of its
//! accepted positions, and tracks within `--map-merge` m are merged. FILE
//! gets `kind,x,y,z,sightings,tracks,trunk_width`, `tracks` the merged
//! track ids joined by `;`. With `--map-static` (and `--crop-classifier`),
//! the map also gets `static` landmarks from every row the CNN does not
//! call a vehicle or a person (rows without a crop included): what should
//! stay where it is, trees and poles but also walls, fences and bushes.
//! Then `--verifier` is not needed.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

use nalgebra::{Isometry3, Point2, Point3, Quaternion, Translation3, UnitQuaternion, Vector3};
use rayon::prelude::*;
use visloc_rs::objects::{
    appearance, band_scan, breast_height_scan, canopy, cluster_obstacles, disparity_points,
    fit_ground_plane, landmark_map, oriented_gradients, scan_trunks, track_features,
    track_obstacles, trunk_width, Appearance, BBox, Canopy, CanopyParams, CropClassifier,
    GradientParams, GrayView, LandmarkMapParams, Obstacle, ObstacleParams, ObstacleTrackParams,
    ObstacleVerifier, ScanParams, SegmentParams, Sighting, StereoParams, TrackSample, TrunkParams,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let usage = "usage: obstacles_offline --mav0 DIR --calibration FILE --trajectory FILE \
                 --out FILE [--every N] [--boxes FILE] [--trunk-scan FILE] [--scan-candidates] [--width-profile] \
                 [--crop-classifier WEIGHTS] [--verifier FILE]... \
                 [--map FILE [--map-static] [--map-min-sightings N] [--map-merge M]]";
    let (mut mav0, mut calibration, mut trajectory, mut out, mut boxes) =
        (None, None, None, None, None);
    let mut every = 2usize;
    let mut trunk_scan: Option<PathBuf> = None;
    let mut scan_candidates = false;
    let mut width_profile = false;
    let mut crop_classifier: Option<CropClassifier> = None;
    let mut verifiers: Vec<ObstacleVerifier> = Vec::new();
    let mut map: Option<PathBuf> = None;
    let mut map_params = LandmarkMapParams::default();
    let mut map_static = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| format!("{arg} needs a value\n{usage}"))
        };
        match arg.as_str() {
            "--mav0" => mav0 = Some(PathBuf::from(value()?)),
            "--calibration" => calibration = Some(PathBuf::from(value()?)),
            "--trajectory" => trajectory = Some(PathBuf::from(value()?)),
            "--out" => out = Some(PathBuf::from(value()?)),
            "--boxes" => boxes = Some(PathBuf::from(value()?)),
            "--trunk-scan" => trunk_scan = Some(PathBuf::from(value()?)),
            "--scan-candidates" => scan_candidates = true,
            "--width-profile" => width_profile = true,
            "--crop-classifier" => {
                crop_classifier = Some(CropClassifier::from_bytes(&fs::read(value()?)?)?)
            }
            "--verifier" => {
                verifiers.push(ObstacleVerifier::from_text(&fs::read_to_string(value()?)?)?)
            }
            "--map" => map = Some(PathBuf::from(value()?)),
            "--map-static" => map_static = true,
            "--map-min-sightings" => {
                map_params.min_sightings = value()?.parse().map_err(|_| usage.to_string())?
            }
            "--map-merge" => {
                map_params.merge_radius = value()?.parse().map_err(|_| usage.to_string())?
            }
            "--every" => every = value()?.parse().map_err(|_| usage.to_string())?,
            _ => return Err(format!("unknown argument {arg}\n{usage}").into()),
        }
    }
    let (mav0, calibration, trajectory, out) = (
        mav0.ok_or(usage)?,
        calibration.ok_or(usage)?,
        trajectory.ok_or(usage)?,
        out.ok_or(usage)?,
    );
    let calibration = visloc_basalt::BasaltCalibration::from_path(&calibration)?;
    let camera = *calibration.camera(0).ok_or("no camera 0")?;
    let (t0, t1) = (
        calibration.camera_to_imu(0).ok_or("no camera 0")?,
        calibration.camera_to_imu(1).ok_or("no camera 1")?,
    );
    let baseline = (t0.translation - t1.translation).norm();
    let focal_baseline = camera.fx * baseline;
    let t_i_c = Isometry3::from_parts(Translation3::from(t0.translation), t0.rotation);
    let poses = read_trajectory(&trajectory)?;
    let detections = match &boxes {
        Some(path) => read_boxes(path)?,
        None => HashMap::new(),
    };

    let mut frames: Vec<i64> = fs::read_dir(mav0.join("cam0").join("data"))?
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            e.path()
                .file_stem()
                .and_then(|s| s.to_str())
                .and_then(|s| s.parse().ok())
        })
        .collect();
    frames.sort_unstable();
    let frames: Vec<i64> = frames.into_iter().step_by(every.max(1)).collect();
    let params = ObstacleParams::default();
    let stereo = StereoParams {
        max_disparity: 96,
        ..StereoParams::default()
    };
    let started = std::time::Instant::now();
    let per_frame: Vec<Frame> = frames
        .par_iter()
        .filter_map(|&t| {
            let pose = pose_at(&poses, t)? * t_i_c;
            let clock = std::time::Instant::now();
            let mut stages = [0.0; STAGES.len()];
            let mut lap = |stage: usize| stages[stage] = clock.elapsed().as_secs_f64();
            let load = |cam: &str| {
                image::open(mav0.join(cam).join("data").join(format!("{t}.png")))
                    .ok()
                    .map(|i| i.to_luma8())
            };
            let (left, right) = (load("cam0")?, load("cam1")?);
            let (l, r) = (gray_view(&left), gray_view(&right));
            lap(0);
            let points: Vec<Point3<f64>> = disparity_points(&l, &r, params.step, &stereo)
                .into_iter()
                .filter_map(|(u, v, d)| {
                    let ray = camera.unproject(&Point2::new(u, v))?;
                    if ray.z <= 1e-6 {
                        return None;
                    }
                    let depth = focal_baseline / d;
                    let p = Point3::from(ray * (depth / ray.z));
                    (p.coords.norm() <= params.max_range).then(|| pose * p)
                })
                .collect();
            lap(1);
            let center = Point3::from(pose.translation.vector);
            let ground = fit_ground_plane(&points, &center, 1.0)?;
            let mut obstacles = cluster_obstacles(&points, &ground, &params);
            lap(2);
            // Trunks in a scan at breast height, without the clustering;
            // with `--scan-candidates`, those within 20 m join the
            // candidates as upright boxes as wide as the trunk.
            let scanned = if trunk_scan.is_some() || scan_candidates {
                scan_frame(&l, &r, &pose, &ground, &camera, focal_baseline, baseline)
            } else {
                Vec::new()
            };
            let mut sources = vec![None; obstacles.len()];
            if scan_candidates {
                for s in scanned.iter().filter(|s| s.depth <= 20.0) {
                    let (x, y) = (s.position.x, s.position.y);
                    obstacles.push(Obstacle {
                        center: Point3::new(x, y, ground[0] * x + ground[1] * y + ground[2]),
                        length: s.width,
                        width: s.width,
                        height: 1.6,
                        yaw: 0.0,
                        points: s.columns.1 + 1 - s.columns.0,
                    });
                    sources.push(Some(s.rises));
                }
            }
            // Only the points in the canopy's height band, once per frame.
            let band = CanopyParams::default();
            let high: Vec<Point3<f64>> = points
                .iter()
                .filter(|p| {
                    let h = p.z - (ground[0] * p.x + ground[1] * p.y + ground[2]);
                    (band.min_height..=band.max_height).contains(&h)
                })
                .copied()
                .collect();
            lap(3);
            let canopies = obstacles
                .iter()
                .map(|o| canopy(&high, &ground, o, &band))
                .collect();
            // The trunk's width at breast height (1.0-1.6 m), at the
            // box's centre: meaningful for trees and poles; and at the
            // other heights of `WIDTH_BANDS`, where a pole stays as thin
            // and a wall or a crown does not.
            lap(4);
            let world_to_camera = pose.inverse();
            let width_at = |o: &Obstacle, (bottom, top): (f64, f64)| -> Option<f64> {
                // The boxes stop at 3 m (`ObstacleParams::max_height`) while
                // a trunk or a pole goes on: above breast height, a box as
                // tall as a trunk's is enough.
                if o.height < top.min(1.6) {
                    return None;
                }
                let middle = 0.5 * (bottom + top);
                let in_camera = |dx: f64, dy: f64, z: f64| {
                    world_to_camera * Point3::new(o.center.x + dx, o.center.y + dy, o.center.z + z)
                };
                let (low, high) = (
                    camera.project(&in_camera(0.0, 0.0, bottom))?,
                    camera.project(&in_camera(0.0, 0.0, top))?,
                );
                if high.y < 0.0 || low.y >= f64::from(left.height()) {
                    return None;
                }
                let rows: Vec<usize> = (high.y.max(0.0) as usize..=low.y as usize)
                    .step_by(2)
                    .collect();
                // Columns: the footprint's corners at the band's middle.
                let (s, c) = o.yaw.sin_cos();
                let mut us = Vec::new();
                for (a, b) in [(1.0, 1.0), (1.0, -1.0), (-1.0, -1.0), (-1.0, 1.0)] {
                    let (dx, dy) = (a * o.length / 2.0, b * o.width / 2.0);
                    us.push(
                        camera
                            .project(&in_camera(c * dx - s * dy, s * dx + c * dy, middle))?
                            .x,
                    );
                }
                let (u0, u1) = us
                    .iter()
                    .fold((f64::MAX, f64::MIN), |(a, b), &u| (a.min(u), b.max(u)));
                if u1 < 0.0 || u0 >= f64::from(left.width()) {
                    return None;
                }
                // The disparity the box's centre should have.
                let depth = in_camera(0.0, 0.0, middle).z;
                if depth <= 0.5 {
                    return None;
                }
                trunk_width(
                    &l,
                    &r,
                    (u0.max(0.0) as usize, u1 as usize),
                    &rows,
                    focal_baseline / depth,
                    &TrunkParams::default(),
                )
                .map(|w| w.metres(baseline))
            };
            let trunks = obstacles.iter().map(|o| width_at(o, (1.0, 1.6))).collect();
            let widths = obstacles
                .iter()
                .map(|o| {
                    if width_profile {
                        WIDTH_BANDS.map(|band| width_at(o, band))
                    } else {
                        [None; WIDTH_BANDS.len()]
                    }
                })
                .collect();
            // What each box looks like in camera 0's image: grey-level
            // statistics and oriented gradients.
            lap(5);
            let (looks, gradients) = obstacles
                .iter()
                .map(|o| {
                    let Some(b) = projected_box(o, &pose, &camera) else {
                        return (None, None);
                    };
                    let bounds = (b.x_min, b.y_min, b.x_max, b.y_max);
                    (
                        appearance(&l, bounds),
                        oriented_gradients(&l, bounds, &GradientParams::default()),
                    )
                })
                .unzip();
            lap(6);
            // The CNN's class probabilities for each box's crop.
            let crops = obstacles
                .iter()
                .map(|o| {
                    let net = crop_classifier.as_ref()?;
                    let b = projected_box(o, &pose, &camera)?;
                    // The box as the CSV writes it (two decimals), which is what
                    // train_crop_classifier.py crops from: a hundredth of a pixel
                    // moves the probabilities by up to 0.06.
                    let csv = |x: f64| format!("{x:.2}").parse().unwrap_or(x);
                    let crop =
                        net.crop(&l, (csv(b.x_min), csv(b.y_min), csv(b.x_max), csv(b.y_max)))?;
                    Some(net.probabilities(&crop))
                })
                .collect();
            lap(7);
            Some(Frame {
                stages,
                time: t,
                scanned,
                sources,
                pose,
                obstacles,
                canopies,
                trunks,
                widths,
                looks,
                gradients,
                crops,
            })
        })
        .collect();
    let seconds = started.elapsed().as_secs_f64();
    let track_input: Vec<(f64, &[Obstacle])> = per_frame
        .iter()
        .map(|f| (f.time as f64 * 1e-9, f.obstacles.as_slice()))
        .collect();
    let track_ids = track_obstacles(&track_input, &ObstacleTrackParams::default());

    let hog_len = GradientParams::default().len();
    let mut header = String::from(
        "timestamp_ns,x,y,z,length,width,height,yaw,points,camera_x,camera_y,camera_z,\
         detector_iou,detector_score,detector_class,track_id,u_min,v_min,u_max,v_max,\
         canopy_points,canopy_top,canopy_radius,trunk_width,look_gradient_x,look_gradient_y,\
         look_vertical,look_columns,look_mean,look_std,source,rises",
    );
    for i in 0..hog_len {
        write!(header, ",hog_{i}")?;
    }
    if width_profile {
        header += ",width_low,width_upper,width_top";
    }
    let crop_classes = crop_classifier.as_ref().map_or(0, |n| n.classes().len());
    for class in crop_classifier.iter().flat_map(|n| n.classes()) {
        write!(header, ",crop_{class}")?;
    }
    // The verifiers read the columns as written: check they are all here.
    let columns: Vec<String> = header.split(',').map(String::from).collect();
    let names: Vec<&str> = columns.iter().map(String::as_str).collect();
    for v in &verifiers {
        let missing = v.missing_columns(&names);
        if !missing.is_empty() {
            return Err(format!(
                "the {} verifier reads columns this run does not write: {}",
                v.real_type,
                missing.join(",")
            )
            .into());
        }
    }
    for v in &verifiers {
        write!(header, ",{0}_probability,{0}_accepted", v.real_type)?;
    }
    let mut csv = header + "\n";
    // Each row's span in `csv`, for the verifiers.
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut count = 0;
    for (frame, ids) in per_frame.iter().zip(&track_ids) {
        let (t, pose) = (&frame.time, &frame.pose);
        let c = Point3::from(pose.translation.vector);
        for ((((((((o, id), above), trunk), look), gradients), source), widths), crop) in frame
            .obstacles
            .iter()
            .zip(ids)
            .zip(&frame.canopies)
            .zip(&frame.trunks)
            .zip(&frame.looks)
            .zip(&frame.gradients)
            .zip(&frame.sources)
            .zip(&frame.widths)
            .zip(&frame.crops)
        {
            count += 1;
            let start = csv.len();
            let image_box = projected_box(o, pose, &camera);
            let (iou, score, class) = image_box
                .and_then(|b| {
                    detections
                        .get(t)?
                        .iter()
                        .map(|(d, score, class)| (b.iou(d), *score, i64::from(*class)))
                        .max_by(|a, b| a.0.total_cmp(&b.0))
                })
                .filter(|(iou, _, _)| *iou > 0.0)
                .unwrap_or((0.0, 0.0, -1));
            write!(
                csv,
                "{t},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.4},{},{:.3},{:.3},{:.3},{iou:.3},{score:.3},{class},{id},{},{},{:.2},{:.2},{},{},{},{}",
                o.center.x,
                o.center.y,
                o.center.z,
                o.length,
                o.width,
                o.height,
                o.yaw,
                o.points,
                c.x,
                c.y,
                c.z,
                image_box.map_or_else(
                    || ",,,".to_string(),
                    |b| format!(
                        "{:.2},{:.2},{:.2},{:.2}",
                        b.x_min, b.y_min, b.x_max, b.y_max
                    )
                ),
                above.points,
                above.top,
                above.radius,
                trunk.map_or_else(String::new, |w| format!("{w:.3}")),
                look.map_or_else(
                    || ",,,,,".to_string(),
                    |a| format!(
                        "{:.2},{:.2},{:.3},{:.3},{:.1},{:.1}",
                        a.gradient_x, a.gradient_y, a.vertical, a.columns, a.mean, a.std
                    )
                ),
                source.map_or_else(|| "0,".to_string(), |r| format!("1,{r:.2}")),
                match gradients {
                    Some(g) => g
                        .iter()
                        .map(|v| format!("{v:.3}"))
                        .collect::<Vec<_>>()
                        .join(","),
                    None => ",".repeat(hog_len - 1),
                }
            )?;
            if width_profile {
                for w in widths {
                    csv.push(',');
                    if let Some(w) = w {
                        write!(csv, "{w:.3}")?;
                    }
                }
            }
            match crop {
                Some(p) => p.iter().try_for_each(|v| write!(csv, ",{v:.4}"))?,
                None => csv.push_str(&",".repeat(crop_classes)),
            }
            spans.push((start, csv.len()));
            csv.push('\n');
        }
    }
    if map_static && (map.is_none() || crop_classifier.is_none()) {
        return Err(format!("--map-static needs --map and --crop-classifier\n{usage}").into());
    }
    if map.is_some() && verifiers.is_empty() && !map_static {
        return Err(format!("--map needs --verifier or --map-static\n{usage}").into());
    }
    // The map's layers: what each verifier accepted, then what stays put.
    let mut layers: Vec<(String, Vec<Sighting>)> = Vec::new();
    if map_static {
        layers.push(("static".to_string(), static_sightings(&csv, &spans, &names)));
    }
    if !verifiers.is_empty() {
        let started = std::time::Instant::now();
        let accepted;
        (csv, accepted) = verify(&csv, &spans, &names, &verifiers);
        println!(
            "verifiers: {:.2} ms per frame",
            1000.0 * started.elapsed().as_secs_f64() / per_frame.len().max(1) as f64
        );
        let kinds = verifiers.iter().map(|v| v.real_type.clone());
        layers.splice(0..0, kinds.zip(accepted));
    }
    if let Some(path) = &map {
        write_map(path, &layers, &map_params)?;
    }
    fs::write(&out, csv)?;
    // Time per stage, the mean over the frames (one thread each).
    let n = per_frame.len().max(1) as f64;
    let mut timing = String::from("ms per frame:");
    for (i, name) in STAGES.iter().enumerate() {
        let spent: f64 = per_frame
            .iter()
            .map(|f| f.stages[i] - if i == 0 { 0.0 } else { f.stages[i - 1] })
            .sum();
        write!(timing, " {name} {:.1},", 1000.0 * spent / n)?;
    }
    println!("{}", timing.trim_end_matches(','));
    if let Some(path) = &trunk_scan {
        let mut text = String::from(
            "timestamp_ns,x,y,z,width,depth,u_min,u_max,row,rises,camera_x,camera_y\n",
        );
        let mut n = 0;
        for frame in &per_frame {
            let c = frame.pose.translation.vector;
            for s in &frame.scanned {
                n += 1;
                writeln!(
                    text,
                    "{},{:.3},{:.3},{:.3},{:.3},{:.2},{},{},{:.0},{:.2},{:.3},{:.3}",
                    frame.time,
                    s.position.x,
                    s.position.y,
                    s.position.z,
                    s.width,
                    s.depth,
                    s.columns.0,
                    s.columns.1,
                    s.row,
                    s.rises,
                    c.x,
                    c.y
                )?;
            }
        }
        fs::write(path, text)?;
        println!("{n} trunks in the breast-height scan: {}", path.display());
    }
    println!(
        "{} frames, {count} obstacles ({:.1} per frame), {:.0} ms per frame on {} threads: {}",
        per_frame.len(),
        count as f64 / per_frame.len().max(1) as f64,
        1000.0 * seconds * rayon::current_num_threads() as f64 / per_frame.len().max(1) as f64,
        rayon::current_num_threads(),
        out.display()
    );
    Ok(())
}

/// The 2D box around an obstacle's eight corners in camera 0, `None` if a
/// corner is behind the camera.
fn projected_box(
    o: &Obstacle,
    camera_to_world: &Isometry3<f64>,
    camera: &visloc_basalt::DoubleSphereCamera,
) -> Option<BBox> {
    let (s, c) = o.yaw.sin_cos();
    let world_to_camera = camera_to_world.inverse();
    let (mut u0, mut v0, mut u1, mut v1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for (a, b) in [(1.0, 1.0), (1.0, -1.0), (-1.0, -1.0), (-1.0, 1.0)] {
        let (dx, dy) = (a * o.length / 2.0, b * o.width / 2.0);
        for z in [0.0, o.height] {
            let p = Point3::new(
                o.center.x + c * dx - s * dy,
                o.center.y + s * dx + c * dy,
                o.center.z + z,
            );
            let q = world_to_camera * p;
            if q.z <= 0.1 {
                return None;
            }
            let px = camera.project(&q)?;
            (u0, v0, u1, v1) = (u0.min(px.x), v0.min(px.y), u1.max(px.x), v1.max(px.y));
        }
    }
    Some(BBox::new(u0, v0, u1, v1))
}

/// The stages timed per frame, in order.
/// `csv` with each verifier's probability and verdict appended to each row
/// (`spans`, in time order), from the row's columns as written. Rows of a
/// track are its samples: a causal verifier sees those up to the row's
/// frame, an offline one all of them.
fn verify(
    csv: &str,
    spans: &[(usize, usize)],
    header: &[&str],
    verifiers: &[ObstacleVerifier],
) -> (String, Vec<Vec<Sighting>>) {
    let col: HashMap<&str, usize> = header.iter().enumerate().map(|(i, h)| (*h, i)).collect();
    let rows: Vec<Vec<&str>> = spans
        .iter()
        .map(|&(a, b)| csv[a..b].split(',').collect())
        .collect();
    let mut appended = vec![String::new(); rows.len()];
    // What each verifier accepted, for the map.
    let mut accepted: Vec<Vec<Sighting>> = Vec::new();
    for v in verifiers {
        let mut kept = Vec::new();
        let mut samples: Vec<(Vec<f64>, TrackSample, &str)> = rows
            .iter()
            .map(|cells| {
                let (x, s) = v.features.row(|k| col.get(k).map(|&i| cells[i]));
                (x, s, cells[col["track_id"]])
            })
            .collect();
        let mut tracks: HashMap<&str, Vec<usize>> = HashMap::new();
        for (i, (_, _, id)) in samples.iter().enumerate() {
            tracks.entry(id).or_default().push(i);
        }
        let mut extra: Vec<Vec<f64>> = vec![Vec::new(); rows.len()];
        if v.features.tracked() {
            for (i, (_, sample, id)) in samples.iter().enumerate() {
                let track: Vec<&TrackSample> = tracks[id]
                    .iter()
                    .map(|&j| &samples[j].1)
                    .filter(|s| !v.causal || s.time <= sample.time)
                    .collect();
                extra[i] = track_features(&track);
            }
        }
        for ((x, _, _), e) in samples.iter_mut().zip(extra) {
            x.extend(e);
        }
        for (((x, _, _), out), cells) in samples.iter().zip(&mut appended).zip(&rows) {
            let p = v.verifier.predict(x);
            let _ = write!(out, ",{p:.4},{}", u8::from(p >= v.threshold));
            if p >= v.threshold {
                let get = |k: &str| cells[col[k]].parse::<f64>().ok();
                kept.push(Sighting {
                    track: cells[col["track_id"]].parse().unwrap_or(0),
                    position: [
                        get("x").unwrap_or(0.0),
                        get("y").unwrap_or(0.0),
                        get("z").unwrap_or(0.0),
                    ],
                    trunk_width: get("trunk_width"),
                });
            }
        }
        accepted.push(kept);
    }
    let mut text = String::with_capacity(csv.len() + rows.len() * 16);
    let mut last = 0;
    for (&(_, end), extra) in spans.iter().zip(&appended) {
        text.push_str(&csv[last..end]);
        text.push_str(extra);
        last = end;
    }
    text.push_str(&csv[last..]);
    (text, accepted)
}

/// The rows whose crop the CNN does not call a vehicle or a person (the
/// most likely of the `crop_*` columns as written, the first on a tie),
/// and the rows without a crop.
fn static_sightings(csv: &str, spans: &[(usize, usize)], header: &[&str]) -> Vec<Sighting> {
    let col: HashMap<&str, usize> = header.iter().enumerate().map(|(i, h)| (*h, i)).collect();
    let crops: Vec<(usize, &str)> = header
        .iter()
        .enumerate()
        .filter_map(|(i, h)| Some((i, h.strip_prefix("crop_")?)))
        .collect();
    spans
        .iter()
        .filter_map(|&(a, b)| {
            let cells: Vec<&str> = csv[a..b].split(',').collect();
            let mut best: Option<(f64, &str)> = None;
            for &(i, class) in &crops {
                let Ok(p) = cells[i].parse::<f64>() else {
                    continue;
                };
                if best.is_none_or(|(q, _)| p > q) {
                    best = Some((p, class));
                }
            }
            if best.is_some_and(|(_, class)| class == "vehicle" || class == "person") {
                return None;
            }
            let get = |k: &str| cells[col[k]].parse::<f64>().ok();
            Some(Sighting {
                track: cells[col["track_id"]].parse().unwrap_or(0),
                position: [
                    get("x").unwrap_or(0.0),
                    get("y").unwrap_or(0.0),
                    get("z").unwrap_or(0.0),
                ],
                trunk_width: get("trunk_width"),
            })
        })
        .collect()
}

/// Writes the map of each layer's sightings.
fn write_map(
    path: &PathBuf,
    layers: &[(String, Vec<Sighting>)],
    params: &LandmarkMapParams,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut text = String::from("kind,x,y,z,sightings,tracks,trunk_width\n");
    for (kind, sightings) in layers {
        let map = landmark_map(sightings, params);
        for l in &map {
            let tracks: Vec<String> = l.tracks.iter().map(u64::to_string).collect();
            writeln!(
                text,
                "{},{:.3},{:.3},{:.3},{},{},{}",
                kind,
                l.position[0],
                l.position[1],
                l.position[2],
                l.sightings,
                tracks.join(";"),
                l.trunk_width
                    .map_or_else(String::new, |w| format!("{w:.3}"))
            )?;
        }
        println!(
            "map: {} {kind} landmarks from {} rows",
            map.len(),
            sightings.len()
        );
    }
    fs::write(path, text)?;
    Ok(())
}

const STAGES: [&str; 8] = [
    "load",
    "disparity",
    "ground, clusters",
    "breast-height scan",
    "canopy",
    "trunk width",
    "look",
    "crop cnn",
];

/// One frame's boxes and what was measured for each.
/// The heights above the ground (m) where `--width-profile` measures a
/// box's width, besides breast height.
const WIDTH_BANDS: [(f64, f64); 3] = [(0.3, 0.8), (1.8, 2.4), (2.6, 3.2)];

struct Frame {
    /// When each stage ended (s from the frame's start).
    stages: [f64; STAGES.len()],
    time: i64,
    /// Camera 0's pose.
    pose: Isometry3<f64>,
    obstacles: Vec<Obstacle>,
    /// What stands over each box.
    canopies: Vec<Canopy>,
    /// Each box's trunk width (m), when one was found.
    trunks: Vec<Option<f64>>,
    /// Each box's width (m) at the heights of `WIDTH_BANDS`
    /// (`--width-profile`).
    widths: Vec<[Option<f64>; WIDTH_BANDS.len()]>,
    /// What each box looks like in camera 0's image.
    looks: Vec<Option<Appearance>>,
    /// Each box's histogram of oriented gradients in camera 0's image.
    gradients: Vec<Option<Vec<f64>>>,
    /// The CNN's class probabilities for each box's crop
    /// (`--crop-classifier`).
    crops: Vec<Option<Vec<f32>>>,
    /// The trunks of the breast-height scan (`--trunk-scan`).
    scanned: Vec<Scanned>,
    /// For each box from the scan (`--scan-candidates`), the share of it
    /// that goes on up; `None` for the clustered boxes.
    sources: Vec<Option<f64>>,
}

/// A trunk of the breast-height scan: where it stands, how wide it is (m),
/// its depth (m) and its columns.
struct Scanned {
    position: Point3<f64>,
    width: f64,
    depth: f64,
    columns: (usize, usize),
    /// The median row of its points.
    row: f64,
    /// The share of its columns with something at its depth 2-3 m up.
    rises: f64,
}

/// The trunks of a frame's breast-height scan (`visloc_objects::scan`).
fn scan_frame(
    left: &GrayView,
    right: &GrayView,
    pose: &Isometry3<f64>,
    ground: &[f64; 3],
    camera: &visloc_basalt::DoubleSphereCamera,
    focal_baseline: f64,
    baseline: f64,
) -> Vec<Scanned> {
    let plane = |x: f64, y: f64| ground[0] * x + ground[1] * y + ground[2];
    let world_to_camera = pose.inverse();
    // The rows where breast height can be: straight ahead, 2-30 m out.
    let centre = pose.translation.vector;
    let ahead = pose.rotation * Vector3::z();
    let flat = Vector3::new(ahead.x, ahead.y, 0.0);
    if flat.norm() < 1e-6 {
        return Vec::new();
    }
    let flat = flat.normalize();
    // The rows where a height band can be: straight ahead, 2-30 m out.
    let band_rows = |band: (f64, f64)| -> Option<(usize, usize)> {
        let mut rows = (f64::MAX, f64::MIN);
        for distance in [2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 30.0] {
            for h in [band.0, band.1] {
                let (x, y) = (centre.x + flat.x * distance, centre.y + flat.y * distance);
                let q = world_to_camera * Point3::new(x, y, plane(x, y) + h);
                if let Some(px) = camera.project(&q) {
                    rows = (rows.0.min(px.y), rows.1.max(px.y));
                }
            }
        }
        let last = left.height as f64 - 1.0;
        (rows.0 <= rows.1).then(|| {
            (
                (rows.0 - 10.0).clamp(0.0, last) as usize,
                (rows.1 + 10.0).clamp(0.0, last) as usize,
            )
        })
    };
    let breast = ScanParams::default();
    let Some(rows) = band_rows(breast.band) else {
        return Vec::new();
    };
    let to_world = |u: f64, v: f64, d: f64| -> Option<Point3<f64>> {
        let ray = camera.unproject(&Point2::new(u, v))?;
        if ray.z <= 1e-6 {
            return None;
        }
        Some(pose * Point3::from(ray * (focal_baseline / d / ray.z)))
    };
    let height = |u: usize, v: usize, d: f64| {
        let p = to_world(u as f64, v as f64, d)?;
        Some(p.z - plane(p.x, p.y))
    };
    let scan = breast_height_scan(left, right, rows, &breast, height);
    // Above the trunk, 2-3 m up: the share of its columns where something
    // stands at its depth. A trunk or a pole goes on up; a car does not.
    let upper = ScanParams {
        band: (2.0, 3.0),
        ..breast
    };
    let upper_rows = band_rows(upper.band);
    scan_trunks(&scan, camera.fx, baseline, &SegmentParams::default())
        .into_iter()
        .filter_map(|t| {
            let u = (t.columns.0 + t.columns.1) as f64 / 2.0;
            let rises = upper_rows.map_or(0.0, |rows| {
                let above = band_scan(
                    left,
                    right,
                    (t.columns.0, t.columns.1 + 1),
                    rows,
                    &upper,
                    height,
                );
                let z = focal_baseline / t.disparity;
                let tolerance = 0.3f64.max(0.05 * z);
                above
                    .iter()
                    .flatten()
                    .filter(|p| (focal_baseline / p.disparity - z).abs() <= tolerance)
                    .count() as f64
                    / above.len().max(1) as f64
            });
            Some(Scanned {
                rises,
                position: to_world(u, t.row, t.disparity)?,
                width: t.width,
                depth: focal_baseline / t.disparity,
                columns: t.columns,
                row: t.row,
            })
        })
        .collect()
}

/// A detector's boxes by time: `(box, score, class)`.
type Detections = HashMap<i64, Vec<(BBox, f64, u32)>>;

/// `timestamp_ns,object_id,class_id,score,x_min,y_min,x_max,y_max`.
fn read_boxes(path: &PathBuf) -> Result<Detections, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out: Detections = HashMap::new();
    for (index, line) in text.lines().enumerate().skip(1) {
        let bad = || format!("{}: line {}", path.display(), index + 1);
        let f: Vec<&str> = line.split(',').collect();
        if f.len() != 8 {
            return Err(bad());
        }
        let n = |i: usize| f[i].parse::<f64>().map_err(|_| bad());
        out.entry(f[0].parse().map_err(|_| bad())?)
            .or_default()
            .push((
                BBox::new(n(4)?, n(5)?, n(6)?, n(7)?),
                n(3)?,
                f[2].parse().map_err(|_| bad())?,
            ));
    }
    Ok(out)
}

fn gray_view(img: &image::GrayImage) -> GrayView<'_> {
    GrayView {
        width: img.width() as usize,
        height: img.height() as usize,
        pixels: img.as_raw(),
    }
}

fn pose_at(poses: &[(i64, Isometry3<f64>)], timestamp_ns: i64) -> Option<Isometry3<f64>> {
    let i = poses.partition_point(|(t, _)| *t < timestamp_ns);
    [i.checked_sub(1), Some(i)]
        .into_iter()
        .flatten()
        .filter_map(|j| poses.get(j))
        .min_by_key(|(t, _)| (t - timestamp_ns).abs())
        .filter(|(t, _)| (t - timestamp_ns).abs() <= 1_000_000)
        .map(|(_, pose)| *pose)
}

/// TUM lines `t tx ty tz qx qy qz qw`, sorted by time.
fn read_trajectory(path: &PathBuf) -> Result<Vec<(i64, Isometry3<f64>)>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut poses = Vec::new();
    for (index, line) in text.lines().enumerate() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let bad = || format!("{}: line {}", path.display(), index + 1);
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() != 8 {
            return Err(bad());
        }
        let (seconds, fraction) = f[0].split_once('.').unwrap_or((f[0], ""));
        let digits = format!("{fraction:0<9}");
        let timestamp_ns = seconds.parse::<i64>().map_err(|_| bad())? * 1_000_000_000
            + digits[..9].parse::<i64>().map_err(|_| bad())?;
        let v: Vec<f64> = f[1..]
            .iter()
            .map(|s| s.parse::<f64>())
            .collect::<Result<_, _>>()
            .map_err(|_| bad())?;
        let rotation = UnitQuaternion::from_quaternion(Quaternion::new(v[6], v[3], v[4], v[5]));
        poses.push((
            timestamp_ns,
            Isometry3::from_parts(Translation3::from(Vector3::new(v[0], v[1], v[2])), rotation),
        ));
    }
    poses.sort_by_key(|(t, _)| *t);
    Ok(poses)
}
