//! Georeference a COLMAP text model with ground control points (GCPs).
//!
//! ```text
//! cargo run --release --example georeference -- \
//!     --sparse sparse/ --gcps gcps.txt --marks gcp_marks.txt --out georef/ \
//!     [--control ID,ID,...] [--check ID,ID,...] \
//!     [--alignment-max-error 1.0] [--max-mark-error-px 4] [--no-ba] \
//!     [--refine-intrinsics] [--refine-distortion] [--least-squares] \
//!     [--camera-priors priors.txt --camera-prior-std 0.05 0.1] \
//!     [--crs EPSG:6677 --heights orthometric [--offset auto|X,Y,Z]]
//! ```
//!
//! Inputs: a COLMAP **text** model (`cameras.txt`, `images.txt`,
//! `points3D.txt`; `colmap model_converter --output_type TXT` converts a
//! binary one) with a single camera, and the GCP and mark files described in
//! `visloc_io::gcp`. `--control` makes exactly the listed points control
//! points and the rest check points; `--check` turns the listed points into
//! check points. `--camera-priors` reads `NAME X Y Z` camera centres in the
//! GCP frame (e.g. RTK / PPK positions) with the σ of `--camera-prior-std`.
//!
//! Output in `--out`: the georeferenced model (the input's files with the
//! poses, points and, with `--refine-intrinsics`, the camera rewritten; image
//! names, colours and tracks kept), `gcp_report.md` and `gcp_residuals.csv`.
//!
//! `--crs` names the GCPs' projected CRS and `--heights` what their heights
//! are measured from. The model is then written in CRS coordinates minus
//! `--offset` (`auto`: the control points' centroid rounded to 1 km,
//! height 0; camera priors are shifted the same) with a `crs.txt` that the
//! `ortho` example reads (`visloc_io::geo_frame::ModelFrame`); the CSV
//! positions stay in full CRS coordinates. GCPs in latitude / longitude
//! convert with the `crs` example first.
//! See `docs/gcp_georeferencing.md`.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use nalgebra::{Point2, Point3, Quaternion, UnitQuaternion, Vector3};
use visloc_rs::io::colmap::{colmap_camera_record, parse_cameras_txt};
use visloc_rs::io::crs::Crs;
use visloc_rs::io::gcp::{mark_image_matches, read_gcp_marks, read_gcps, GcpKind};
use visloc_rs::io::geo_frame::{HeightReference, ModelFrame};
use visloc_rs::io::gps_prior::{GpsPriorSet, PriorCoordinates};
use visloc_rs::slam::georef::{
    georeference, GcpErrorStats, GcpObservation, GcpResidual, GeorefConfig, GeorefGcp,
    GeorefReport, TieObservation,
};
use visloc_rs::slam::incremental_sfm::ImagePositionPrior;
use visloc_rs::slam::RobustKernel;
use visloc_rs::Pose;

type Error = Box<dyn std::error::Error>;

struct Args {
    sparse: PathBuf,
    gcps: PathBuf,
    marks: PathBuf,
    out: PathBuf,
    control: Option<Vec<String>>,
    check: Vec<String>,
    camera_priors: Option<PathBuf>,
    camera_prior_std: (f64, f64),
    config: GeorefConfig,
    /// `--crs`: the GCPs' CRS, their heights, and the offset (`None`: auto).
    frame: Option<(Crs, HeightReference, Option<Vector3<f64>>)>,
}

fn usage() -> &'static str {
    "usage: georeference --sparse DIR --gcps FILE --marks FILE --out DIR \
     [--control IDS] [--check IDS] [--alignment-max-error M] [--max-mark-error-px PX] \
     [--no-ba] [--refine-intrinsics] [--refine-distortion] [--least-squares] \
     [--ba-iterations N] [--camera-priors FILE] [--camera-prior-std H V] \
     [--crs CRS --heights orthometric|ellipsoidal [--offset auto|X,Y,Z]]"
}

fn parse_args() -> Result<Args, Error> {
    let mut a: Vec<String> = std::env::args().skip(1).collect();
    let mut sparse = None;
    let mut gcps = None;
    let mut marks = None;
    let mut out = None;
    let mut control = None;
    let mut check = Vec::new();
    let mut camera_priors = None;
    let mut camera_prior_std = (0.05, 0.1);
    let mut config = GeorefConfig::default();
    let mut crs = None;
    let mut heights = None;
    let mut offset = None;
    let list = |s: String| -> Vec<String> {
        s.split(',')
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(str::to_owned)
            .collect()
    };
    while !a.is_empty() {
        let flag = a.remove(0);
        let mut value = || -> Result<String, Error> {
            if a.is_empty() {
                Err(format!("{flag} needs a value\n{}", usage()).into())
            } else {
                Ok(a.remove(0))
            }
        };
        match flag.as_str() {
            "--sparse" => sparse = Some(PathBuf::from(value()?)),
            "--gcps" => gcps = Some(PathBuf::from(value()?)),
            "--marks" => marks = Some(PathBuf::from(value()?)),
            "--out" => out = Some(PathBuf::from(value()?)),
            "--control" => control = Some(list(value()?)),
            "--check" => check.extend(list(value()?)),
            "--alignment-max-error" => config.alignment_max_error = value()?.parse()?,
            "--max-mark-error-px" => config.max_mark_error_px = value()?.parse()?,
            "--ba-iterations" => config.ba_config.max_iterations = value()?.parse()?,
            "--no-ba" => config.bundle_adjust = false,
            "--refine-intrinsics" => {
                config.ba_config.refine_intrinsics = true;
                config.ba_config.shared_focal = true;
            }
            "--refine-distortion" => {
                config.ba_config.refine_intrinsics = true;
                config.ba_config.shared_focal = true;
                config.ba_config.refine_distortion = true;
            }
            "--least-squares" => config.ba_config.robust_kernel = RobustKernel::None,
            "--camera-priors" => camera_priors = Some(PathBuf::from(value()?)),
            "--crs" => crs = Some(Crs::parse(&value()?)?),
            "--heights" => heights = Some(value()?.parse::<HeightReference>()?),
            "--offset" => {
                let v = value()?;
                if v != "auto" {
                    let p: Vec<f64> = v
                        .split(',')
                        .map(|t| t.trim().parse())
                        .collect::<Result<_, _>>()?;
                    if p.len() != 3 {
                        return Err("--offset takes auto or X,Y,Z".into());
                    }
                    offset = Some(Vector3::new(p[0], p[1], p[2]));
                }
            }
            "--camera-prior-std" => {
                let h = value()?.parse()?;
                let v = value()?.parse()?;
                camera_prior_std = (h, v);
            }
            "-h" | "--help" => {
                println!("{}", usage());
                std::process::exit(0);
            }
            other => return Err(format!("unknown flag `{other}`\n{}", usage()).into()),
        }
    }
    let need = |v: Option<PathBuf>, name: &str| -> Result<PathBuf, Error> {
        v.ok_or_else(|| format!("{name} is required\n{}", usage()).into())
    };
    let frame = match (crs, heights) {
        (Some(c), Some(h)) => {
            if c.is_geographic() {
                return Err(
                    "--crs must be projected: convert the GCPs with the crs example".into(),
                );
            }
            Some((c, h, offset))
        }
        (Some(_), None) => {
            return Err(
                "--crs needs --heights: are the GCP heights orthometric or ellipsoidal?".into(),
            )
        }
        (None, _) if heights.is_some() || offset.is_some() => {
            return Err("--heights and --offset go with --crs".into())
        }
        (None, _) => None,
    };
    Ok(Args {
        sparse: need(sparse, "--sparse")?,
        gcps: need(gcps, "--gcps")?,
        marks: need(marks, "--marks")?,
        out: need(out, "--out")?,
        control,
        check,
        camera_priors,
        camera_prior_std,
        config,
        frame,
    })
}

/// One `images.txt` record, kept verbatim except for its pose.
struct ImageRecord {
    id: u64,
    pose: Pose,
    camera_id: u64,
    name: String,
    points_line: String,
    keypoints: Vec<Point2<f64>>,
}

fn read_images(path: &Path) -> Result<Vec<ImageRecord>, Error> {
    let text = std::fs::read_to_string(path)?;
    let mut lines = text.lines().filter(|l| !l.trim_start().starts_with('#'));
    let mut out = Vec::new();
    while let Some(header) = lines.next() {
        if header.trim().is_empty() {
            continue;
        }
        let t: Vec<&str> = header.split_whitespace().collect();
        if t.len() < 10 {
            return Err(format!("images.txt: bad line `{header}`").into());
        }
        let f = |i: usize| -> Result<f64, Error> { Ok(t[i].parse::<f64>()?) };
        let q = UnitQuaternion::from_quaternion(Quaternion::new(f(1)?, f(2)?, f(3)?, f(4)?));
        let pose = Pose::from_world_to_camera(q, Vector3::new(f(5)?, f(6)?, f(7)?));
        let points_line = lines.next().unwrap_or("").to_string();
        let p: Vec<&str> = points_line.split_whitespace().collect();
        let mut keypoints = Vec::with_capacity(p.len() / 3);
        for c in p.chunks(3) {
            if c.len() == 3 {
                keypoints.push(Point2::new(c[0].parse()?, c[1].parse()?));
            }
        }
        out.push(ImageRecord {
            id: t[0].parse()?,
            pose,
            camera_id: t[8].parse()?,
            // Names may contain spaces: everything after CAMERA_ID.
            name: t[9..].join(" "),
            points_line,
            keypoints,
        });
    }
    Ok(out)
}

/// One `points3D.txt` record: id, position and the rest of the line verbatim.
struct PointRecord {
    id: u64,
    position: Point3<f64>,
    rest: Vec<String>,
    track: Vec<(u64, usize)>,
}

fn read_points(path: &Path) -> Result<Vec<PointRecord>, Error> {
    let text = std::fs::read_to_string(path)?;
    let mut out = Vec::new();
    for line in text.lines() {
        if line.trim_start().starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let t: Vec<&str> = line.split_whitespace().collect();
        if t.len() < 8 {
            return Err(format!("points3D.txt: bad line `{line}`").into());
        }
        let mut track = Vec::new();
        for c in t[8..].chunks(2) {
            if c.len() == 2 {
                track.push((c[0].parse()?, c[1].parse()?));
            }
        }
        out.push(PointRecord {
            id: t[0].parse()?,
            position: Point3::new(t[1].parse()?, t[2].parse()?, t[3].parse()?),
            rest: t[4..].iter().map(|s| s.to_string()).collect(),
            track,
        });
    }
    Ok(out)
}

fn write_model(
    dir: &Path,
    sparse: &Path,
    report: &GeorefReport,
    images: &[ImageRecord],
    poses: &[Option<Pose>],
    points: &[PointRecord],
    positions: &[Point3<f64>],
) -> Result<(), Error> {
    std::fs::create_dir_all(dir)?;
    // cameras.txt: the input's, with the refined camera's line replaced.
    let cameras_in = std::fs::read_to_string(sparse.join("cameras.txt"))?;
    let camera = &report.camera;
    let (model, params) = colmap_camera_record(camera);
    let mut cameras = String::new();
    for line in cameras_in.lines() {
        let first = line.split_whitespace().next();
        if !line.starts_with('#') && first.and_then(|f| f.parse::<u64>().ok()) == Some(camera.id) {
            let _ = write!(
                cameras,
                "{} {} {} {}",
                camera.id,
                model.colmap_name().unwrap_or("PINHOLE"),
                camera.width,
                camera.height
            );
            for p in params.iter() {
                let _ = write!(cameras, " {p}");
            }
            cameras.push('\n');
        } else {
            cameras.push_str(line);
            cameras.push('\n');
        }
    }
    std::fs::write(dir.join("cameras.txt"), cameras)?;

    let mut text = String::from(
        "# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n# POINTS2D[] as X Y POINT3D_ID\n",
    );
    for (image, record) in images.iter().enumerate() {
        let pose = poses[image].as_ref().unwrap_or(&record.pose);
        let q = pose.world_to_camera.rotation.quaternion();
        let t = pose.world_to_camera.translation;
        let _ = writeln!(
            text,
            "{} {} {} {} {} {} {} {} {} {}",
            record.id, q.w, q.i, q.j, q.k, t.x, t.y, t.z, record.camera_id, record.name
        );
        text.push_str(&record.points_line);
        text.push('\n');
    }
    std::fs::write(dir.join("images.txt"), text)?;

    let mut text = String::from("# POINT3D_ID X Y Z R G B ERROR TRACK[] as IMAGE_ID POINT2D_IDX\n");
    for (record, p) in points.iter().zip(positions) {
        let _ = writeln!(
            text,
            "{} {} {} {} {}",
            record.id,
            p.x,
            p.y,
            p.z,
            record.rest.join(" ")
        );
    }
    std::fs::write(dir.join("points3D.txt"), text)?;
    Ok(())
}

fn stats_row(label: &str, s: &GcpErrorStats) -> String {
    format!(
        "| {label} | {} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | ({:+.4}, {:+.4}, {:+.4}) | {:.4} |\n",
        s.count,
        s.rmse_x,
        s.rmse_y,
        s.rmse_z,
        s.rmse_horizontal,
        s.rmse_3d,
        s.mean.x,
        s.mean.y,
        s.mean.z,
        s.max_3d
    )
}

fn format_report(report: &GeorefReport, args: &Args, num_images: usize) -> String {
    let mut md = String::from("# GCP georeferencing report\n\n");
    let _ = writeln!(
        md,
        "- Model: `{}` ({num_images} registered images)",
        args.sparse.display()
    );
    let _ = writeln!(
        md,
        "- GCPs: `{}`, marks: `{}`",
        args.gcps.display(),
        args.marks.display()
    );
    let _ = writeln!(
        md,
        "- Alignment: {} of {} triangulated control points within {} m, RMSE {:.4} m; scale {:.6}",
        report.alignment_inliers.len(),
        report.num_control_candidates,
        args.config.alignment_max_error,
        report.alignment_rmse,
        report.similarity.scale
    );
    if report.bundle_adjusted {
        let _ = writeln!(
            md,
            "- Bundle adjustment: {} iterations, cost {:.4e} → {:.4e}{}",
            report.ba_iterations,
            report.ba_initial_cost,
            report.ba_final_cost,
            if args.config.ba_config.refine_intrinsics {
                format!(", camera refined to {:?}", report.camera.params)
            } else {
                String::new()
            }
        );
    } else {
        md.push_str("- Bundle adjustment: off (similarity only)\n");
    }
    md.push_str("\nErrors are triangulated position minus survey, in the survey's units.\n\n");
    md.push_str(
        "| Set | n | RMSE X | RMSE Y | RMSE Z | RMSE XY | RMSE 3D | mean (X, Y, Z) | max 3D |\n",
    );
    md.push_str("|---|---:|---:|---:|---:|---:|---:|---|---:|\n");
    md.push_str(&stats_row("Check points", &report.check()));
    md.push_str(&stats_row(
        "Check points, similarity only",
        &report.check_after_alignment(),
    ));
    md.push_str(&stats_row("Control points", &report.control()));
    md.push_str("\n## Per point\n\n| ID | Kind | Used | Marks (kept) | dX | dY | dZ | 3D | Reproj. RMS px |\n|---|---|---|---:|---:|---:|---:|---:|---:|\n");
    for r in &report.residuals {
        let kind = if r.control { "control" } else { "check" };
        match r.error {
            Some(e) => {
                let _ = writeln!(
                    md,
                    "| {} | {kind} | {} | {} ({}) | {:+.4} | {:+.4} | {:+.4} | {:.4} | {:.2} |",
                    r.id,
                    if r.used { "yes" } else { "no" },
                    r.num_marks,
                    r.num_marks_used,
                    e.x,
                    e.y,
                    e.z,
                    e.norm(),
                    r.reprojection_rms_px.unwrap_or(f64::NAN)
                );
            }
            None => {
                let _ = writeln!(
                    md,
                    "| {} | {kind} | {} | {} ({}) | – | – | – | – | – |",
                    r.id,
                    if r.used { "yes" } else { "no" },
                    r.num_marks,
                    r.num_marks_used
                );
            }
        }
    }
    md
}

fn residuals_csv(rows: &[GcpResidual], offset: Vector3<f64>) -> String {
    let mut csv = String::from("id,kind,used,marks,marks_used,x,y,z,dx,dy,dz,reproj_rms_px\n");
    for r in rows {
        let kind = if r.control { "control" } else { "check" };
        let (p, e) = match (r.estimated, r.error) {
            (Some(p), Some(e)) => (
                format!("{},{},{}", p.x + offset.x, p.y + offset.y, p.z + offset.z),
                format!("{},{},{}", e.x, e.y, e.z),
            ),
            _ => (",,".into(), ",,".into()),
        };
        let _ = writeln!(
            csv,
            "{},{kind},{},{},{},{p},{e},{}",
            r.id,
            r.used,
            r.num_marks,
            r.num_marks_used,
            r.reprojection_rms_px
                .map_or(String::new(), |v| v.to_string())
        );
    }
    csv
}

fn run() -> Result<(), Error> {
    let mut args = parse_args()?;
    let cameras = parse_cameras_txt(&std::fs::read_to_string(args.sparse.join("cameras.txt"))?)?;
    let images = read_images(&args.sparse.join("images.txt"))?;
    let points = read_points(&args.sparse.join("points3D.txt"))?;
    let [camera] = cameras.as_slice() else {
        return Err(format!(
            "the model has {} cameras; georeference supports one shared camera",
            cameras.len()
        )
        .into());
    };
    let mut camera = camera.clone();

    let image_index: HashMap<u64, usize> =
        images.iter().enumerate().map(|(i, r)| (r.id, i)).collect();
    let mut poses: Vec<Option<Pose>> = images.iter().map(|r| Some(r.pose.clone())).collect();
    let mut positions: Vec<Point3<f64>> = points.iter().map(|p| p.position).collect();
    let mut ties = Vec::new();
    for (point, record) in points.iter().enumerate() {
        for &(image_id, keypoint) in &record.track {
            let Some(&image) = image_index.get(&image_id) else {
                continue;
            };
            if let Some(&xy) = images[image].keypoints.get(keypoint) {
                ties.push(TieObservation { image, point, xy });
            }
        }
    }

    let mut survey = read_gcps(&args.gcps)?;
    // With --crs, work in CRS coordinates minus an offset (crs.txt).
    let model_frame = args.frame.as_ref().map(|(crs, heights, offset)| {
        let offset = offset.unwrap_or_else(|| {
            let control: Vec<_> = survey
                .iter()
                .filter(|g| g.kind == GcpKind::Control)
                .map(|g| g.position.coords)
                .collect();
            let all: Vec<_> = survey.iter().map(|g| g.position.coords).collect();
            let pts = if control.is_empty() { &all } else { &control };
            let c = pts.iter().sum::<Vector3<f64>>() / pts.len().max(1) as f64;
            Vector3::new(
                (c.x / 1000.0).round() * 1000.0,
                (c.y / 1000.0).round() * 1000.0,
                0.0,
            )
        });
        ModelFrame {
            crs: crs.clone(),
            heights: *heights,
            geoid: None,
            offset,
        }
    });
    let offset = model_frame.as_ref().map_or(Vector3::zeros(), |f| f.offset);
    for g in &mut survey {
        g.position -= offset;
    }
    let marks = read_gcp_marks(&args.marks)?;
    let mut gcps: Vec<GeorefGcp> = survey
        .iter()
        .map(|g| {
            let control = match &args.control {
                Some(list) => list.contains(&g.id),
                None => g.kind == GcpKind::Control,
            } && !args.check.contains(&g.id);
            GeorefGcp {
                id: g.id.clone(),
                survey: g.position,
                control,
                marks: Vec::new(),
            }
        })
        .collect();
    let mut unmatched_images = 0usize;
    let mut unknown_gcps = 0usize;
    for mark in &marks {
        let Some(gcp) = gcps.iter_mut().find(|g| g.id == mark.gcp_id) else {
            unknown_gcps += 1;
            continue;
        };
        match images
            .iter()
            .position(|r| mark_image_matches(&mark.image, &r.name))
        {
            Some(image) => gcp.marks.push(GcpObservation { image, xy: mark.xy }),
            None => unmatched_images += 1,
        }
    }
    eprintln!(
        "georeference: {} images, {} points, {} tie observations; {} GCPs ({} control), {} marks ({} on images not in the model, {} of unknown GCPs)",
        images.len(),
        points.len(),
        ties.len(),
        gcps.len(),
        gcps.iter().filter(|g| g.control).count(),
        marks.len(),
        unmatched_images,
        unknown_gcps
    );

    if let Some(path) = &args.camera_priors {
        let set = GpsPriorSet::read(path, PriorCoordinates::Cartesian)?;
        let (h, v) = args.camera_prior_std;
        let priors: Vec<Option<ImagePositionPrior>> = images
            .iter()
            .map(|r| {
                set.lookup(&r.name).map(|p| ImagePositionPrior {
                    position: Point3::from(p.coords) - offset,
                    std_dev: Vector3::new(
                        p.std_horizontal_m.unwrap_or(h),
                        p.std_horizontal_m.unwrap_or(h),
                        p.std_vertical_m.unwrap_or(v),
                    ),
                })
            })
            .collect();
        eprintln!(
            "georeference: {} camera priors (σ {h} m horizontal, {v} m vertical)",
            priors.iter().flatten().count()
        );
        args.config.camera_priors = Some(priors);
    }

    let report = georeference(
        &mut camera,
        &mut poses,
        &mut positions,
        &ties,
        &gcps,
        &args.config,
    )?;
    write_model(
        &args.out,
        &args.sparse,
        &report,
        &images,
        &poses,
        &points,
        &positions,
    )?;
    let md = format_report(&report, &args, images.len());
    std::fs::write(args.out.join("gcp_report.md"), &md)?;
    std::fs::write(
        args.out.join("gcp_residuals.csv"),
        residuals_csv(&report.residuals, offset),
    )?;
    if let Some(frame) = &model_frame {
        frame.write(&args.out.join(ModelFrame::FILE_NAME))?;
        eprintln!(
            "georeference: model in {} ({} heights) minus offset {} {} {}; wrote crs.txt",
            frame.crs,
            frame.heights.as_str(),
            offset.x,
            offset.y,
            offset.z
        );
    }
    let check = report.check();
    let control = report.control();
    println!(
        "georeference: control {}/{} used, RMSE XY {:.4} Z {:.4}; check n={} RMSE XY {:.4} Z {:.4} 3D {:.4} (similarity only: 3D {:.4})",
        report.alignment_inliers.len(),
        report.num_control_candidates,
        control.rmse_horizontal,
        control.rmse_z,
        check.count,
        check.rmse_horizontal,
        check.rmse_z,
        check.rmse_3d,
        report.check_after_alignment().rmse_3d
    );
    println!(
        "georeference: wrote {}",
        args.out.join("gcp_report.md").display()
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("georeference: {error}");
        std::process::exit(1);
    }
}
