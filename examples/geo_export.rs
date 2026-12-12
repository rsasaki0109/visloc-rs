//! Move a COLMAP text model from the SfM's local ENU frame into a map CRS.
//!
//! ```text
//! cargo run --release --example geo_export -- \
//!     --sparse sfm/ --out sfm_crs/ --crs EPSG:6677 \
//!     --input-heights orthometric|ellipsoidal [--heights orthometric|ellipsoidal] \
//!     [--geoid jp_gsi_gsigeo2011.tif] [--offset auto|X,Y,Z]
//! ```
//!
//! `--sparse` is a model made with GPS priors in WGS 84
//! (`unordered_sfm_demo --gps-priors-from-exif`, or `--gps-priors` in
//! `wgs84` format), which writes its ENU origin to `enu_origin.txt`.
//! `--input-heights` states what the priors' altitudes were: EXIF
//! `GPSAltitude` is above sea level (`orthometric`), raw GNSS and most PPK
//! output above the ellipsoid. `--heights` picks the output's (default: the
//! same); a geoid grid (`visloc_io::geoid`) is needed when they differ.
//!
//! The model is moved by one similarity, fitted to the exact conversion over
//! the model's extent; its residual (mostly Earth curvature) is printed.
//! Output: the model with poses and points moved (names, colours, tracks
//! kept) and `crs.txt` (`visloc_io::geo_frame::ModelFrame`): the CRS, the
//! height reference and the offset subtracted from every coordinate
//! (`auto`: the camera centroid rounded to 1 km, height 0). The `ortho`
//! example reads `crs.txt` for its GeoTIFFs.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use nalgebra::{Point3, Quaternion, Rotation3, UnitQuaternion, Vector3};
use visloc_rs::io::crs::{Crs, Projection};
use visloc_rs::io::geo_frame::{fit_enu_to_crs, HeightReference, ModelFrame};
use visloc_rs::io::geoid::GeoidGrid;
use visloc_rs::io::kitti_raw_gnss::LocalEnuFrame;

type Error = Box<dyn std::error::Error>;

fn usage() -> &'static str {
    "usage: geo_export --sparse DIR --out DIR --crs CRS \
     --input-heights orthometric|ellipsoidal [--heights orthometric|ellipsoidal] \
     [--geoid FILE] [--offset auto|X,Y,Z]"
}

fn read_enu_origin(dir: &Path) -> Result<LocalEnuFrame, Error> {
    let path = dir.join("enu_origin.txt");
    let text = std::fs::read_to_string(&path).map_err(|e| {
        format!(
            "{}: {e} (the model must come from GPS priors in WGS 84)",
            path.display()
        )
    })?;
    for line in text.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let v: Vec<f64> = t
            .split_whitespace()
            .map(str::parse)
            .collect::<Result<_, _>>()?;
        if v.len() == 3 {
            return Ok(LocalEnuFrame::new(v[0], v[1], v[2]));
        }
    }
    Err(format!("{}: no `LAT LON ALT` line", path.display()).into())
}

fn quantile(v: &mut [f64], q: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * q).round() as usize]
}

fn main() -> Result<(), Error> {
    let mut sparse = None;
    let mut out = None;
    let mut crs = None;
    let mut input_heights: Option<HeightReference> = None;
    let mut heights: Option<HeightReference> = None;
    let mut geoid_path: Option<PathBuf> = None;
    let mut offset: Option<Vector3<f64>> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || {
            args.next()
                .ok_or_else(|| format!("{a} needs a value\n{}", usage()))
        };
        match a.as_str() {
            "--sparse" => sparse = Some(PathBuf::from(val()?)),
            "--out" => out = Some(PathBuf::from(val()?)),
            "--crs" => crs = Some(Crs::parse(&val()?)?),
            "--input-heights" => input_heights = Some(val()?.parse()?),
            "--heights" => heights = Some(val()?.parse()?),
            "--geoid" => geoid_path = Some(val()?.into()),
            "--offset" => {
                let v = val()?;
                if v != "auto" {
                    let p: Vec<f64> = v
                        .split(',')
                        .map(|s| s.trim().parse())
                        .collect::<Result<_, _>>()?;
                    if p.len() != 3 {
                        return Err("--offset takes auto or X,Y,Z".into());
                    }
                    offset = Some(Vector3::new(p[0], p[1], p[2]));
                }
            }
            "-h" | "--help" => {
                println!("{}", usage());
                return Ok(());
            }
            other => return Err(format!("unknown argument {other}\n{}", usage()).into()),
        }
    }
    let sparse = sparse.ok_or_else(|| format!("--sparse is required\n{}", usage()))?;
    let out = out.ok_or_else(|| format!("--out is required\n{}", usage()))?;
    let crs = crs.ok_or_else(|| format!("--crs is required\n{}", usage()))?;
    if crs.is_geographic() {
        return Err("--crs must be a projected CRS (a model cannot be in degrees)".into());
    }
    let input_heights = input_heights.ok_or_else(|| {
        format!(
            "--input-heights is required: were the priors' altitudes above sea level \
             (orthometric, as EXIF) or above the ellipsoid?\n{}",
            usage()
        )
    })?;
    let heights = heights.unwrap_or(input_heights);
    let geoid = geoid_path.as_deref().map(GeoidGrid::read).transpose()?;
    if heights != input_heights && geoid.is_none() {
        return Err("converting between height references needs --geoid".into());
    }
    let enu = read_enu_origin(&sparse)?;

    // Model extent: camera centres and the 1-99 % quantiles of the points.
    let images = std::fs::read_to_string(sparse.join("images.txt"))?;
    let points = std::fs::read_to_string(sparse.join("points3D.txt"))?;
    let mut centres = Vec::new();
    let mut header = true;
    for line in images.lines() {
        // An image without observations has an empty second line.
        if line.starts_with('#') || (line.trim().is_empty() && header) {
            continue;
        }
        if header {
            let f: Vec<&str> = line.split_whitespace().collect();
            let v: Vec<f64> = f[1..8]
                .iter()
                .map(|s| s.parse())
                .collect::<Result<_, _>>()?;
            let q = UnitQuaternion::from_quaternion(Quaternion::new(v[0], v[1], v[2], v[3]));
            let t = Vector3::new(v[4], v[5], v[6]);
            centres.push(Point3::from(-(q.inverse() * t)));
        }
        header = !header;
    }
    let mut xs = [Vec::new(), Vec::new(), Vec::new()];
    for line in points.lines() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split_whitespace().take(4).collect();
        for k in 0..3 {
            xs[k].push(f[k + 1].parse::<f64>()?);
        }
    }
    let mut lo = Point3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut hi = -lo;
    for c in &centres {
        lo = lo.inf(c);
        hi = hi.sup(c);
    }
    if !xs[0].is_empty() {
        for k in 0..3 {
            lo[k] = lo[k].min(quantile(&mut xs[k], 0.01));
            hi[k] = hi[k].max(quantile(&mut xs[k], 0.99));
        }
    }
    if centres.is_empty() {
        return Err("the model has no images".into());
    }

    let mut frame = ModelFrame {
        crs: crs.clone(),
        heights,
        geoid: geoid.as_ref().map(|_| {
            geoid_path
                .as_deref()
                .and_then(Path::file_name)
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default()
        }),
        offset: Vector3::zeros(),
    };
    let offset = match offset {
        Some(o) => o,
        None => {
            let c = centres.iter().map(|c| c.coords).sum::<Vector3<f64>>() / centres.len() as f64;
            let [lat, lon, _] = enu.enu_to_geodetic(c);
            let [x, y] = crs.from_geodetic(lat, lon);
            Vector3::new(
                (x / 1000.0).round() * 1000.0,
                (y / 1000.0).round() * 1000.0,
                0.0,
            )
        }
    };
    frame.offset = offset;
    let (sim, res) = fit_enu_to_crs(&enu, input_heights, &frame, geoid.as_ref(), lo, hi)?;
    let rot = Rotation3::from_matrix_unchecked(sim.rotation);
    let q_sim = UnitQuaternion::from_rotation_matrix(&rot);

    std::fs::create_dir_all(&out)?;
    // cameras.txt unchanged.
    std::fs::copy(sparse.join("cameras.txt"), out.join("cameras.txt"))?;
    let mut images_out = String::with_capacity(images.len());
    let mut header = true;
    for line in images.lines() {
        if line.starts_with('#') || (line.trim().is_empty() && header) {
            images_out.push_str(line);
            images_out.push('\n');
            continue;
        }
        if header {
            let f: Vec<&str> = line.split_whitespace().collect();
            let v: Vec<f64> = f[1..8]
                .iter()
                .map(|s| s.parse())
                .collect::<Result<_, _>>()?;
            let q = UnitQuaternion::from_quaternion(Quaternion::new(v[0], v[1], v[2], v[3]));
            let t = Vector3::new(v[4], v[5], v[6]);
            let c = Point3::from(-(q.inverse() * t));
            let q2 = q * q_sim.inverse();
            let t2 = -(q2 * sim.apply(&c).coords);
            let _ = writeln!(
                images_out,
                "{} {} {} {} {} {} {} {} {}",
                f[0],
                q2.w,
                q2.i,
                q2.j,
                q2.k,
                t2.x,
                t2.y,
                t2.z,
                f[8..].join(" ")
            );
        } else {
            images_out.push_str(line);
            images_out.push('\n');
        }
        header = !header;
    }
    std::fs::write(out.join("images.txt"), images_out)?;
    let mut points_out = String::with_capacity(points.len());
    for line in points.lines() {
        if line.starts_with('#') || line.trim().is_empty() {
            points_out.push_str(line);
            points_out.push('\n');
            continue;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        let p = Point3::new(f[1].parse()?, f[2].parse()?, f[3].parse()?);
        let q = sim.apply(&p);
        let _ = writeln!(
            points_out,
            "{} {} {} {} {}",
            f[0],
            q.x,
            q.y,
            q.z,
            f[4..].join(" ")
        );
    }
    std::fs::write(out.join("points3D.txt"), points_out)?;
    frame.write(&out.join(ModelFrame::FILE_NAME))?;

    let centre = enu.enu_to_geodetic(Vector3::zeros());
    let factors = match &crs.projection {
        Projection::TransverseMercator(tm) => Some(tm.factors(centre[0], centre[1])),
        Projection::Geographic => None,
    };
    println!(
        "geo_export: {} images, {} points -> {crs}, {} heights{}",
        centres.len(),
        xs[0].len(),
        heights.as_str(),
        frame
            .geoid
            .as_ref()
            .map(|g| format!(" (geoid {g})"))
            .unwrap_or_default()
    );
    println!(
        "  extent {:.0} x {:.0} x {:.0} m; similarity scale {:.7}{}",
        hi.x - lo.x,
        hi.y - lo.y,
        hi.z - lo.z,
        sim.scale,
        factors
            .map(|f| format!(
                " (grid scale {:.7}, convergence {:.4} deg at the ENU origin)",
                f.scale, f.convergence_deg
            ))
            .unwrap_or_default()
    );
    println!(
        "  fit residual over the extent: RMS {:.4} m, max {:.4} m (horizontal {:.4}, vertical {:.4})",
        res.rms_m, res.max_m, res.max_horizontal_m, res.max_vertical_m
    );
    println!(
        "  offset {} {} {}; wrote {}",
        offset.x,
        offset.y,
        offset.z,
        out.display()
    );
    Ok(())
}
