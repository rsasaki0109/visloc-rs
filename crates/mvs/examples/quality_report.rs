//! A processing quality report (HTML) for a georeferenced reconstruction.
//!
//! ```text
//! cargo run --release -p visloc-mvs --example quality_report -- \
//!     --sparse <model dir> --out <report dir> [--ortho <ortho dir>] \
//!     [--images <image dir>] [--initial-cameras cameras.txt] \
//!     [--camera-priors priors.txt] [--title TEXT]
//! ```
//!
//! Reads the COLMAP text model (and, when present in it, `crs.txt` and the
//! `georeference` example's `gcp_residuals.csv`), and optionally:
//! `--ortho` the `ortho` example's `dsm.tif` / `ortho.tif`; `--images` the
//! image folder, to count the images left out; `--initial-cameras` the
//! cameras before optimisation, to show how far the calibration moved;
//! `--camera-priors` `NAME X Y Z` camera positions in the model's CRS (full
//! coordinates, e.g. RTK), to compare with the solved ones.
//!
//! Writes `report.html`, its figures (`overlap.png`, `dsm.png`,
//! `ortho.png`) and `report.json`. See `docs/quality_report.md`.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use nalgebra::Vector3;
use visloc_mvs::geotiff::{read_geotiff, OwnedSamples};
use visloc_mvs::model::{read_cameras_txt, read_crs_info, CrsInfo, SparseModel};
use visloc_mvs::ortho::{Dsm, Grid};
use visloc_mvs::read_text_model;
use visloc_mvs::report::{
    dsm_relief, ground_from_sparse, overlap_colour, overlap_counts, reprojection_residuals, Summary,
};

type Error = Box<dyn std::error::Error>;

const USAGE: &str = "usage: quality_report --sparse DIR --out DIR [--ortho DIR] [--images DIR] \
[--initial-cameras cameras.txt] [--camera-priors FILE] [--title TEXT]";

struct Args {
    sparse: PathBuf,
    out: PathBuf,
    ortho: Option<PathBuf>,
    images: Option<PathBuf>,
    initial_cameras: Option<PathBuf>,
    camera_priors: Option<PathBuf>,
    title: String,
}

fn parse_args() -> Result<Args, Error> {
    let mut a: Vec<String> = std::env::args().skip(1).collect();
    let mut get = HashMap::new();
    while !a.is_empty() {
        let flag = a.remove(0);
        if flag == "-h" || flag == "--help" {
            println!("{USAGE}");
            std::process::exit(0);
        }
        let known = [
            "--sparse",
            "--out",
            "--ortho",
            "--images",
            "--initial-cameras",
            "--camera-priors",
            "--title",
        ];
        if !known.contains(&flag.as_str()) {
            return Err(format!("unknown flag `{flag}`\n{USAGE}").into());
        }
        if a.is_empty() {
            return Err(format!("{flag} needs a value\n{USAGE}").into());
        }
        get.insert(flag, a.remove(0));
    }
    let path = |k: &str| get.get(k).map(PathBuf::from);
    Ok(Args {
        sparse: path("--sparse").ok_or(format!("--sparse is required\n{USAGE}"))?,
        out: path("--out").ok_or(format!("--out is required\n{USAGE}"))?,
        ortho: path("--ortho"),
        images: path("--images"),
        initial_cameras: path("--initial-cameras"),
        camera_priors: path("--camera-priors"),
        title: get
            .get("--title")
            .cloned()
            .unwrap_or_else(|| "Quality report".into()),
    })
}

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Traffic light: 0 good, 1 warning, 2 problem, 3 not available.
fn light(level: u8) -> &'static str {
    match level {
        0 => "<span class=\"ok\">●</span>",
        1 => "<span class=\"warn\">●</span>",
        2 => "<span class=\"bad\">●</span>",
        _ => "<span class=\"na\">○</span>",
    }
}

fn grade(value: f64, good: f64, fair: f64, higher_is_better: bool) -> u8 {
    let better = |a: f64, b: f64| if higher_is_better { a >= b } else { a <= b };
    if better(value, good) {
        0
    } else if better(value, fair) {
        1
    } else {
        2
    }
}

/// `gcp_residuals.csv` of the `georeference` example.
struct GcpRow {
    id: String,
    kind: String,
    used: bool,
    marks: usize,
    marks_used: usize,
    error: Option<Vector3<f64>>,
    reproj_px: Option<f64>,
}

fn read_gcp_csv(path: &Path) -> Result<Vec<GcpRow>, Error> {
    let text = std::fs::read_to_string(path)?;
    let mut rows = Vec::new();
    for line in text.lines().skip(1) {
        let f: Vec<&str> = line.split(',').collect();
        if f.len() < 12 {
            continue;
        }
        let num = |s: &str| s.parse::<f64>().ok();
        let error = match (num(f[8]), num(f[9]), num(f[10])) {
            (Some(x), Some(y), Some(z)) => Some(Vector3::new(x, y, z)),
            _ => None,
        };
        rows.push(GcpRow {
            id: f[0].to_string(),
            kind: f[1].to_string(),
            used: f[2] == "true",
            marks: f[3].parse().unwrap_or(0),
            marks_used: f[4].parse().unwrap_or(0),
            error,
            reproj_px: num(f[11]),
        });
    }
    Ok(rows)
}

fn rmse(errors: &[Vector3<f64>]) -> Option<(f64, f64, f64, f64)> {
    if errors.is_empty() {
        return None;
    }
    let n = errors.len() as f64;
    let m = |k: usize| (errors.iter().map(|e| e[k] * e[k]).sum::<f64>() / n).sqrt();
    let (x, y, z) = (m(0), m(1), m(2));
    Some((x, y, z, (x * x + y * y + z * z).sqrt()))
}

fn save_rgba(path: &Path, w: usize, h: usize, rgba: Vec<u8>, max_side: u32) -> Result<(), Error> {
    let img = image::RgbaImage::from_raw(w as u32, h as u32, rgba).ok_or("bad image size")?;
    let scale = (max_side as f64 / w.max(h) as f64).min(1.0);
    let img = if scale < 1.0 {
        image::imageops::thumbnail(
            &img,
            ((w as f64 * scale).round() as u32).max(1),
            ((h as f64 * scale).round() as u32).max(1),
        )
    } else {
        img
    };
    img.save(path)?;
    Ok(())
}

fn count_images(dir: &Path) -> usize {
    std::fs::read_dir(dir)
        .map(|it| {
            it.filter_map(Result::ok)
                .filter(|e| {
                    e.path()
                        .extension()
                        .and_then(|x| x.to_str())
                        .is_some_and(|x| {
                            matches!(
                                x.to_ascii_lowercase().as_str(),
                                "jpg" | "jpeg" | "png" | "tif" | "tiff"
                            )
                        })
                })
                .count()
        })
        .unwrap_or(0)
}

fn focal(c: &visloc_mvs::model::Camera) -> Option<f64> {
    match c.model.as_str() {
        "SIMPLE_PINHOLE" | "SIMPLE_RADIAL" | "RADIAL" => c.params.first().copied(),
        "PINHOLE" | "OPENCV" | "FULL_OPENCV" => Some(0.5 * (c.params[0] + c.params[1])),
        _ => None,
    }
}

fn param_names(model: &str) -> &'static [&'static str] {
    match model {
        "SIMPLE_PINHOLE" => &["f", "cx", "cy"],
        "PINHOLE" => &["fx", "fy", "cx", "cy"],
        "SIMPLE_RADIAL" => &["f", "cx", "cy", "k"],
        "RADIAL" => &["f", "cx", "cy", "k1", "k2"],
        "OPENCV" => &["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2"],
        "FULL_OPENCV" => &[
            "fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6",
        ],
        _ => &[],
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("quality_report: {e}");
        std::process::exit(1);
    }
}

#[allow(clippy::too_many_lines)]
fn run() -> Result<(), Error> {
    let args = parse_args()?;
    std::fs::create_dir_all(&args.out)?;
    let model: SparseModel = read_text_model(&args.sparse)?;
    let crs: Option<CrsInfo> = read_crs_info(&args.sparse)?;
    let offset = crs.as_ref().map_or([0.0; 3], |c| c.offset);
    let mut json = serde_like::Object::default();

    // --- Reconstruction statistics.
    let n_images = model.images.len();
    let total_images = args.images.as_deref().map(count_images);
    let residuals = reprojection_residuals(&model);
    let errs: Vec<f64> = residuals.iter().map(|r| r.error).collect();
    let reproj = Summary::of(&errs);
    let mut per_image = vec![(0usize, 0.0f64); n_images];
    for r in &residuals {
        per_image[r.image].0 += 1;
        per_image[r.image].1 += r.error;
    }
    let keypoints: Vec<f64> = model
        .images
        .iter()
        .map(|i| i.keypoints.len() as f64)
        .collect();
    let observed: Vec<f64> = per_image.iter().map(|p| p.0 as f64).collect();
    let tracks: Vec<f64> = model.points.values().map(|p| p.track_len as f64).collect();
    let kp = Summary::of(&keypoints);
    let obs = Summary::of(&observed);
    let track = Summary::of(&tracks);

    // --- Extent, ground and overlap.
    let centres: Vec<Vector3<f64>> = model.images.iter().map(|i| i.center()).collect();
    let mut xs: Vec<f64> = model.points.values().map(|p| p.xyz.x).collect();
    let mut ys: Vec<f64> = model.points.values().map(|p| p.xyz.y).collect();
    let q = |v: &mut Vec<f64>, p: f64| {
        v.sort_by(f64::total_cmp);
        v[((v.len() - 1) as f64 * p).round() as usize]
    };
    if xs.is_empty() {
        return Err("the model has no 3D points".into());
    }
    let (mut x0, mut x1, mut y0, mut y1) = (
        q(&mut xs, 0.005),
        q(&mut xs, 0.995),
        q(&mut ys, 0.005),
        q(&mut ys, 0.995),
    );
    for c in &centres {
        x0 = x0.min(c.x);
        x1 = x1.max(c.x);
        y0 = y0.min(c.y);
        y1 = y1.max(c.y);
    }
    let res = ((x1 - x0).max(y1 - y0) / 600.0).max(1e-3);
    let grid = Grid::covering(x0, y0, x1, y1, res);
    let ground: Dsm = ground_from_sparse(&model, grid);
    let overlap = overlap_counts(&model, &ground);
    // Ground sampling distance: camera height above the ground at its nadir
    // over the focal length.
    let mut gsds = Vec::new();
    for (image, c) in model.images.iter().zip(&centres) {
        let (Some(camera), Some(z)) =
            (model.cameras.get(&image.camera_id), ground.sample(c.x, c.y))
        else {
            continue;
        };
        if let Some(f) = focal(camera) {
            gsds.push((c.z - z).abs() / f);
        }
    }
    let gsd = Summary::of(&gsds).median;
    // Oblique images (optical axis more than 20° from straight down): the GSD
    // above is then their nadir-equivalent, finer than at their image centre.
    let n_oblique = model
        .images
        .iter()
        .filter(|im| {
            let axis = im.rotation().transpose() * Vector3::z();
            (-axis.z).clamp(-1.0, 1.0).acos().to_degrees() > 20.0
        })
        .count();
    let oblique_row = if n_oblique > 0 {
        format!(
            "<tr><td>Oblique images</td><td>{n_oblique} tilted more than 20° (GSD above: nadir-equivalent, from the camera height)</td></tr>\n"
        )
    } else {
        String::new()
    };
    let cell_area = res * res;
    let covered = overlap.iter().filter(|&&n| n >= 1).count();
    let well = overlap.iter().filter(|&&n| n >= 5).count();
    let area_ha = overlap.iter().filter(|&&n| n >= 2).count() as f64 * cell_area / 1e4;
    let share5 = if covered > 0 {
        well as f64 / covered as f64
    } else {
        0.0
    };

    // Overlap figure with camera positions.
    let (gw, gh) = (grid.width, grid.height);
    let mut rgba = vec![255u8; gw * gh * 4];
    for (i, n) in overlap.iter().enumerate() {
        let c = overlap_colour(*n);
        if c[3] > 0 {
            rgba[i * 4..i * 4 + 4].copy_from_slice(&c);
        } else {
            rgba[i * 4..i * 4 + 4].copy_from_slice(&[255, 255, 255, 255]);
        }
    }
    for c in &centres {
        if let Some((col, row)) = grid.cell_of(c.x, c.y) {
            for dr in -1i64..=1 {
                for dc in -1i64..=1 {
                    let (cc, rr) = (col as i64 + dc, row as i64 + dr);
                    if cc >= 0 && rr >= 0 && (cc as usize) < gw && (rr as usize) < gh {
                        let i = (rr as usize * gw + cc as usize) * 4;
                        rgba[i..i + 4].copy_from_slice(&[20, 20, 20, 255]);
                    }
                }
            }
        }
    }
    // Upscale small maps (nearest neighbour) so cells stay crisp.
    let up = (900 / gw.max(1)).max(1);
    let (uw, uh) = (gw * up, gh * up);
    let mut big = vec![0u8; uw * uh * 4];
    for r in 0..uh {
        for c in 0..uw {
            let src = ((r / up) * gw + c / up) * 4;
            big[(r * uw + c) * 4..(r * uw + c) * 4 + 4].copy_from_slice(&rgba[src..src + 4]);
        }
    }
    save_rgba(&args.out.join("overlap.png"), uw, uh, big, 1800)?;

    // --- DSM and orthomosaic previews.
    let mut raster_rows = Vec::new();
    if let Some(dir) = &args.ortho {
        if let Ok(r) = read_geotiff(&dir.join("dsm.tif")) {
            if let OwnedSamples::F32(h) = r.samples {
                let dsm = Dsm {
                    grid: Grid {
                        min_x: r.geo.min_x,
                        max_y: r.geo.max_y,
                        resolution: r.geo.pixel_size_x,
                        width: r.width,
                        height: r.height,
                    },
                    heights: h,
                };
                let valid = dsm.valid_cells();
                let (lo, hi) = dsm.height_range().unwrap_or((0.0, 0.0));
                save_rgba(
                    &args.out.join("dsm.png"),
                    r.width,
                    r.height,
                    dsm_relief(&dsm),
                    1200,
                )?;
                raster_rows.push(format!(
                    "<tr><td>DSM</td><td>{} × {} at {:.3} m</td><td>{:.1} % with data, {:.2} ha</td><td>{:.2} – {:.2} m</td></tr>",
                    r.width,
                    r.height,
                    r.geo.pixel_size_x,
                    100.0 * valid as f64 / (r.width * r.height) as f64,
                    valid as f64 * r.geo.pixel_size_x * r.geo.pixel_size_y / 1e4,
                    lo,
                    hi
                ));
                json.num("dsm_resolution_m", r.geo.pixel_size_x);
                json.num(
                    "dsm_area_ha",
                    valid as f64 * r.geo.pixel_size_x * r.geo.pixel_size_y / 1e4,
                );
            }
        }
        if let Ok(r) = read_geotiff(&dir.join("ortho.tif")) {
            if let OwnedSamples::U8 { data, channels } = r.samples {
                let mut rgba = vec![255u8; r.width * r.height * 4];
                let mut covered = 0usize;
                for i in 0..r.width * r.height {
                    let px = &data[i * channels..(i + 1) * channels];
                    let (rgb, a) = match channels {
                        2 => ([px[0]; 3], px[1]),
                        4 => ([px[0], px[1], px[2]], px[3]),
                        3 => ([px[0], px[1], px[2]], 255),
                        _ => ([px[0]; 3], 255),
                    };
                    if a > 0 {
                        covered += 1;
                        rgba[i * 4..i * 4 + 3].copy_from_slice(&rgb);
                    }
                }
                save_rgba(&args.out.join("ortho.png"), r.width, r.height, rgba, 1600)?;
                raster_rows.push(format!(
                    "<tr><td>Orthomosaic</td><td>{} × {} at {:.3} m</td><td>{:.1} % covered, {:.2} ha</td><td>{}</td></tr>",
                    r.width,
                    r.height,
                    r.geo.pixel_size_x,
                    100.0 * covered as f64 / (r.width * r.height) as f64,
                    covered as f64 * r.geo.pixel_size_x * r.geo.pixel_size_y / 1e4,
                    if channels >= 3 { "RGB" } else { "grey" }
                ));
            }
        }
    }

    // --- Calibration.
    let initial = args
        .initial_cameras
        .as_deref()
        .map(read_cameras_txt)
        .transpose()?;
    let mut ids: Vec<&u32> = model.cameras.keys().collect();
    ids.sort();
    let mut calib = String::new();
    let mut focal_change: Option<f64> = None;
    for id in ids {
        let c = &model.cameras[id];
        let names = param_names(&c.model);
        let init = initial.as_ref().and_then(|m| m.get(id));
        let _ = write!(
            calib,
            "<h3>Camera {} — {} {}×{}</h3><table><tr><th>Parameter</th><th>Optimised</th>{}</tr>",
            id,
            html_escape(&c.model),
            c.width,
            c.height,
            if init.is_some() {
                "<th>Initial</th><th>Change</th>"
            } else {
                ""
            }
        );
        // Initial values by parameter name, so a PINHOLE start compares with
        // an OPENCV result; distortion the initial model lacks was zero.
        let initial_by_name: HashMap<&str, f64> = init
            .map(|i| {
                param_names(&i.model)
                    .iter()
                    .copied()
                    .zip(i.params.iter().copied())
                    .collect()
            })
            .unwrap_or_default();
        let initial_value = |name: &str| -> Option<f64> {
            init?;
            let alias = |n: &str| match n {
                "f" => initial_by_name.get("fx").copied(),
                "fx" | "fy" => initial_by_name.get("f").copied(),
                _ => None,
            };
            initial_by_name
                .get(name)
                .copied()
                .or_else(|| alias(name))
                .or_else(|| matches!(name.as_bytes()[0], b'k' | b'p').then_some(0.0))
        };
        for (k, v) in c.params.iter().enumerate() {
            let name = names.get(k).copied().unwrap_or("?");
            let extra = match initial_value(name) {
                Some(iv) => {
                    let change = if iv.abs() > 1e-9 {
                        format!("{:+.2} %", 100.0 * (v - iv) / iv)
                    } else {
                        format!("{:+.6}", v - iv)
                    };
                    format!("<td>{iv:.6}</td><td>{change}</td>")
                }
                None if init.is_some() => "<td>–</td><td>–</td>".to_string(),
                None => String::new(),
            };
            let _ = write!(calib, "<tr><td>{name}</td><td>{v:.6}</td>{extra}</tr>");
        }
        calib.push_str("</table>");
        if let (Some(f), Some(f0)) = (focal(c), init.and_then(focal)) {
            let ch = 100.0 * (f - f0).abs() / f0;
            focal_change = Some(focal_change.map_or(ch, |m: f64| m.max(ch)));
        }
    }

    // --- Georeferencing.
    let gcp_rows = {
        let p = args.sparse.join("gcp_residuals.csv");
        if p.exists() {
            read_gcp_csv(&p)?
        } else {
            Vec::new()
        }
    };
    let errs_of = |kind: &str, need_used: bool| -> Vec<Vector3<f64>> {
        gcp_rows
            .iter()
            .filter(|r| r.kind == kind && (!need_used || r.used))
            .filter_map(|r| r.error)
            .collect()
    };
    let control = rmse(&errs_of("control", true));
    let check = rmse(&errs_of("check", false));
    let mut gcp_html = String::new();
    if !gcp_rows.is_empty() {
        let _ = write!(
            gcp_html,
            "<table><tr><th></th><th>Points</th><th>RMSE X</th><th>RMSE Y</th><th>RMSE Z</th><th>RMSE 3D</th></tr>"
        );
        for (name, kind, r) in [("Control", "control", control), ("Check", "check", check)] {
            let n = gcp_rows
                .iter()
                .filter(|g| g.kind == kind && g.error.is_some())
                .count();
            if let Some((x, y, z, d)) = r {
                let _ = write!(
                    gcp_html,
                    "<tr><td>{name}</td><td>{n}</td><td>{x:.4} m</td><td>{y:.4} m</td><td>{z:.4} m</td><td>{d:.4} m</td></tr>"
                );
            }
        }
        gcp_html.push_str("</table><details><summary>Every point</summary><table><tr><th>ID</th><th>Kind</th><th>Marks (used)</th><th>dX</th><th>dY</th><th>dZ</th><th>Reprojection</th></tr>");
        for r in &gcp_rows {
            let (dx, dy, dz) = r.error.map_or(("–".into(), "–".into(), "–".into()), |e| {
                (
                    format!("{:+.4}", e.x),
                    format!("{:+.4}", e.y),
                    format!("{:+.4}", e.z),
                )
            });
            let _ = write!(
                gcp_html,
                "<tr><td>{}</td><td>{}{}</td><td>{} ({})</td><td>{dx}</td><td>{dy}</td><td>{dz}</td><td>{}</td></tr>",
                html_escape(&r.id),
                r.kind,
                if r.kind == "control" && !r.used { " (rejected)" } else { "" },
                r.marks,
                r.marks_used,
                r.reproj_px.map_or("–".to_string(), |v| format!("{v:.2} px"))
            );
        }
        gcp_html.push_str("</table></details>");
    }
    let mut prior_html = String::new();
    let mut prior_rmse = None;
    if let Some(p) = &args.camera_priors {
        let text = std::fs::read_to_string(p)?;
        let mut priors = HashMap::new();
        for line in text.lines() {
            let f: Vec<&str> = line.split_whitespace().collect();
            if line.starts_with('#') || f.len() < 4 {
                continue;
            }
            if let (Ok(x), Ok(y), Ok(z)) = (f[1].parse::<f64>(), f[2].parse(), f[3].parse()) {
                priors.insert(f[0].to_string(), Vector3::new(x, y, z));
            }
        }
        let errs: Vec<Vector3<f64>> = model
            .images
            .iter()
            .zip(&centres)
            .filter_map(|(img, c)| {
                let stem = |s: &str| {
                    Path::new(s)
                        .file_stem()
                        .map(|x| x.to_string_lossy().into_owned())
                };
                let prior = priors.get(&img.name).or_else(|| {
                    let s = stem(&img.name)?;
                    priors
                        .iter()
                        .find(|(k, _)| stem(k) == Some(s.clone()))
                        .map(|(_, v)| v)
                })?;
                Some(c + Vector3::from(offset) - prior)
            })
            .collect();
        if let Some((x, y, z, d)) = rmse(&errs) {
            prior_rmse = Some(d);
            let _ = write!(
                prior_html,
                "<p>{} cameras with a given position. Solved − given, RMSE X {x:.3} m, Y {y:.3} m, Z {z:.3} m (3D {d:.3} m).</p>",
                errs.len()
            );
        }
    }

    // --- Quality check.
    let registered_share = total_images.map(|t| n_images as f64 / t.max(1) as f64);
    let gcp_grade = check.or(control).map(|(_, _, _, d)| {
        // Pix4D's guide: below the GSD is good, below twice it fair.
        if gsd > 0.0 {
            grade(d, gsd, 2.0 * gsd, false)
        } else {
            3
        }
    });
    let mut checks = String::new();
    let mut row = |level: u8, name: &str, text: String| {
        let _ = write!(
            checks,
            "<tr><td>{}</td><td>{name}</td><td>{text}</td></tr>",
            light(level)
        );
    };
    row(
        grade(kp.median, 10_000.0, 1_000.0, true),
        "Images",
        format!(
            "median of {:.0} keypoints per image (in the model)",
            kp.median
        ),
    );
    match registered_share {
        Some(s) => row(
            grade(s, 0.95, 0.6, true),
            "Dataset",
            format!(
                "{n_images} of {} images ({:.0} %) calibrated in one block",
                total_images.unwrap_or(0),
                100.0 * s
            ),
        ),
        None => row(
            3,
            "Dataset",
            format!("{n_images} images calibrated (give --images to count the rest)"),
        ),
    }
    match focal_change {
        Some(c) => row(
            grade(c, 5.0, 20.0, false),
            "Camera optimisation",
            format!("{c:.2} % largest change of the focal length from the initial value"),
        ),
        None => row(
            3,
            "Camera optimisation",
            "no initial calibration given (--initial-cameras)".into(),
        ),
    }
    row(
        grade(obs.median, 1_000.0, 100.0, true),
        "Matching",
        format!(
            "median of {:.0} matches (3D observations) per image",
            obs.median
        ),
    );
    match (gcp_grade, check.or(control)) {
        (Some(level), Some((_, _, _, d))) => row(
            level,
            "Georeferencing",
            format!(
                "{} RMSE {:.3} m with GSD {:.3} m",
                if check.is_some() {
                    "check-point"
                } else {
                    "control-point"
                },
                d,
                gsd
            ),
        ),
        _ => row(
            if crs.is_some() { 1 } else { 3 },
            "Georeferencing",
            match &crs {
                Some(c) => format!("{} without ground control points", html_escape(&c.crs)),
                None => "not georeferenced (no crs.txt)".into(),
            },
        ),
    }

    // --- JSON.
    json.num("images_calibrated", n_images as f64);
    if let Some(t) = total_images {
        json.num("images_total", t as f64);
    }
    json.num("points", model.points.len() as f64);
    json.num("observations", reproj.count as f64);
    json.num("reprojection_mean_px", reproj.mean);
    json.num("reprojection_rms_px", reproj.rms);
    json.num("median_keypoints_per_image", kp.median);
    json.num("median_matches_per_image", obs.median);
    json.num("mean_track_length", track.mean);
    json.num("gsd_m", gsd);
    if n_oblique > 0 {
        json.num("oblique_images", n_oblique as f64);
    }
    json.num("area_two_or_more_images_ha", area_ha);
    json.num("share_five_or_more_images", share5);
    if let Some((x, y, z, d)) = control {
        json.num("control_rmse_x_m", x);
        json.num("control_rmse_y_m", y);
        json.num("control_rmse_z_m", z);
        json.num("control_rmse_3d_m", d);
    }
    if let Some((x, y, z, d)) = check {
        json.num("check_rmse_x_m", x);
        json.num("check_rmse_y_m", y);
        json.num("check_rmse_z_m", z);
        json.num("check_rmse_3d_m", d);
    }
    if let Some(d) = prior_rmse {
        json.num("camera_prior_rmse_3d_m", d);
    }
    if let Some(c) = focal_change {
        json.num("focal_change_percent", c);
    }
    if let Some(c) = &crs {
        json.text("crs", &c.crs);
    }
    std::fs::write(args.out.join("report.json"), json.finish())?;

    // --- Worst images by mean reprojection error.
    let mut worst: Vec<(usize, f64, usize)> = per_image
        .iter()
        .enumerate()
        .filter(|(_, p)| p.0 > 0)
        .map(|(i, p)| (i, p.1 / p.0 as f64, p.0))
        .collect();
    worst.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut worst_html = String::new();
    for (i, e, n) in worst.iter().take(5) {
        let _ = write!(
            worst_html,
            "<tr><td>{}</td><td>{n}</td><td>{e:.3} px</td></tr>",
            html_escape(&model.images[*i].name)
        );
    }

    // --- HTML.
    let crs_text = crs.as_ref().map_or("local (no crs.txt)".to_string(), |c| {
        format!(
            "{}{}{}; offset {} {} {}",
            html_escape(&c.crs),
            c.name
                .as_ref()
                .map_or(String::new(), |n| format!(" ({})", html_escape(n))),
            c.heights
                .as_ref()
                .map_or(String::new(), |h| format!(", {h} heights")),
            c.offset[0],
            c.offset[1],
            c.offset[2]
        )
    });
    let figure = |file: &str, caption: &str| {
        if args.out.join(file).exists() {
            format!("<figure><img src=\"{file}\" alt=\"{caption}\"><figcaption>{caption}</figcaption></figure>")
        } else {
            String::new()
        }
    };
    let mut html = String::new();
    let _ = write!(
        html,
        r#"<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body {{ font-family: system-ui, sans-serif; max-width: 980px; margin: 2em auto; padding: 0 1em; color: #222; line-height: 1.45; }}
h1 {{ margin-bottom: .2em; }} h2 {{ border-bottom: 1px solid #ddd; padding-bottom: .2em; margin-top: 1.8em; }}
table {{ border-collapse: collapse; margin: .6em 0; }} td, th {{ padding: .25em .7em; border-bottom: 1px solid #eee; text-align: left; font-variant-numeric: tabular-nums; }}
th {{ background: #f6f6f6; }} .muted {{ color: #777; }}
.ok {{ color: #1a9641; }} .warn {{ color: #e8a317; }} .bad {{ color: #d7191c; }} .na {{ color: #aaa; }}
figure {{ margin: 1em 0; }} img {{ max-width: 100%; border: 1px solid #ddd; }} figcaption {{ color: #555; font-size: .92em; }}
.legend span {{ display: inline-block; width: 1em; height: 1em; vertical-align: middle; margin: 0 .2em 0 .8em; border: 1px solid #999; }}
</style></head><body>
<h1>{title}</h1>
<p class="muted">Model <code>{model_dir}</code> · generated by visloc-rs <code>quality_report</code></p>
<h2>Quality check</h2>
<table>{checks}</table>
<h2>Summary</h2>
<table>
<tr><td>Images calibrated</td><td>{n_images}{total}</td></tr>
<tr><td>Cameras</td><td>{n_cameras}</td></tr>
<tr><td>3D points</td><td>{n_points}</td></tr>
<tr><td>Observations</td><td>{n_obs} (mean track length {track_mean:.2}, max {track_max:.0})</td></tr>
<tr><td>Reprojection error</td><td>mean {r_mean:.3} px, RMS {r_rms:.3} px, median {r_med:.3} px, 95 % {r_p95:.3} px</td></tr>
<tr><td>Ground sampling distance</td><td>{gsd_cm:.2} cm (median over images)</td></tr>
{oblique_row}<tr><td>Area seen by ≥ 2 images</td><td>{area_ha:.2} ha</td></tr>
<tr><td>Coordinate system</td><td>{crs_text}</td></tr>
</table>
<h2>Overlap</h2>
<p>Number of images that see each patch of ground (frames only; occlusion is not considered). {share5:.0} % of the covered area is seen by five images or more.</p>
<p class="legend"><span style="background:#d7191c"></span>1<span style="background:#fd8d3c"></span>2<span style="background:#fee04c"></span>3<span style="background:#a6d96a"></span>4<span style="background:#1a9641"></span>≥ 5 · black: camera positions</p>
{overlap_fig}
<h2>Camera calibration</h2>
{calib}
<h2>Bundle block</h2>
<table><tr><th>Per image</th><th>Median</th><th>Min</th><th>Max</th></tr>
<tr><td>Keypoints in the model</td><td>{kp_med:.0}</td><td>{kp_min:.0}</td><td>{kp_max:.0}</td></tr>
<tr><td>Matches (3D observations)</td><td>{ob_med:.0}</td><td>{ob_min:.0}</td><td>{ob_max:.0}</td></tr></table>
<p>Images with the largest mean reprojection error:</p>
<table><tr><th>Image</th><th>Observations</th><th>Mean error</th></tr>{worst_html}</table>
<h2>Georeferencing</h2>
{georef}
<h2>DSM and orthomosaic</h2>
{rasters}
{dsm_fig}
{ortho_fig}
</body></html>
"#,
        title = html_escape(&args.title),
        model_dir = html_escape(&args.sparse.display().to_string()),
        total = total_images.map_or(String::new(), |t| format!(" of {t}")),
        n_cameras = model.cameras.len(),
        n_points = model.points.len(),
        n_obs = reproj.count,
        track_mean = track.mean,
        track_max = track.max,
        r_mean = reproj.mean,
        r_rms = reproj.rms,
        r_med = reproj.median,
        r_p95 = reproj.p95,
        gsd_cm = gsd * 100.0,
        share5 = share5 * 100.0,
        overlap_fig = figure("overlap.png", "Image overlap"),
        kp_med = kp.median,
        kp_min = keypoints.iter().copied().fold(f64::INFINITY, f64::min),
        kp_max = kp.max,
        ob_med = obs.median,
        ob_min = observed.iter().copied().fold(f64::INFINITY, f64::min),
        ob_max = obs.max,
        georef = if gcp_html.is_empty() && prior_html.is_empty() {
            "<p class=\"muted\">No ground control points (<code>gcp_residuals.csv</code>) or camera positions (<code>--camera-priors</code>).</p>".to_string()
        } else {
            format!("{gcp_html}{prior_html}")
        },
        rasters = if raster_rows.is_empty() {
            "<p class=\"muted\">No DSM / orthomosaic (<code>--ortho</code>).</p>".to_string()
        } else {
            format!(
                "<table><tr><th></th><th>Size</th><th>Coverage</th><th></th></tr>{}</table>",
                raster_rows.join("")
            )
        },
        dsm_fig = figure("dsm.png", "DSM (hillshade, low blue to high brown)"),
        ortho_fig = figure("ortho.png", "Orthomosaic"),
    );
    std::fs::write(args.out.join("report.html"), html)?;
    println!(
        "quality_report: {n_images} images, {} points, reprojection RMS {:.3} px, GSD {:.2} cm, {:.2} ha; wrote {}",
        model.points.len(),
        reproj.rms,
        gsd * 100.0,
        area_ha,
        args.out.join("report.html").display()
    );
    Ok(())
}

/// A tiny ordered JSON object writer (numbers and strings), to keep the
/// example free of a serde dependency.
mod serde_like {
    #[derive(Default)]
    pub struct Object(Vec<(String, String)>);

    impl Object {
        pub fn num(&mut self, key: &str, v: f64) {
            let value = if v.is_finite() {
                format!("{v}")
            } else {
                "null".into()
            };
            self.0.push((key.into(), value));
        }
        pub fn text(&mut self, key: &str, v: &str) {
            let escaped = v.replace('\\', "\\\\").replace('"', "\\\"");
            self.0.push((key.into(), format!("\"{escaped}\"")));
        }
        pub fn finish(&self) -> String {
            let body: Vec<String> = self
                .0
                .iter()
                .map(|(k, v)| format!("  \"{k}\": {v}"))
                .collect();
            format!("{{\n{}\n}}\n", body.join(",\n"))
        }
    }
}
