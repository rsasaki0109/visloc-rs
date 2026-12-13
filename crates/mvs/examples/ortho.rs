//! DSM and orthomosaic GeoTIFFs from a georeferenced reconstruction.
//!
//! ```text
//! cargo run --release -p visloc-mvs --example ortho -- \
//!     --sparse <georeferenced model: cameras.txt/images.txt/points3D.txt> \
//!     --images <image dir> --out <dir> [--points fused.ply] \
//!     [--gsd <m>] [--dsm-gsd <m>] [--epsg <code>] [--offset X,Y,Z] \
//!     [--statistic median|max] [--min-points 1] [--spike <m>] [--max-gap <m>] \
//!     [--close-cliffs CELLS,M] [--hole-points PLY] \
//!     [--blend weighted|best] [--power 4] [--resolution-weight Q] \
//!     [--max-normal-tilt DEG] [--no-occlusion] \
//!     [--bounds minX,minY,maxX,maxY]
//! ```
//!
//! The model must be in a metric frame with `+Z` up (a projected CRS or a
//! local ENU frame, e.g. after `georeference`) with pinhole cameras
//! (undistorted images). Heights come from `--points` (the dense
//! `fused.ply` of the `mvs` example), or from the sparse points without it.
//!
//! Writes `<out>/dsm.tif` (32-bit float heights, `NaN` no-data) and
//! `<out>/ortho.tif` (8-bit grey or RGB with alpha). `--gsd` is the
//! orthomosaic's pixel size (default: the images' median ground sampling
//! distance), `--dsm-gsd` the DSM's (default twice that). Cells more than
//! `--spike` (default 10 DSM cells) from their neighbourhood's median are
//! dropped, and gaps are interpolated up to `--max-gap` (5 m) from data.
//! `--close-cliffs CELLS,M` then raises every cell more than M below the
//! highest cell within CELLS cells to that height: dense matching loses the
//! rim of a near-vertical face and the gap fills from its foot, so a crest
//! reads low (3,1.0 on the gravel block; off by default).
//! `--hole-points PLY` measures the cells the `--points` cloud leaves empty
//! from a second cloud, before gaps are interpolated: `mvs --loose-fusion`
//! writes one from the same depth maps.
//! `--max-normal-tilt DEG` drops dense points whose normal is tilted more
//! than DEG from vertical before gridding (walls and the points that bleed
//! across step edges; needs normals in the PLY, as `mvs` writes them).
//! `--resolution-weight Q` multiplies each image's blending weight by its
//! pixels per cell on the surface to the power Q (oblique or mixed blocks;
//! 1 is a good start).
//! `--offset` is
//! added to every coordinate written, for models kept near the origin
//! (dense points are stored as `f32`). `--epsg` names the CRS in the files.
//! Both default to the model's `crs.txt` when it has one (`geo_export`
//! writes it). See `docs/orthomosaic_dsm.md`.

use std::path::PathBuf;
use std::time::Instant;

use visloc_mvs::geotiff::{write_geotiff, GeoReference, Samples};
use visloc_mvs::ortho::{
    close_cliffs, dsm_from_points, fill_all, fill_from, remove_spikes, CellStatistic, Grid,
    OrthoBlend, OrthoOptions, OrthoView, Orthomosaic,
};
use visloc_mvs::ply::read_ply_cloud;
use visloc_mvs::read_text_model;

type Error = Box<dyn std::error::Error>;

struct Args {
    sparse: PathBuf,
    images: PathBuf,
    out: PathBuf,
    points: Option<PathBuf>,
    gsd: Option<f64>,
    dsm_gsd: Option<f64>,
    epsg: Option<u16>,
    offset: [f64; 3],
    statistic: CellStatistic,
    spike: Option<f64>,
    max_gap: f64,
    close_cliffs: Option<(usize, f64)>,
    hole_points: Option<PathBuf>,
    max_normal_tilt: Option<f64>,
    min_points: usize,
    options: OrthoOptions,
    bounds: Option<[f64; 4]>,
}

const USAGE: &str = "usage: ortho --sparse DIR --images DIR --out DIR [--points fused.ply] \
[--gsd M] [--dsm-gsd M] [--epsg CODE] [--offset X,Y,Z] [--statistic median|max] \
[--min-points N] [--spike M] [--max-gap M] [--close-cliffs CELLS,M] [--hole-points PLY] [--blend weighted|best] [--power P] [--resolution-weight Q] [--max-normal-tilt DEG] [--no-occlusion] \
[--bounds minX,minY,maxX,maxY]";

fn parse_list<const N: usize>(s: &str) -> Result<[f64; N], Error> {
    let v: Vec<f64> = s
        .split(',')
        .map(|t| t.trim().parse::<f64>())
        .collect::<Result<_, _>>()?;
    v.try_into()
        .map_err(|_| format!("expected {N} comma-separated numbers, got `{s}`").into())
}

fn parse_args() -> Result<Args, Error> {
    let mut a: Vec<String> = std::env::args().skip(1).collect();
    let mut args = Args {
        sparse: PathBuf::new(),
        images: PathBuf::new(),
        out: PathBuf::new(),
        points: None,
        gsd: None,
        dsm_gsd: None,
        epsg: None,
        offset: [0.0; 3],
        statistic: CellStatistic::Median,
        spike: None,
        max_gap: 5.0,
        close_cliffs: None,
        hole_points: None,
        max_normal_tilt: None,
        min_points: 1,
        options: OrthoOptions::default(),
        bounds: None,
    };
    let (mut sparse, mut images, mut out) = (None, None, None);
    let (mut epsg_given, mut offset_given) = (false, false);
    let mut power = 4.0;
    let mut best = false;
    while !a.is_empty() {
        let flag = a.remove(0);
        let mut value = || -> Result<String, Error> {
            if a.is_empty() {
                Err(format!("{flag} needs a value\n{USAGE}").into())
            } else {
                Ok(a.remove(0))
            }
        };
        match flag.as_str() {
            "--sparse" => sparse = Some(PathBuf::from(value()?)),
            "--images" => images = Some(PathBuf::from(value()?)),
            "--out" => out = Some(PathBuf::from(value()?)),
            "--points" => args.points = Some(PathBuf::from(value()?)),
            "--gsd" => args.gsd = Some(value()?.parse()?),
            "--dsm-gsd" => args.dsm_gsd = Some(value()?.parse()?),
            "--epsg" => {
                args.epsg = Some(value()?.parse()?);
                epsg_given = true;
            }
            "--offset" => {
                args.offset = parse_list::<3>(&value()?)?;
                offset_given = true;
            }
            "--statistic" => {
                args.statistic = match value()?.as_str() {
                    "median" => CellStatistic::Median,
                    "max" => CellStatistic::Max,
                    other => return Err(format!("unknown statistic `{other}`").into()),
                }
            }
            "--spike" => args.spike = Some(value()?.parse()?),
            "--max-gap" => args.max_gap = value()?.parse()?,
            "--hole-points" => args.hole_points = Some(PathBuf::from(value()?)),
            "--close-cliffs" => {
                let [r, t] = parse_list::<2>(&value()?)?;
                if r < 1.0 || r.fract() != 0.0 || t.is_nan() || t <= 0.0 {
                    return Err("--close-cliffs wants CELLS,M with CELLS >= 1 and M > 0".into());
                }
                args.close_cliffs = Some((r as usize, t));
            }
            "--min-points" => args.min_points = value()?.parse()?,
            "--blend" => {
                best = match value()?.as_str() {
                    "weighted" => false,
                    "best" => true,
                    other => return Err(format!("unknown blend `{other}`").into()),
                }
            }
            "--power" => power = value()?.parse()?,
            "--no-occlusion" => args.options.no_occlusion = true,
            "--max-normal-tilt" => args.max_normal_tilt = Some(value()?.parse()?),
            "--resolution-weight" => args.options.resolution_weight = value()?.parse()?,
            "--bounds" => args.bounds = Some(parse_list::<4>(&value()?)?),
            "-h" | "--help" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            other => return Err(format!("unknown flag `{other}`\n{USAGE}").into()),
        }
    }
    args.options.blend = if best {
        OrthoBlend::Best
    } else {
        OrthoBlend::Weighted { power }
    };
    let need = |v: Option<PathBuf>, n: &str| v.ok_or_else(|| format!("{n} is required\n{USAGE}"));
    args.sparse = need(sparse, "--sparse")?;
    args.images = need(images, "--images")?;
    args.out = need(out, "--out")?;
    if let Some((epsg, offset)) = read_model_frame(&args.sparse)? {
        if !epsg_given {
            args.epsg = epsg;
        }
        if !offset_given {
            args.offset = offset;
        }
        eprintln!(
            "ortho: {}: EPSG {}, offset {:?}",
            args.sparse.join("crs.txt").display(),
            args.epsg.map_or("none".to_string(), |c| c.to_string()),
            args.offset
        );
    }
    Ok(args)
}

/// The `CRS EPSG:<code>` and `OFFSET X Y Z` of a model's `crs.txt`
/// (`visloc_io::geo_frame::ModelFrame`, written by `geo_export`), if any.
/// EPSG code (when it fits GeoTIFF's 16 bits) and offset of a model's
/// `crs.txt`, if it has one.
type FrameDefaults = (Option<u16>, [f64; 3]);

fn read_model_frame(dir: &std::path::Path) -> Result<Option<FrameDefaults>, Error> {
    Ok(visloc_mvs::model::read_crs_info(dir)?
        .map(|info| (info.epsg.and_then(|c| u16::try_from(c).ok()), info.offset)))
}

/// Value at quantile `q` of `v` (reorders it).
fn quantile(v: &mut [f64], q: f64) -> f64 {
    let k = ((v.len() - 1) as f64 * q).round() as usize;
    *v.select_nth_unstable_by(k, f64::total_cmp).1
}

fn run() -> Result<(), Error> {
    let args = parse_args()?;
    let started = Instant::now();
    let model = read_text_model(&args.sparse)?;
    let mut views = Vec::new();
    for image in &model.images {
        let camera = model
            .cameras
            .get(&image.camera_id)
            .ok_or("image with an unknown camera")?;
        let (fx, fy, cx, cy) = camera.pinhole().ok_or_else(|| {
            format!(
                "camera {} is {}: undistort the images to a pinhole camera first",
                camera.id, camera.model
            )
        })?;
        views.push(OrthoView {
            rotation: image.rotation(),
            translation: image.translation(),
            fx,
            fy,
            cx,
            cy,
            width: camera.width as usize,
            height: camera.height as usize,
        });
    }

    let points: Vec<[f64; 3]> = match &args.points {
        Some(path) => {
            let cloud = read_ply_cloud(path)?;
            match (args.max_normal_tilt, &cloud.normals) {
                (Some(deg), Some(normals)) => {
                    // Wall and edge-bleed points (normals near horizontal)
                    // drag a DSM cell at a step towards the lower level.
                    let min_nz = deg.to_radians().cos() as f32;
                    let kept: Vec<[f64; 3]> = cloud
                        .positions
                        .iter()
                        .zip(normals)
                        .filter(|(_, n)| n[2].abs() >= min_nz)
                        .map(|(p, _)| *p)
                        .collect();
                    eprintln!(
                        "ortho: --max-normal-tilt {deg}: kept {} of {} points",
                        kept.len(),
                        cloud.positions.len()
                    );
                    kept
                }
                (Some(_), None) => return Err("--max-normal-tilt needs a PLY with normals".into()),
                _ => cloud.positions,
            }
        }
        None => model.points.values().map(|p| p.xyz.into()).collect(),
    };
    if points.is_empty() {
        return Err("no points".into());
    }
    let oblique = views.iter().filter(|v| v.tilt_deg() > 20.0).count();
    eprintln!(
        "ortho: {} images ({} tilted more than 20 degrees), {} points",
        views.len(),
        oblique,
        points.len()
    );

    // Ground sampling distance: per image, the median depth of the points in
    // front of it over its focal length; the median over images.
    let gsd = match args.gsd {
        Some(g) => g,
        None => {
            let mut z: Vec<f64> = points.iter().map(|p| p[2]).collect();
            let ground = quantile(&mut z, 0.5);
            let mut per_image: Vec<f64> = views
                .iter()
                .map(|v| {
                    let c = -(v.rotation.transpose() * v.translation);
                    (c.z - ground).abs() / v.fx.max(v.fy)
                })
                .filter(|g| g.is_finite() && *g > 0.0)
                .collect();
            if per_image.is_empty() {
                return Err("cannot estimate the GSD: pass --gsd".into());
            }
            quantile(&mut per_image, 0.5)
        }
    };
    let dsm_gsd = args.dsm_gsd.unwrap_or(2.0 * gsd);

    let [min_x, min_y, max_x, max_y] = match args.bounds {
        Some(b) => [
            b[0] - args.offset[0],
            b[1] - args.offset[1],
            b[2] - args.offset[0],
            b[3] - args.offset[1],
        ],
        None => {
            let mut xs: Vec<f64> = points.iter().map(|p| p[0]).collect();
            let mut ys: Vec<f64> = points.iter().map(|p| p[1]).collect();
            [
                quantile(&mut xs, 0.001),
                quantile(&mut ys, 0.001),
                quantile(&mut xs, 0.999),
                quantile(&mut ys, 0.999),
            ]
        }
    };
    let dsm_grid = Grid::covering(min_x, min_y, max_x, max_y, dsm_gsd);
    let mut dsm = dsm_from_points(dsm_grid, &points, args.statistic, args.min_points);
    let measured = dsm.valid_cells();
    if let Some(path) = &args.hole_points {
        let extra = read_ply_cloud(path)?.positions;
        let other = dsm_from_points(dsm_grid, &extra, args.statistic, args.min_points);
        let added = fill_from(&mut dsm, &other);
        eprintln!(
            "ortho: {added} empty DSM cells measured from the {} points of {}",
            extra.len(),
            path.display()
        );
    }
    let spike = args.spike.unwrap_or(10.0 * dsm_gsd);
    let spikes = remove_spikes(&mut dsm, 2, spike);
    let filled = fill_all(&mut dsm, args.max_gap);
    if let Some((radius, threshold)) = args.close_cliffs {
        let raised = close_cliffs(&mut dsm, radius, threshold);
        eprintln!(
            "ortho: {raised} DSM cells raised to a cliff top (> {threshold:.2} m below a cell within {radius} cells)"
        );
    }
    eprintln!(
        "ortho: DSM {}x{} at {:.4} m: {} cells measured, {} spikes (> {:.2} m) removed, {} interpolated, {} no-data",
        dsm_grid.width,
        dsm_grid.height,
        dsm_gsd,
        measured,
        spikes,
        spike,
        filled,
        dsm_grid.len() - dsm.valid_cells()
    );

    std::fs::create_dir_all(&args.out)?;
    let geo = |g: &Grid| GeoReference {
        min_x: g.min_x + args.offset[0],
        max_y: g.max_y + args.offset[1],
        pixel_size_x: g.resolution,
        pixel_size_y: g.resolution,
        epsg: args.epsg,
    };
    let heights: Vec<f32> = if args.offset[2] == 0.0 {
        dsm.heights.clone()
    } else {
        dsm.heights
            .iter()
            .map(|h| (*h as f64 + args.offset[2]) as f32)
            .collect()
    };
    write_geotiff(
        &args.out.join("dsm.tif"),
        dsm_grid.width,
        dsm_grid.height,
        Samples::F32(&heights),
        &geo(&dsm_grid),
        Some(f64::NAN),
    )?;

    // The orthomosaic grid, the DSM resampled onto it.
    let ortho_grid = Grid::covering(min_x, min_y, max_x, max_y, gsd);
    let ortho_dsm = dsm.resample(ortho_grid);
    // Grey unless some image has colour.
    let first = image::open(args.images.join(&model.images[0].name))?;
    let channels = if first.color().has_color() { 3 } else { 1 };
    let mut mosaic = Orthomosaic::new(&ortho_dsm, channels, args.options);
    for (image, view) in model.images.iter().zip(&views) {
        let img = image::open(args.images.join(&image.name))?;
        if img.width() as usize != view.width || img.height() as usize != view.height {
            return Err(format!(
                "{} is {}x{}, its camera {}x{}",
                image.name,
                img.width(),
                img.height(),
                view.width,
                view.height
            )
            .into());
        }
        let pixels = if channels == 3 {
            img.to_rgb8().into_raw()
        } else {
            img.to_luma8().into_raw()
        };
        mosaic.add_image(view, &pixels);
    }
    let rgba = mosaic.finish();
    write_geotiff(
        &args.out.join("ortho.tif"),
        ortho_grid.width,
        ortho_grid.height,
        Samples::U8 {
            data: &rgba,
            channels: channels as u16 + 1,
        },
        &geo(&ortho_grid),
        None,
    )?;
    let covered = mosaic.covered_cells() + mosaic.fallback_cells();
    eprintln!(
        "ortho: {} cells seen occluded by every image that covers them (filled from the most central one)",
        mosaic.fallback_cells()
    );
    println!(
        "ortho: GSD {:.4} m; DSM {}x{} ({:.1}% with data); orthomosaic {}x{} ({:.1}% covered); {:.1} s; wrote {}",
        gsd,
        dsm_grid.width,
        dsm_grid.height,
        100.0 * dsm.valid_cells() as f64 / dsm_grid.len() as f64,
        ortho_grid.width,
        ortho_grid.height,
        100.0 * covered as f64 / ortho_grid.len() as f64,
        started.elapsed().as_secs_f64(),
        args.out.display()
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("ortho: {error}");
        std::process::exit(1);
    }
}
