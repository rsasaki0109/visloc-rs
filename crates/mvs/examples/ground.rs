//! Ground classification (SMRF) and the digital terrain model.
//!
//! ```text
//! cargo run --release -p visloc-mvs --features laz --example ground -- \
//!     --sparse <model dir> --out <dir> [--points fused.ply] \
//!     [--slope 0.15] [--window 18] [--cell 1] [--threshold 0.5] [--scalar 1.25] \
//!     [--resolution 0.25] [--max-gap 20] [--min-quantile 0] [--max-below M] [--epsg CODE] [--offset X,Y,Z] [--laz]
//! ```
//!
//! Classifies the dense points of `--points` (or the sparse points of
//! `--sparse`) into ground and non-ground with
//! [`visloc_mvs::ground::classify_ground`], then writes
//!
//! - `dtm.tif`: the median height of the ground points per `--resolution`
//!   cell, gaps (under removed objects) filled up to `--max-gap` metres;
//! - `classified.las` (`.laz` with `--laz`): every point with ASPRS class
//!   2 (ground) or 1 (unclassified).
//!
//! `--offset` and `--epsg` default to the model's `crs.txt`, as in `ortho`.

use std::path::PathBuf;
use std::time::Instant;

use visloc_mvs::geotiff::{write_geotiff, GeoReference, Samples};
use visloc_mvs::ground::{classify_ground, GroundOptions};
use visloc_mvs::las::{write_las_classified, LasOptions, CLASS_GROUND, CLASS_UNCLASSIFIED};
use visloc_mvs::model::read_crs_info;
use visloc_mvs::ortho::{dsm_from_points, fill_all, CellStatistic, Grid};
use visloc_mvs::ply::read_ply_points;
use visloc_mvs::read_text_model;

type Error = Box<dyn std::error::Error>;

const USAGE: &str = "usage: ground --sparse DIR --out DIR [--points fused.ply] [--slope S] \
[--window M] [--cell M] [--threshold M] [--scalar S] [--resolution M] [--max-gap M] \
[--min-quantile Q] [--max-below M] \
[--epsg CODE] [--offset X,Y,Z] [--laz]";

fn main() {
    if let Err(e) = run() {
        eprintln!("ground: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Error> {
    let mut a: Vec<String> = std::env::args().skip(1).collect();
    let (mut sparse, mut out, mut points) = (None, None, None);
    let mut epsg: Option<u16> = None;
    let mut offset: Option<[f64; 3]> = None;
    let mut options = GroundOptions::default();
    let mut resolution = 0.25;
    let mut max_gap = 20.0;
    let mut laz = false;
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
            "--out" => out = Some(PathBuf::from(value()?)),
            "--points" => points = Some(PathBuf::from(value()?)),
            "--slope" => options.slope = value()?.parse()?,
            "--window" => options.window = value()?.parse()?,
            "--cell" => options.cell = value()?.parse()?,
            "--threshold" => options.elevation_threshold = value()?.parse()?,
            "--scalar" => options.elevation_scalar = value()?.parse()?,
            "--min-quantile" => options.min_quantile = value()?.parse()?,
            "--max-below" => options.max_below = Some(value()?.parse()?),
            "--resolution" => resolution = value()?.parse()?,
            "--max-gap" => max_gap = value()?.parse()?,
            "--epsg" => epsg = Some(value()?.parse()?),
            "--offset" => {
                let v: Vec<f64> = value()?
                    .split(',')
                    .map(|t| t.trim().parse())
                    .collect::<Result<_, _>>()?;
                if v.len() != 3 {
                    return Err("--offset takes X,Y,Z".into());
                }
                offset = Some([v[0], v[1], v[2]]);
            }
            "--laz" => laz = true,
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            other => return Err(format!("unknown flag `{other}`\n{USAGE}").into()),
        }
    }
    let sparse = sparse.ok_or_else(|| format!("--sparse is required\n{USAGE}"))?;
    let out = out.ok_or_else(|| format!("--out is required\n{USAGE}"))?;
    if !(options.cell > 0.0 && resolution > 0.0 && options.window > 0.0) {
        return Err("--cell, --window and --resolution must be positive".into());
    }
    if let Some(info) = read_crs_info(&sparse)? {
        epsg = epsg.or(info.epsg.and_then(|c| u16::try_from(c).ok()));
        offset = offset.or(Some(info.offset));
    }
    let offset = offset.unwrap_or([0.0; 3]);

    let started = Instant::now();
    let (positions, colours) = match &points {
        Some(path) => read_ply_points(path)?,
        None => {
            let model = read_text_model(&sparse)?;
            let mut pts: Vec<_> = model.points.values().collect();
            pts.sort_by_key(|p| p.id);
            (
                pts.iter().map(|p| [p.xyz.x, p.xyz.y, p.xyz.z]).collect(),
                Some(pts.iter().map(|p| p.rgb).collect()),
            )
        }
    };
    if positions.is_empty() {
        return Err("no points".into());
    }
    let read_s = started.elapsed().as_secs_f64();

    let t = Instant::now();
    let result = classify_ground(&positions, &options);
    let classify_s = t.elapsed().as_secs_f64();
    let n_ground = result.ground.iter().filter(|g| **g).count();

    // The DTM from the ground points only.
    let ground_pts: Vec<[f64; 3]> = positions
        .iter()
        .zip(&result.ground)
        .filter(|(_, g)| **g)
        .map(|(p, _)| *p)
        .collect();
    let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for p in &positions {
        x0 = x0.min(p[0]);
        y0 = y0.min(p[1]);
        x1 = x1.max(p[0]);
        y1 = y1.max(p[1]);
    }
    let grid = Grid::covering(x0, y0, x1, y1, resolution);
    let mut dtm = dsm_from_points(grid, &ground_pts, CellStatistic::Median, 1);
    let measured = dtm.valid_cells();
    let filled = fill_all(&mut dtm, max_gap);

    std::fs::create_dir_all(&out)?;
    let heights: Vec<f32> = dtm
        .heights
        .iter()
        .map(|h| (f64::from(*h) + offset[2]) as f32)
        .collect();
    write_geotiff(
        &out.join("dtm.tif"),
        grid.width,
        grid.height,
        Samples::F32(&heights),
        &GeoReference {
            min_x: grid.min_x + offset[0],
            max_y: grid.max_y + offset[1],
            pixel_size_x: resolution,
            pixel_size_y: resolution,
            epsg,
        },
        Some(f64::NAN),
    )?;

    let world: Vec<[f64; 3]> = positions
        .iter()
        .map(|p| [p[0] + offset[0], p[1] + offset[1], p[2] + offset[2]])
        .collect();
    let classes: Vec<u8> = result
        .ground
        .iter()
        .map(|g| if *g { CLASS_GROUND } else { CLASS_UNCLASSIFIED })
        .collect();
    let las_path = out.join(if laz {
        "classified.laz"
    } else {
        "classified.las"
    });
    write_las_classified(
        &las_path,
        &world,
        colours.as_deref(),
        Some(&classes),
        &LasOptions {
            epsg,
            compress: laz,
            ..LasOptions::default()
        },
    )?;

    println!(
        "ground: {} of {} points ground ({:.1} %), {} object cells of {:.2} m; \
         slope {}, window {} m",
        n_ground,
        positions.len(),
        100.0 * n_ground as f64 / positions.len() as f64,
        result.object_cells,
        options.cell,
        options.slope,
        options.window
    );
    println!(
        "ground: DTM {}x{} at {} m: {} cells measured, {} filled, {} no-data -> {}",
        grid.width,
        grid.height,
        resolution,
        measured,
        filled,
        grid.len() - dtm.valid_cells(),
        out.join("dtm.tif").display()
    );
    println!(
        "ground: read {:.1} s, classify {:.1} s, total {:.1} s -> {}",
        read_s,
        classify_s,
        started.elapsed().as_secs_f64(),
        las_path.display()
    );
    Ok(())
}
