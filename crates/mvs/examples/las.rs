//! Point cloud to LAS / LAZ.
//!
//! ```text
//! cargo run --release -p visloc-mvs --features laz --example las -- \
//!     --sparse <model dir> --out points.laz [--points fused.ply] \
//!     [--epsg CODE] [--offset X,Y,Z] [--scale 0.001]
//! ```
//!
//! Writes the dense points of `--points` (a binary PLY, e.g. the `mvs`
//! example's `fused.ply`, with its colours) or, without it, the sparse
//! points of `--sparse` with theirs. `--offset` is added to every
//! coordinate and `--epsg` names the CRS; both default to the model's
//! `crs.txt` (`geo_export`, `georeference --crs`). `.laz` output needs the
//! `laz` feature. Coordinates are stored to `--scale` metres (1 mm).

use std::path::PathBuf;
use std::time::Instant;

use visloc_mvs::las::{write_las, LasOptions};
use visloc_mvs::model::read_crs_info;
use visloc_mvs::ply::read_ply_points;
use visloc_mvs::read_text_model;

type Error = Box<dyn std::error::Error>;

const USAGE: &str = "usage: las --sparse DIR --out FILE.las|FILE.laz [--points fused.ply] \
[--epsg CODE] [--offset X,Y,Z] [--scale M]";

fn main() {
    if let Err(e) = run() {
        eprintln!("las: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Error> {
    let mut a: Vec<String> = std::env::args().skip(1).collect();
    let (mut sparse, mut out, mut points) = (None, None, None);
    let mut epsg: Option<u16> = None;
    let mut offset: Option<[f64; 3]> = None;
    let mut options = LasOptions::default();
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
            "--scale" => options.scale = value()?.parse()?,
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            other => return Err(format!("unknown flag `{other}`\n{USAGE}").into()),
        }
    }
    let sparse = sparse.ok_or_else(|| format!("--sparse is required\n{USAGE}"))?;
    let out = out.ok_or_else(|| format!("--out is required\n{USAGE}"))?;
    options.compress = out
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("laz"));
    let info = read_crs_info(&sparse)?;
    if let Some(info) = &info {
        epsg = epsg.or(info.epsg.and_then(|c| u16::try_from(c).ok()));
        offset = offset.or(Some(info.offset));
    }
    options.epsg = epsg;
    let offset = offset.unwrap_or([0.0; 3]);

    let started = Instant::now();
    let (mut positions, colours) = match &points {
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
    for p in &mut positions {
        for k in 0..3 {
            p[k] += offset[k];
        }
    }
    write_las(&out, &positions, colours.as_deref(), &options)?;
    let bytes = std::fs::metadata(&out)?.len();
    println!(
        "las: {} points{} -> {} ({:.1} MB, EPSG {}, offset {:?}) in {:.1} s",
        positions.len(),
        if colours.is_some() {
            " with colour"
        } else {
            ""
        },
        out.display(),
        bytes as f64 / 1e6,
        epsg.map_or("none".to_string(), |c| c.to_string()),
        offset,
        started.elapsed().as_secs_f64()
    );
    Ok(())
}
