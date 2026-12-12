//! Convert coordinates in a text file between CRSs and height references.
//!
//! ```text
//! cargo run --release --example crs -- --from EPSG:6668 --to EPSG:6677 \
//!     [--from-heights ellipsoidal|orthometric] [--to-heights ...] [--geoid FILE] \
//!     [--columns 2,3,4] [--input gcps_latlon.txt] [--output gcps.txt]
//! ```
//!
//! Every line that is not blank or a `#` comment has its three coordinate
//! fields replaced and the rest kept, so a GCP file (`ID X Y Z ...`) or a
//! prior file (`NAME X Y Z`) converts in place. Geographic coordinates are
//! `LAT LON` in degrees; projected ones `EASTING NORTHING`. `--columns`
//! gives the 1-based fields (default: 1,2,3, or 2,3,4 when the first field
//! is not a number). Heights are converted with `--geoid` (a PROJ GeoTIFF,
//! ISG or GSI ASCII grid) when the two references differ.
//!
//! CRS forms and the supported EPSG codes: `visloc_io::crs` (`EPSG:32654`,
//! `utm:54n`, `jgd2011:9`, `mtm:7`, `tmerc:LAT0,LON0,K0,FE,FN`). No datum
//! shift is applied (WGS 84, JGD2011, NAD83, ETRS89 are taken as one frame).

use std::io::{BufRead, BufWriter, Read, Write};
use std::path::PathBuf;

use visloc_rs::io::crs::Crs;
use visloc_rs::io::geo_frame::{convert_height, HeightReference};
use visloc_rs::io::geoid::GeoidGrid;

type Error = Box<dyn std::error::Error>;

fn usage() -> &'static str {
    "usage: crs --from CRS --to CRS [--from-heights ellipsoidal|orthometric] \
     [--to-heights ellipsoidal|orthometric] [--geoid FILE] [--columns A,B,C] \
     [--input FILE] [--output FILE]"
}

fn main() -> Result<(), Error> {
    let mut from = None;
    let mut to = None;
    let mut from_h = HeightReference::Ellipsoidal;
    let mut to_h = None;
    let mut geoid_path: Option<PathBuf> = None;
    let mut columns: Option<[usize; 3]> = None;
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || {
            args.next()
                .ok_or_else(|| format!("{a} needs a value\n{}", usage()))
        };
        match a.as_str() {
            "--from" => from = Some(Crs::parse(&val()?)?),
            "--to" => to = Some(Crs::parse(&val()?)?),
            "--from-heights" => from_h = val()?.parse()?,
            "--to-heights" => to_h = Some(val()?.parse()?),
            "--geoid" => geoid_path = Some(val()?.into()),
            "--columns" => {
                let v: Vec<usize> = val()?
                    .split(',')
                    .map(|s| s.trim().parse::<usize>())
                    .collect::<Result<_, _>>()?;
                if v.len() != 3 || v.contains(&0) {
                    return Err("--columns takes three 1-based field numbers".into());
                }
                columns = Some([v[0] - 1, v[1] - 1, v[2] - 1]);
            }
            "--input" => input = Some(val()?.into()),
            "--output" => output = Some(val()?.into()),
            "-h" | "--help" => {
                println!("{}", usage());
                return Ok(());
            }
            other => return Err(format!("unknown argument {other}\n{}", usage()).into()),
        }
    }
    let from = from.ok_or_else(|| format!("--from is required\n{}", usage()))?;
    let to = to.ok_or_else(|| format!("--to is required\n{}", usage()))?;
    let to_h = to_h.unwrap_or(from_h);
    let geoid = geoid_path.as_deref().map(GeoidGrid::read).transpose()?;
    if from_h != to_h && geoid.is_none() {
        return Err("converting between height references needs --geoid".into());
    }

    let mut text = String::new();
    match &input {
        Some(p) => text = std::fs::read_to_string(p)?,
        None => {
            std::io::stdin().lock().read_to_string(&mut text)?;
        }
    }
    let mut out: Box<dyn Write> = match &output {
        Some(p) => Box::new(BufWriter::new(std::fs::File::create(p)?)),
        None => Box::new(BufWriter::new(std::io::stdout().lock())),
    };
    let prec_xy = if to.is_geographic() { 11 } else { 6 };
    let mut converted = 0usize;
    for (n, line) in text.as_bytes().lines().enumerate() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            writeln!(out, "{line}")?;
            continue;
        }
        let mut fields: Vec<String> = trimmed.split_whitespace().map(str::to_string).collect();
        let cols = columns.unwrap_or(if fields[0].parse::<f64>().is_ok() {
            [0, 1, 2]
        } else {
            [1, 2, 3]
        });
        let get = |i: usize| -> Result<f64, Error> {
            fields
                .get(i)
                .ok_or_else(|| format!("line {}: no field {}", n + 1, i + 1))?
                .parse::<f64>()
                .map_err(|_| format!("line {}: field {} is not a number", n + 1, i + 1).into())
        };
        let (a, b, h) = (get(cols[0])?, get(cols[1])?, get(cols[2])?);
        let [lat, lon] = from.to_geodetic([a, b]);
        let h = convert_height(h, lat, lon, from_h, to_h, geoid.as_ref()).ok_or_else(|| {
            format!(
                "line {}: {lat:.6} {lon:.6} is outside the geoid grid",
                n + 1
            )
        })?;
        let [x, y] = to.from_geodetic(lat, lon);
        fields[cols[0]] = format!("{x:.prec_xy$}");
        fields[cols[1]] = format!("{y:.prec_xy$}");
        fields[cols[2]] = format!("{h:.6}");
        writeln!(out, "{}", fields.join(" "))?;
        converted += 1;
    }
    out.flush()?;
    eprintln!(
        "crs: {converted} points {from} ({}) -> {to} ({})",
        from_h.as_str(),
        to_h.as_str()
    );
    Ok(())
}
