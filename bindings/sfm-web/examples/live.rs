//! Refines a tracked path (`visloc_sfm_web::live`) natively and writes it as a
//! COLMAP text model, to train and score a splat on it:
//!
//! ```text
//! cargo run --release --example live -- <in> <out> [--corners 1000] [--revisits 8]
//! ```
//!
//! `<in>/sparse/0` is a COLMAP text model (one PINHOLE camera) of the tracker's
//! poses and map, `<in>/gray` the keyframes' undistorted images at the
//! camera's size, `<in>/tracks.txt` its tracked points (`image_name track_id
//! x y`, the first pixel's centre at 0.5), optional.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::time::Instant;

use nalgebra::{Quaternion, UnitQuaternion, Vector2, Vector3};
use visloc_core::types::Camera;
use visloc_sfm_web::live::{Path, PathOptions, WorldToCamera};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: live <in> <out> [options]";
    let dir = std::path::PathBuf::from(args.next().ok_or(usage)?);
    let out = std::path::PathBuf::from(args.next().ok_or(usage)?);
    let mut options = PathOptions::default();
    while let Some(a) = args.next() {
        let mut next = || args.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--corners" => options.corners = next()?.parse()?,
            "--revisits" => options.revisits = next()?.parse()?,
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    let read = |name: &str| std::fs::read_to_string(dir.join(name));
    let rows = |text: String| -> Vec<Vec<String>> {
        text.lines()
            .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
            .map(|l| l.split_whitespace().map(String::from).collect())
            .collect()
    };
    let cameras = rows(read("sparse/0/cameras.txt")?);
    let c: Vec<f64> = cameras[0][2..]
        .iter()
        .map(|v| v.parse())
        .collect::<Result<_, _>>()?;
    let (w, h) = (c[0] as u32, c[1] as u32);
    let camera = Camera::pinhole(1, w, h, c[2], c[3], c[4], c[5]);
    let mut tracks: HashMap<String, Vec<(u64, Vector2<f64>)>> = HashMap::new();
    for r in rows(read("tracks.txt").unwrap_or_default()) {
        tracks
            .entry(r[0].clone())
            .or_default()
            .push((r[1].parse()?, Vector2::new(r[2].parse()?, r[3].parse()?)));
    }
    let landmarks: Vec<Vector3<f64>> = rows(read("sparse/0/points3D.txt")?)
        .iter()
        .map(|r| {
            Ok(Vector3::new(
                r[1].parse()?,
                r[2].parse()?,
                r[3].parse::<f64>()?,
            ))
        })
        .collect::<Result<_, std::num::ParseFloatError>>()?;

    let mut path = Path::new(camera, options);
    let mut images = Vec::new();
    let t = Instant::now();
    let mut decoding = 0.0;
    for r in rows(read("sparse/0/images.txt")?) {
        let v: Vec<f64> = r[1..8]
            .iter()
            .map(|v| v.parse())
            .collect::<Result<_, _>>()?;
        let pose = WorldToCamera {
            rotation: UnitQuaternion::from_quaternion(Quaternion::new(v[0], v[1], v[2], v[3])),
            translation: Vector3::new(v[4], v[5], v[6]),
        };
        let d = Instant::now();
        let image = image::open(dir.join("gray").join(&r[9]))?;
        decoding += d.elapsed().as_secs_f64();
        path.add(
            pose,
            image.to_luma8().as_raw(),
            tracks.remove(&r[9]).unwrap_or_default(),
        )?;
        images.push((r[9].clone(), image.to_rgb8()));
    }
    println!(
        "{} keyframes: corners {:.1} s",
        path.len(),
        t.elapsed().as_secs_f64() - decoding
    );
    let t = Instant::now();
    let pairs = path.plan(&landmarks);
    let (mut verified, mut far) = (0, 0);
    for &(i, j) in &pairs {
        if path.match_pair(i, j) > 0 {
            verified += 1;
            far += usize::from(j - i > 5);
        }
    }
    println!(
        "{} pairs, {verified} verified ({far} more than 5 keyframes apart): {:.1} s",
        pairs.len(),
        t.elapsed().as_secs_f64()
    );
    let t = Instant::now();
    let refined = path.refine()?;
    println!(
        "bundle adjustment: focal x{:.4}, {} points, {} observations, {:.3} px rms: {:.1} s",
        refined.focal_factor,
        refined.points.len(),
        refined.observations,
        refined.rms_px,
        t.elapsed().as_secs_f64()
    );

    let model = out.join("sparse/0");
    std::fs::create_dir_all(&model)?;
    let f = refined.focal_factor;
    std::fs::write(
        model.join("cameras.txt"),
        format!(
            "1 PINHOLE {w} {h} {} {} {} {}\n",
            c[2] * f,
            c[3] * f,
            c[4],
            c[5]
        ),
    )?;
    let mut text = String::new();
    for (i, (pose, (name, _))) in refined.poses.iter().zip(&images).enumerate() {
        let (q, t) = (pose.rotation, pose.translation);
        writeln!(
            text,
            "{} {} {} {} {} {} {} {} 1 {name}\n",
            i + 1,
            q.w,
            q.i,
            q.j,
            q.k,
            t.x,
            t.y,
            t.z
        )?;
    }
    std::fs::write(model.join("images.txt"), text)?;
    let mut text = String::new();
    for (i, p) in refined.points.iter().enumerate() {
        let image = &images[p.keyframe].1;
        let c = image.get_pixel(
            (p.pixel.x.max(0.0) as u32).min(w - 1),
            (p.pixel.y.max(0.0) as u32).min(h - 1),
        );
        let x = p.position;
        writeln!(
            text,
            "{} {} {} {} {} {} {} {:.3}",
            i + 1,
            x.x,
            x.y,
            x.z,
            c[0],
            c[1],
            c[2],
            refined.rms_px
        )?;
    }
    std::fs::write(model.join("points3D.txt"), text)?;
    println!("wrote {}", model.display());
    Ok(())
}
