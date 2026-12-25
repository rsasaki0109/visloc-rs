//! Refines a tracked path (`visloc_sfm_web::live`) natively and writes it as a
//! COLMAP text model, to train and score a splat on it:
//!
//! ```text
//! cargo run --release --example live -- <in> <out> [--corners 1000] [--revisits 8] [--online]
//! cargo run --release --example live -- <in> <out> --preview 8
//! ```
//!
//! `<in>/sparse/0` is a COLMAP text model (one PINHOLE camera) of the tracker's
//! poses and map, `<in>/gray` the keyframes' undistorted images at the
//! camera's size, `<in>/tracks.txt` its tracked points (`image_name track_id
//! x y`, the first pixel's centre at 0.5), optional. `--online` plans each
//! keyframe's pairs as it arrives, as the live page does.
//!
//! `--preview N` plays the live page's filming instead: each keyframe as it
//! comes into a growing run, `N` training steps after each, and what the
//! camera then sees of the splat (left the photo, right the splat) in `<out>`.
//! The camera can then be an OPENCV one, with the images as the lens gave them.
//! `--final N` follows it with the page's final training, `N` steps, and
//! scores it on every eighth keyframe, left out of it; `--keyframes N` stops
//! filming after so many, `--size N` sets the training images' long side (320), and
//! `--max N` the final training's most gaussians (60000), `--more N`
//! goes on `N` times for as long again, as the page's **Train more**.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::time::Instant;

use nalgebra::{Quaternion, UnitQuaternion, Vector2, Vector3};
use visloc_core::types::Camera;
use visloc_gsplat_train::config::TrainConfig;
use visloc_gsplat_train::trainer::Trainer;
use visloc_sfm_web::capture::{preview_config, Capture, CaptureCamera, PREVIEW_RECENT};
use visloc_sfm_web::live::{Path, PathOptions, WorldToCamera};
use visloc_sfm_web::SplatOptions;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: live <in> <out> [options]";
    let dir = std::path::PathBuf::from(args.next().ok_or(usage)?);
    let out = std::path::PathBuf::from(args.next().ok_or(usage)?);
    let mut options = PathOptions::default();
    let mut online = false;
    let mut preview = None;
    let mut last = 0;
    let mut size = 320;
    let mut most = 60_000;
    let mut more = 0;
    let mut keyframes = usize::MAX;
    while let Some(a) = args.next() {
        if a == "--online" {
            online = true;
            continue;
        }
        let mut next = || args.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--corners" => options.corners = next()?.parse()?,
            "--preview" => preview = Some(next()?.parse::<usize>()?),
            "--final" => last = next()?.parse()?,
            "--more" => more = next()?.parse()?,
            "--max" => most = next()?.parse()?,
            "--size" => size = next()?.parse()?,
            "--keyframes" => keyframes = next()?.parse()?,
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

    if let Some(steps) = preview {
        return film(
            &dir, &out, &c, &landmarks, tracks, steps, last, keyframes, size, most, more,
        );
    }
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
    let pairs: Vec<(usize, usize)> = if online {
        (0..path.len())
            .flat_map(|i| path.plan_for(i, &landmarks))
            .collect()
    } else {
        path.plan(&landmarks)
    };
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

/// The live page's worker, natively: see `--preview`.
#[allow(clippy::too_many_arguments)]
fn film(
    dir: &std::path::Path,
    out: &std::path::Path,
    c: &[f64],
    landmarks: &[Vector3<f64>],
    mut tracks: HashMap<String, Vec<(u64, Vector2<f64>)>>,
    steps: usize,
    last: usize,
    keyframes: usize,
    size: u32,
    most: usize,
    more: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let camera = CaptureCamera {
        width: c[0] as u32,
        height: c[1] as u32,
        focal: [c[2], c[3]],
        centre: [c[4] - 0.5, c[5] - 0.5],
        distortion: std::array::from_fn(|i| c.get(6 + i).copied().unwrap_or(0.0)),
    };
    let options = SplatOptions {
        max_image_size: size,
        ..Default::default()
    };
    std::fs::create_dir_all(out)?;
    let mut capture = Capture::new(camera, options);
    let mut trainer: Option<Trainer> = None;
    let mut refine_at = 24;
    for line in std::fs::read_to_string(dir.join("sparse/0/images.txt"))?.lines() {
        let r: Vec<&str> = line.split_whitespace().collect();
        if r.len() != 10 {
            continue;
        }
        if capture.len() == keyframes {
            break;
        }
        let v: Vec<f64> = r[1..8]
            .iter()
            .map(|v| v.parse())
            .collect::<Result<_, _>>()?;
        let pose = WorldToCamera {
            rotation: UnitQuaternion::from_quaternion(Quaternion::new(v[0], v[1], v[2], v[3])),
            translation: Vector3::new(v[4], v[5], v[6]),
        };
        let points = tracks.remove(r[9]).unwrap_or_default();
        // The window's landmarks: those that lie on a tracked point.
        let window: Vec<(u64, Vector3<f64>)> = (0u64..)
            .zip(landmarks)
            .filter(|(_, x)| {
                let p = pose.apply(x);
                let uv = Vector2::new(c[2] * p.x / p.z + c[4], c[3] * p.y / p.z + c[5]);
                p.z > 0.2 && points.iter().any(|(_, t)| (t - uv).norm() < 3.0)
            })
            .map(|(i, x)| (i, *x))
            .collect();
        let half = Vector2::new(0.5, 0.5);
        let points = points.into_iter().map(|(id, p)| (id, p - half)).collect();
        let rgba = image::open(dir.join("gray").join(r[9]))?.to_rgba8();
        let growth = capture.add(pose, rgba.as_raw(), points, &window)?;
        let photo = growth.image.clone();
        let refined = capture.len() >= refine_at;
        if refined {
            println!("refined: {:?}", capture.refine()?);
            refine_at = (capture.len() as f64 * 1.6).ceil() as usize;
        }
        match &mut trainer {
            Some(t) => {
                t.add_view(growth.view, growth.image)?;
                t.append(&growth.seeds)?;
                if refined {
                    t.set_cameras(&capture.cameras())?;
                }
            }
            None if capture.len() >= 8 && capture.map_size() >= 60 => {
                let input = capture.preview()?;
                let ctx = visloc_gsplat_render::try_context().ok_or("no GPU")?;
                let cfg = preview_config(30_000);
                let (views, images) = (input.views, input.images);
                let mut t = Trainer::from_images(ctx, views, images, &input.init, cfg)?;
                t.set_recent(PREVIEW_RECENT);
                trainer = Some(t);
            }
            None => {}
        }
        let Some(t) = &mut trainer else { continue };
        if steps == 0 {
            continue;
        }
        for _ in 0..steps {
            t.step()?;
        }
        if capture.len().is_multiple_of(10) {
            let view = capture.look(&pose);
            let (w, h) = (view.camera.width, view.camera.height);
            let splat = t.render(&view).rgb;
            let mut error = 0.0_f32;
            let sheet = image::RgbImage::from_fn(2 * w, h, |x, y| {
                let i = (y * w + x % w) as usize;
                let [r, g, b, _] = photo[i].to_le_bytes();
                let s: [f32; 3] = splat[i].map(|v| v.clamp(0.0, 1.0));
                if x < w {
                    return image::Rgb([r, g, b]);
                }
                for (a, b) in s.iter().zip([r, g, b]) {
                    error += (a - f32::from(b) / 255.0).powi(2) / (3 * w * h) as f32;
                }
                image::Rgb(s.map(|v| (v * 255.0).round() as u8))
            });
            sheet.save(out.join(format!("{:04}.png", capture.len())))?;
            println!(
                "{} keyframes, {} steps, {} gaussians: {:.1} dB on the newest",
                capture.len(),
                t.steps_done(),
                t.num_gaussians(),
                -10.0 * error.log10()
            );
        }
    }
    if last > 0 {
        finish(&mut capture, out, last, most, more)?;
    }
    Ok(())
}

/// The final training, `steps` long, without every eighth keyframe: its PSNR
/// on those, and a sheet of them (photo above splat).
fn finish(
    capture: &mut Capture,
    out: &std::path::Path,
    steps: usize,
    most: usize,
    more: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    match capture.refine() {
        Ok(r) => println!("refined: {r:?}"),
        Err(e) => println!("not refined: {e}"),
    }
    let input = capture.input()?;
    let (mut views, mut images, mut held) = (Vec::new(), Vec::new(), Vec::new());
    for (i, (v, image)) in input.views.into_iter().zip(input.images).enumerate() {
        if i % 8 == 4 {
            held.push((v, image));
        } else {
            views.push(v);
            images.push(image);
        }
    }
    let ctx = visloc_gsplat_render::try_context().ok_or("no GPU")?;
    let cfg = TrainConfig::quick_preset(steps, most);
    let seeds = input.init.len();
    let mut t = Trainer::from_images(ctx, views, images, &input.init, cfg)?;
    for _ in 0..steps {
        t.step()?;
    }
    // As the page's "Train more": each time as long again.
    for k in 0..more {
        t.set_total_steps((k + 2) * steps);
        for _ in 0..steps {
            t.step()?;
        }
    }
    let steps = t.steps_done();
    let mut psnr = 0.0;
    let mut sheet: Option<image::RgbImage> = None;
    for (k, (view, photo)) in held.iter().enumerate() {
        let (w, h) = (view.camera.camera.width, view.camera.camera.height);
        let splat = t.render(&view.camera).rgb;
        let sheet = sheet.get_or_insert_with(|| image::RgbImage::new(w * held.len() as u32, 2 * h));
        let (mut error, mut n) = (0.0_f64, 0.0);
        for (i, (s, p)) in splat.iter().zip(photo).enumerate() {
            let [r, g, b, shown] = p.to_le_bytes();
            let (x, y) = (k as u32 * w + i as u32 % w, i as u32 / w);
            let s = s.map(|v| v.clamp(0.0, 1.0));
            sheet.put_pixel(x, y, image::Rgb([r, g, b]));
            sheet.put_pixel(x, y + h, image::Rgb(s.map(|v| (v * 255.0).round() as u8)));
            if shown > 0 {
                for (a, b) in s.iter().zip([r, g, b]) {
                    error += f64::from(a - f32::from(b) / 255.0).powi(2);
                    n += 1.0;
                }
            }
        }
        psnr -= 10.0 * (error / n).log10() / held.len() as f64;
    }
    if let Some(sheet) = sheet {
        sheet.save(out.join("final.png"))?;
    }
    println!(
        "final: {seeds} gaussians, {} after {steps} steps: {psnr:.2} dB on {} held-out keyframes",
        t.num_gaussians(),
        held.len()
    );
    Ok(())
}
