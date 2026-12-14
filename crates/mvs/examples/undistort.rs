//! Undistort a COLMAP text model and its images to pinhole cameras.
//!
//! ```text
//! cargo run --release -p visloc-mvs --example undistort -- \
//!     --sparse <model dir> --images <image dir> --out <dir> [--quality 95]
//! ```
//!
//! `mvs`, `ortho` and `texture_mesh` need pinhole cameras. This resamples
//! every image of a `SIMPLE_RADIAL`, `RADIAL`, `OPENCV` or `FULL_OPENCV`
//! model (e.g. after `unordered_sfm_demo --refine-distortion`) to a
//! `PINHOLE` camera with the same size, focal lengths and principal point
//! (bilinear; pixels that fall outside the original image are black).
//! Writes `<out>/images/<name>` (JPEG at `--quality`, or PNG for `.png`
//! names) and `<out>/sparse/` with `cameras.txt` rewritten, the keypoints
//! of `images.txt` undistorted and every other file of the model directory
//! (`points3D.txt`, `enu_origin.txt`, `crs.txt`, ...) copied. Pinhole
//! cameras are copied as they are.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use nalgebra::Vector3;
use rayon::prelude::*;
use visloc_mvs::model::Camera;
use visloc_mvs::read_text_model;

type Error = Box<dyn std::error::Error>;

const USAGE: &str = "usage: undistort --sparse DIR --images DIR --out DIR [--quality 95]";

fn main() {
    if let Err(e) = run() {
        eprintln!("undistort: {e}");
        std::process::exit(1);
    }
}

/// `(fx, fy, cx, cy)` of any supported model: the pinhole the undistorted
/// image gets.
fn intrinsics(camera: &Camera) -> Option<(f64, f64, f64, f64)> {
    match (camera.model.as_str(), camera.params.as_slice()) {
        ("SIMPLE_PINHOLE" | "SIMPLE_RADIAL" | "RADIAL", [f, cx, cy, ..]) => {
            Some((*f, *f, *cx, *cy))
        }
        ("PINHOLE" | "OPENCV" | "FULL_OPENCV", [fx, fy, cx, cy, ..]) => Some((*fx, *fy, *cx, *cy)),
        _ => None,
    }
}

/// The undistorted pixel of distorted pixel `p` (fixed-point iteration on
/// the normalised coordinates).
fn undistort_point(camera: &Camera, k: (f64, f64, f64, f64), p: [f64; 2]) -> [f64; 2] {
    let (fx, fy, cx, cy) = k;
    let target = [(p[0] - cx) / fx, (p[1] - cy) / fy];
    let mut x = target;
    for _ in 0..50 {
        let Some(d) = camera.project(&Vector3::new(x[0], x[1], 1.0)) else {
            break;
        };
        let e = [target[0] - (d[0] - cx) / fx, target[1] - (d[1] - cy) / fy];
        x = [x[0] + e[0], x[1] + e[1]];
        if e[0].abs() + e[1].abs() < 1e-12 {
            break;
        }
    }
    [fx * x[0] + cx, fy * x[1] + cy]
}

fn run() -> Result<(), Error> {
    let mut a: Vec<String> = std::env::args().skip(1).collect();
    let (mut sparse, mut images, mut out) = (None, None, None);
    let mut quality = 95u8;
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
            "--quality" => quality = value()?.parse()?,
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            other => return Err(format!("unknown argument {other}\n{USAGE}").into()),
        }
    }
    let sparse = sparse.ok_or(USAGE)?;
    let images = images.ok_or(USAGE)?;
    let out = out.ok_or(USAGE)?;
    let started = Instant::now();
    let model = read_text_model(&sparse)?;
    let mut ks = HashMap::new();
    for (id, camera) in &model.cameras {
        let k = intrinsics(camera)
            .ok_or_else(|| format!("camera {id}: model {} not supported", camera.model))?;
        ks.insert(*id, k);
    }
    let out_sparse = out.join("sparse");
    let out_images = out.join("images");
    fs::create_dir_all(&out_sparse)?;
    fs::create_dir_all(&out_images)?;

    // The images, in parallel.
    model
        .images
        .par_iter()
        .try_for_each(|im| -> Result<(), String> {
            let camera = &model.cameras[&im.camera_id];
            let src = images.join(&im.name);
            let dst = out_images.join(&im.name);
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            if camera.pinhole().is_some() {
                fs::copy(&src, &dst).map_err(|e| format!("{}: {e}", src.display()))?;
                return Ok(());
            }
            let rgb = image::open(&src)
                .map_err(|e| format!("{}: {e}", src.display()))?
                .to_rgb8();
            let (w, h) = rgb.dimensions();
            if (w, h) != (camera.width, camera.height) {
                return Err(format!(
                    "{}: {w}x{h}, camera {} is {}x{}",
                    src.display(),
                    im.camera_id,
                    camera.width,
                    camera.height
                ));
            }
            let (fx, fy, cx, cy) = ks[&im.camera_id];
            let mut undistorted = image::RgbImage::new(w, h);
            for (c, r, px) in undistorted.enumerate_pixels_mut() {
                let x = (c as f64 + 0.5 - cx) / fx;
                let y = (r as f64 + 0.5 - cy) / fy;
                let Some([u, v]) = camera.project(&Vector3::new(x, y, 1.0)) else {
                    continue;
                };
                let (u, v) = (u - 0.5, v - 0.5);
                if u < 0.0 || v < 0.0 || u > (w - 1) as f64 || v > (h - 1) as f64 {
                    continue;
                }
                let (u0, v0) = (u.floor() as u32, v.floor() as u32);
                let (u1, v1) = ((u0 + 1).min(w - 1), (v0 + 1).min(h - 1));
                let (tu, tv) = (u - u0 as f64, v - v0 as f64);
                let (a, b) = (rgb.get_pixel(u0, v0).0, rgb.get_pixel(u1, v0).0);
                let (c2, d) = (rgb.get_pixel(u0, v1).0, rgb.get_pixel(u1, v1).0);
                for ch in 0..3 {
                    let top = a[ch] as f64 * (1.0 - tu) + b[ch] as f64 * tu;
                    let bottom = c2[ch] as f64 * (1.0 - tu) + d[ch] as f64 * tu;
                    px.0[ch] = (top * (1.0 - tv) + bottom * tv).round() as u8;
                }
            }
            let is_png = dst
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("png"));
            if is_png {
                undistorted.save(&dst).map_err(|e| e.to_string())?;
            } else {
                let file = fs::File::create(&dst).map_err(|e| e.to_string())?;
                let mut writer = std::io::BufWriter::new(file);
                image::codecs::jpeg::JpegEncoder::new_with_quality(&mut writer, quality)
                    .encode_image(&undistorted)
                    .map_err(|e| format!("{}: {e}", dst.display()))?;
            }
            Ok(())
        })?;

    // The model: cameras.txt rewritten, images.txt's keypoints undistorted,
    // everything else copied.
    let mut cameras = String::from("# Camera list: CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]\n");
    let mut ids: Vec<_> = model.cameras.keys().copied().collect();
    ids.sort_unstable();
    for id in ids {
        let camera = &model.cameras[&id];
        let (fx, fy, cx, cy) = ks[&id];
        cameras.push_str(&format!(
            "{id} PINHOLE {} {} {fx:.17} {fy:.17} {cx:.17} {cy:.17}\n",
            camera.width, camera.height
        ));
    }
    fs::write(out_sparse.join("cameras.txt"), cameras)?;
    let mut text = String::from(
        "# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n# POINTS2D[] as X Y POINT3D_ID\n",
    );
    for im in &model.images {
        let camera = &model.cameras[&im.camera_id];
        let k = ks[&im.camera_id];
        let [qw, qx, qy, qz] = im.qvec;
        let [tx, ty, tz] = im.tvec;
        text.push_str(&format!(
            "{} {qw:.17} {qx:.17} {qy:.17} {qz:.17} {tx:.17} {ty:.17} {tz:.17} {} {}\n",
            im.id, im.camera_id, im.name
        ));
        let points: Vec<String> = im
            .keypoints
            .iter()
            .zip(&im.point3d_ids)
            .map(|(p, id)| {
                let q = if camera.pinhole().is_some() {
                    *p
                } else {
                    undistort_point(camera, k, *p)
                };
                let id = id.map_or_else(|| "-1".to_owned(), |i| i.to_string());
                format!("{:.6} {:.6} {id}", q[0], q[1])
            })
            .collect();
        text.push_str(&points.join(" "));
        text.push('\n');
    }
    fs::write(out_sparse.join("images.txt"), text)?;
    copy_other_files(&sparse, &out_sparse)?;
    eprintln!(
        "undistort: {} images, {} cameras in {:.1} s -> {}",
        model.images.len(),
        model.cameras.len(),
        started.elapsed().as_secs_f64(),
        out.display()
    );
    Ok(())
}

/// Copy every file of `from` but `cameras.txt` and `images.txt` to `to`.
fn copy_other_files(from: &Path, to: &Path) -> Result<(), Error> {
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let name = entry.file_name();
        if entry.file_type()?.is_file() && name != "cameras.txt" && name != "images.txt" {
            fs::copy(entry.path(), to.join(name))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn undistorting_a_projected_point_inverts_it() {
        let camera = Camera {
            id: 1,
            model: "OPENCV".into(),
            width: 1000,
            height: 800,
            params: vec![900.0, 905.0, 500.0, 400.0, 0.05, -0.02, 0.001, -0.002],
        };
        let k = intrinsics(&camera).unwrap();
        for (x, y) in [(0.3, -0.2), (-0.5, 0.4), (0.0, 0.0)] {
            let d = camera.project(&Vector3::new(x, y, 1.0)).unwrap();
            let u = undistort_point(&camera, k, d);
            assert!((u[0] - (900.0 * x + 500.0)).abs() < 1e-6, "{u:?}");
            assert!((u[1] - (905.0 * y + 400.0)).abs() < 1e-6, "{u:?}");
        }
    }
}
