//! The browser SfM's functions natively on a folder of photos, one thread as
//! in the page, with the time each stage takes:
//!
//! ```text
//! cargo run --release --example photos -- <folder> [--max-size 800] [--max-keypoints 2000]
//!     [--focal F] [--window 8] [--exhaustive-max 40] [--out model.json]
//!     [--dense 640] [--dense-sources 6] [--dense-out dense.ply] [--raster <dir>] [--no-gps]
//! ```
//!
//! `--dense` runs the page's dense step after the mapper (PatchMatch on
//! images of that long side, then fusion); run it with
//! `RAYON_NUM_THREADS=1` for the page's single thread. `--raster` (with
//! `--dense`) writes the page's rasters to a folder: `dem.tif`, `ortho.tif` (GeoTIFF,
//! georeferenced when the photos have GPS fixes), `dem.asc`, `dem.json`,
//! `relief.png` (shaded relief) and `ortho.png`. `--splat <steps>` trains the
//! page's Gaussian splat with every 8th photo held out and prints their PSNR
//! (`--splat-size 480`, `--splat-max 60000`, `--splat-sh 1`, `--splat-out
//! splat.ply`).

use std::time::Instant;

use visloc_core::types::Camera;
use visloc_gsplat_render::GpuContext;
use visloc_gsplat_train::config::TrainConfig;
use visloc_gsplat_train::metrics::psnr;
use visloc_gsplat_train::trainer::Trainer;
use visloc_sfm_web::{
    decode, densify, exif_fix, extract, model_json, photo_pairs, rasters, reconstruct, sift_config,
    splat_input, verify_matches, DenseOptions, Model, Rasters, SplatOptions,
};
use visloc_vision::matching::BruteForceMatcher;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let dir = args.next().ok_or("usage: photos <folder> [options]")?;
    let (mut max_size, mut max_keypoints, mut focal, mut window, mut exhaustive_max) =
        (800u32, 2000usize, 0.0f64, 8usize, 40usize);
    let mut out: Option<String> = None;
    let mut dense: Option<DenseOptions> = None;
    let mut dense_out: Option<String> = None;
    let mut splat: Option<SplatOptions> = None;
    let mut splat_out: Option<String> = None;
    let mut no_gps = false;
    let mut raster_dir: Option<std::path::PathBuf> = None;
    while let Some(a) = args.next() {
        let mut next = || args.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--max-size" => max_size = next()?.parse()?,
            "--max-keypoints" => max_keypoints = next()?.parse()?,
            "--no-gps" => no_gps = true,
            "--focal" => focal = next()?.parse()?,
            "--window" => window = next()?.parse()?,
            "--exhaustive-max" => exhaustive_max = next()?.parse()?,
            "--out" => out = Some(next()?),
            "--dense" => {
                dense
                    .get_or_insert_with(DenseOptions::default)
                    .max_image_size = next()?.parse()?
            }
            "--dense-sources" => {
                dense.get_or_insert_with(DenseOptions::default).num_sources = next()?.parse()?
            }
            "--dense-scales" => {
                dense.get_or_insert_with(DenseOptions::default).scales = next()?.parse()?
            }
            "--dense-iterations" => {
                dense.get_or_insert_with(DenseOptions::default).iterations = next()?.parse()?
            }
            "--dense-geom" => {
                dense.get_or_insert_with(DenseOptions::default).geom_passes = next()?.parse()?
            }
            "--no-planar-prior" => {
                dense.get_or_insert_with(DenseOptions::default).planar_prior = false
            }
            "--raster" => raster_dir = Some(next()?.into()),
            "--splat" => splat.get_or_insert_with(SplatOptions::default).steps = next()?.parse()?,
            "--splat-size" => {
                splat
                    .get_or_insert_with(SplatOptions::default)
                    .max_image_size = next()?.parse()?
            }
            "--splat-max" => {
                splat
                    .get_or_insert_with(SplatOptions::default)
                    .max_gaussians = next()?.parse()?
            }
            "--splat-sh" => {
                splat.get_or_insert_with(SplatOptions::default).sh_degree = next()?.parse()?
            }
            "--splat-out" => splat_out = Some(next()?),
            "--dense-out" => dense_out = Some(next()?),
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    let mut files: Vec<_> = std::fs::read_dir(&dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "jpg" | "jpeg" | "png"))
        })
        .collect();
    files.sort();
    let cfg = sift_config(max_keypoints);
    let t = Instant::now();
    let mut photos = Vec::new();
    let mut images = Vec::new();
    let mut fixes = Vec::new();
    for f in &files {
        let bytes = std::fs::read(f)?;
        fixes.push(exif_fix(&bytes));
        let img = decode(&bytes, max_size)?;
        photos.push(extract(
            &f.file_name().unwrap().to_string_lossy(),
            &img,
            &cfg,
        )?);
        if dense.is_some() || splat.is_some() {
            images.push(img);
        }
    }
    let mean = photos
        .iter()
        .map(|p| p.features.keypoints.len())
        .sum::<usize>()
        / photos.len().max(1);
    println!(
        "{} photos at {}x{}, {mean} keypoints each: decode + SIFT {:.1} s",
        photos.len(),
        photos[0].width,
        photos[0].height,
        t.elapsed().as_secs_f64()
    );
    let (w, h) = (photos[0].width, photos[0].height);
    let f = if focal > 0.0 {
        focal
    } else {
        1.2 * w.max(h) as f64
    };
    let camera = Camera::pinhole(1, w, h, f, f, w as f64 / 2.0, h as f64 / 2.0);
    let t = Instant::now();
    if no_gps {
        fixes.fill(None);
    }
    let candidates = photo_pairs(photos.len(), &fixes, window, exhaustive_max);
    let matches: Vec<_> = candidates
        .iter()
        .map(|&(i, j)| {
            let (a, b) = (&photos[i].features, &photos[j].features);
            BruteForceMatcher { ratio: Some(0.8) }
                .match_descriptors_cross_checked(&a.descriptors, &b.descriptors)
        })
        .collect();
    let t_match = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let pairs: Vec<_> = candidates
        .iter()
        .zip(&matches)
        .filter_map(|(&(i, j), dm)| {
            let (a, b) = (&photos[i].features, &photos[j].features);
            verify_matches(&camera, a, b, dm, 15).map(|m| (i, j, m))
        })
        .collect();
    println!(
        "{} of {} pairs verified: matching {t_match:.1} s, verification {:.1} s",
        pairs.len(),
        candidates.len(),
        t.elapsed().as_secs_f64()
    );
    let t = Instant::now();
    let model = reconstruct(&camera, &photos, &pairs, &fixes)?;
    println!(
        "{} of {} photos registered, {} points, focal {:.1} px: mapper {:.1} s",
        model.cameras.len(),
        photos.len(),
        model.points.len(),
        model.intrinsics.0,
        t.elapsed().as_secs_f64()
    );
    if let Some(out) = out {
        std::fs::write(&out, model_json(&model, &photos))?;
        println!("wrote {out}");
    }
    if let Some(options) = dense {
        let t = Instant::now();
        let dense = densify(&model, &photos, &images, &options, &mut |line| {
            println!("  {line}")
        })?;
        println!(
            "dense: {} points in {:.1} s",
            dense.points.len(),
            t.elapsed().as_secs_f64()
        );
        if let Some(path) = dense_out {
            std::fs::write(&path, visloc_mvs::ply_bytes(&dense.points))?;
            println!("wrote {path}");
        }
        if let Some(dir) = raster_dir {
            let t = Instant::now();
            let Rasters { dem, ortho } = rasters(
                &dense,
                &fixes,
                &visloc_mvs::RasterOptions::default(),
                &mut |line| println!("  {line}"),
            )?;
            println!("rasters: {:.1} s", t.elapsed().as_secs_f64());
            std::fs::create_dir_all(&dir)?;
            std::fs::write(dir.join("dem.tif"), dem.geotiff())?;
            std::fs::write(dir.join("ortho.tif"), ortho.geotiff(&dem))?;
            std::fs::write(dir.join("dem.asc"), dem.esri_ascii())?;
            std::fs::write(dir.join("dem.json"), dem.metadata_json())?;
            std::fs::write(
                dir.join("relief.png"),
                visloc_mvs::png_rgba(dem.width, dem.height, &dem.hillshade_rgba()),
            )?;
            std::fs::write(
                dir.join("ortho.png"),
                visloc_mvs::png_rgba(ortho.width, ortho.height, &ortho.rgba),
            )?;
            println!("wrote {}", dir.display());
        }
    }
    if let Some(options) = splat {
        train_splat(&model, &images, &options, splat_out.as_deref())?;
    }
    Ok(())
}

/// The page's splat step, every 8th registered photo (in name order) held
/// out to score it.
fn train_splat(
    model: &Model,
    images: &[image::RgbImage],
    options: &SplatOptions,
    out: Option<&str>,
) -> Result<(), Box<dyn std::error::Error>> {
    let input = splat_input(model, images, options)?;
    let mut all: Vec<_> = input.views.into_iter().zip(input.images).collect();
    all.sort_by_key(|(v, _)| v.name.parse::<usize>().unwrap_or(0));
    let (mut views, mut packed, mut held_out) = (Vec::new(), Vec::new(), Vec::new());
    for (k, (view, img)) in all.into_iter().enumerate() {
        if k % 8 == 0 {
            held_out.push((view, img));
        } else {
            views.push(view);
            packed.push(img);
        }
    }
    let cam = views.first().ok_or("no training photos")?.camera.camera;
    println!(
        "splat: {} photos at {}x{} ({} held out), {} points",
        views.len(),
        cam.width,
        cam.height,
        held_out.len(),
        input.init.len()
    );
    let cfg = TrainConfig::quick_preset(options.steps, options.max_gaussians);
    let mut trainer = Trainer::from_images(GpuContext::new()?, views, packed, &input.init, cfg)?;
    let mut spent = 0.0;
    for step in 1..=options.steps {
        let t = Instant::now();
        trainer.step()?;
        spent += t.elapsed().as_secs_f64();
        if step % (options.steps / 4).max(1) == 0 || step == options.steps {
            let mut db = 0.0;
            for (view, gt) in &held_out {
                let gt: Vec<[f32; 3]> = gt
                    .iter()
                    .map(|p| [0, 8, 16].map(|s| ((p >> s) & 255) as f32 / 255.0))
                    .collect();
                db += psnr(&trainer.render(&view.camera).rgb, &gt) / held_out.len() as f64;
            }
            println!(
                "  step {step}: {} gaussians, loss {:.4}, held-out {db:.2} dB, {spent:.1} s",
                trainer.num_gaussians(),
                trainer.take_mean_loss(),
            );
        }
    }
    if let Some(path) = out {
        visloc_gsplat_core::ply::save_ply(&trainer.scene(), path)?;
        println!("wrote {path}");
    }
    Ok(())
}
