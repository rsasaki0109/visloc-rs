//! How much a trained splat loses in each file format, on its own cameras.
//!
//! ```text
//! cargo run --release -p visloc-gsplat-train --features studio --example splat_format_fidelity -- \
//!     --data <colmap root> --ply scene.ply [--sog-sh-palette 4096] [--spz-attributes]
//! ```
//!
//! Writes the splat as `.spz`, `.sog` and `.splat` in memory, reads each
//! back and renders it on the CPU from every camera of the COLMAP model
//! (`--data`, with its images). For each format it prints the file size,
//! the PSNR against the original splat's render (what the format loses),
//! and the PSNR against the photos (what that costs the scene). Every view
//! counts, train and held out alike: the question is the file, not the fit.
//!
//! `--spz-attributes` then splits the `.spz` loss by attribute: the original
//! with only one attribute (position, opacity, colour, scale, rotation,
//! higher SH) taken from the decoded `.spz`, each rendered and compared.

use std::path::PathBuf;
use std::time::Instant;

use visloc_gsplat_core::ply::{encode_ply, scene_from_ply};
use visloc_gsplat_core::sog::{decode_sog, encode_sog, SogOptions};
use visloc_gsplat_core::splat::{encode_splat, scene_from_splat};
use visloc_gsplat_core::spz::{decode_spz, encode_spz, SpzOptions};
use visloc_gsplat_core::{render, Gaussian, Scene};
use visloc_gsplat_train::dataset::{load_colmap_dataset_with, load_view_rgb, EquirectOptions};
use visloc_gsplat_train::metrics::psnr;

type Error = Box<dyn std::error::Error>;

fn main() -> Result<(), Error> {
    let mut args = std::env::args().skip(1);
    let (mut data, mut ply) = (None, None);
    let mut sog = SogOptions::default();
    let mut spz_attributes = false;
    while let Some(a) = args.next() {
        let mut next = || args.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--data" => data = Some(PathBuf::from(next()?)),
            "--ply" => ply = Some(PathBuf::from(next()?)),
            "--sog-sh-palette" => sog.sh_palette = next()?.parse()?,
            "--spz-attributes" => spz_attributes = true,
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    let data = data.ok_or("--data <colmap root> is required")?;
    let ply = ply.ok_or("--ply <trained splat> is required")?;

    let dataset = load_colmap_dataset_with(&data, None, &EquirectOptions::default(), &mut |m| {
        println!("{m}")
    })?;
    let views: Vec<_> = dataset.train.iter().chain(&dataset.eval).collect();
    let photos: Vec<Vec<[f32; 3]>> = views
        .iter()
        .map(|v| load_view_rgb(v))
        .collect::<Result<_, _>>()?;
    let original = scene_from_ply(&std::fs::read(&ply)?)?;
    println!(
        "{} gaussians, SH degree {}, {} views",
        original.len(),
        original.sh_degree,
        views.len()
    );

    let renders = |scene: &Scene| -> Vec<Vec<[f32; 3]>> {
        views
            .iter()
            .map(|v| render(scene, &v.camera, [0.0; 3]).rgb)
            .collect()
    };
    let reference = renders(&original);
    let mean = |xs: &[f64]| xs.iter().sum::<f64>() / xs.len().max(1) as f64;
    let min = |xs: &[f64]| xs.iter().copied().fold(f64::INFINITY, f64::min);
    let vs_photos: Vec<f64> = reference
        .iter()
        .zip(&photos)
        .map(|(r, p)| psnr(r, p))
        .collect();

    println!();
    println!(
        "| Format | Size | vs original: mean / worst view | vs photos: mean | encode + decode |"
    );
    println!("| --- | ---: | ---: | ---: | ---: |");
    let ply_bytes = encode_ply(&original)?;
    println!(
        "| .ply | {:.1} MB | (reference) | {:.2} dB | - |",
        ply_bytes.len() as f64 / 1e6,
        mean(&vs_photos)
    );
    type Codec<'a> = Box<dyn Fn(&Scene) -> Result<(Vec<u8>, Scene), Error> + 'a>;
    let codecs: Vec<(&str, Codec)> = vec![
        (
            ".spz",
            Box::new(|s| {
                let b = encode_spz(s, &SpzOptions::default())?;
                let back = decode_spz(&b, &SpzOptions::default())?;
                Ok((b, back))
            }),
        ),
        (
            ".sog",
            Box::new(|s| {
                let b = encode_sog(s, &sog)?;
                let back = decode_sog(&b)?;
                Ok((b, back))
            }),
        ),
        (
            ".splat",
            Box::new(|s| {
                let b = encode_splat(s)?;
                let back = scene_from_splat(&b)?;
                Ok((b, back))
            }),
        ),
    ];
    for (name, codec) in codecs {
        let t = Instant::now();
        let (bytes, back) = codec(&original)?;
        let secs = t.elapsed().as_secs_f64();
        let imgs = renders(&back);
        let vs_orig: Vec<f64> = imgs
            .iter()
            .zip(&reference)
            .map(|(a, b)| psnr(a, b))
            .collect();
        let vs_ph: Vec<f64> = imgs.iter().zip(&photos).map(|(a, p)| psnr(a, p)).collect();
        println!(
            "| {name} | {:.1} MB | {:.1} / {:.1} dB | {:.2} dB ({:+.2}) | {secs:.1} s |",
            bytes.len() as f64 / 1e6,
            mean(&vs_orig),
            min(&vs_orig),
            mean(&vs_ph),
            mean(&vs_ph) - mean(&vs_photos)
        );
    }
    if spz_attributes {
        // The .spz leaves out gaussians with a non-finite mean; split on the
        // rest, so each decoded gaussian lines up with its original.
        let finite = Scene::new(
            original
                .gaussians
                .iter()
                .filter(|g| g.mean.iter().all(|v| v.is_finite()))
                .cloned()
                .collect(),
            original.sh_degree,
        );
        let opts = SpzOptions::default();
        let back = decode_spz(&encode_spz(&finite, &opts)?, &opts)?;
        assert_eq!(back.len(), finite.len());
        type Take = fn(&mut Gaussian, &Gaussian);
        let attributes: [(&str, Take); 8] = [
            ("none (finite means only)", |_, _| {}),
            ("position", |g, b| g.mean = b.mean),
            ("opacity", |g, b| g.opacity_logit = b.opacity_logit),
            ("colour (DC)", |g, b| g.sh_dc = b.sh_dc),
            ("scale", |g, b| g.scale_log = b.scale_log),
            ("rotation", |g, b| g.rotation = b.rotation),
            ("higher SH", |g, b| g.sh_rest.clone_from(&b.sh_rest)),
            // Not from the file: how much the higher SH carry at all.
            ("(higher SH all zero)", |g, _| g.sh_rest.fill(0.0)),
        ];
        println!();
        println!("| Only this attribute from the .spz | vs original: mean / worst view | vs photos: mean |");
        println!("| --- | ---: | ---: |");
        for (name, take) in attributes {
            let mut mixed = finite.clone();
            for (g, b) in mixed.gaussians.iter_mut().zip(&back.gaussians) {
                take(g, b);
            }
            let imgs = renders(&mixed);
            let vs_orig: Vec<f64> = imgs
                .iter()
                .zip(&reference)
                .map(|(a, b)| psnr(a, b))
                .collect();
            let vs_ph: Vec<f64> = imgs.iter().zip(&photos).map(|(a, p)| psnr(a, p)).collect();
            println!(
                "| {name} | {:.1} / {:.1} dB | {:.2} dB ({:+.2}) |",
                mean(&vs_orig),
                min(&vs_orig),
                mean(&vs_ph),
                mean(&vs_ph) - mean(&vs_photos)
            );
        }
    }
    Ok(())
}
