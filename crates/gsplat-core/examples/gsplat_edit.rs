//! Edit a trained splat from the command line: crop, remove floaters,
//! transform, merge, and print statistics. No GPU.
//!
//! ```text
//! cargo run --release -p visloc-gsplat-core [--features compressed-formats] --example gsplat_edit -- \
//!     --in scene.ply --stats \
//!     --crop-box -5,-2,-5,5,3,5 --min-opacity 0.05 --max-scale 0.5 \
//!     --rotate-deg 90,0,0 --out cleaned.ply
//! ```
//!
//! Operations run in the order they are given, so `--crop-box` before
//! `--rotate-deg` crops in the input's frame and after it in the rotated
//! frame. Input and output may be Inria `.ply` (lossless, with SH) or
//! antimatter15 `.splat` (degree 0, quantized), by extension. Built with
//! `--features compressed-formats`, also Niantic's `.spz` (SH kept, about a
//! tenth of the PLY; written as version 3 in SPZ's RUB frame) and
//! PlayCanvas's `.sog` (version 2: lossless WebP images in a zip, SH as a
//! palette of `--sog-sh-palette` entries, default 4096).
//!
//! - `--in FILE` (required, first) and `--out FILE` (optional: without it
//!   nothing is written, e.g. to only look at `--stats`).
//! - `--stats`: count, bounds, the 1–99 % bounds of the means (a starting
//!   crop box), and opacity and largest-scale histograms with percentiles,
//!   for picking the thresholds below. May be given more than once.
//! - `--crop-box x0,y0,z0,x1,y1,z1[,rx,ry,rz]`: keep what is inside the box
//!   with these corners; the optional angles (degrees, about x then y then z
//!   in the world frame) turn the box about its centre.
//!   `--cut-box ...` removes what is inside instead.
//! - `--crop-sphere x,y,z,r` / `--cut-sphere x,y,z,r`: the same for a ball.
//! - `--min-opacity a`, `--max-scale s` (largest one-sigma axis, scene
//!   units), `--max-aspect r` (largest over smallest axis): floater removal.
//! - `--keep-top N`: the `N` most important gaussians (opacity × volume).
//! - `--scale s`, `--rotate-deg rx,ry,rz`, `--translate x,y,z`: similarity
//!   transforms about the origin; the SH colour is rotated with the scene.
//! - `--recenter`: translate so the 1–99 % bounds' centre is at the origin.
//! - `--merge FILE`: append another splat (SH degrees are padded to the
//!   higher one).
//! - `--sh-degree d`: drop or zero-pad SH bands.

use std::path::Path;

use nalgebra::{UnitQuaternion, Vector3};
use visloc_gsplat_core::edit::{self, FloaterFilter, Histogram, Region, SceneStats, Similarity};
use visloc_gsplat_core::gaussian::Scene;
use visloc_gsplat_core::splat::importance_order;
use visloc_gsplat_core::{load_ply, load_splat, save_ply, save_splat};

type Error = Box<dyn std::error::Error>;

fn load(path: &Path) -> Result<Scene, Error> {
    Ok(match extension(path).as_str() {
        "splat" => load_splat(path)?,
        "ply" => load_ply(path)?,
        #[cfg(feature = "compressed-formats")]
        "spz" => visloc_gsplat_core::spz::load_spz(path)?,
        #[cfg(feature = "compressed-formats")]
        "sog" => visloc_gsplat_core::sog::load_sog(path)?,
        #[cfg(not(feature = "compressed-formats"))]
        "spz" | "sog" => {
            return Err("build with --features compressed-formats for .spz and .sog".into())
        }
        other => {
            return Err(format!(
                "{}: unknown extension {other:?} (ply, splat, spz or sog)",
                path.display()
            )
            .into())
        }
    })
}

fn save(scene: &Scene, path: &Path, sog_palette: usize) -> Result<(), Error> {
    match extension(path).as_str() {
        "splat" => save_splat(scene, path)?,
        "ply" => save_ply(scene, path)?,
        #[cfg(feature = "compressed-formats")]
        "spz" => visloc_gsplat_core::spz::save_spz(scene, path)?,
        #[cfg(feature = "compressed-formats")]
        "sog" => {
            use visloc_gsplat_core::sog::{encode_sog, SogOptions};
            let opts = SogOptions {
                sh_palette: sog_palette,
                ..SogOptions::default()
            };
            std::fs::write(path, encode_sog(scene, &opts)?)?;
        }
        #[cfg(not(feature = "compressed-formats"))]
        "spz" | "sog" => {
            let _ = sog_palette;
            return Err("build with --features compressed-formats for .spz and .sog".into());
        }
        other => {
            return Err(format!(
                "{}: unknown extension {other:?} (ply, splat, spz or sog)",
                path.display()
            )
            .into())
        }
    }
    Ok(())
}

fn extension(path: &Path) -> String {
    path.extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
}

fn floats(s: &str, counts: &[usize], flag: &str) -> Result<Vec<f32>, Error> {
    let v: Vec<f32> = s
        .split(',')
        .map(|x| x.trim().parse::<f32>())
        .collect::<Result<_, _>>()
        .map_err(|e| format!("{flag} {s}: {e}"))?;
    if !counts.contains(&v.len()) || v.iter().any(|x| !x.is_finite()) {
        return Err(
            format!("{flag} takes {counts:?} finite comma-separated numbers, got {s}").into(),
        );
    }
    Ok(v)
}

fn euler_deg(rx: f32, ry: f32, rz: f32) -> UnitQuaternion<f32> {
    // Extrinsic x, then y, then z: R = Rz Ry Rx.
    UnitQuaternion::from_euler_angles(rx.to_radians(), ry.to_radians(), rz.to_radians())
}

fn box_region(v: &[f32]) -> Region {
    let a = Vector3::new(v[0], v[1], v[2]);
    let b = Vector3::new(v[3], v[4], v[5]);
    let Region::Box {
        center,
        half_extents,
        ..
    } = Region::aabb(a, b)
    else {
        unreachable!()
    };
    let rotation = if v.len() == 9 {
        euler_deg(v[6], v[7], v[8])
    } else {
        UnitQuaternion::identity()
    };
    Region::Box {
        center,
        half_extents,
        rotation,
    }
}

fn sphere_region(v: &[f32]) -> Result<Region, Error> {
    if v[3] < 0.0 {
        return Err("sphere radius must not be negative".into());
    }
    Ok(Region::Sphere {
        center: Vector3::new(v[0], v[1], v[2]),
        radius: v[3],
    })
}

fn print_histogram(name: &str, h: &Histogram, log10: bool) {
    let max = h.counts.iter().copied().max().unwrap_or(0).max(1);
    let width = (h.hi - h.lo) / h.counts.len() as f32;
    println!("  {name}:");
    for (i, &c) in h.counts.iter().enumerate() {
        let (lo, hi) = (h.lo + width * i as f32, h.lo + width * (i + 1) as f32);
        let (lo, hi) = if log10 {
            (10f32.powf(lo), 10f32.powf(hi))
        } else {
            (lo, hi)
        };
        let bar = "#".repeat((c * 40).div_ceil(max));
        println!("    {lo:>10.4} .. {hi:<10.4} {c:>9} {bar}");
    }
}

fn print_stats(s: &SceneStats) {
    println!("{} gaussians, SH degree {}", s.count, s.sh_degree);
    let v = |p: Vector3<f32>| format!("{:.3},{:.3},{:.3}", p.x, p.y, p.z);
    if let Some((lo, hi)) = s.bounds {
        println!("  bounds          {} .. {}", v(lo), v(hi));
    }
    if let Some((lo, hi)) = s.robust_bounds {
        println!(
            "  1-99% bounds    {} .. {}   (--crop-box {},{})",
            v(lo),
            v(hi),
            v(lo),
            v(hi)
        );
    }
    let p = |a: [f32; 5]| {
        a.iter()
            .map(|x| format!("{x:.4}"))
            .collect::<Vec<_>>()
            .join(" / ")
    };
    println!(
        "  opacity   p1/p10/p50/p90/p99  {}",
        p(s.opacity_percentiles)
    );
    println!(
        "  max scale p1/p10/p50/p90/p99  {}",
        p(s.max_scale_percentiles)
    );
    print_histogram("opacity", &s.opacity, false);
    print_histogram("largest scale (log bins)", &s.log10_max_scale, true);
}

fn main() -> Result<(), Error> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        for line in include_str!("gsplat_edit.rs").lines() {
            let Some(doc) = line.strip_prefix("//!") else {
                break;
            };
            println!("{}", doc.strip_prefix(' ').unwrap_or(doc));
        }
        return Ok(());
    }
    let mut it = args.iter();
    let mut scene: Option<Scene> = None;
    let mut out = None;
    let mut sog_palette = 4096usize;
    while let Some(flag) = it.next() {
        let flag = flag.as_str();
        let mut value = || {
            it.next()
                .map(String::as_str)
                .ok_or_else(|| format!("{flag} needs a value"))
        };
        if flag == "--in" {
            let path = Path::new(value()?);
            let s = load(path)?;
            println!(
                "{}: {} gaussians, SH degree {}",
                path.display(),
                s.len(),
                s.sh_degree
            );
            scene = Some(s);
            continue;
        }
        if flag == "--sog-sh-palette" {
            sog_palette = value()?.parse()?;
            continue;
        }
        if flag == "--out" {
            out = Some(value()?.to_string());
            continue;
        }
        let scene = scene
            .as_mut()
            .ok_or("--in must come before the operations")?;
        let before = scene.len();
        match flag {
            "--stats" => print_stats(&edit::stats(scene)),
            "--crop-box" | "--cut-box" => {
                let r = box_region(&floats(value()?, &[6, 9], flag)?);
                edit::retain_region(scene, &r, flag == "--crop-box");
            }
            "--crop-sphere" | "--cut-sphere" => {
                let r = sphere_region(&floats(value()?, &[4], flag)?)?;
                edit::retain_region(scene, &r, flag == "--crop-sphere");
            }
            "--min-opacity" | "--max-scale" | "--max-aspect" => {
                let t = floats(value()?, &[1], flag)?[0];
                let mut f = FloaterFilter::default();
                match flag {
                    "--min-opacity" => f.min_opacity = Some(t),
                    "--max-scale" => f.max_scale = Some(t),
                    _ => f.max_aspect = Some(t),
                }
                edit::remove_floaters(scene, &f);
            }
            "--keep-top" => {
                let n: usize = value()?.parse()?;
                let mut order = importance_order(scene, n);
                order.sort_unstable();
                let kept = order.iter().map(|&i| scene.gaussians[i].clone()).collect();
                scene.gaussians = kept;
            }
            "--scale" => {
                let s = floats(value()?, &[1], flag)?[0];
                if s <= 0.0 {
                    return Err("--scale must be positive".into());
                }
                edit::transform(
                    scene,
                    &Similarity {
                        scale: s,
                        ..Default::default()
                    },
                );
            }
            "--rotate-deg" => {
                let v = floats(value()?, &[3], flag)?;
                edit::transform(
                    scene,
                    &Similarity {
                        rotation: euler_deg(v[0], v[1], v[2]),
                        ..Default::default()
                    },
                );
            }
            "--translate" => {
                let v = floats(value()?, &[3], flag)?;
                edit::transform(
                    scene,
                    &Similarity {
                        translation: Vector3::new(v[0], v[1], v[2]),
                        ..Default::default()
                    },
                );
            }
            "--recenter" => {
                if let Some((lo, hi)) = edit::stats(scene).robust_bounds {
                    let c = (lo + hi) * 0.5;
                    println!("  recenter by {:.3},{:.3},{:.3}", -c.x, -c.y, -c.z);
                    edit::transform(
                        scene,
                        &Similarity {
                            translation: -c,
                            ..Default::default()
                        },
                    );
                }
            }
            "--merge" => {
                let path = Path::new(value()?);
                let other = load(path)?;
                let added = other.len();
                *scene = edit::merge([std::mem::replace(scene, Scene::new(Vec::new(), 0)), other]);
                println!("{flag} {}: +{added} gaussians", path.display());
                continue;
            }
            "--sh-degree" => {
                let d: u32 = value()?.parse()?;
                if d > 3 {
                    return Err("--sh-degree is 0..=3".into());
                }
                edit::set_sh_degree(scene, d);
            }
            other => return Err(format!("unknown argument {other} (see --help)").into()),
        }
        if scene.len() != before {
            println!(
                "{flag}: {before} -> {} gaussians (-{})",
                scene.len(),
                before - scene.len()
            );
        }
    }
    let scene = scene.ok_or("--in is required")?;
    if let Some(out) = out {
        let path = Path::new(&out);
        if scene.is_empty() {
            return Err("nothing left to write: every gaussian was removed".into());
        }
        save(&scene, path, sog_palette)?;
        println!(
            "wrote {} gaussians to {} ({:.1} MB)",
            scene.len(),
            path.display(),
            std::fs::metadata(path)?.len() as f64 / 1e6
        );
    }
    Ok(())
}
