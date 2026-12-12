//! Orthomosaic from nadir and oblique images on a synthetic scene.
//!
//! ```text
//! cargo run --release -p visloc-mvs --example ortho_oblique_synthetic
//! ```
//!
//! Renders a 120 m × 120 m textured ground with six box buildings (8–22 m)
//! from:
//! - a 5 × 5 grid of nadir images at 80 m;
//! - a 3 × 3 grid of "Maltese cross" stations: four 45° oblique views
//!   (north, east, south, west) each.
//!
//! The camera is 1000 × 750 px, f = 1000 px, GSD 8 cm at nadir; pixels are
//! integrated over 2 × 2 samples. Each run drapes the images over the exact
//! DSM with `visloc_mvs::ortho::Orthomosaic` and compares the mosaic with
//! the true top-view texture (4 × 4 samples per 8 cm cell):
//! - RMSE in grey levels;
//! - sharpness: the mean |Laplacian| of the mosaic over that of the truth,
//!   1 when no detail is lost;
//! - the same two on the ground within 8 m of a building, where tall
//!   occluders and long oblique rays make mistakes.
//!
//! Configurations: image sets (nadir, nadir + oblique, oblique) × the
//! `resolution_weight` of [`OrthoOptions`] (0, the default, and 1, 2, 4).
//! See `docs/oblique.md`.

use nalgebra::{Matrix3, Vector3};
use rayon::prelude::*;
use visloc_mvs::ortho::{Dsm, Grid, OrthoOptions, OrthoView, Orthomosaic};

const W: usize = 1000;
const H: usize = 750;
const F: f64 = 1000.0;
const RES: f64 = 0.08;

struct Building {
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    h: f64,
}

const BUILDINGS: [Building; 6] = [
    Building {
        x0: 20.0,
        y0: 20.0,
        x1: 34.0,
        y1: 32.0,
        h: 15.0,
    },
    Building {
        x0: 50.0,
        y0: 15.0,
        x1: 58.0,
        y1: 40.0,
        h: 22.0,
    },
    Building {
        x0: 75.0,
        y0: 30.0,
        x1: 95.0,
        y1: 42.0,
        h: 8.0,
    },
    Building {
        x0: 25.0,
        y0: 60.0,
        x1: 40.0,
        y1: 85.0,
        h: 12.0,
    },
    Building {
        x0: 60.0,
        y0: 65.0,
        x1: 72.0,
        y1: 77.0,
        h: 18.0,
    },
    Building {
        x0: 85.0,
        y0: 80.0,
        x1: 100.0,
        y1: 98.0,
        h: 10.0,
    },
];

fn hash(x: i64, y: i64, k: i64) -> f64 {
    let mut h = (x.wrapping_mul(73_856_093)
        ^ y.wrapping_mul(19_349_663)
        ^ k.wrapping_mul(83_492_791)) as u64;
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    (h & 0xffff) as f64 / 65535.0
}

/// Ground / roof texture: smooth patches, 0.4 m stripes and 0.16 m noise.
fn texture(x: f64, y: f64, roof: bool) -> f64 {
    let patch = hash((x / 6.0).floor() as i64, (y / 6.0).floor() as i64, 1);
    let fine = hash((x / 0.16).floor() as i64, (y / 0.16).floor() as i64, 2);
    let stripes = (std::f64::consts::TAU * (x + 0.5 * y) / 0.4).sin();
    let base = if roof { 60.0 } else { 110.0 };
    base + 60.0 * patch + 25.0 * stripes + 35.0 * fine
}

fn wall_texture(z: f64, along: f64) -> f64 {
    let bricks = hash((along / 0.5).floor() as i64, (z / 0.25).floor() as i64, 3);
    200.0 - 60.0 * bricks
}

fn top_height(x: f64, y: f64) -> (f64, bool) {
    for b in &BUILDINGS {
        if x >= b.x0 && x < b.x1 && y >= b.y0 && y < b.y1 {
            return (b.h, true);
        }
    }
    (0.0, false)
}

/// The grey level a ray from `o` along `d` sees.
fn trace(o: Vector3<f64>, d: Vector3<f64>) -> f64 {
    let mut best = f64::INFINITY;
    let mut value = 0.0;
    if d.z < 0.0 {
        let t = -o.z / d.z;
        let p = o + d * t;
        best = t;
        value = texture(p.x, p.y, false);
    }
    for b in &BUILDINGS {
        // Slab intersection.
        let lo = Vector3::new(b.x0, b.y0, 0.0);
        let hi = Vector3::new(b.x1, b.y1, b.h);
        let mut t0 = f64::NEG_INFINITY;
        let mut t1 = f64::INFINITY;
        let mut axis = 0;
        for k in 0..3 {
            let (a, c) = ((lo[k] - o[k]) / d[k], (hi[k] - o[k]) / d[k]);
            let (near, far) = if a < c { (a, c) } else { (c, a) };
            if near > t0 {
                t0 = near;
                axis = k;
            }
            t1 = t1.min(far);
        }
        if t0 <= t1 && t0 > 0.0 && t0 < best {
            best = t0;
            let p = o + d * t0;
            value = match axis {
                2 => texture(p.x, p.y, true),
                0 => wall_texture(p.z, p.y),
                _ => wall_texture(p.z, p.x),
            };
        }
    }
    value
}

/// World-to-camera rotation for a camera looking along `forward`.
fn look(forward: Vector3<f64>) -> Matrix3<f64> {
    let z = forward.normalize();
    let up = Vector3::z();
    let x = if z.cross(&up).norm() < 1e-6 {
        Vector3::x()
    } else {
        z.cross(&up).normalize()
    };
    // (Nadir: image right = east, image down = south.)
    let y = z.cross(&x);
    Matrix3::from_rows(&[x.transpose(), y.transpose(), z.transpose()])
}

fn view(center: Vector3<f64>, forward: Vector3<f64>) -> OrthoView {
    let rotation = look(forward);
    OrthoView {
        rotation,
        translation: -(rotation * center),
        fx: F,
        fy: F,
        cx: W as f64 / 2.0,
        cy: H as f64 / 2.0,
        width: W,
        height: H,
    }
}

fn render(v: &OrthoView) -> Vec<u8> {
    let rt = v.rotation.transpose();
    let c = v.center();
    let mut out = vec![0u8; W * H];
    out.par_chunks_mut(W).enumerate().for_each(|(row, line)| {
        for (col, px) in line.iter_mut().enumerate() {
            let mut sum = 0.0;
            for (du, dv) in [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)] {
                let (u, vv) = (col as f64 + du, row as f64 + dv);
                let d = rt * Vector3::new((u - v.cx) / v.fx, (vv - v.cy) / v.fy, 1.0);
                sum += trace(c, d);
            }
            *px = (sum / 4.0).round().clamp(0.0, 255.0) as u8;
        }
    });
    out
}

fn laplacian_mean(img: &[f64], valid: &[bool], w: usize, h: usize, mask: &[bool]) -> f64 {
    let mut s = 0.0;
    let mut n = 0usize;
    for r in 1..h - 1 {
        for c in 1..w - 1 {
            let i = r * w + c;
            if !(mask[i]
                && valid[i]
                && valid[i - 1]
                && valid[i + 1]
                && valid[i - w]
                && valid[i + w])
            {
                continue;
            }
            s += (4.0 * img[i] - img[i - 1] - img[i + 1] - img[i - w] - img[i + w]).abs();
            n += 1;
        }
    }
    s / n.max(1) as f64
}

fn main() {
    // Cameras.
    let mut nadir = Vec::new();
    for i in 0..5 {
        for j in 0..5 {
            let c = Vector3::new(10.0 + 25.0 * i as f64, 10.0 + 25.0 * j as f64, 80.0);
            nadir.push(view(c, -Vector3::z()));
        }
    }
    let mut obliques = Vec::new();
    for i in 0..3 {
        for j in 0..3 {
            let c = Vector3::new(20.0 + 40.0 * i as f64, 20.0 + 40.0 * j as f64, 80.0);
            for dir in [Vector3::y(), Vector3::x(), -Vector3::y(), -Vector3::x()] {
                obliques.push(view(c, dir - Vector3::z()));
            }
        }
    }
    let t = std::time::Instant::now();
    let nadir_px: Vec<Vec<u8>> = nadir.iter().map(render).collect();
    let oblique_px: Vec<Vec<u8>> = obliques.iter().map(render).collect();
    eprintln!(
        "rendered {} nadir and {} oblique images in {:.1} s",
        nadir.len(),
        obliques.len(),
        t.elapsed().as_secs_f64()
    );

    // Exact DSM and true texture on a 120 m grid.
    let grid = Grid::covering(0.0, 0.0, 120.0 - 1e-6, 120.0 - 1e-6, RES);
    let (gw, gh) = (grid.width, grid.height);
    let mut heights = vec![0f32; grid.len()];
    let mut truth = vec![0f64; grid.len()];
    let mut near = vec![false; grid.len()];
    for r in 0..gh {
        for c in 0..gw {
            let (x, y) = grid.cell_center(c, r);
            let (h, roof) = top_height(x, y);
            heights[r * gw + c] = h as f32;
            let mut s = 0.0;
            for a in 0..4 {
                for b in 0..4 {
                    let (xx, yy) = (
                        x + (a as f64 - 1.5) * RES / 4.0,
                        y + (b as f64 - 1.5) * RES / 4.0,
                    );
                    let (_, rf) = top_height(xx, yy);
                    s += texture(xx, yy, rf);
                }
            }
            truth[r * gw + c] = s / 16.0;
            near[r * gw + c] = !roof
                && BUILDINGS.iter().any(|b| {
                    let dx = (b.x0 - x).max(x - b.x1).max(0.0);
                    let dy = (b.y0 - y).max(y - b.y1).max(0.0);
                    dx.hypot(dy) < 8.0
                });
        }
    }
    let dsm = Dsm { grid, heights };
    let all = vec![true; grid.len()];
    let truth_lap = laplacian_mean(&truth, &all, gw, gh, &all);
    let truth_lap_near = laplacian_mean(&truth, &all, gw, gh, &near);

    println!("| Images | resolution_weight | Covered | RMSE | Sharpness | RMSE near buildings | Sharpness near buildings |");
    println!("|---|---:|---:|---:|---:|---:|---:|");
    let sets: [(&str, bool, bool); 3] = [
        ("25 nadir", true, false),
        ("25 nadir + 36 oblique", true, true),
        ("36 oblique", false, true),
    ];
    for (label, use_nadir, use_oblique) in sets {
        for q in [0.0, 1.0, 2.0, 4.0] {
            if !use_oblique && q > 0.0 {
                continue;
            }
            let options = OrthoOptions {
                resolution_weight: q,
                ..OrthoOptions::default()
            };
            let mut mosaic = Orthomosaic::new(&dsm, 1, options);
            if use_nadir {
                for (v, px) in nadir.iter().zip(&nadir_px) {
                    mosaic.add_image(v, px);
                }
            }
            if use_oblique {
                for (v, px) in obliques.iter().zip(&oblique_px) {
                    mosaic.add_image(v, px);
                }
            }
            let out = mosaic.finish();
            let img: Vec<f64> = out.chunks(2).map(|p| f64::from(p[0])).collect();
            let valid: Vec<bool> = out.chunks(2).map(|p| p[1] > 0).collect();
            let rmse = |mask: &[bool]| {
                let (mut s, mut n) = (0.0, 0usize);
                for i in 0..img.len() {
                    if valid[i] && mask[i] {
                        s += (img[i] - truth[i]).powi(2);
                        n += 1;
                    }
                }
                (s / n.max(1) as f64).sqrt()
            };
            let covered = valid.iter().filter(|v| **v).count() as f64 / valid.len() as f64;
            println!(
                "| {label} | {q} | {:.1} % | {:.1} | {:.2} | {:.1} | {:.2} |",
                100.0 * covered,
                rmse(&all),
                laplacian_mean(&img, &valid, gw, gh, &all) / truth_lap,
                rmse(&near),
                laplacian_mean(&img, &valid, gw, gh, &near) / truth_lap_near
            );
        }
    }
}
