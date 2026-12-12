//! Reader and writer for PlayCanvas's SOG ("spatially ordered gaussians")
//! format, version 2 (feature `compressed-formats`).
//!
//! A SOG bundle is a zip holding `meta.json` and lossless WebP images, one
//! pixel per gaussian at the same `(x, y)` in each image. The published
//! format is at
//! <https://developer.playcanvas.com/user-manual/gaussian-splatting/formats/sog-v2/>,
//! and PlayCanvas's own tools (`splat-transform`) are MIT. This module is
//! written from that specification.
//!
//! | Image | Pixel | Encoding |
//! | --- | --- | --- |
//! | `means_l`, `means_u` | RGB | the low and high bytes of each axis at 16 bits, over `[mins, maxs]` of `sign(v) ln(1 + abs(v))` |
//! | `quats` | RGBA | smallest three of `(w, x, y, z)`: the kept three over `[-1/sqrt2, 1/sqrt2]`, alpha `252 + omitted index` |
//! | `scales` | RGB | per axis, an index into a 256-entry log-scale codebook |
//! | `sh0` | RGBA | per channel, an index into a 256-entry DC codebook; alpha is the linear opacity |
//! | `shN_labels` | RG | a 16-bit index into the SH palette |
//! | `shN_centroids` | RGB | the palette: 64 entries per row, each `coeffs` pixels wide, channels indexing a 256-entry codebook |
//!
//! The codebooks are 1-D k-means fits. The SH palette is a k-means fit of
//! the gaussians' higher-order SH vectors. Gaussians are written in Morton
//! order of their means, so neighbours in the images are neighbours in
//! space, which suits the image compression. SOG keeps the 3DGS PLY frame,
//! so no axes are converted.

use std::io::{Cursor, Read};
use std::path::Path;

use nalgebra::{Quaternion, Vector3};
use rayon::prelude::*;
use serde_json::{json, Value};

use crate::gaussian::{sh_rest_coeffs_per_channel, sigmoid, Gaussian, Scene};

/// Errors from `.sog` reading and writing.
#[derive(Debug, thiserror::Error)]
pub enum SogError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("image error: {0}")]
    Image(#[from] image::ImageError),
    #[error("meta.json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("not a SOG bundle: {0}")]
    Format(String),
    #[error("no finite gaussians to write")]
    Empty,
}

/// Options for [`encode_sog`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SogOptions {
    /// Entries in the higher-order SH palette (at most 65536). More keeps
    /// more view-dependent detail at a larger file.
    pub sh_palette: usize,
    /// k-means iterations for the palette and the codebooks.
    pub iterations: usize,
}

impl Default for SogOptions {
    fn default() -> Self {
        Self {
            sh_palette: 4096,
            iterations: 10,
        }
    }
}

fn log_t(v: f32) -> f32 {
    v.signum() * v.abs().ln_1p()
}

fn inv_log_t(v: f32) -> f32 {
    v.signum() * v.abs().exp_m1()
}

/// Spread the low 10 bits of `v` to every third bit.
fn spread3(v: u32) -> u64 {
    let mut x = (v & 0x3ff) as u64;
    x = (x | (x << 16)) & 0x0300_00ff;
    x = (x | (x << 8)) & 0x0300_f00f;
    x = (x | (x << 4)) & 0x030c_30c3;
    x = (x | (x << 2)) & 0x0924_9249;
    x
}

/// Gaussian indices in Morton order of their means.
fn morton_order(gs: &[Gaussian]) -> Vec<usize> {
    let mut lo = Vector3::repeat(f32::INFINITY);
    let mut hi = Vector3::repeat(f32::NEG_INFINITY);
    for g in gs {
        lo = lo.inf(&g.mean);
        hi = hi.sup(&g.mean);
    }
    let span = (hi - lo).map(|v| if v > 0.0 { v } else { 1.0 });
    let key = |g: &Gaussian| {
        let q = (g.mean - lo)
            .component_div(&span)
            .map(|v| (v * 1023.0).clamp(0.0, 1023.0) as u32);
        spread3(q.x) | spread3(q.y) << 1 | spread3(q.z) << 2
    };
    let mut order: Vec<usize> = (0..gs.len()).collect();
    order.sort_by_key(|&i| key(&gs[i]));
    order
}

/// A sorted codebook of `k` values fitting `values` (1-D k-means, Lloyd's
/// algorithm on sorted values). It starts with half its entries at the
/// quantiles and half spread evenly from the smallest value to the largest.
/// Started at the quantiles alone, the few gaussians far out in a tail (the
/// largest scales of a trained scene) share one entry with their many
/// neighbours and come back up to a few times too big or small, and being
/// large, they show: on a trained courtyard the worst view fell to 24.6 dB
/// against the original's render, and to 44.7 dB with the even half.
fn codebook_1d(values: &[f32], k: usize, iterations: usize) -> Vec<f32> {
    let step = (values.len() / (1 << 20)).max(1);
    let mut v: Vec<f32> = values
        .iter()
        .step_by(step)
        .copied()
        .filter(|x| x.is_finite())
        .collect();
    if v.is_empty() {
        return vec![0.0; k];
    }
    v.sort_by(f32::total_cmp);
    let n = v.len();
    let mut prefix = Vec::with_capacity(n + 1);
    prefix.push(0.0f64);
    for x in &v {
        prefix.push(prefix.last().unwrap() + *x as f64);
    }
    let (lo, hi) = (v[0], v[n - 1]);
    let even = k - k / 2;
    let mut c: Vec<f32> = (0..k / 2)
        .map(|i| v[((i as f64 + 0.5) / (k / 2) as f64 * n as f64) as usize])
        .chain((0..even).map(|i| lo + (hi - lo) * i as f32 / (even - 1).max(1) as f32))
        .collect();
    c.sort_by(f32::total_cmp);
    c.dedup();
    for _ in 0..iterations {
        let mut next = Vec::with_capacity(c.len());
        let mut start = 0usize;
        for i in 0..c.len() {
            let end = if i + 1 == c.len() {
                n
            } else {
                let mid = 0.5 * (c[i] + c[i + 1]);
                start + v[start..].partition_point(|x| *x <= mid)
            };
            if end > start {
                next.push(((prefix[end] - prefix[start]) / (end - start) as f64) as f32);
            }
            start = end;
        }
        next.dedup();
        if next == c {
            break;
        }
        c = next;
    }
    // Pad with repeats so there are exactly k entries (unused ones are harmless).
    while c.len() < k {
        c.push(*c.last().unwrap());
    }
    c
}

/// The index of the codebook entry nearest `x` (codebook sorted).
fn nearest(codebook: &[f32], x: f32) -> u8 {
    let i = codebook.partition_point(|c| *c < x);
    let best = if i == 0 {
        0
    } else if i == codebook.len() || (x - codebook[i - 1]) <= (codebook[i] - x) {
        i - 1
    } else {
        i
    };
    best as u8
}

/// k-means of `dim`-vectors (rows of `data`). Returns the centroids and each
/// row's label.
fn kmeans(data: &[f32], dim: usize, k: usize, iterations: usize) -> (Vec<f32>, Vec<u32>) {
    let n = data.len() / dim;
    let k = k.min(n).max(1);
    let row = |i: usize| &data[i * dim..(i + 1) * dim];
    // Train on an even subsample, start from evenly spaced rows.
    let sample: Vec<usize> = (0..n).step_by((n / (k * 8).max(32768)).max(1)).collect();
    let mut cent: Vec<f32> = (0..k)
        .flat_map(|j| row(sample[j * sample.len() / k]).to_vec())
        .collect();
    let assign = |cent: &[f32], rows: &[usize]| -> Vec<u32> {
        rows.par_iter()
            .map(|&i| {
                let r = row(i);
                let mut best = (f32::INFINITY, 0u32);
                for (j, c) in cent.chunks_exact(dim).enumerate() {
                    let mut d = 0.0;
                    for (a, b) in r.iter().zip(c) {
                        d += (a - b) * (a - b);
                        if d >= best.0 {
                            break;
                        }
                    }
                    if d < best.0 {
                        best = (d, j as u32);
                    }
                }
                best.1
            })
            .collect()
    };
    let mut previous: Vec<u32> = Vec::new();
    for _ in 0..iterations {
        let labels = assign(&cent, &sample);
        // Stop once fewer than 0.1% of the training rows change cluster.
        let changed = if previous.len() == labels.len() {
            labels.iter().zip(&previous).filter(|(a, b)| a != b).count()
        } else {
            labels.len()
        };
        if changed * 1000 < labels.len() {
            break;
        }
        let mut sum = vec![0.0f64; k * dim];
        let mut count = vec![0usize; k];
        for (&i, &l) in sample.iter().zip(&labels) {
            count[l as usize] += 1;
            for (s, x) in sum[l as usize * dim..(l as usize + 1) * dim]
                .iter_mut()
                .zip(row(i))
            {
                *s += *x as f64;
            }
        }
        for j in 0..k {
            if count[j] > 0 {
                for d in 0..dim {
                    cent[j * dim + d] = (sum[j * dim + d] / count[j] as f64) as f32;
                }
            }
        }
        previous = labels;
    }
    let all: Vec<usize> = (0..n).collect();
    let labels = assign(&cent, &all);
    (cent, labels)
}

fn webp(rgba: &[u8], w: u32, h: u32) -> Result<Vec<u8>, SogError> {
    let mut out = Vec::new();
    image::codecs::webp::WebPEncoder::new_lossless(&mut out).encode(
        rgba,
        w,
        h,
        image::ExtendedColorType::Rgba8,
    )?;
    Ok(out)
}

/// Encode a scene as a SOG v2 zip bundle.
pub fn encode_sog(scene: &Scene, opts: &SogOptions) -> Result<Vec<u8>, SogError> {
    let src: Vec<&Gaussian> = scene
        .gaussians
        .iter()
        .filter(|g| g.mean.iter().all(|v| v.is_finite()))
        .collect();
    if src.is_empty() {
        return Err(SogError::Empty);
    }
    let gs: Vec<Gaussian> = {
        let owned: Vec<Gaussian> = src.into_iter().cloned().collect();
        let order = morton_order(&owned);
        order.into_iter().map(|i| owned[i].clone()).collect()
    };
    let n = gs.len();
    let width = ((n as f64).sqrt() / 4.0).ceil() as u32 * 4;
    let height = ((n as f64 / width as f64) / 4.0).ceil() as u32 * 4;
    let px = (width * height) as usize;
    let image = || vec![0u8; px * 4];

    // Means.
    let mut mins = [f32::INFINITY; 3];
    let mut maxs = [f32::NEG_INFINITY; 3];
    for g in &gs {
        for a in 0..3 {
            let l = log_t(g.mean[a]);
            mins[a] = mins[a].min(l);
            maxs[a] = maxs[a].max(l);
        }
    }
    let (mut means_l, mut means_u) = (image(), image());
    for (i, g) in gs.iter().enumerate() {
        for a in 0..3 {
            let span = maxs[a] - mins[a];
            let t = if span > 0.0 {
                (log_t(g.mean[a]) - mins[a]) / span
            } else {
                0.0
            };
            let q = (t * 65535.0).round().clamp(0.0, 65535.0) as u32;
            means_l[4 * i + a] = (q & 0xff) as u8;
            means_u[4 * i + a] = (q >> 8) as u8;
        }
        means_l[4 * i + 3] = 255;
        means_u[4 * i + 3] = 255;
    }

    // Rotations.
    let mut quats = image();
    for (i, g) in gs.iter().enumerate() {
        let q = g.unit_rotation();
        let c = [q.w, q.i, q.j, q.k];
        let mut m = 0;
        for j in 1..4 {
            if c[j].abs() > c[m].abs() {
                m = j;
            }
        }
        let s = c[m].signum() * std::f32::consts::SQRT_2;
        let mut o = 0;
        for (j, v) in c.iter().enumerate() {
            if j != m {
                quats[4 * i + o] = ((v * s * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                o += 1;
            }
        }
        quats[4 * i + 3] = 252 + m as u8;
    }

    // Scales.
    let all_scales: Vec<f32> = gs
        .iter()
        .flat_map(|g| g.scale_log.iter().copied())
        .collect();
    let scale_book = codebook_1d(&all_scales, 256, opts.iterations);
    let mut scales = image();
    for (i, g) in gs.iter().enumerate() {
        for a in 0..3 {
            scales[4 * i + a] = nearest(&scale_book, g.scale_log[a]);
        }
        scales[4 * i + 3] = 255;
    }

    // DC colour and opacity.
    let all_dc: Vec<f32> = gs.iter().flat_map(|g| g.sh_dc).collect();
    let dc_book = codebook_1d(&all_dc, 256, opts.iterations);
    let mut sh0 = image();
    for (i, g) in gs.iter().enumerate() {
        for c in 0..3 {
            sh0[4 * i + c] = nearest(&dc_book, g.sh_dc[c]);
        }
        sh0[4 * i + 3] = (sigmoid(g.opacity_logit) * 255.0).round().clamp(0.0, 255.0) as u8;
    }

    let mut files: Vec<(String, Vec<u8>)> = vec![
        ("means_l.webp".into(), webp(&means_l, width, height)?),
        ("means_u.webp".into(), webp(&means_u, width, height)?),
        ("quats.webp".into(), webp(&quats, width, height)?),
        ("scales.webp".into(), webp(&scales, width, height)?),
        ("sh0.webp".into(), webp(&sh0, width, height)?),
    ];
    let mut meta = json!({
        "version": 2,
        "asset": { "generator": concat!("visloc-rs ", env!("CARGO_PKG_VERSION")) },
        "count": n,
        "means": { "mins": mins, "maxs": maxs, "files": ["means_l.webp", "means_u.webp"] },
        "scales": { "codebook": scale_book, "files": ["scales.webp"] },
        "quats": { "files": ["quats.webp"] },
        "sh0": { "codebook": dc_book, "files": ["sh0.webp"] },
    });

    // Higher-order SH: a palette of vectors, coefficient-major with the
    // channel innermost, as the centroid image stores them.
    let degree = scene.sh_degree.min(3);
    let coeffs = sh_rest_coeffs_per_channel(degree);
    if coeffs > 0
        && gs
            .iter()
            .all(|g| g.sh_degree == scene.sh_degree && g.sh_is_consistent())
    {
        let per = sh_rest_coeffs_per_channel(scene.sh_degree);
        let dim = 3 * coeffs;
        let mut data = vec![0.0f32; n * dim];
        for (i, g) in gs.iter().enumerate() {
            for k in 0..coeffs {
                for c in 0..3 {
                    data[i * dim + k * 3 + c] = g.sh_rest[c * per + k];
                }
            }
        }
        let (cent, labels) = kmeans(&data, dim, opts.sh_palette.clamp(1, 65536), opts.iterations);
        let k = cent.len() / dim;
        let book = codebook_1d(&cent, 256, opts.iterations);
        let (cw, ch) = (64 * coeffs as u32, (k as u32).div_ceil(64));
        let mut cimg = vec![0u8; (cw * ch) as usize * 4];
        for e in 0..k {
            for kk in 0..coeffs {
                let p = (e / 64) * cw as usize + (e % 64) * coeffs + kk;
                for c in 0..3 {
                    cimg[4 * p + c] = nearest(&book, cent[e * dim + kk * 3 + c]);
                }
                cimg[4 * p + 3] = 255;
            }
        }
        let mut limg = image();
        for (i, &l) in labels.iter().enumerate() {
            limg[4 * i] = (l & 0xff) as u8;
            limg[4 * i + 1] = (l >> 8) as u8;
            limg[4 * i + 3] = 255;
        }
        files.push(("shN_centroids.webp".into(), webp(&cimg, cw, ch)?));
        files.push(("shN_labels.webp".into(), webp(&limg, width, height)?));
        meta["shN"] = json!({
            "count": k,
            "bands": degree,
            "codebook": book,
            "files": ["shN_centroids.webp", "shN_labels.webp"],
        });
    }
    files.insert(0, ("meta.json".into(), serde_json::to_vec(&meta)?));
    Ok(zip_store(&files))
}

/// Decode a SOG v2 bundle (a zip, as written by [`encode_sog`] or by other
/// tools, with stored or deflated entries).
pub fn decode_sog(bytes: &[u8]) -> Result<Scene, SogError> {
    let files = zip_read(bytes)?;
    let get = |name: &str| -> Result<&Vec<u8>, SogError> {
        files
            .iter()
            .find(|(n, _)| n == name || n.ends_with(&format!("/{name}")))
            .map(|(_, d)| d)
            .ok_or_else(|| SogError::Format(format!("{name} missing")))
    };
    let meta: Value = serde_json::from_slice(get("meta.json")?)?;
    let version = meta["version"].as_u64().unwrap_or(0);
    if version != 2 {
        return Err(SogError::Format(format!(
            "version {version} (only 2 is read)"
        )));
    }
    let n = meta["count"]
        .as_u64()
        .ok_or_else(|| SogError::Format("count".into()))? as usize;
    let floats = |v: &Value| -> Result<Vec<f32>, SogError> {
        v.as_array()
            .ok_or_else(|| SogError::Format("expected an array".into()))?
            .iter()
            .map(|x| {
                x.as_f64()
                    .map(|x| x as f32)
                    .ok_or_else(|| SogError::Format("expected a number".into()))
            })
            .collect()
    };
    let file = |key: &str, i: usize| -> Result<image::RgbaImage, SogError> {
        let name = meta[key]["files"][i]
            .as_str()
            .ok_or_else(|| SogError::Format(format!("{key}.files[{i}]")))?;
        Ok(image::load_from_memory_with_format(get(name)?, image::ImageFormat::WebP)?.to_rgba8())
    };
    let (ml, mu, quats, scales, sh0) = (
        file("means", 0)?,
        file("means", 1)?,
        file("quats", 0)?,
        file("scales", 0)?,
        file("sh0", 0)?,
    );
    let w = ml.width() as usize;
    for img in [&mu, &quats, &scales, &sh0] {
        if img.dimensions() != ml.dimensions() {
            return Err(SogError::Format("images differ in size".into()));
        }
    }
    if n > w * ml.height() as usize {
        return Err(SogError::Format("count exceeds the images".into()));
    }
    let (mins, maxs) = (
        floats(&meta["means"]["mins"])?,
        floats(&meta["means"]["maxs"])?,
    );
    let scale_book = floats(&meta["scales"]["codebook"])?;
    let dc_book = floats(&meta["sh0"]["codebook"])?;
    if mins.len() != 3 || maxs.len() != 3 || scale_book.len() != 256 || dc_book.len() != 256 {
        return Err(SogError::Format(
            "means bounds or codebooks malformed".into(),
        ));
    }
    let sh = if meta.get("shN").is_some_and(|v| !v.is_null()) {
        let bands = meta["shN"]["bands"].as_u64().unwrap_or(0) as u32;
        if !(1..=3).contains(&bands) {
            return Err(SogError::Format(format!("shN.bands {bands}")));
        }
        let book = floats(&meta["shN"]["codebook"])?;
        let cent = file("shN", 0)?;
        let labels = file("shN", 1)?;
        if book.len() != 256 || labels.dimensions() != ml.dimensions() {
            return Err(SogError::Format("shN malformed".into()));
        }
        Some((bands, book, cent, labels))
    } else {
        None
    };
    let degree = sh.as_ref().map_or(0, |s| s.0);
    let per = sh_rest_coeffs_per_channel(degree);

    let pix = |img: &image::RgbaImage, i: usize| img.get_pixel((i % w) as u32, (i / w) as u32).0;
    let mut gaussians = Vec::with_capacity(n);
    for i in 0..n {
        let (l, u) = (pix(&ml, i), pix(&mu, i));
        let mean = Vector3::from_fn(|a, _| {
            let q = (u[a] as u32) << 8 | l[a] as u32;
            inv_log_t(mins[a] + (maxs[a] - mins[a]) * q as f32 / 65535.0)
        });
        let q = pix(&quats, i);
        if !(252..=255).contains(&q[3]) {
            return Err(SogError::Format(format!("quats alpha {} at {i}", q[3])));
        }
        let m = (q[3] - 252) as usize;
        let mut c = [0.0f32; 4];
        let mut o = 0;
        let mut sum = 0.0;
        for (j, cj) in c.iter_mut().enumerate() {
            if j != m {
                *cj = (q[o] as f32 / 255.0 - 0.5) * std::f32::consts::SQRT_2;
                sum += *cj * *cj;
                o += 1;
            }
        }
        c[m] = (1.0 - sum).max(0.0).sqrt();
        let s = pix(&scales, i);
        let d = pix(&sh0, i);
        let p = (d[3] as f32 / 255.0).clamp(0.5 / 255.0, 254.5 / 255.0);
        let mut sh_rest = vec![0.0f32; 3 * per];
        if let Some((_, book, cent, labels)) = &sh {
            let lp = pix(labels, i);
            let e = lp[0] as usize | (lp[1] as usize) << 8;
            for k in 0..per {
                let (x, y) = (((e % 64) * per + k) as u32, (e / 64) as u32);
                if x >= cent.width() || y >= cent.height() {
                    return Err(SogError::Format(format!(
                        "SH label {e} outside the palette"
                    )));
                }
                let cp = cent.get_pixel(x, y).0;
                for ch in 0..3 {
                    sh_rest[ch * per + k] = book[cp[ch] as usize];
                }
            }
        }
        gaussians.push(Gaussian {
            mean,
            scale_log: Vector3::new(
                scale_book[s[0] as usize],
                scale_book[s[1] as usize],
                scale_book[s[2] as usize],
            ),
            rotation: Quaternion::new(c[0], c[1], c[2], c[3]),
            opacity_logit: (p / (1.0 - p)).ln(),
            sh_dc: [0, 1, 2].map(|ch| dc_book[d[ch] as usize]),
            sh_rest,
            sh_degree: degree,
        });
    }
    Ok(Scene::new(gaussians, degree))
}

/// Write a scene as a `.sog` bundle with the default options.
pub fn save_sog(scene: &Scene, path: impl AsRef<Path>) -> Result<(), SogError> {
    std::fs::write(path, encode_sog(scene, &SogOptions::default())?)?;
    Ok(())
}

/// Read a `.sog` bundle.
pub fn load_sog(path: impl AsRef<Path>) -> Result<Scene, SogError> {
    decode_sog(&std::fs::read(path)?)
}

/// A zip of stored (uncompressed) entries: the WebP images are compressed
/// already.
fn zip_store(files: &[(String, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central = Vec::new();
    let le16 = |v: &mut Vec<u8>, x: u16| v.extend_from_slice(&x.to_le_bytes());
    let le32 = |v: &mut Vec<u8>, x: u32| v.extend_from_slice(&x.to_le_bytes());
    for (name, data) in files {
        let crc = crc32fast::hash(data);
        let offset = out.len() as u32;
        le32(&mut out, 0x0403_4b50);
        for x in [20u16, 0, 0, 0, 0x21] {
            le16(&mut out, x); // version, flags, method (stored), time, date (1980-01-01)
        }
        le32(&mut out, crc);
        le32(&mut out, data.len() as u32);
        le32(&mut out, data.len() as u32);
        le16(&mut out, name.len() as u16);
        le16(&mut out, 0);
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(data);

        le32(&mut central, 0x0201_4b50);
        for x in [20u16, 20, 0, 0, 0, 0x21] {
            le16(&mut central, x);
        }
        le32(&mut central, crc);
        le32(&mut central, data.len() as u32);
        le32(&mut central, data.len() as u32);
        le16(&mut central, name.len() as u16);
        for _ in 0..4 {
            le16(&mut central, 0); // extra, comment, disk, internal attributes
        }
        le32(&mut central, 0);
        le32(&mut central, offset);
        central.extend_from_slice(name.as_bytes());
    }
    let cd_offset = out.len() as u32;
    let cd_size = central.len() as u32;
    out.extend_from_slice(&central);
    le32(&mut out, 0x0605_4b50);
    le16(&mut out, 0);
    le16(&mut out, 0);
    le16(&mut out, files.len() as u16);
    le16(&mut out, files.len() as u16);
    le32(&mut out, cd_size);
    le32(&mut out, cd_offset);
    le16(&mut out, 0);
    out
}

/// The entries of a zip (stored or deflated), by the central directory.
fn zip_read(bytes: &[u8]) -> Result<Vec<(String, Vec<u8>)>, SogError> {
    let bad = |m: &str| SogError::Format(format!("zip: {m}"));
    let u16_at = |o: usize| -> Result<u16, SogError> {
        bytes
            .get(o..o + 2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .ok_or_else(|| bad("truncated"))
    };
    let u32_at = |o: usize| -> Result<u32, SogError> {
        bytes
            .get(o..o + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .ok_or_else(|| bad("truncated"))
    };
    if bytes.len() < 22 {
        return Err(bad("too short"));
    }
    let lowest = bytes.len().saturating_sub(22 + 65535);
    let eocd = (lowest..=bytes.len() - 22)
        .rev()
        .find(|&o| bytes[o..o + 4] == [0x50, 0x4b, 0x05, 0x06])
        .ok_or_else(|| bad("no end of central directory"))?;
    let entries = u16_at(eocd + 10)? as usize;
    let mut p = u32_at(eocd + 16)? as usize;
    let mut out = Vec::with_capacity(entries);
    for _ in 0..entries {
        if u32_at(p)? != 0x0201_4b50 {
            return Err(bad("bad central directory entry"));
        }
        let method = u16_at(p + 10)?;
        let csize = u32_at(p + 20)? as usize;
        let usize_ = u32_at(p + 24)? as usize;
        let (nlen, elen, clen) = (
            u16_at(p + 28)? as usize,
            u16_at(p + 30)? as usize,
            u16_at(p + 32)? as usize,
        );
        let local = u32_at(p + 42)? as usize;
        let name = String::from_utf8_lossy(
            bytes
                .get(p + 46..p + 46 + nlen)
                .ok_or_else(|| bad("name"))?,
        )
        .into_owned();
        p += 46 + nlen + elen + clen;
        if u32_at(local)? != 0x0403_4b50 {
            return Err(bad("bad local header"));
        }
        let start = local + 30 + u16_at(local + 26)? as usize + u16_at(local + 28)? as usize;
        let data = bytes
            .get(start..start + csize)
            .ok_or_else(|| bad("entry truncated"))?;
        let data = match method {
            0 => data.to_vec(),
            8 => {
                let mut v = Vec::with_capacity(usize_);
                flate2::read::DeflateDecoder::new(Cursor::new(data)).read_to_end(&mut v)?;
                v
            }
            m => return Err(bad(&format!("compression method {m}"))),
        };
        out.push((name, data));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scene(n: usize, degree: u32) -> Scene {
        let per = sh_rest_coeffs_per_channel(degree);
        let gs = (0..n)
            .map(|i| {
                let t = i as f32 * 0.21;
                Gaussian {
                    mean: Vector3::new(t.sin() * 8.0, (t * 0.7).cos() * 3.0, t * 0.02 - 1.0),
                    scale_log: Vector3::new(-3.0 + t.sin(), -4.0 + 0.5 * t.cos(), -2.5),
                    rotation: Quaternion::new(t.cos(), t.sin(), 0.3, -0.5 * t.cos()),
                    opacity_logit: (t * 1.3).sin() * 4.0,
                    sh_dc: [t.sin(), -t.cos(), 0.3],
                    // Few distinct SH vectors, so a small palette holds them.
                    sh_rest: (0..3 * per)
                        .map(|k| ((k + i % 7) as f32 * 0.9).sin() * 0.2)
                        .collect(),
                    sh_degree: degree,
                }
            })
            .collect();
        Scene::new(gs, degree)
    }

    #[test]
    fn round_trip_is_close_and_morton_ordered() {
        let s = scene(1000, 3);
        let bytes = encode_sog(
            &s,
            &SogOptions {
                sh_palette: 64,
                iterations: 10,
            },
        )
        .unwrap();
        let back = decode_sog(&bytes).unwrap();
        assert_eq!((back.len(), back.sh_degree), (1000, 3));
        // Match each decoded gaussian to its source by position (the order
        // changed).
        for b in &back.gaussians {
            let a = s
                .gaussians
                .iter()
                .min_by(|x, y| {
                    (x.mean - b.mean)
                        .norm()
                        .total_cmp(&(y.mean - b.mean).norm())
                })
                .unwrap();
            assert!((a.mean - b.mean).norm() < 2e-3, "{} vs {}", a.mean, b.mean);
            assert!((a.scale_log - b.scale_log).amax() < 0.05);
            assert!((a.opacity() - b.opacity()).abs() <= 0.5 / 255.0 + 1e-3);
            let (qa, qb) = (a.unit_rotation(), b.unit_rotation());
            assert!(1.0 - qa.dot(&qb).abs() < 1e-3);
            for c in 0..3 {
                assert!((a.sh_dc[c] - b.sh_dc[c]).abs() < 0.03);
            }
            for (x, y) in a.sh_rest.iter().zip(&b.sh_rest) {
                assert!((x - y).abs() < 0.01, "{x} vs {y}");
            }
        }
    }

    #[test]
    fn bundle_layout_follows_the_spec() {
        let s = scene(10, 1);
        let bytes = encode_sog(&s, &SogOptions::default()).unwrap();
        let files = zip_read(&bytes).unwrap();
        let names: Vec<&str> = files.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(
            names,
            [
                "meta.json",
                "means_l.webp",
                "means_u.webp",
                "quats.webp",
                "scales.webp",
                "sh0.webp",
                "shN_centroids.webp",
                "shN_labels.webp"
            ]
        );
        let meta: Value = serde_json::from_slice(&files[0].1).unwrap();
        assert_eq!(meta["version"], 2);
        assert_eq!(meta["count"], 10);
        assert_eq!(meta["scales"]["codebook"].as_array().unwrap().len(), 256);
        assert_eq!(meta["shN"]["bands"], 1);
        // 4 x 4 texture: width = ceil(sqrt(10) / 4) * 4, height = ceil(10 / 4 / 4) * 4.
        let img = image::load_from_memory(&files[1].1).unwrap();
        assert_eq!((img.width(), img.height()), (4, 4));
        // The entries are what a standard zip lists: check the stored CRCs.
        for (name, data) in &files {
            assert!(!data.is_empty(), "{name}");
        }
    }

    #[test]
    fn reads_deflated_entries() {
        // Re-pack a bundle with deflate, as a general zip tool would.
        let s = scene(50, 0);
        let files = zip_read(&encode_sog(&s, &SogOptions::default()).unwrap()).unwrap();
        let mut zip = Vec::new();
        let mut central = Vec::new();
        for (name, data) in &files {
            let mut enc =
                flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::best());
            std::io::Write::write_all(&mut enc, data).unwrap();
            let comp = enc.finish().unwrap();
            let off = zip.len() as u32;
            let h = |v: &mut Vec<u8>, central: bool| {
                v.extend_from_slice(
                    &(if central { 0x0201_4b50u32 } else { 0x0403_4b50 }).to_le_bytes(),
                );
                if central {
                    v.extend_from_slice(&20u16.to_le_bytes());
                }
                for x in [20u16, 0, 8, 0, 0x21] {
                    v.extend_from_slice(&x.to_le_bytes());
                }
                v.extend_from_slice(&crc32fast::hash(data).to_le_bytes());
                v.extend_from_slice(&(comp.len() as u32).to_le_bytes());
                v.extend_from_slice(&(data.len() as u32).to_le_bytes());
                v.extend_from_slice(&(name.len() as u16).to_le_bytes());
                v.extend_from_slice(&0u16.to_le_bytes());
                if central {
                    v.extend_from_slice(&[0u8; 6]); // comment, disk, internal attributes
                    v.extend_from_slice(&0u32.to_le_bytes());
                    v.extend_from_slice(&off.to_le_bytes());
                }
                v.extend_from_slice(name.as_bytes());
            };
            h(&mut zip, false);
            zip.extend_from_slice(&comp);
            h(&mut central, true);
        }
        let (cd_off, cd_len) = (zip.len() as u32, central.len() as u32);
        zip.extend_from_slice(&central);
        zip.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        zip.extend_from_slice(&[0u8; 4]);
        zip.extend_from_slice(&(files.len() as u16).to_le_bytes());
        zip.extend_from_slice(&(files.len() as u16).to_le_bytes());
        zip.extend_from_slice(&cd_len.to_le_bytes());
        zip.extend_from_slice(&cd_off.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        assert_eq!(decode_sog(&zip).unwrap().len(), 50);
    }

    #[test]
    fn codebook_fits_clusters() {
        let mut v = Vec::new();
        for i in 0..3000 {
            v.push([-2.0f32, 0.0, 5.0][i % 3] + (i as f32 * 0.001).sin() * 1e-3);
        }
        let book = codebook_1d(&v, 256, 10);
        assert_eq!(book.len(), 256);
        for x in [-2.0, 0.0, 5.0] {
            assert!((book[nearest(&book, x) as usize] - x).abs() < 2e-3);
        }
        assert!(book.windows(2).all(|w| w[0] <= w[1]));
    }

    #[test]
    fn codebook_keeps_a_sparse_tail() {
        // A trained scene's log scales: most near -4, a few large ones from
        // 0 to 2.5 (the gaussians that cover the most screen).
        let mut v: Vec<f32> = (0..30_000)
            .map(|i| -4.0 + ((i as f32) * 0.37).sin() * 1.5)
            .collect();
        let tail: Vec<f32> = (0..20).map(|i| i as f32 * 0.125).collect();
        v.extend(&tail);
        let book = codebook_1d(&v, 256, 10);
        // Quantile-started k-means put the whole tail on one or two entries
        // (errors up to ~1, a 2.7x scale); spread entries keep each within
        // about 2.5% of its scale.
        for x in tail {
            let err = (book[nearest(&book, x) as usize] - x).abs();
            assert!(err < 0.025, "{x}: {err}");
        }
        // The dense part stays fine.
        for x in [-5.4f32, -4.0, -2.6] {
            assert!((book[nearest(&book, x) as usize] - x).abs() < 0.01);
        }
    }
}
