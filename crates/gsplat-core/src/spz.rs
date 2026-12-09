//! Reader and writer for Niantic's `.spz` splat format (feature
//! `compressed-formats`).
//!
//! SPZ quantizes each attribute into its own byte array and compresses the
//! whole with gzip. It is about a tenth of a `.ply` and keeps the
//! spherical harmonics. The format is published under the MIT license at
//! <https://github.com/nianticlabs/spz>. This module is written from that
//! specification.
//!
//! Version 3 is written: a gzip stream holding a 16-byte header (magic
//! `NGSP` as `0x5053474e`, version, point count, SH degree, fractional
//! bits, flags, a reserved byte), then per point arrays in this order:
//!
//! | Array | Bytes | Encoding |
//! | --- | --- | --- |
//! | positions | 9 | 24-bit signed fixed point per axis, `fractional_bits` after the point |
//! | alphas | 1 | `sigmoid(opacity_logit) * 255` |
//! | colours | 3 | `f_dc * 0.15 * 255 + 127.5` |
//! | scales | 3 | `(log scale + 10) * 16` |
//! | rotations | 4 | smallest three: the largest component's index in the top 2 bits, then three 10-bit sign-magnitude fields |
//! | SH | `3 * (deg+1)^2 - 3` | `x * 128 + 128`, coefficient-major with the channel innermost; 5 bits kept for degree 1, 4 above |
//!
//! Versions 2 and 3 are read (version 2 stores three bytes of rotation with
//! a non-negative `w`). Version 4 replaces gzip with zstd frames and is not
//! read here. The reference library still reads version 3.
//!
//! SPZ's own frame is RUB (x right, y up, z back), and Niantic's tools
//! convert from a PLY's RDF (x right, y down, z forward) on export. With
//! [`SpzOptions::convert_rdf_rub`] (the default) the scene is turned 180°
//! about x on writing and back on reading. That is a rotation, so
//! [`crate::edit::transform`] turns the SH colour with it. A visloc-rs scene
//! (COLMAP's RDF) therefore opens upright in SPZ viewers and reads back
//! unchanged.

use std::io::{Read, Write};
use std::path::Path;

use nalgebra::{Quaternion, UnitQuaternion, Vector3};

use crate::edit::{transform, Similarity};
use crate::gaussian::{sh_rest_coeffs_per_channel, sigmoid, Gaussian, Scene};

const MAGIC: u32 = 0x5053_474e;
const VERSION: u32 = 3;
const COLOR_SCALE: f32 = 0.15;
const SQRT1_2: f32 = std::f32::consts::FRAC_1_SQRT_2;
/// Fractional bits of the 24-bit positions when the scene fits.
const DEFAULT_FRACTIONAL_BITS: u8 = 12;
const SH1_BITS: u32 = 5;
const SH_REST_BITS: u32 = 4;

/// Errors from `.spz` reading and writing.
#[derive(Debug, thiserror::Error)]
pub enum SpzError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("not an spz file: {0}")]
    Format(String),
    #[error("spz version {0} is not supported (2 and 3 are; version 4 needs zstd)")]
    Version(u32),
    #[error("no finite gaussians to write")]
    Empty,
}

/// Options for [`encode_spz`] and [`decode_spz`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpzOptions {
    /// Turn the scene from RDF (COLMAP, PLY) to SPZ's RUB on writing, and
    /// back on reading. Default `true`.
    pub convert_rdf_rub: bool,
}

impl Default for SpzOptions {
    fn default() -> Self {
        Self {
            convert_rdf_rub: true,
        }
    }
}

fn rdf_rub() -> Similarity {
    Similarity {
        rotation: UnitQuaternion::from_axis_angle(&Vector3::x_axis(), std::f32::consts::PI),
        ..Similarity::default()
    }
}

fn to_u8(v: f32) -> u8 {
    v.round().clamp(0.0, 255.0) as u8
}

fn quantize_sh(x: f32, bits: u32) -> u8 {
    let q = ((x * 128.0).round() + 128.0).clamp(-1e6, 1e6) as i32;
    let bucket = 1i32 << (8 - bits);
    let q = (q + bucket / 2) / bucket * bucket;
    q.clamp(0, 255) as u8
}

/// The largest fractional bit count (at most 12) that keeps every
/// coordinate inside the signed 24-bit range.
fn fractional_bits(scene: &Scene) -> u8 {
    let max = scene
        .gaussians
        .iter()
        .flat_map(|g| g.mean.iter().copied())
        .filter(|v| v.is_finite())
        .fold(0.0f32, |m, v| m.max(v.abs()));
    let mut bits = DEFAULT_FRACTIONAL_BITS;
    while bits > 0 && max * (1u32 << bits) as f32 >= ((1 << 23) - 1) as f32 {
        bits -= 1;
    }
    bits
}

/// Pack a unit quaternion `(x, y, z, w)` as SPZ's smallest three.
fn pack_rotation(q: &Quaternion<f32>) -> [u8; 4] {
    let n = q.norm();
    let q = if n.is_finite() && n > 0.0 {
        q / n
    } else {
        Quaternion::identity()
    };
    let c = [q.i, q.j, q.k, q.w];
    let mut largest = 0;
    for i in 1..4 {
        if c[i].abs() > c[largest].abs() {
            largest = i;
        }
    }
    let negate = c[largest] < 0.0;
    let mut comp = largest as u32;
    for (i, &v) in c.iter().enumerate() {
        if i == largest {
            continue;
        }
        let negbit = ((v < 0.0) ^ negate) as u32;
        let mag = ((511.0 * (v.abs() / SQRT1_2) + 0.5) as u32).min(511);
        comp = (comp << 10) | (negbit << 9) | mag;
    }
    comp.to_le_bytes()
}

fn unpack_rotation_v3(b: &[u8]) -> Quaternion<f32> {
    let mut comp = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let largest = (comp >> 30) as usize;
    let mut c = [0.0f32; 4];
    let mut sum = 0.0;
    for i in (0..4).rev() {
        if i == largest {
            continue;
        }
        let mag = comp & 511;
        let neg = (comp >> 9) & 1;
        comp >>= 10;
        let v = SQRT1_2 * mag as f32 / 511.0;
        c[i] = if neg == 1 { -v } else { v };
        sum += c[i] * c[i];
    }
    c[largest] = (1.0 - sum).max(0.0).sqrt();
    Quaternion::new(c[3], c[0], c[1], c[2])
}

fn unpack_rotation_v2(b: &[u8]) -> Quaternion<f32> {
    let xyz = Vector3::new(b[0], b[1], b[2]).map(|v| v as f32 / 127.5 - 1.0);
    let w = (1.0 - xyz.norm_squared()).max(0.0).sqrt();
    Quaternion::new(w, xyz.x, xyz.y, xyz.z)
}

/// Encode a scene as a (gzip-compressed) version-3 `.spz`. Gaussians with a
/// non-finite mean are left out.
pub fn encode_spz(scene: &Scene, opts: &SpzOptions) -> Result<Vec<u8>, SpzError> {
    let mut scene = Scene::new(
        scene
            .gaussians
            .iter()
            .filter(|g| g.mean.iter().all(|v| v.is_finite()))
            .cloned()
            .collect(),
        scene.sh_degree,
    );
    if scene.is_empty() {
        return Err(SpzError::Empty);
    }
    if scene.sh_degree > 3 {
        return Err(SpzError::Format(format!(
            "SH degree {} (at most 3)",
            scene.sh_degree
        )));
    }
    if scene
        .gaussians
        .iter()
        .any(|g| g.sh_degree != scene.sh_degree || !g.sh_is_consistent())
    {
        let degree = scene.sh_degree;
        crate::edit::set_sh_degree(&mut scene, degree);
    }
    if opts.convert_rdf_rub {
        transform(&mut scene, &rdf_rub());
    }
    let n = scene.len();
    let per = sh_rest_coeffs_per_channel(scene.sh_degree);
    let bits = fractional_bits(&scene);
    let scale = (1u32 << bits) as f32;

    let mut raw = Vec::with_capacity(16 + n * (20 + 3 * per));
    raw.extend_from_slice(&MAGIC.to_le_bytes());
    raw.extend_from_slice(&VERSION.to_le_bytes());
    raw.extend_from_slice(&(n as u32).to_le_bytes());
    raw.extend_from_slice(&[scene.sh_degree as u8, bits, 0, 0]);
    for g in &scene.gaussians {
        for v in g.mean.iter() {
            let fixed = (v * scale).round() as i32;
            raw.extend_from_slice(&fixed.to_le_bytes()[..3]);
        }
    }
    for g in &scene.gaussians {
        raw.push(to_u8(sigmoid(g.opacity_logit) * 255.0));
    }
    for g in &scene.gaussians {
        for c in g.sh_dc {
            raw.push(to_u8(c * (COLOR_SCALE * 255.0) + 0.5 * 255.0));
        }
    }
    for g in &scene.gaussians {
        for s in g.scale_log.iter() {
            raw.push(to_u8((s + 10.0) * 16.0));
        }
    }
    for g in &scene.gaussians {
        raw.extend_from_slice(&pack_rotation(&g.rotation));
    }
    for g in &scene.gaussians {
        for k in 0..per {
            let bits = if k < 3 { SH1_BITS } else { SH_REST_BITS };
            for c in 0..3 {
                raw.push(quantize_sh(g.sh_rest[c * per + k], bits));
            }
        }
    }
    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    gz.write_all(&raw)?;
    Ok(gz.finish()?)
}

/// Decode a gzip `.spz` of version 2 or 3.
pub fn decode_spz(bytes: &[u8], opts: &SpzOptions) -> Result<Scene, SpzError> {
    if bytes.starts_with(b"NGSP") {
        let v = bytes
            .get(4..8)
            .map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        return Err(SpzError::Version(v));
    }
    if !bytes.starts_with(&[0x1f, 0x8b]) {
        return Err(SpzError::Format("neither gzip nor NGSP".into()));
    }
    let mut raw = Vec::new();
    flate2::read::GzDecoder::new(bytes).read_to_end(&mut raw)?;
    if raw.len() < 16 {
        return Err(SpzError::Format("header truncated".into()));
    }
    let u32_at = |o: usize| u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
    if u32_at(0) != MAGIC {
        return Err(SpzError::Format("bad magic".into()));
    }
    let version = u32_at(4);
    if !(2..=3).contains(&version) {
        return Err(SpzError::Version(version));
    }
    let n = u32_at(8) as usize;
    let degree = raw[12] as u32;
    let bits = raw[13];
    if degree > 3 {
        return Err(SpzError::Format(format!(
            "SH degree {degree} (at most 3 here)"
        )));
    }
    let per = sh_rest_coeffs_per_channel(degree);
    let rot_bytes = if version >= 3 { 4 } else { 3 };
    let need = n
        .checked_mul(9 + 1 + 3 + 3 + rot_bytes + 3 * per)
        .ok_or_else(|| SpzError::Format("point count overflows".into()))?;
    if raw.len() < 16 + need {
        return Err(SpzError::Format(format!(
            "{} bytes of data for {n} points, {need} needed",
            raw.len() - 16
        )));
    }
    let mut o = 16;
    let pos = &raw[o..o + 9 * n];
    o += 9 * n;
    let alpha = &raw[o..o + n];
    o += n;
    let color = &raw[o..o + 3 * n];
    o += 3 * n;
    let scales = &raw[o..o + 3 * n];
    o += 3 * n;
    let rots = &raw[o..o + rot_bytes * n];
    o += rot_bytes * n;
    let sh = &raw[o..o + 3 * per * n];

    let inv = 1.0 / (1u32 << bits) as f32;
    let mut gaussians = Vec::with_capacity(n);
    for i in 0..n {
        let mut mean = Vector3::zeros();
        for a in 0..3 {
            let b = &pos[9 * i + 3 * a..9 * i + 3 * a + 3];
            let mut v = b[0] as i32 | (b[1] as i32) << 8 | (b[2] as i32) << 16;
            if v & 0x80_0000 != 0 {
                v |= !0xff_ffff;
            }
            mean[a] = v as f32 * inv;
        }
        // Keep the opacity finite: bytes 0 and 255 would give infinite logits.
        let p = (alpha[i] as f32 / 255.0).clamp(0.5 / 255.0, 254.5 / 255.0);
        let rotation = if version >= 3 {
            unpack_rotation_v3(&rots[4 * i..4 * i + 4])
        } else {
            unpack_rotation_v2(&rots[3 * i..3 * i + 3])
        };
        let mut sh_rest = vec![0.0f32; 3 * per];
        for k in 0..per {
            for c in 0..3 {
                sh_rest[c * per + k] = (sh[(i * per + k) * 3 + c] as f32 - 128.0) / 128.0;
            }
        }
        gaussians.push(Gaussian {
            mean,
            scale_log: Vector3::new(scales[3 * i], scales[3 * i + 1], scales[3 * i + 2])
                .map(|s| s as f32 / 16.0 - 10.0),
            rotation,
            opacity_logit: (p / (1.0 - p)).ln(),
            sh_dc: [0, 1, 2].map(|c| (color[3 * i + c] as f32 / 255.0 - 0.5) / COLOR_SCALE),
            sh_rest,
            sh_degree: degree,
        });
    }
    let mut scene = Scene::new(gaussians, degree);
    if opts.convert_rdf_rub {
        transform(&mut scene, &rdf_rub());
    }
    Ok(scene)
}

/// Write a scene as `.spz` with the default options.
pub fn save_spz(scene: &Scene, path: impl AsRef<Path>) -> Result<(), SpzError> {
    std::fs::write(path, encode_spz(scene, &SpzOptions::default())?)?;
    Ok(())
}

/// Read a `.spz` with the default options.
pub fn load_spz(path: impl AsRef<Path>) -> Result<Scene, SpzError> {
    decode_spz(&std::fs::read(path)?, &SpzOptions::default())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scene(degree: u32) -> Scene {
        let per = sh_rest_coeffs_per_channel(degree);
        let gs = (0..200)
            .map(|i| {
                let t = i as f32 * 0.37;
                Gaussian {
                    mean: Vector3::new(t.sin() * 30.0, t.cos() * 5.0 - 2.0, t * 0.1),
                    scale_log: Vector3::new(-3.0 + t.sin(), -4.0, -2.5 + 0.1 * t.cos()),
                    rotation: Quaternion::new(t.cos(), t.sin(), 0.3 * t, -0.5),
                    opacity_logit: (t * 1.3).sin() * 4.0,
                    sh_dc: [t.sin(), -t.cos(), 0.3],
                    sh_rest: (0..3 * per)
                        .map(|k| ((k as f32 + t) * 0.7).sin() * 0.3)
                        .collect(),
                    sh_degree: degree,
                }
            })
            .collect();
        Scene::new(gs, degree)
    }

    fn same_rotation(a: &Quaternion<f32>, b: &Quaternion<f32>) -> f32 {
        let (a, b) = (a.normalize(), b.normalize());
        1.0 - a.dot(&b).abs()
    }

    #[test]
    fn round_trip_within_quantization() {
        for (degree, convert) in [(0, true), (1, false), (3, true)] {
            let s = scene(degree);
            let opts = SpzOptions {
                convert_rdf_rub: convert,
            };
            let bytes = encode_spz(&s, &opts).unwrap();
            let back = decode_spz(&bytes, &opts).unwrap();
            assert_eq!((back.len(), back.sh_degree), (s.len(), degree));
            for (a, b) in s.gaussians.iter().zip(&back.gaussians) {
                assert!((a.mean - b.mean).amax() < 1e-3, "{} vs {}", a.mean, b.mean);
                assert!((a.scale_log - b.scale_log).amax() <= 1.0 / 32.0 + 1e-4);
                assert!((a.opacity() - b.opacity()).abs() <= 0.5 / 255.0 + 1e-3);
                assert!(same_rotation(&a.rotation, &b.rotation) < 1e-4);
                for c in 0..3 {
                    assert!((a.sh_dc[c] - b.sh_dc[c]).abs() <= 0.5 / 255.0 / COLOR_SCALE + 1e-4);
                }
                for (x, y) in a.sh_rest.iter().zip(&b.sh_rest) {
                    // 4-bit buckets of 16 / 128, plus the rotation's rounding.
                    assert!((x - y).abs() <= 0.07, "{x} vs {y}");
                }
            }
        }
    }

    #[test]
    fn header_and_rub_frame() {
        let s = scene(1);
        let bytes = encode_spz(&s, &SpzOptions::default()).unwrap();
        let mut raw = Vec::new();
        flate2::read::GzDecoder::new(&bytes[..])
            .read_to_end(&mut raw)
            .unwrap();
        assert_eq!(&raw[..4], b"NGSP");
        assert_eq!(u32::from_le_bytes(raw[4..8].try_into().unwrap()), 3);
        assert_eq!(u32::from_le_bytes(raw[8..12].try_into().unwrap()), 200);
        assert_eq!((raw[12], raw[13]), (1, 12));
        assert_eq!(raw.len(), 16 + 200 * (9 + 1 + 3 + 3 + 4 + 9));
        // Raw (no conversion) shows the 180° turn about x: y and z negate.
        let raw_scene = decode_spz(
            &bytes,
            &SpzOptions {
                convert_rdf_rub: false,
            },
        )
        .unwrap();
        let (a, b) = (&s.gaussians[5].mean, &raw_scene.gaussians[5].mean);
        assert!((a.x - b.x).abs() < 1e-3 && (a.y + b.y).abs() < 1e-3 && (a.z + b.z).abs() < 1e-3);
    }

    #[test]
    fn large_scenes_drop_fractional_bits() {
        let mut s = scene(0);
        s.gaussians[0].mean.x = 5000.0;
        let back = decode_spz(
            &encode_spz(&s, &SpzOptions::default()).unwrap(),
            &SpzOptions::default(),
        )
        .unwrap();
        assert!((back.gaussians[0].mean.x - 5000.0).abs() < 0.01);
    }

    #[test]
    fn rotation_packing_is_the_spec_bit_layout() {
        // Identity: w (index 3) is largest, the other three are zero.
        assert_eq!(
            u32::from_le_bytes(pack_rotation(&Quaternion::identity())),
            3 << 30
        );
        // A negative largest component flips the sign bits of the others.
        let q = Quaternion::new(-0.8, 0.6, 0.0, 0.0);
        let comp = u32::from_le_bytes(pack_rotation(&q));
        assert_eq!(comp >> 30, 3);
        assert_eq!(
            (comp >> 20) & 0x3ff,
            (1 << 9) | ((511.0 * 0.6 / SQRT1_2 + 0.5) as u32)
        );
        assert!(same_rotation(&unpack_rotation_v3(&comp.to_le_bytes()), &q) < 1e-5);
    }

    #[test]
    fn rejects_v4_and_garbage() {
        assert!(matches!(
            decode_spz(b"NGSP\x04\0\0\0", &SpzOptions::default()),
            Err(SpzError::Version(4))
        ));
        assert!(decode_spz(b"hello", &SpzOptions::default()).is_err());
    }
}
