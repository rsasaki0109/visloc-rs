//! The compressed formats judged by what they are for: how close a decoded
//! splat renders to the original, plus edge cases and damaged files.
//!
//! The unit tests in `spz.rs` / `sog.rs` bound each attribute's error; these
//! render a scene before and after a round trip with the CPU renderer and
//! compare the images, and check that cut or corrupted files are refused
//! with an error, never a panic.
#![cfg(feature = "compressed-formats")]

use std::panic::AssertUnwindSafe;

use nalgebra::{Matrix3, Quaternion, Rotation3, Vector3};
use visloc_gsplat_core::gaussian::sh_rest_coeffs_per_channel;
use visloc_gsplat_core::sog::{decode_sog, encode_sog, SogOptions};
use visloc_gsplat_core::splat::{encode_splat, scene_from_splat};
use visloc_gsplat_core::spz::{decode_spz, encode_spz, SpzOptions};
use visloc_gsplat_core::{render, CameraView, Gaussian, Image, PinholeCamera, Scene};

/// A small deterministic generator (xorshift), so the scene is the same on
/// every platform.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next()
    }
}

/// A trained-looking scene: a textured back wall, a floor and a cluster of
/// small, mostly opaque gaussians, with view-dependent colour.
fn scene(degree: u32) -> Scene {
    let per = sh_rest_coeffs_per_channel(degree);
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut gs = Vec::new();
    let mut push = |rng: &mut Rng, mean: Vector3<f32>, size: f32, flat: Option<usize>| {
        let mut scale = Vector3::repeat(size.ln()) + Vector3::from_fn(|_, _| rng.range(-0.4, 0.4));
        if let Some(axis) = flat {
            scale[axis] -= 2.5;
        }
        let tone = rng.next();
        gs.push(Gaussian {
            mean,
            scale_log: scale,
            rotation: Quaternion::new(
                rng.range(-1.0, 1.0),
                rng.range(-1.0, 1.0),
                rng.range(-1.0, 1.0),
                rng.range(-1.0, 1.0),
            ),
            opacity_logit: rng.range(-1.0, 5.0),
            sh_dc: [
                (mean.x * 3.0).sin() * 0.8 + tone - 0.5,
                (mean.y * 2.0).cos() * 0.6,
                tone * 1.2 - 0.6,
            ],
            sh_rest: (0..3 * per).map(|_| rng.range(-0.15, 0.15)).collect(),
            sh_degree: degree,
        });
    };
    for _ in 0..500 {
        // The wall at z = 4 and the floor at y = 1 (y down), a few cm thick:
        // gaussians at exactly the same depth composite in file order, which
        // SOG changes, so a flat wall would measure the order, not the codec.
        let (x, y, d) = (
            rng.range(-3.0, 3.0),
            rng.range(-2.0, 1.0),
            rng.range(-0.03, 0.03),
        );
        push(&mut rng, Vector3::new(x, y, 4.0 + d), 0.12, Some(2));
        let (x, z, d) = (
            rng.range(-3.0, 3.0),
            rng.range(1.0, 4.0),
            rng.range(-0.03, 0.03),
        );
        push(&mut rng, Vector3::new(x, 1.0 + d, z), 0.12, Some(1));
    }
    for _ in 0..400 {
        let m = Vector3::new(
            rng.range(-0.8, 0.8),
            rng.range(-0.5, 0.9),
            rng.range(2.0, 3.0),
        );
        push(&mut rng, m, 0.04, None);
    }
    Scene::new(gs, degree)
}

/// Views from the front, the left and the right of the cluster.
fn views() -> Vec<CameraView> {
    let cam = PinholeCamera::new(96, 72, 84.0, 84.0, 48.0, 36.0);
    [-0.35f32, 0.0, 0.35]
        .iter()
        .map(|&yaw| {
            // Camera at distance 2.5 from (0, 0.2, 2.5), looking at it.
            let target = Vector3::new(0.0, 0.2, 2.5);
            let r: Matrix3<f32> = *Rotation3::from_euler_angles(0.0, yaw, 0.0).matrix();
            let center = target - r.transpose() * Vector3::new(0.0, 0.0, 2.5);
            CameraView::new(r, -(r * center), cam)
        })
        .collect()
}

fn psnr(a: &Image, b: &Image) -> f64 {
    let mse: f64 = a
        .rgb
        .iter()
        .zip(&b.rgb)
        .flat_map(|(p, q)| {
            (0..3).map(move |c| (p[c].clamp(0.0, 1.0) - q[c].clamp(0.0, 1.0)) as f64)
        })
        .map(|d| d * d)
        .sum::<f64>()
        / (a.rgb.len() * 3) as f64;
    -10.0 * mse.max(1e-12).log10()
}

/// The worst PSNR over the views of `back` against `orig`.
fn worst_psnr(orig: &Scene, back: &Scene) -> f64 {
    views()
        .iter()
        .map(|v| psnr(&render(orig, v, [0.0; 3]), &render(back, v, [0.0; 3])))
        .fold(f64::INFINITY, f64::min)
}

#[test]
fn renders_match_after_a_round_trip() {
    // The scene must cover the views, or a matching render proves little.
    let s = scene(3);
    for v in views() {
        let img = render(&s, &v, [0.0; 3]);
        let lit = img
            .rgb
            .iter()
            .filter(|p| p.iter().sum::<f32>() > 0.05)
            .count();
        assert!(lit * 10 > img.rgb.len() * 9, "{lit} of {}", img.rgb.len());
    }

    let spz = decode_spz(
        &encode_spz(&s, &SpzOptions::default()).unwrap(),
        &SpzOptions::default(),
    )
    .unwrap();
    let sog = decode_sog(&encode_sog(&s, &SogOptions::default()).unwrap()).unwrap();
    let small_palette = decode_sog(
        &encode_sog(
            &s,
            &SogOptions {
                sh_palette: 64,
                iterations: 10,
            },
        )
        .unwrap(),
    )
    .unwrap();
    let splat = scene_from_splat(&encode_splat(&s).unwrap()).unwrap();

    let (p_spz, p_sog, p_small, p_splat) = (
        worst_psnr(&s, &spz),
        worst_psnr(&s, &sog),
        worst_psnr(&s, &small_palette),
        worst_psnr(&s, &splat),
    );
    println!(
        "worst-view PSNR: spz {p_spz:.1} dB, sog {p_sog:.1} dB, sog with 64 SH entries \
         {p_small:.1} dB, splat (no higher-order SH) {p_splat:.1} dB"
    );
    // Measured: spz 35.5, sog 62.2, sog with 64 entries 28.1, splat 26.9 dB.
    // spz's error is almost all its 4-bit higher-order SH (the spec's
    // buckets; this scene's SH is noise, harder than a trained one's), and
    // sog's palette here has an entry per gaussian. The thresholds sit a
    // few dB under, so a quantization regression shows.
    assert!(p_spz > 33.0, "spz {p_spz}");
    assert!(p_sog > 50.0, "sog {p_sog}");
    // A small palette loses view-dependent colour, and only that.
    assert!(p_small > 25.0 && p_small < p_sog, "{p_small} {p_sog}");
    // Both keep more than .splat, which drops the higher-order SH.
    assert!(
        p_spz > p_splat && p_small > p_splat,
        "{p_spz} {p_small} {p_splat}"
    );
}

#[test]
fn every_sh_degree_round_trips() {
    for degree in 0..=3 {
        let s = scene(degree);
        let spz = decode_spz(
            &encode_spz(&s, &SpzOptions::default()).unwrap(),
            &SpzOptions::default(),
        )
        .unwrap();
        let sog = decode_sog(&encode_sog(&s, &SogOptions::default()).unwrap()).unwrap();
        for (name, back) in [("spz", &spz), ("sog", &sog)] {
            assert_eq!((back.len(), back.sh_degree), (s.len(), degree), "{name}");
            // As above: spz 35.8 dB at degree 3, 55 dB at degree 0.
            let p = worst_psnr(&s, back);
            let min = if name == "spz" && degree > 0 {
                33.0
            } else {
                50.0
            };
            assert!(p > min, "{name} degree {degree}: {p}");
        }
    }
}

#[test]
fn edge_cases() {
    let g = |mean: Vector3<f32>| Gaussian {
        mean,
        scale_log: Vector3::new(-3.0, -3.0, -3.0),
        rotation: Quaternion::identity(),
        opacity_logit: 2.0,
        sh_dc: [0.5, -0.2, 0.1],
        sh_rest: vec![0.05; 9],
        sh_degree: 1,
    };

    // Nothing to write is an error, not an empty file.
    let empty = Scene::new(Vec::new(), 1);
    assert!(encode_spz(&empty, &SpzOptions::default()).is_err());
    assert!(encode_sog(&empty, &SogOptions::default()).is_err());

    // One gaussian: codebooks and the palette with a single entry.
    let one = Scene::new(vec![g(Vector3::new(0.1, -0.2, 3.0))], 1);
    let back = decode_sog(&encode_sog(&one, &SogOptions::default()).unwrap()).unwrap();
    assert_eq!(back.len(), 1);
    assert!((back.gaussians[0].mean - one.gaussians[0].mean).norm() < 1e-3);
    let back = decode_spz(
        &encode_spz(&one, &SpzOptions::default()).unwrap(),
        &SpzOptions::default(),
    )
    .unwrap();
    assert!((back.gaussians[0].mean - one.gaussians[0].mean).norm() < 1e-3);

    // Many gaussians at one point (SOG's position range is then zero),
    // extreme opacities and scales, and quaternions that are not unit length.
    let mut odd: Vec<Gaussian> = (0..50).map(|_| g(Vector3::new(1.0, 2.0, 3.0))).collect();
    odd[0].opacity_logit = 30.0;
    odd[1].opacity_logit = -30.0;
    odd[2].scale_log = Vector3::new(-20.0, 5.0, 0.0);
    odd[3].rotation = Quaternion::new(0.0, 0.0, 0.0, 7.0);
    odd[4].rotation = Quaternion::new(-2.0, 0.0, 0.0, 0.0);
    let odd = Scene::new(odd, 1);
    for back in [
        decode_sog(&encode_sog(&odd, &SogOptions::default()).unwrap()).unwrap(),
        decode_spz(
            &encode_spz(&odd, &SpzOptions::default()).unwrap(),
            &SpzOptions::default(),
        )
        .unwrap(),
    ] {
        assert_eq!(back.len(), 50);
        for b in &back.gaussians {
            assert!(
                (b.mean - Vector3::new(1.0, 2.0, 3.0)).norm() < 1e-3,
                "{}",
                b.mean
            );
            assert!(b.opacity().is_finite() && b.scale_log.iter().all(|v| v.is_finite()));
            assert!((b.unit_rotation().norm() - 1.0).abs() < 1e-3);
        }
        let opac: Vec<f32> = back.gaussians.iter().map(|b| b.opacity()).collect();
        assert!(opac.iter().any(|&o| o > 0.99) && opac.iter().any(|&o| o < 0.01));
    }
}

/// Whether a decoder accepts the bytes.
type Decode = dyn Fn(&[u8]) -> bool;

#[test]
fn damaged_files_are_errors_not_panics() {
    let s = scene(1);
    let spz = encode_spz(&s, &SpzOptions::default()).unwrap();
    let sog = encode_sog(&s, &SogOptions::default()).unwrap();
    let mut rng = Rng(7);
    let decoders: [(&str, &[u8], &Decode); 2] = [
        ("spz", &spz, &|b| {
            decode_spz(b, &SpzOptions::default()).is_ok()
        }),
        ("sog", &sog, &|b| decode_sog(b).is_ok()),
    ];
    for (name, bytes, decode) in decoders {
        // Cut short anywhere: an error (a gzip or zip stream that ends early).
        for i in 0..40 {
            let n = (bytes.len() as f32 * rng.next()) as usize * i / 40;
            let ok = std::panic::catch_unwind(AssertUnwindSafe(|| decode(&bytes[..n])));
            assert!(
                matches!(ok, Ok(false)),
                "{name} cut at {n} of {}: {ok:?}",
                bytes.len()
            );
        }
        // Flipped bytes: whatever the result, no panic.
        for _ in 0..200 {
            let mut b = bytes.to_vec();
            for _ in 0..4 {
                let i = (b.len() as f32 * rng.next()) as usize % b.len();
                b[i] ^= 1 << ((rng.next() * 8.0) as u32 % 8);
            }
            assert!(
                std::panic::catch_unwind(AssertUnwindSafe(|| decode(&b))).is_ok(),
                "{name} panicked on flipped bytes"
            );
        }
    }
}
