//! The uncompressed readers (`.ply`, `.splat`) on damaged input: a file cut
//! short, flipped bytes and lying headers are refused with an error or read
//! as something, never a panic or a huge allocation. The web viewer hands
//! them whatever a visitor drops on the page.

use std::panic::AssertUnwindSafe;

use nalgebra::{Quaternion, Vector3};
use visloc_gsplat_core::ply::{encode_ply, scene_from_ply};
use visloc_gsplat_core::splat::{encode_splat, scene_from_splat};
use visloc_gsplat_core::{Gaussian, Scene};

/// xorshift, so the inputs are the same everywhere.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn scene(n: usize) -> Scene {
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let mut r = || rng.next() * 2.0 - 1.0;
    let gaussians = (0..n)
        .map(|_| Gaussian {
            mean: Vector3::new(r(), r(), r()),
            scale_log: Vector3::new(r() - 3.0, r() - 3.0, r() - 3.0),
            rotation: Quaternion::new(r(), r(), r(), r()),
            opacity_logit: r() * 4.0,
            sh_dc: [r(), r(), r()],
            sh_rest: (0..45).map(|_| r() * 0.2).collect(),
            sh_degree: 3,
        })
        .collect();
    Scene::new(gaussians, 3)
}

/// Runs `decode` and returns whether it read the bytes, failing the test on
/// a panic.
fn no_panic(what: &str, decode: impl Fn(&[u8]) -> bool, bytes: &[u8]) -> bool {
    std::panic::catch_unwind(AssertUnwindSafe(|| decode(bytes)))
        .unwrap_or_else(|_| panic!("{what}: panicked on {} bytes", bytes.len()))
}

fn flip_bytes(what: &str, bytes: &[u8], decode: impl Fn(&[u8]) -> bool, skip: usize) {
    let mut rng = Rng(11);
    for _ in 0..300 {
        let mut b = bytes.to_vec();
        for _ in 0..4 {
            let i = skip + (((b.len() - skip) as f32 * rng.next()) as usize % (b.len() - skip));
            b[i] ^= 1 << ((rng.next() * 8.0) as u32 % 8);
        }
        no_panic(what, &decode, &b);
    }
}

#[test]
fn a_ply_cut_short_is_an_error() {
    let bytes = encode_ply(&scene(20)).unwrap();
    let read = |b: &[u8]| scene_from_ply(b).is_ok();
    assert!(read(&bytes));
    for n in (0..bytes.len()).step_by(37) {
        assert!(
            !no_panic("ply cut", read, &bytes[..n]),
            "ply cut at {n} of {} read",
            bytes.len()
        );
    }
    assert!(!read(&bytes[..bytes.len() - 1]));
}

#[test]
fn a_ply_with_flipped_bytes_never_panics() {
    let bytes = encode_ply(&scene(20)).unwrap();
    let header = bytes.windows(10).position(|w| w == b"end_header").unwrap() + 11;
    // Flipped anywhere (the header too), then only in the body, where a
    // flip must still read: the floats are taken as they come.
    flip_bytes("ply", &bytes, |b| scene_from_ply(b).is_ok(), 0);
    flip_bytes("ply body", &bytes, |b| scene_from_ply(b).is_ok(), header);
}

#[test]
fn a_ply_header_that_lies_is_an_error() {
    let bytes = encode_ply(&scene(3)).unwrap();
    let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    let header_end = bytes.windows(10).position(|w| w == b"end_header").unwrap();
    let header = text(&bytes[..header_end]);
    let body = &bytes[header_end..];
    let with = |h: String| [h.as_bytes(), body].concat();
    let cases = [
        // Far more vertices than the body holds (and than memory could).
        header.replace("element vertex 3", "element vertex 4294967295"),
        header.replace("element vertex 3", "element vertex 18446744073709551615"),
        header.replace("element vertex 3", "element vertex 99999999999999999999999"),
        header.replace("element vertex 3", "element vertex -1"),
        header.replace("element vertex 3", "element vertex"),
        // A format this reader does not take.
        header.replace("binary_little_endian", "binary_big_endian"),
        header.replace("binary_little_endian", "ascii"),
        // A required property missing.
        header.replace("property float opacity\n", ""),
        // A property of a type with no size.
        header.replace("property float x", "property bogus x"),
        // No header at all.
        String::new(),
        "ply\n".into(),
    ];
    for h in cases {
        let b = with(h.clone());
        assert!(
            !no_panic("ply header", |b| scene_from_ply(b).is_ok(), &b),
            "read a ply whose header is:\n{h}"
        );
    }
}

#[test]
fn a_splat_of_the_wrong_length_is_an_error() {
    let bytes = encode_splat(&scene(20)).unwrap();
    let read = |b: &[u8]| scene_from_splat(b).is_ok();
    assert!(read(&bytes));
    for n in 0..bytes.len() {
        if n % 32 != 0 {
            assert!(
                !no_panic("splat cut", read, &bytes[..n]),
                "splat cut at {n} read"
            );
        }
    }
    // Every byte is part of some float or colour: a flip changes a value,
    // the file still reads.
    let mut rng = Rng(5);
    for _ in 0..300 {
        let mut b = bytes.clone();
        let i = (b.len() as f32 * rng.next()) as usize % b.len();
        b[i] ^= 1 << ((rng.next() * 8.0) as u32 % 8);
        assert!(no_panic("splat flip", read, &b));
    }
}

#[test]
fn random_bytes_never_panic_either_reader() {
    let mut rng = Rng(99);
    for len in [0, 1, 3, 31, 32, 33, 64, 200, 1000, 4096] {
        for _ in 0..20 {
            let mut b: Vec<u8> = (0..len).map(|_| (rng.next() * 256.0) as u8).collect();
            no_panic("random splat", |b| scene_from_splat(b).is_ok(), &b);
            no_panic("random ply", |b| scene_from_ply(b).is_ok(), &b);
            // And behind a plausible PLY magic.
            b.splice(0..0, *b"ply\nformat binary_little_endian 1.0\n");
            no_panic("random ply body", |b| scene_from_ply(b).is_ok(), &b);
        }
    }
}
