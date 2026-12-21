//! A tiny COLMAP map for the single-image localization tests (the same as
//! `ros2/visloc-ros2`'s tests): three fronto-parallel slabs seen from the
//! origin, and a query image rendered from a camera moved along x.

use std::path::PathBuf;

use nalgebra::Point3;
use visloc_core::types::{Camera, Landmark, LandmarkDescriptorStore, VisualMap};
use visloc_map_localize::colmap_localize::LocalizeOptions;
use visloc_vision::features::sift::{extract_sift_features, GrayImage};

use super::*;

pub const LOC_WIDTH: usize = 320;
pub const LOC_HEIGHT: usize = 240;
pub const LOC_FOCAL: f64 = 300.0;
/// The scene is three fronto-parallel slabs, one per horizontal image band
/// (rows `[0, 80)`, `[80, 160)`, `[160, 240)`), at these depths. A planar
/// scene would be degenerate for the default DLT-PnP minimal solver.
pub const BAND_DEPTHS: [f64; 3] = [4.0, 6.0, 8.0];
pub const BAND_ROWS: usize = 80;
/// Query camera translation along +x (m): shifts the bands by exactly
/// `f * tx / Z` = 12, 8 and 6 pixels.
pub const QUERY_TX: f64 = 0.16;

fn band_depth(row: f64) -> f64 {
    BAND_DEPTHS[((row.max(0.0) as usize) / BAND_ROWS).min(BAND_DEPTHS.len() - 1)]
}

pub fn loc_camera() -> Camera {
    Camera::pinhole(
        1,
        LOC_WIDTH as u32,
        LOC_HEIGHT as u32,
        LOC_FOCAL,
        LOC_FOCAL,
        LOC_WIDTH as f64 / 2.0,
        LOC_HEIGHT as f64 / 2.0,
    )
}

/// Value noise plus a few hundred random bright/dark Gaussian blobs of
/// several sizes: blob-like structure is what DoG/SIFT detects reliably.
pub fn loc_map_image() -> Vec<u8> {
    let (width, height) = (LOC_WIDTH, LOC_HEIGHT);
    let base = texture(width, height, 21);
    let mut image: Vec<f64> = base.iter().map(|&v| 0.5 * f64::from(v)).collect();
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    for _ in 0..400 {
        let cx = next() * width as f64;
        let cy = next() * height as f64;
        let sigma = 1.5 + next() * 4.0;
        let amplitude = if next() < 0.5 { -110.0 } else { 110.0 };
        let reach = (3.0 * sigma).ceil() as i64;
        for y in (cy as i64 - reach).max(0)..(cy as i64 + reach).min(height as i64) {
            for x in (cx as i64 - reach).max(0)..(cx as i64 + reach).min(width as i64) {
                let d2 = (x as f64 - cx).powi(2) + (y as f64 - cy).powi(2);
                image[y as usize * width + x as usize] +=
                    amplitude * (-d2 / (2.0 * sigma * sigma)).exp();
            }
        }
    }
    image
        .iter()
        .map(|v| (v + 64.0).round().clamp(0.0, 255.0) as u8)
        .collect()
}

/// The query rendered from a camera translated by `QUERY_TX` along x: for
/// each fronto-parallel band that is exactly a horizontal image shift.
pub fn loc_query_image() -> Vec<u8> {
    let src = loc_map_image();
    let mut out = vec![0u8; LOC_WIDTH * LOC_HEIGHT];
    for y in 0..LOC_HEIGHT {
        let shift = (LOC_FOCAL * QUERY_TX / band_depth(y as f64)).round() as i64;
        let row = shift_horizontally(
            &src[y * LOC_WIDTH..(y + 1) * LOC_WIDTH],
            LOC_WIDTH,
            1,
            shift,
        );
        out[y * LOC_WIDTH..(y + 1) * LOC_WIDTH].copy_from_slice(&row);
    }
    out
}

pub fn expected_query_center_x() -> f64 {
    QUERY_TX
}

/// Builds a tiny map: SIFT on the map image, every keypoint back-projected
/// onto its band's slab depth, seen by a camera at the origin.
pub fn synthetic_map(options: &LocalizeOptions) -> (VisualMap, LandmarkDescriptorStore) {
    let pixels: Vec<f32> = loc_map_image()
        .iter()
        .map(|&v| f32::from(v) / 255.0)
        .collect();
    let gray = GrayImage::new(LOC_WIDTH, LOC_HEIGHT, &pixels).unwrap();
    let features = extract_sift_features(&gray, &options.sift).unwrap();
    assert!(
        features.keypoints.len() > 50,
        "texture should give SIFT features, got {}",
        features.keypoints.len()
    );
    let camera = loc_camera();
    let mut map = VisualMap::new();
    map.cameras.insert(camera.id, camera.clone());
    let mut store = LandmarkDescriptorStore::new();
    for (index, (keypoint, descriptor)) in features
        .keypoints
        .iter()
        .zip(features.descriptors.iter())
        .enumerate()
    {
        let normalized = camera.normalize_pixel(keypoint).unwrap();
        let depth = band_depth(keypoint.y);
        let id = index as u64 + 1;
        map.landmarks.insert(
            id,
            Landmark::new(
                id,
                Point3::new(normalized.x * depth, normalized.y * depth, depth),
            ),
        );
        store.insert(id, descriptor.clone());
    }
    (map, store)
}

/// Writes a descriptor store in `read_landmark_descriptors_txt` format.
pub fn write_descriptor_store(store: &LandmarkDescriptorStore, path: &std::path::Path) -> PathBuf {
    use std::fmt::Write as _;
    let mut text = String::new();
    let mut entries: Vec<_> = store.iter().collect();
    entries.sort_by_key(|(id, _)| *id);
    for (id, descriptor) in entries {
        write!(text, "{id}").unwrap();
        for value in descriptor {
            write!(text, " {value}").unwrap();
        }
        text.push('\n');
    }
    std::fs::write(path, text).unwrap();
    path.to_path_buf()
}

/// Writes the synthetic map as a COLMAP text model + descriptor store into
/// `dir`; returns the descriptor store path.
pub fn write_synthetic_map(dir: &std::path::Path) -> PathBuf {
    let (map, store) = synthetic_map(&LocalizeOptions::default());
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    visloc_io::colmap::write_colmap_text_model(&map, dir).unwrap();
    write_descriptor_store(&store, &dir.join("landmark_descriptors.txt"))
}
