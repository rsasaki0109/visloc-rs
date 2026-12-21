//! Binary PLY output of fused point clouds.

use std::io::Write;
use std::path::Path;

use crate::fusion::FusedPoint;

/// `points` as a binary little-endian PLY with positions, normals and
/// colours (the layout COLMAP's `fused.ply` uses).
pub fn ply_bytes(points: &[FusedPoint]) -> Vec<u8> {
    let mut out = format!(
        "ply\nformat binary_little_endian 1.0\nelement vertex {}\n\
         property float x\nproperty float y\nproperty float z\n\
         property float nx\nproperty float ny\nproperty float nz\n\
         property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n",
        points.len()
    )
    .into_bytes();
    out.reserve(27 * points.len());
    for point in points {
        for v in point.position.iter().chain(&point.normal) {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&point.color);
    }
    out
}

/// Writes `points` to `path` as [`ply_bytes`] lays them out.
pub fn write_ply(path: &Path, points: &[FusedPoint]) -> std::io::Result<()> {
    let mut out = std::fs::File::create(path)?;
    out.write_all(&ply_bytes(points))?;
    out.flush()
}
