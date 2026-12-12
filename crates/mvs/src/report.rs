//! Figures and statistics of a processing quality report, from a COLMAP
//! model: reprojection errors, the number of images that see each patch of
//! ground (Pix4D's "overlap" figure), and colour maps for the overlap and a
//! DSM. The `quality_report` example puts them in an HTML page.

use crate::model::SparseModel;
use crate::ortho::{dsm_from_points, fill_all, CellStatistic, Dsm, Grid};

/// One observation's reprojection error.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Residual {
    /// Index into `model.images`.
    pub image: usize,
    /// Pixels.
    pub error: f64,
}

/// Reprojection error of every observation of a 3D point, by projecting the
/// point through its image's camera (distortion included).
pub fn reprojection_residuals(model: &SparseModel) -> Vec<Residual> {
    let mut out = Vec::new();
    for (index, image) in model.images.iter().enumerate() {
        let Some(camera) = model.cameras.get(&image.camera_id) else {
            continue;
        };
        let (r, t) = (image.rotation(), image.translation());
        for (id, kp) in image.point3d_ids.iter().zip(&image.keypoints) {
            let Some(point) = id.and_then(|id| model.points.get(&id)) else {
                continue;
            };
            if let Some([u, v]) = camera.project(&(r * point.xyz + t)) {
                out.push(Residual {
                    image: index,
                    error: (u - kp[0]).hypot(v - kp[1]),
                });
            }
        }
    }
    out
}

/// Summary statistics of a sample.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Summary {
    pub count: usize,
    pub mean: f64,
    pub median: f64,
    pub rms: f64,
    pub p95: f64,
    pub max: f64,
}

impl Summary {
    pub fn of(values: &[f64]) -> Self {
        if values.is_empty() {
            return Self::default();
        }
        let mut v = values.to_vec();
        v.sort_by(f64::total_cmp);
        let n = v.len();
        let q = |p: f64| v[((n - 1) as f64 * p).round() as usize];
        Self {
            count: n,
            mean: v.iter().sum::<f64>() / n as f64,
            median: q(0.5),
            rms: (v.iter().map(|x| x * x).sum::<f64>() / n as f64).sqrt(),
            p95: q(0.95),
            max: v[n - 1],
        }
    }
}

/// The ground surface the overlap is counted on: the sparse points'
/// median height per cell, gaps filled, else their overall median.
pub fn ground_from_sparse(model: &SparseModel, grid: Grid) -> Dsm {
    let points: Vec<[f64; 3]> = model
        .points
        .values()
        .map(|p| [p.xyz.x, p.xyz.y, p.xyz.z])
        .collect();
    let mut dsm = dsm_from_points(grid, &points, CellStatistic::Median, 1);
    let far = (grid.width.max(grid.height) as f64) * grid.resolution;
    fill_all(&mut dsm, far);
    let mut z: Vec<f64> = points.iter().map(|p| p[2]).collect();
    let median = if z.is_empty() {
        0.0
    } else {
        z.sort_by(f64::total_cmp);
        z[z.len() / 2]
    };
    for h in &mut dsm.heights {
        if !h.is_finite() {
            *h = median as f32;
        }
    }
    dsm
}

/// For each cell of `ground`, the number of images whose frame contains
/// the cell's centre on the surface (occlusion ignored).
pub fn overlap_counts(model: &SparseModel, ground: &Dsm) -> Vec<u16> {
    let g = &ground.grid;
    let mut counts = vec![0u16; g.width * g.height];
    for image in &model.images {
        let Some(camera) = model.cameras.get(&image.camera_id) else {
            continue;
        };
        let (r, t) = (image.rotation(), image.translation());
        let (w, h) = (f64::from(camera.width), f64::from(camera.height));
        for row in 0..g.height {
            for col in 0..g.width {
                let i = row * g.width + col;
                let z = ground.heights[i];
                if !z.is_finite() {
                    continue;
                }
                let (x, y) = g.cell_center(col, row);
                let p = r * nalgebra::Vector3::new(x, y, f64::from(z)) + t;
                if let Some([u, v]) = camera.project(&p) {
                    if (0.0..w).contains(&u) && (0.0..h).contains(&v) {
                        counts[i] = counts[i].saturating_add(1);
                    }
                }
            }
        }
    }
    counts
}

/// Pix4D-style overlap colours: none transparent, 1 red, 2 orange,
/// 3 yellow, 4 light green, 5 or more green.
pub fn overlap_colour(n: u16) -> [u8; 4] {
    match n {
        0 => [0, 0, 0, 0],
        1 => [215, 25, 28, 255],
        2 => [253, 141, 60, 255],
        3 => [254, 224, 76, 255],
        4 => [166, 217, 106, 255],
        _ => [26, 150, 65, 255],
    }
}

/// A hillshaded, height-tinted RGBA image of a DSM (no data transparent),
/// one pixel per cell.
pub fn dsm_relief(dsm: &Dsm) -> Vec<u8> {
    let g = &dsm.grid;
    let (lo, hi) = dsm.height_range().unwrap_or((0.0, 1.0));
    let span = (hi - lo).max(1e-6);
    let mut out = vec![0u8; g.width * g.height * 4];
    let h = |c: usize, r: usize| dsm.heights[r * g.width + c];
    // Light from the north-west, 45 degrees up.
    let light = nalgebra::Vector3::new(-1.0f64, 1.0, 1.4).normalize();
    for r in 0..g.height {
        for c in 0..g.width {
            let z = h(c, r);
            if !z.is_finite() {
                continue;
            }
            let at = |dc: isize, dr: isize| {
                let cc = (c as isize + dc).clamp(0, g.width as isize - 1) as usize;
                let rr = (r as isize + dr).clamp(0, g.height as isize - 1) as usize;
                let v = h(cc, rr);
                if v.is_finite() {
                    f64::from(v)
                } else {
                    f64::from(z)
                }
            };
            let dzdx = (at(1, 0) - at(-1, 0)) / (2.0 * g.resolution);
            // Rows run south: north is -row.
            let dzdy = (at(0, -1) - at(0, 1)) / (2.0 * g.resolution);
            let n = nalgebra::Vector3::new(-dzdx, -dzdy, 1.0).normalize();
            let shade = 0.35 + 0.65 * n.dot(&light).max(0.0);
            let t = ((f64::from(z) - lo) / span).clamp(0.0, 1.0);
            // Blue-green-yellow-brown ramp.
            let stops = [
                (0.0, [44.0, 123.0, 182.0]),
                (0.33, [171.0, 221.0, 164.0]),
                (0.66, [253.0, 174.0, 97.0]),
                (1.0, [140.0, 81.0, 10.0]),
            ];
            let k = stops.iter().rposition(|s| s.0 <= t).unwrap_or(0).min(2);
            let (t0, c0) = stops[k];
            let (t1, c1) = stops[k + 1];
            let f = (t - t0) / (t1 - t0);
            let i = (r * g.width + c) * 4;
            for ch in 0..3 {
                out[i + ch] = ((c0[ch] + (c1[ch] - c0[ch]) * f) * shade).round() as u8;
            }
            out[i + 3] = 255;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Camera, Image, Point3D};
    use nalgebra::Vector3;
    use std::collections::HashMap;

    /// Two nadir cameras 10 m up over a flat field at z = 0.
    fn field() -> SparseModel {
        let mut cameras = HashMap::new();
        cameras.insert(
            1,
            Camera {
                id: 1,
                model: "PINHOLE".into(),
                width: 100,
                height: 100,
                params: vec![100.0, 100.0, 50.0, 50.0],
            },
        );
        // Looking down: camera z axis = world -Z, x = world X, y = world -Y.
        let q = [0.0, 1.0, 0.0, 0.0];
        let image = |id: u32, cx: f64| Image {
            id,
            camera_id: 1,
            name: format!("{id}.jpg"),
            qvec: q,
            // t = -R C with C = (cx, 0, 10): R C = (cx, 0, -10).
            tvec: [-cx, 0.0, 10.0],
            point3d_ids: vec![Some(7)],
            keypoints: vec![[50.0 + 0.5, 50.0]],
        };
        let mut points = HashMap::new();
        points.insert(
            7,
            Point3D {
                id: 7,
                xyz: Vector3::new(0.0, 0.0, 0.0),
                rgb: [0; 3],
                error: 0.0,
                track_len: 2,
            },
        );
        SparseModel {
            cameras,
            images: vec![image(1, 0.0), image(2, 6.0)],
            points,
        }
    }

    #[test]
    fn residuals_measure_the_keypoint_offset() {
        let m = field();
        let r = reprojection_residuals(&m);
        assert_eq!(r.len(), 2);
        // Image 1 sees the point at its centre; the keypoint is 0.5 px off.
        assert!((r[0].error - 0.5).abs() < 1e-9);
        // Image 2 is 6 m east: the point is 60 px left of the centre.
        assert!((r[1].error - 60.5).abs() < 1e-9);
        let s = Summary::of(&[1.0, 2.0, 3.0, 4.0]);
        assert_eq!((s.count, s.mean, s.max), (4, 2.5, 4.0));
    }

    #[test]
    fn overlap_counts_footprints() {
        let m = field();
        // Each image covers +-5 m around its nadir point.
        let grid = Grid::covering(-10.0, -2.0, 15.0, 2.0, 1.0);
        let ground = Dsm {
            grid,
            heights: vec![0.0; grid.width * grid.height],
        };
        let n = overlap_counts(&m, &ground);
        let at = |x: f64| {
            let col = ((x - grid.min_x) / grid.resolution) as usize;
            n[(grid.height / 2) * grid.width + col]
        };
        assert_eq!(at(-3.5), 1);
        assert_eq!(at(3.5), 2);
        assert_eq!(at(9.5), 1);
        assert_eq!(at(-8.5), 0);
        assert_eq!(overlap_colour(7), overlap_colour(5));
    }
}
