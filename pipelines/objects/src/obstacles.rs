//! Object candidates without a detector: whatever stands on the ground in a
//! stereo pair's points (stage 2, "candidates", of
//! `docs/object_pipeline_plan.md`).
//!
//! A detector only finds the classes it was trained on, and is sure of
//! them; this finds everything that rises from the ground, and is sure of
//! nothing. Cars, people and bicycles come out, and so do poles, walls,
//! hedges and bins. Telling them apart is the verifier's job (Phase 2).
//!
//! 1. [`disparity_points`]: the disparity on a grid of the left image, by
//!    the same matching as [`crate::box_disparity`].
//! 2. [`fit_ground_plane`]: the ground under the camera, a plane through the
//!    points below it, by RANSAC.
//! 3. [`cluster_obstacles`]: the points between `min_height` and
//!    `max_height` above the ground, binned on a bird's-eye grid, joined
//!    into clusters of touching cells; each becomes an upright box.

use std::collections::HashMap;

use nalgebra::{Matrix2, Point3, SymmetricEigen, Vector2};

use crate::stereo::{match_point, GrayView, StereoParams};

/// Settings of [`disparity_points`] and [`cluster_obstacles`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObstacleParams {
    /// Spacing of the disparity grid (4 px).
    pub step: usize,
    /// Points further than this are left out (30 m): beyond, a pixel of
    /// disparity is metres of depth.
    pub max_range: f64,
    /// Height band above the ground that counts as an obstacle (0.3 to
    /// 3.0 m): kerbs and the ground's own noise below, roofs and trees
    /// above.
    pub min_height: f64,
    pub max_height: f64,
    /// Bird's-eye cell size (0.25 m).
    pub cell: f64,
    /// Points a cell needs to count (2), and a cluster (20).
    pub min_cell_points: usize,
    pub min_points: usize,
}

impl Default for ObstacleParams {
    fn default() -> Self {
        Self {
            step: 4,
            max_range: 30.0,
            min_height: 0.3,
            max_height: 3.0,
            cell: 0.25,
            min_cell_points: 2,
            min_points: 20,
        }
    }
}

/// An upright box around a cluster of points standing on the ground.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Obstacle {
    /// The middle of its footprint, on the ground.
    pub center: Point3<f64>,
    /// Along `yaw` (the longer side) and across it, and its height (m).
    pub length: f64,
    pub width: f64,
    pub height: f64,
    pub yaw: f64,
    pub points: usize,
}

/// `(u, v, disparity)` on a grid of `step` pixels over the left image of a
/// rectified pair, where the match is unique.
pub fn disparity_points(
    left: &GrayView,
    right: &GrayView,
    step: usize,
    stereo: &StereoParams,
) -> Vec<(f64, f64, f64)> {
    let step = step.max(1);
    let mut out = Vec::new();
    for y in (0..left.height).step_by(step) {
        for x in (0..left.width).step_by(step) {
            if let Some(d) = match_point(left, right, x, y, stereo) {
                if d > 0.5 {
                    out.push((x as f64, y as f64, d));
                }
            }
        }
    }
    out
}

/// A small deterministic generator for RANSAC.
struct Lcg(u64);

impl Lcg {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) as usize) % n.max(1)
    }
}

/// The ground as `z = a x + b y + c`, from the points at least
/// `below_camera` m below `camera` (the ground and what is low on it),
/// by RANSAC (inliers within 0.1 m, slope under 15 %), refined by least
/// squares on the inliers. `None` with fewer than 30 such points.
pub fn fit_ground_plane(
    points: &[Point3<f64>],
    camera: &Point3<f64>,
    below_camera: f64,
) -> Option<[f64; 3]> {
    let low: Vec<&Point3<f64>> = points
        .iter()
        .filter(|p| p.z < camera.z - below_camera)
        .collect();
    if low.len() < 30 {
        return None;
    }
    let solve = |ps: &[&Point3<f64>]| -> Option<[f64; 3]> {
        let mut ata = nalgebra::Matrix3::<f64>::zeros();
        let mut atb = nalgebra::Vector3::<f64>::zeros();
        for p in ps {
            let row = nalgebra::Vector3::new(p.x, p.y, 1.0);
            ata += row * row.transpose();
            atb += row * p.z;
        }
        let x = ata.try_inverse()? * atb;
        Some([x[0], x[1], x[2]])
    };
    let inliers = |plane: &[f64; 3]| -> Vec<&Point3<f64>> {
        low.iter()
            .copied()
            .filter(|p| (p.z - (plane[0] * p.x + plane[1] * p.y + plane[2])).abs() < 0.1)
            .collect()
    };
    let mut rng = Lcg(0x5eed);
    let mut best: Option<([f64; 3], usize)> = None;
    for _ in 0..200 {
        let sample = [
            low[rng.below(low.len())],
            low[rng.below(low.len())],
            low[rng.below(low.len())],
        ];
        let Some(plane) = solve(&sample) else {
            continue;
        };
        if plane[0].abs() > 0.15 || plane[1].abs() > 0.15 {
            continue;
        }
        let n = inliers(&plane).len();
        if best.is_none_or(|(_, m)| n > m) {
            best = Some((plane, n));
        }
    }
    let (plane, _) = best?;
    let support = inliers(&plane);
    if support.len() < 3 {
        return Some(plane);
    }
    solve(&support).or(Some(plane))
}

/// The value at `q` (0..1) of sorted `v`.
fn quantile(v: &[f64], q: f64) -> f64 {
    v[((v.len() - 1) as f64 * q).round() as usize]
}

/// Clusters of `points` (world, z up) standing on `ground`
/// (`z = a x + b y + c`), each as an upright box. The box's sides are along the cluster's
/// principal axes, and span its points from the 5th to the 95th percentile
/// (stereo points smear along the ray).
pub fn cluster_obstacles(
    points: &[Point3<f64>],
    ground: &[f64; 3],
    params: &ObstacleParams,
) -> Vec<Obstacle> {
    let ground_at = |x: f64, y: f64| ground[0] * x + ground[1] * y + ground[2];
    let mut cells: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for (i, p) in points.iter().enumerate() {
        let h = p.z - ground_at(p.x, p.y);
        if (params.min_height..=params.max_height).contains(&h) {
            let key = (
                (p.x / params.cell).floor() as i64,
                (p.y / params.cell).floor() as i64,
            );
            cells.entry(key).or_default().push(i);
        }
    }
    cells.retain(|_, v| v.len() >= params.min_cell_points);
    let mut keys: Vec<(i64, i64)> = cells.keys().copied().collect();
    keys.sort_unstable();
    let mut seen: HashMap<(i64, i64), bool> = HashMap::new();
    let mut out = Vec::new();
    for start in keys {
        if seen.contains_key(&start) {
            continue;
        }
        let mut stack = vec![start];
        seen.insert(start, true);
        let mut members = Vec::new();
        while let Some(k) = stack.pop() {
            members.extend_from_slice(&cells[&k]);
            for dx in -1..=1 {
                for dy in -1..=1 {
                    let n = (k.0 + dx, k.1 + dy);
                    if cells.contains_key(&n) && !seen.contains_key(&n) {
                        seen.insert(n, true);
                        stack.push(n);
                    }
                }
            }
        }
        if members.len() < params.min_points {
            continue;
        }
        let xy: Vec<Vector2<f64>> = members
            .iter()
            .map(|&i| Vector2::new(points[i].x, points[i].y))
            .collect();
        let mean = xy.iter().sum::<Vector2<f64>>() / xy.len() as f64;
        let cov = xy
            .iter()
            .map(|p| (p - mean) * (p - mean).transpose())
            .sum::<Matrix2<f64>>()
            / xy.len() as f64;
        let eigen = SymmetricEigen::new(cov);
        let major = if eigen.eigenvalues[0] >= eigen.eigenvalues[1] {
            eigen.eigenvectors.column(0).into_owned()
        } else {
            eigen.eigenvectors.column(1).into_owned()
        };
        let minor = Vector2::new(-major.y, major.x);
        let mut along: Vec<f64> = xy.iter().map(|p| (p - mean).dot(&major)).collect();
        let mut across: Vec<f64> = xy.iter().map(|p| (p - mean).dot(&minor)).collect();
        let mut heights: Vec<f64> = members
            .iter()
            .map(|&i| points[i].z - ground_at(points[i].x, points[i].y))
            .collect();
        along.sort_by(f64::total_cmp);
        across.sort_by(f64::total_cmp);
        heights.sort_by(f64::total_cmp);
        let (a0, a1) = (quantile(&along, 0.05), quantile(&along, 0.95));
        let (c0, c1) = (quantile(&across, 0.05), quantile(&across, 0.95));
        let center = mean + major * (a0 + a1) / 2.0 + minor * (c0 + c1) / 2.0;
        out.push(Obstacle {
            center: Point3::new(center.x, center.y, ground_at(center.x, center.y)),
            length: (a1 - a0).max(params.cell),
            width: (c1 - c0).max(params.cell),
            height: quantile(&heights, 0.95),
            yaw: major.y.atan2(major.x),
            points: members.len(),
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A ground plane rising 2 % along x, 1.6 m under the camera, with a
    /// 4 x 1.8 x 1.5 m box of points on it 10 m ahead and a 0.3 x 0.3 x
    /// 2.5 m pole 6 m to the side.
    fn scene() -> (Vec<Point3<f64>>, Point3<f64>) {
        let ground = |x: f64, _y: f64| 0.02 * x;
        let mut pts = Vec::new();
        for i in 0..60 {
            for j in -20..20 {
                let (x, y) = (i as f64 * 0.5, j as f64 * 0.5);
                pts.push(Point3::new(x, y, ground(x, y)));
            }
        }
        for i in 0..=16 {
            for k in 0..=6 {
                for j in 0..=7 {
                    let (x, y) = (10.0 + i as f64 * 0.25, -0.9 + j as f64 * 0.257);
                    let h = 0.35 + k as f64 * 0.19;
                    if i == 0 || i == 16 || j == 0 || j == 7 || k == 6 {
                        pts.push(Point3::new(x, y, ground(x, y) + h));
                    }
                }
            }
        }
        for k in 0..12 {
            for (dx, dy) in [(0.0, 0.0), (0.2, 0.0), (0.0, 0.2), (0.2, 0.2)] {
                let (x, y) = (8.0 + dx, 6.0 + dy);
                pts.push(Point3::new(x, y, ground(x, y) + 0.4 + k as f64 * 0.18));
            }
        }
        (pts, Point3::new(0.0, 0.0, 1.6))
    }

    #[test]
    fn finds_the_ground_under_the_camera() {
        let (pts, camera) = scene();
        let plane = fit_ground_plane(&pts, &camera, 1.0).expect("a plane");
        assert!((plane[0] - 0.02).abs() < 1e-6, "{plane:?}");
        assert!(plane[1].abs() < 1e-6 && plane[2].abs() < 1e-6, "{plane:?}");
    }

    #[test]
    fn boxes_the_car_and_the_pole() {
        let (pts, camera) = scene();
        let plane = fit_ground_plane(&pts, &camera, 1.0).unwrap();
        let mut found = cluster_obstacles(&pts, &plane, &ObstacleParams::default());
        found.sort_by(|a, b| b.points.cmp(&a.points));
        assert_eq!(found.len(), 2, "{found:?}");
        let car = found[0];
        assert!(
            (car.center.x - 12.0).abs() < 0.2 && car.center.y.abs() < 0.2,
            "{car:?}"
        );
        assert!(
            (car.length - 4.0).abs() < 0.5 && (car.width - 1.8).abs() < 0.4,
            "{car:?}"
        );
        assert!((car.height - 1.5).abs() < 0.2, "{car:?}");
        let pole = found[1];
        assert!((pole.center.x - 8.1).abs() < 0.2 && (pole.center.y - 6.1).abs() < 0.2);
        assert!(pole.height > 2.0, "{pole:?}");
    }
}
