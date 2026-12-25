//! The camera's rotation from the images against the gyroscope's.
//!
//! Over a short time the camera turns by the rotation vector `c`, measured
//! from tracked points, and the IMU by `g`, the integral of the gyroscope.
//! They are the same turn seen in two frames:
//!
//! ```text
//! c = s R (g(t + d) - b dt)
//! ```
//!
//! with `R` the IMU-to-camera rotation, `d` the time offset, `b` the gyroscope
//! bias and `s = 1` when the units and the focal length are right. All four
//! come out of a few hundred short turns, with no scale, gravity or SLAM.

use nalgebra::{Matrix3, Rotation3, Vector3};
use rayon::prelude::*;
use visloc_core::types::Camera;
use visloc_vision::two_view::spherical::{estimate_spherical_relative_pose, SphericalRansacConfig};

use crate::observations::PointPairs;
use crate::recording::{median, ImuSample};

/// Fewer turns than this are not compared.
pub const MIN_ROTATION_PAIRS: usize = 30;
/// Residual at which a turn counts half as an outlier, radians.
const ROBUST_SCALE: f64 = 0.5 * std::f64::consts::PI / 180.0;
/// Time offsets searched, seconds.
const MAX_OFFSET: f64 = 1.0;
/// Point noise, pixels.
const PIXEL_NOISE: f64 = 1.0;

/// The camera's rotation vector between two images.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RotationPair {
    pub chunk: usize,
    /// Nanoseconds on the camera's clock.
    pub from: i64,
    pub to: i64,
    /// Takes a direction from the first image's frame to the second's.
    pub rotation: Vector3<f64>,
}

/// Rotations between the images of `pairs`; those the points do not settle are
/// left out.
pub fn camera_rotations(
    pairs: &[PointPairs],
    timestamps: &[i64],
    camera: &Camera,
) -> Vec<RotationPair> {
    let Some(focal) = camera.pixels_per_radian() else {
        return Vec::new();
    };
    let noise = PIXEL_NOISE / focal;
    pairs
        .par_iter()
        .filter_map(|pair| {
            let (mut a, mut b) = (Vec::new(), Vec::new());
            for [p, q] in &pair.points {
                if let (Some(p), Some(q)) =
                    (camera.unit_ray_from_pixel(p), camera.unit_ray_from_pixel(q))
                {
                    a.push(p);
                    b.push(q);
                }
            }
            let rotation = relative_rotation(&a, &b, noise)?;
            Some(RotationPair {
                chunk: pair.chunk,
                from: timestamps[pair.from],
                to: timestamps[pair.to],
                rotation,
            })
        })
        .collect()
}

fn relative_rotation(a: &[Vector3<f64>], b: &[Vector3<f64>], noise: f64) -> Option<Vector3<f64>> {
    if a.len() < 10 {
        return None;
    }
    // Without parallax the essential matrix is not defined, but the rotation
    // alone explains the points.
    let mut weights = vec![1.0; a.len()];
    let mut turn = Rotation3::identity();
    let mut errors = Vec::new();
    for _ in 0..5 {
        let mut h = Matrix3::zeros();
        for ((a, b), w) in a.iter().zip(b).zip(&weights) {
            h += *w * b * a.transpose();
        }
        turn = nearest_rotation(&h, false)?;
        errors = a
            .iter()
            .zip(b)
            .map(|(a, b)| (turn * a - b).norm())
            .collect();
        for (w, e) in weights.iter_mut().zip(&errors) {
            *w = 1.0 / (1.0 + (e / noise).powi(2));
        }
    }
    if median(&mut errors) < 0.7 * noise {
        return Some(turn.scaled_axis());
    }
    let pose = estimate_spherical_relative_pose(
        a,
        b,
        &SphericalRansacConfig {
            max_angle: noise,
            // Tracks checked forwards and backwards are mostly inliers.
            iterations: 100,
            ..Default::default()
        },
    )?;
    let vector = Rotation3::from_matrix(&pose.rotation).scaled_axis();
    // Beyond 60 degrees in a fraction of a second is the other solution of
    // the essential matrix, not a camera.
    (pose.inliers.len() * 2 >= a.len() && vector.norm() < 1.0).then_some(vector)
}

/// The rotation (or, with `mirror`, the reflection) closest to `h`.
fn nearest(h: &Matrix3<f64>, mirror: bool) -> Option<Matrix3<f64>> {
    let svd = h.svd(true, true);
    let (u, vt) = (svd.u?, svd.v_t?);
    let mut d = Matrix3::identity();
    let smallest = svd.singular_values.imin();
    let sign = if mirror { -1.0 } else { 1.0 };
    d[(smallest, smallest)] = sign * (u.determinant() * vt.determinant()).signum();
    Some(u * d * vt)
}

fn nearest_rotation(h: &Matrix3<f64>, mirror: bool) -> Option<Rotation3<f64>> {
    nearest(h, mirror).map(Rotation3::from_matrix_unchecked)
}

/// The integral of the gyroscope since the first sample.
#[derive(Debug, Clone)]
struct GyroIntegral {
    start: i64,
    time: Vec<f64>,
    sum: Vec<Vector3<f64>>,
    longest_step: f64,
}

impl GyroIntegral {
    fn new(imu: &[ImuSample]) -> Option<Self> {
        let mut samples: Vec<&ImuSample> = imu
            .iter()
            .filter(|s| s.gyro.iter().all(|v| v.is_finite()))
            .collect();
        samples.sort_by_key(|s| s.timestamp);
        samples.dedup_by_key(|s| s.timestamp);
        let start = samples.first()?.timestamp;
        let time: Vec<f64> = samples
            .iter()
            .map(|s| s.timestamp.saturating_sub(start) as f64 * 1e-9)
            .collect();
        let mut sum = vec![Vector3::zeros()];
        let mut steps = Vec::new();
        for i in 1..samples.len() {
            let dt = time[i] - time[i - 1];
            steps.push(dt);
            sum.push(sum[i - 1] + 0.5 * dt * (samples[i].gyro + samples[i - 1].gyro));
        }
        Some(Self {
            start,
            time,
            sum,
            longest_step: 3.5 * median(&mut steps),
        })
    }

    /// `None` outside the samples or in a gap between them.
    fn at(&self, t: f64) -> Option<(usize, Vector3<f64>)> {
        let i = self.time.partition_point(|&x| x <= t);
        if i == 0 || i == self.time.len() {
            return None;
        }
        let (t0, t1) = (self.time[i - 1], self.time[i]);
        let f = (t - t0) / (t1 - t0);
        Some((i, self.sum[i - 1].lerp(&self.sum[i], f)))
    }

    fn between(&self, from: f64, to: f64) -> Option<Vector3<f64>> {
        let ((i, a), (j, b)) = (self.at(from)?, self.at(to)?);
        let whole = (i..=j).all(|k| self.time[k] - self.time[k - 1] <= self.longest_step);
        whole.then(|| b - a)
    }
}

/// The best match of the two rotations at one time offset.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RotationFit {
    /// IMU to camera; a reflection when fitted as one.
    pub rotation: Matrix3<f64>,
    /// Camera turn over gyroscope turn.
    pub scale: f64,
    /// Gyroscope bias, in the gyroscope's units.
    pub bias: Vector3<f64>,
    /// Seconds to add to the camera's timestamps to get the IMU's.
    pub offset: f64,
    /// Share of the turns that the fit does not explain, 0 to 1.
    pub cost: f64,
    /// Median difference between the two turns, radians.
    pub residual: f64,
    /// Spread of the turns along their second and third axes relative to the
    /// first: near zero, only one axis was turned about and the rotation
    /// around it is unknown.
    pub axes: [f64; 2],
}

/// Both rotations of one camera, ready to be matched.
#[derive(Debug, Clone)]
pub struct RotationComparison {
    gyro: GyroIntegral,
    /// Chunk, times on the IMU's clock, and the turn as the IMU would see its
    /// own: from the second frame to the first.
    turns: Vec<(usize, f64, f64, Vector3<f64>)>,
}

impl RotationComparison {
    /// `None` with fewer than [`MIN_ROTATION_PAIRS`] turns.
    pub fn new(imu: &[ImuSample], pairs: &[RotationPair]) -> Option<Self> {
        let gyro = GyroIntegral::new(imu)?;
        let turns: Vec<_> = pairs
            .iter()
            .map(|p| {
                let time = |t: i64| t.saturating_sub(gyro.start) as f64 * 1e-9;
                (p.chunk, time(p.from), time(p.to), -p.rotation)
            })
            .filter(|(_, from, to, _)| to > from && to - from < 0.5)
            .collect();
        (turns.len() >= MIN_ROTATION_PAIRS).then_some(Self { gyro, turns })
    }

    /// Median turn between the images, radians.
    pub fn median_turn(&self) -> f64 {
        median(&mut self.turns.iter().map(|t| t.3.norm()).collect::<Vec<_>>())
    }

    /// The best fit over all time offsets, as a rotation or a reflection.
    pub fn best(&self, mirror: bool) -> Option<RotationFit> {
        self.search((0.0, MAX_OFFSET), mirror, |_| true)
    }

    /// The best fit with a time offset near `offset`, as a rotation.
    pub fn best_near(&self, offset: f64) -> Option<RotationFit> {
        self.search((offset, 0.02), false, |_| true)
    }

    /// How far the time offsets of the recording's two interleaved halves are
    /// apart around `offset`, seconds.
    pub fn offset_spread(&self, offset: f64) -> Option<f64> {
        let even = self.search((offset, 0.05), false, |chunk| chunk % 2 == 0)?;
        let odd = self.search((offset, 0.05), false, |chunk| chunk % 2 == 1)?;
        Some((even.offset - odd.offset).abs())
    }

    fn search(
        &self,
        (mut center, mut half): (f64, f64),
        mirror: bool,
        keep: impl Fn(usize) -> bool + Sync,
    ) -> Option<RotationFit> {
        // Coarse steps only have to find the valley: few iterations do.
        for (step, iterations) in [(1e-2, 3), (2e-3, 5), (4e-4, 5), (1e-4, 10)] {
            let steps = (half / step).round() as i64;
            let found = (-steps..=steps)
                .into_par_iter()
                .filter_map(|i| self.fit(center + i as f64 * step, iterations, mirror, &keep))
                .min_by(|a, b| a.cost.total_cmp(&b.cost))?;
            center = found.offset;
            half = step;
        }
        self.fit(center, 10, mirror, &keep)
    }

    fn fit(
        &self,
        offset: f64,
        iterations: usize,
        mirror: bool,
        keep: impl Fn(usize) -> bool,
    ) -> Option<RotationFit> {
        let chosen = self.turns.iter().filter(|t| keep(t.0));
        let mut total = 0;
        let mut turns = Vec::with_capacity(self.turns.len());
        for (_, from, to, c) in chosen {
            total += 1;
            if let Some(g) = self.gyro.between(from + offset, to + offset) {
                turns.push((to - from, *c, g));
            }
        }
        // An offset that pushes the images off the IMU's record would win by
        // leaving nothing to explain.
        if turns.len() < MIN_ROTATION_PAIRS / 2 || turns.len() * 3 < total * 2 {
            return None;
        }
        let mut weights = vec![1.0; turns.len()];
        let (mut rotation, mut scale, mut bias) = (Matrix3::identity(), 1.0, Vector3::zeros());
        let mut errors = vec![0.0; turns.len()];
        let mut axes = [0.0; 2];
        for _ in 0..iterations {
            let mut h = Matrix3::zeros();
            for ((dt, c, g), w) in turns.iter().zip(&weights) {
                h += *w * c * (g - bias * *dt).transpose();
            }
            rotation = nearest(&h, mirror)?;
            let mut spread: Vec<f64> = h.singular_values().iter().copied().collect();
            spread.sort_by(|a, b| b.total_cmp(a));
            axes = [spread[1] / spread[0], spread[2] / spread[0]];
            let (mut cg, mut gg) = (0.0, 0.0);
            for ((dt, c, g), w) in turns.iter().zip(&weights) {
                let turned = rotation * (g - bias * *dt);
                cg += w * c.dot(&turned);
                gg += w * turned.norm_squared();
            }
            scale = (cg / gg).max(1e-6);
            let (mut sum, mut weight) = (Vector3::zeros(), 0.0);
            for ((dt, c, g), w) in turns.iter().zip(&weights) {
                sum += *w * dt * (g - rotation.transpose() * c / scale);
                weight += w * dt * dt;
            }
            bias = sum / weight;
            for (((dt, c, g), w), e) in turns.iter().zip(&mut weights).zip(&mut errors) {
                *e = (c - scale * rotation * (g - bias * *dt)).norm();
                *w = (1.0 + (*e / ROBUST_SCALE).powi(2)).powi(-2);
            }
        }
        let cost = errors
            .iter()
            .map(|e| {
                let e2 = (e / ROBUST_SCALE).powi(2);
                e2 / (1.0 + e2)
            })
            .sum::<f64>()
            / errors.len() as f64;
        Some(RotationFit {
            rotation,
            scale,
            bias,
            offset,
            cost,
            residual: median(&mut errors),
            axes,
        })
    }
}
